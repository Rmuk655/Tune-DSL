"""src/replica_fit.py (mix fitting against a reference) and the
fit_replica.py CLI, on synthetic signals only: no song files and no real
renders (the CLI test stubs the render with a NumPy model of the master
eq and master automation)."""

import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import numpy as np
import pytest

import fit_replica
import mixing
import replica_fit as rf
from audio_io import write_wav

SR = 22050

TUNE = """tempo 120
time 4/4

instrument a = sine
instrument drums = kit
instrument bass = triangle program 34 gain 0.5

pattern p {
%s}

play a p
""" % ("  note C4 : 4\n" * 10)          # 40 beats = 20 s at 120 bpm


def _noise(seconds: float, seed: int = 1, sr: int = SR) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(int(seconds * sr)) * 0.1


def _loud_corr(ref: np.ndarray, x: np.ndarray, sr: int) -> float:
    import audio_compare as ac
    Le, _ = rf.frame_loudness(ref, sr)
    La, _ = rf.frame_loudness(x, sr)
    K = ac.LOUDNESS_SMOOTH_FRAMES
    fl = lambda L: ac._smooth(np.maximum(L, L.max() - ac.LOUDNESS_RANGE_DB), K)   # noqa: E731
    return rf._best_lag(fl(Le), fl(La), 100)[0]


def test_tempo_read_from_the_tune():
    assert rf.read_tempo(TUNE) == pytest.approx(120.0)
    assert rf.read_tempo(TUNE.replace("tempo 120", "tempo 141.12")) == pytest.approx(141.12)


def test_beat_map_follows_tempo_changes():
    text = TUNE.replace("time 4/4\n", "time 4/4\ntempo 60 at bar 3\n")
    bmap = rf.BeatMap(rf.analyze_tune(text), 30.0)
    # bars 1-2 at 120 bpm (8 beats = 4 s), then 1 s per beat
    assert bmap.to_sec(8.0) == pytest.approx(4.0, abs=1e-6)
    assert bmap.to_sec(10.0) == pytest.approx(6.0, abs=1e-6)
    assert bmap.to_beat(6.0) == pytest.approx(10.0, abs=1e-6)


def test_eq_fit_recovers_a_known_tilt():
    render = _noise(30.0, sr=44100)
    truth = [mixing.EqBand("lowshelf", 120.0, 4.0), mixing.EqBand("highshelf", 8000.0, -3.0)]
    ref = mixing.apply_eq(render.copy(), truth, 44100)
    bands, info = rf.fit_eq(ref, render, 44100)
    got = {b.kind: b.gain_db for b in bands}
    assert got.get("lowshelf", 0.0) == pytest.approx(4.0, abs=1.0)
    assert got.get("highshelf", 0.0) == pytest.approx(-3.0, abs=1.0)
    assert all(abs(b.gain_db) <= 1.0 for b in bands if b.kind == "peak")
    assert not any(b.kind in ("lowpass", "highpass") for b in bands)
    assert info["rms_db_after"] < 0.5 * info["rms_db_before"]


def test_eq_refit_predicts_no_gain_when_the_bands_already_fit():
    render = _noise(30.0, sr=44100)
    truth = [mixing.EqBand("lowshelf", 120.0, 4.0), mixing.EqBand("highshelf", 8000.0, -3.0)]
    ref = mixing.apply_eq(render.copy(), truth, 44100)
    bands, info = rf.fit_eq(ref, render, 44100)
    assert info["predicted_gain_db"] > 1.0                  # first fit: large predicted gain
    fitted = mixing.apply_eq(render.copy(), bands, 44100)
    _, info2 = rf.fit_eq(ref, fitted, 44100, prior=bands)   # refit on the eq'd render
    assert info2["predicted_gain_db"] < 0.1


def test_round_two_eq_is_skipped_when_no_gain_is_predicted():
    """Round 2 renders no eq candidate when the refit predicts no gain
    (the stub render applies the master eq exactly)."""
    sr = 44100
    render = _noise(20.0, sr=sr)
    ref = mixing.apply_eq(render.copy(), [mixing.EqBand("lowshelf", 120.0, 4.0)], sr)
    calls = []

    def stub(text: str) -> str:
        calls.append(text)
        _, st = rf.split_fitted(text)
        path = os.path.join(stub.dir, f"r{len(calls)}.wav")
        write_wav(path, mixing.apply_eq(render.copy(), st.eq, sr).astype(np.float32), sr, "float32")
        return path

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        stub.dir = d
        _, rep = rf.fit_replica(ref, sr, TUNE, stub, config=rf.FitConfig(rounds=2, steps=("eq",),
                                                                        stop_below=-1.0,
                                                                        eq_probe_renders=0),
                                log=lambda m: None)
    eqs = [s for s in rep["steps"] if s["step"] == "eq"]
    assert eqs[0]["kept"] and len(eqs) == 2
    assert eqs[1]["S_after"] is None and "predicted spectral gain" in eqs[1]["info"]["note"]
    assert len(calls) == 2                                   # draft + round-1 candidate only


def test_a_dropped_candidate_is_not_rendered_again():
    """The stub renderer applies the eq inverted, so the eq candidate lowers
    S and is dropped; round 2 fits the same candidate and must not render it."""
    sr = 22050
    render = _noise(20.0, sr=sr)
    ref = mixing.apply_eq(render.copy(), [mixing.EqBand("lowshelf", 120.0, 5.0)], sr)
    calls = []

    def stub(text: str) -> str:
        calls.append(text)
        _, st = rf.split_fitted(text)
        inv = [mixing.EqBand(b.kind, b.freq, -b.gain_db, b.q) for b in st.eq]
        path = os.path.join(stub.dir, f"r{len(calls)}.wav")
        write_wav(path, mixing.apply_eq(render.copy(), inv, sr).astype(np.float32), sr, "float32")
        return path

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        stub.dir = d
        _, rep = rf.fit_replica(ref, sr, TUNE, stub, log=lambda m: None,
                                config=rf.FitConfig(rounds=2, steps=("eq",), stop_below=-1.0,
                                                    eq_probe_renders=0, eq_skip_below_db=-99.0))
    eqs = [s for s in rep["steps"] if s["step"] == "eq"]
    assert not eqs[0]["kept"] and eqs[1]["S_after"] is None
    assert "earlier dropped" in eqs[1]["info"]["note"] and len(calls) == 2


def test_eq_probe_starts_from_the_current_bands_when_the_refit_is_worse():
    """Inverted-eq renderer: the spectral refit lowers S, so the probe
    starts from the current (empty) eq and climbs the other way, moving a
    band further while S rises (not stopped by a per-band budget)."""
    sr = 22050
    render = _noise(20.0, sr=sr)
    ref = mixing.apply_eq(render.copy(), [mixing.EqBand("lowshelf", 120.0, 5.0)], sr)
    calls = []

    def stub(text: str) -> str:
        calls.append(text)
        _, st = rf.split_fitted(text)
        inv = [mixing.EqBand(b.kind, b.freq, -b.gain_db, b.q) for b in st.eq]
        path = os.path.join(stub.dir, f"r{len(calls)}.wav")
        write_wav(path, mixing.apply_eq(render.copy(), inv, sr).astype(np.float32), sr, "float32")
        return path

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        stub.dir = d
        _, rep = rf.fit_replica(ref, sr, TUNE, stub, log=lambda m: None,
                                config=rf.FitConfig(steps=("eq",), eq_probe_renders=12))
    eq = rep["steps"][0]
    assert eq["info"]["probe_start"] == "current" and eq["info"]["refit_S"] < rep["S0"]
    assert eq["kept"] and rep["S"] > rep["S0"]
    moves = [p for p in eq["info"]["probe"] if p["band"] == "lowshelf 120"]
    assert sum(p["better"] for p in moves) >= 2 and all(p["delta_db"] < 0 for p in moves if p["better"])
    assert len(calls) <= 1 + 1 + 12


def test_shift_eq_band_adds_clips_and_drops():
    bands = [mixing.EqBand("lowpass", 14000.0), mixing.EqBand("peak", 350.0, -1.0, 1.0)]
    up = rf.shift_eq_band(bands, 0, 2.0)                       # lowshelf absent: added
    assert [b.kind for b in up] == ["lowpass", "lowshelf", "peak"] and up[1].gain_db == 2.0
    assert rf.shift_eq_band([mixing.EqBand("lowshelf", 120.0, 9.0)], 0, 2.0) is None   # at bound
    assert rf.shift_eq_band([mixing.EqBand("lowshelf", 120.0, 8.0)], 0, 2.0)[0].gain_db == 9.0
    gone = rf.shift_eq_band(bands, 1, 1.0)                     # -1 + 1 = 0 dB: dropped
    assert [b.kind for b in gone] == ["lowpass"]


def test_eq_probe_finds_what_the_spectral_fit_misses():
    """The stub renderer applies the master eq at half strength (a renderer
    whose response differs from the eq model): the spectral fit under-shoots,
    the S-gated probe moves the band further and S rises."""
    sr = 22050
    render = _noise(20.0, sr=sr)
    ref = mixing.apply_eq(render.copy(), [mixing.EqBand("lowshelf", 120.0, 5.0)], sr)
    calls = []

    def stub(text: str) -> str:
        calls.append(text)
        _, st = rf.split_fitted(text)
        half = [mixing.EqBand(b.kind, b.freq, b.gain_db / 2, b.q) for b in st.eq]
        path = os.path.join(stub.dir, f"r{len(calls)}.wav")
        write_wav(path, mixing.apply_eq(render.copy(), half, sr).astype(np.float32), sr, "float32")
        return path

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        stub.dir = d
        _, rep = rf.fit_replica(ref, sr, TUNE, stub, config=rf.FitConfig(steps=("eq",), eq_probe_renders=4),
                                log=lambda m: None)
    eq = rep["steps"][0]
    assert eq["kept"] and eq["info"]["probe_gain"] > 0
    assert 1 <= len(eq["info"]["probe"]) <= 4 and len(calls) <= 1 + 1 + 4
    assert any(line.startswith("eq lowshelf") and float(line.split()[4]) >= 5.5 for line in eq["info"]["bands"])


def test_gains_half_step_wins_when_the_full_step_overshoots():
    """Stub renderer that doubles every instrument gain in dB: the full gain
    step overshoots, the half step lands on the reference balance."""
    import re
    t = np.arange(int(20 * SR)) / SR
    src = {"a": 0.3 * np.sin(2 * np.pi * 440.0 * t), "drums": _noise(20.0, seed=7) * 0.3,
           "bass": 0.3 * np.sin(2 * np.pi * 55.0 * t)}
    roles = {"a": "other", "drums": "drums", "bass": "bass"}
    want = {"a": 1.0, "drums": 0.5, "bass": 2.0}
    stems = {roles[k]: want[k] * v for k, v in src.items()}
    ref = sum(stems.values())

    def stub(text: str) -> str:
        g = {m.group(1): float(m.group(3) or 1.0)
             for m in re.finditer(r"^instrument (\w+) = [^\n]*?(gain ([\d.e-]+))?\s*$", text, re.M)}
        x = sum(g.get(k, 1.0) ** 2 * v for k, v in src.items())
        stub.n += 1
        p = os.path.join(stub.dir, f"g{stub.n}.wav")
        write_wav(p, (0.9 * x / max(1e-9, float(np.abs(x).max()))).astype(np.float32), SR, "float32")
        return p

    import tempfile
    tune = TUNE.replace("program 34 gain 0.5", "program 34")
    with tempfile.TemporaryDirectory() as d:
        stub.dir, stub.n = d, 0
        _, rep = rf.fit_replica(ref, SR, tune, stub, stems=stems,
                                config=rf.FitConfig(steps=("gains",)), log=lambda m: None)
    st = rep["steps"][0]
    assert st["kept"] and st["info"]["chosen"] == "half"
    assert st["info"]["half_step_S"] > st["info"]["full_step_S"]


def test_eq_fit_adds_a_lowpass_where_the_reference_has_nothing():
    render = _noise(20.0, sr=44100)
    spec = np.fft.rfft(render)
    spec[np.fft.rfftfreq(len(render), 1 / 44100) > 12000.0] = 0.0     # a lossy file's brickwall
    ref = np.fft.irfft(spec, len(render))
    bands, _ = rf.fit_eq(ref, render, 44100)
    lp = [b for b in bands if b.kind == "lowpass"]
    assert len(lp) == 1 and 10000.0 <= lp[0].freq <= 15000.0
    bands, _ = rf.fit_eq(render, render, 44100)                          # same file: nothing
    assert bands == []


def test_compressor_only_when_the_render_is_more_dynamic():
    t = np.arange(int(20 * SR)) / SR
    steady = _noise(20.0) * 0.5
    swing = steady * (0.2 + 1.8 * (np.sin(2 * np.pi * 0.1 * t) > 0))   # +-9 dB sections
    comp, _ = rf.fit_compressor(steady, swing, SR)
    assert comp is not None and comp.ratio > 1.5
    comp, info = rf.fit_compressor(swing, steady, SR)
    assert comp is None and "note" in info


def test_silence_detection_and_tail_cut():
    tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(5 * SR)) / SR)
    ref = np.concatenate([np.zeros(2 * SR), tone, np.zeros(3 * SR)])
    start, end = rf.active_span(ref, SR)
    assert start == pytest.approx(2.0, abs=0.1) and end == pytest.approx(7.0, abs=0.1)
    render = np.concatenate([np.zeros(2 * SR), tone, tone[: 3 * SR]])   # plays on to 10 s
    pts, info = rf.fit_cut(ref, render, SR, None)
    assert pts is not None and "tail_cut_sec" in info and "lead_cut_sec" not in info
    cut = [t for t, v in pts if v is not None and v <= rf.CUT_LEVEL_DB]
    assert min(cut) == pytest.approx(7.0, abs=0.5)
    pts, info = rf.fit_cut(ref, ref.copy(), SR, None)
    assert pts is None
    lead = np.concatenate([tone[: 2 * SR], tone, np.zeros(3 * SR)])        # starts 2 s early
    pts, info = rf.fit_cut(ref, lead, SR, None)
    assert pts is not None and info["lead_cut_sec"] == pytest.approx(1.9, abs=0.2)


def test_automation_fit_raises_loudness_correlation():
    sr = SR
    render = _noise(20.0, seed=3)
    t = np.arange(len(render)) / sr
    env_db = np.where((t // 2) % 2 == 0, 0.0, -10.0) + 3.0 * np.sin(2 * np.pi * t / 7.0)
    ref = _noise(20.0, seed=4) * 10 ** (env_db / 20)
    bmap = rf.BeatMap(rf.analyze_tune(TUNE), 20.0)
    before = _loud_corr(ref, render, sr)
    pts, info = rf.fit_automation(ref, render, sr, bmap, None, res_beats=1.0, smooth=0.02)
    assert len(pts) > 5 and max(v for _, v in pts if v is not None) == pytest.approx(0.0)
    gain = 10 ** (rf.curve_db(pts, t) / 20)
    after = _loud_corr(ref, render * gain, sr)
    assert after > before + 0.3
    assert info["loud_corr_sim_after"] > info["loud_corr_sim_before"]


def test_apply_mix_round_trip_and_gains_apply_once():
    st = rf.MixState(eq=[mixing.EqBand("lowshelf", 120.0, 2.0), mixing.EqBand("lowpass", 15000.0)],
                     compressor=mixing.Compressor(threshold_db=-18.0, ratio=3.0, attack_sec=0.02,
                                                  release_sec=0.15),
                     automation=[(0.0, -3.0), (10.0, -6.0), (19.0, rf.CUT_LEVEL_DB)],
                     gains={"bass": 2.0, "drums": 0.5})
    text = rf.apply_mix(TUNE, st)
    res = rf.analyze_tune(text)
    assert res.master is not None and res.master.compressor is not None
    assert res.master.compressor.ratio == pytest.approx(3.0)
    assert "gain 1\n" in text or "program 34 gain 1" in text       # 0.5 * 2
    assert "drums = kit gain 0.5" in text
    base, back = rf.split_fitted(text)
    assert [rf._eq_line(b) for b in back.eq] == [rf._eq_line(b) for b in st.eq]
    assert back.automation is not None and back.automation[-1][1] == pytest.approx(rf.CUT_LEVEL_DB)
    again = rf.apply_mix(base, back)
    assert again == text                      # refit of a fitted file: same text, gains once
    # a fitted compressor or automation replaces the tune's own master ones
    own = TUNE + "compress ratio 2\nautomate volume [0: -2 dB, 8: -4 dB]\nfade out 2 beats\n"
    text2 = rf.apply_mix(own, st)
    rf.analyze_tune(text2)
    assert text2.count(rf.REPLACED_PREFIX) == 3


def test_instrument_roles():
    res = rf.analyze_tune(TUNE)
    assert rf.instrument_roles(res, ["drums", "bass", "other"]) == {
        "a": "other", "drums": "drums", "bass": "bass"}
    assert rf.instrument_roles(res, ["drums", "other"]) == {"a": "other", "drums": "drums"}


def _stub_renderer(base_audio: np.ndarray, out_dir: str):
    """Render model: base_audio through the tune's master eq bands and
    master automation (no synthesis)."""
    n = {"i": 0}

    def render(text: str) -> str:
        res = rf.analyze_tune(text)
        x = base_audio.copy()
        if res.master is not None:
            x = mixing.apply_eq(x, [b for b in res.master.eq if b.kind in mixing.EQ_HAS_GAIN], SR)
        if res.master_volume:
            x = x * mixing.automation_gain(mixing.automation_pieces(res.master_volume, SR), len(x))
        x = 0.9 * x / max(1e-9, float(np.abs(x).max()))
        n["i"] += 1
        p = os.path.join(out_dir, f"stub{n['i']}.wav")
        write_wav(p, x.astype(np.float32), SR, "float32")
        return p

    return render


def test_cli_smoke_with_stub_render(tmp_path):
    t = np.arange(int(20 * SR)) / SR
    tones = sum(0.2 * np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0))
    base = tones + _noise(20.0, seed=5) * 0.3
    env_db = np.where((t // 4) % 2 == 0, 0.0, -8.0)
    ref = mixing.apply_eq(base.copy(), [mixing.EqBand("lowshelf", 120.0, 5.0)], SR) * 10 ** (env_db / 20)
    ref[int(17 * SR):] = 0.0                     # the reference stops at 17 s
    song = tmp_path / "song.wav"
    write_wav(str(song), (0.9 * ref / np.abs(ref).max()).astype(np.float32), SR, "float32")
    draft = tmp_path / "draft.tune"
    draft.write_text(TUNE, encoding="utf-8")
    out = tmp_path / "fitted.tune"
    rep = tmp_path / "report.json"
    code = fit_replica.main([str(song), str(draft), "-o", str(out), "--steps", "eq,cut,auto",
                             "--no-parts", "--report", str(rep), "--work-dir", str(tmp_path / "w")],
                            render_fn=_stub_renderer(base, str(tmp_path)))
    assert code == 0
    fitted = out.read_text(encoding="utf-8")
    rf.analyze_tune(fitted)
    assert rf.BLOCK_BEGIN in fitted and "automate volume" in fitted
    report = json.loads(rep.read_text(encoding="utf-8"))
    assert report["S"] > report["S0"] + 0.05
    assert report["gate_renderer"] == "cpp" and report["fit_seconds"] >= 0
    assert [s["step"] for s in report["steps"]] == ["eq", "cut", "auto"]
    assert all(s["kept"] for s in report["steps"] if s["step"] in ("cut", "auto"))
    assert draft.read_text(encoding="utf-8") == TUNE        # the draft is never touched
    assert fit_replica.main([str(song), str(draft), "-o", str(draft)]) == 1


def test_sf2_renders_go_through_the_python_backend():
    # tune.py rejects --renderer sf2 with --backend cpp
    assert fit_replica.RENDER_ARGS["sf2"] == ["--backend", "python", "--renderer", "sf2"]
    assert fit_replica.RENDER_ARGS["cpp"] == ["--backend", "cpp"]
    r = fit_replica.make_render_fn("sf2", ".")
    assert isinstance(r, fit_replica.Renderer) and r.count == 0


def test_slope_limit_holds_and_leaves_cuts_alone():
    p = np.array([0.0, -20.0, 0.0, 0.0, rf.CUT_LEVEL_DB, 0.0])
    fixed = np.array([False, False, False, False, True, False])
    q = rf.limit_slope(p, np.full(6, 2.0), fixed)
    d = np.abs(np.diff(q))
    assert d[0] <= 2.0 + 1e-9 and d[1] <= 2.0 + 1e-9 and d[2] <= 2.0 + 1e-9
    assert q[4] == rf.CUT_LEVEL_DB                      # the cut point is not moved
    res = rf.analyze_tune(TUNE.replace("time 4/4", "time 3/4"))
    assert rf.bar_beats_at(res, np.array([0.0, 10.0])) == pytest.approx([3.0, 3.0])


def test_automation_slope_limit_costs_little_and_is_reported():
    render = _noise(20.0, seed=3)
    t = np.arange(len(render)) / SR
    env_db = np.where((t // 2) % 2 == 0, 0.0, -10.0)           # 10 dB steps
    ref = _noise(20.0, seed=4) * 10 ** (env_db / 20)
    bmap = rf.BeatMap(rf.analyze_tune(TUNE), 20.0)
    free, fi = rf.fit_automation(ref, render, SR, bmap, None, res_beats=0.5)
    lim, li = rf.fit_automation(ref, render, SR, bmap, None, res_beats=0.5, max_db_per_bar=8.0)
    assert fi["db_per_bar_max"] > 8.0
    assert li["db_per_bar_max"] <= 8.0 + 0.5                 # 0.1 dB rounding
    assert li["loud_corr_sim_after"] > li["loud_corr_sim_before"]
    assert li["loud_corr_sim_after"] <= fi["loud_corr_sim_after"] + 1e-3


def test_joint_automation_and_eq_use_every_render():
    a = _noise(20.0, seed=3)
    b = mixing.apply_eq(_noise(20.0, seed=7), [mixing.EqBand("highshelf", 8000.0, -6.0)], SR)
    t = np.arange(len(a)) / SR
    ref = _noise(20.0, seed=4) * 10 ** (np.where((t // 2) % 2 == 0, 0.0, -10.0) / 20)
    bmap = rf.BeatMap(rf.analyze_tune(TUNE), 20.0)
    pts, info = rf.fit_automation(ref, a, SR, bmap, None, others=[b])
    assert info["renders_fitted"] == 2
    g = 10 ** (rf.curve_db(pts, t) / 20)
    assert _loud_corr(ref, a * g, SR) > _loud_corr(ref, a, SR) + 0.3
    assert _loud_corr(ref, b * g, SR) > _loud_corr(ref, b, SR) + 0.3
    one, _ = rf.fit_eq(a, a, SR)
    both, _ = rf.fit_eq(a, a, SR, others=[b])                 # mean level: b is dark up top
    assert one == [] and any(x.kind == "highshelf" and x.gain_db > 0 for x in both)


def test_gain_shares_predicted_without_renders():
    assert rf.predict_shares({"a": 0.5, "b": 0.5}, {"a": 2.0}) == pytest.approx({"a": 0.8, "b": 0.2})

    def no_render(text):
        raise AssertionError("must not render")
    stems = {"drums": _noise(5.0, 1), "bass": _noise(5.0, 2) * 2, "other": _noise(5.0, 3)}
    gains, info = rf.fit_gains(TUNE, rf.MixState(), _noise(5.0, 9), SR, stems, no_render,
                               shares={"drums": 0.2, "bass": 0.2, "other": 0.6})
    assert info["shares_measured"] is False and gains["bass"] > 1.0


def test_joint_fit_gates_on_the_mean_of_both_renderers(tmp_path):
    t = np.arange(int(20 * SR)) / SR
    base = sum(0.2 * np.sin(2 * np.pi * f * t) for f in (261.6, 329.6)) + _noise(20.0, seed=5) * 0.3
    ref = base * 10 ** (np.where((t // 4) % 2 == 0, 0.0, -8.0) / 20)
    dark = mixing.apply_eq(base.copy(), [mixing.EqBand("highshelf", 4000.0, -6.0)], SR)
    cfg = rf.FitConfig(steps=("eq", "auto"), max_db_per_bar=12.0)
    alt = tmp_path / "alt"
    alt.mkdir()
    text, rep = rf.fit_replica(ref, SR, TUNE, _stub_renderer(base, str(tmp_path)), config=cfg,
                               others={"sf2": _stub_renderer(dark, str(alt))},
                               gate_name="cpp", log=lambda s: None)
    assert set(rep["by_renderer"]) == {"cpp", "sf2"} and rep["objective"] == "mean"
    s = rep["by_renderer"]
    assert rep["S"] == pytest.approx((s["cpp"]["S"] + s["sf2"]["S"]) / 2, abs=1e-3)
    assert s["cpp"]["S"] > s["cpp"]["S0"] and s["sf2"]["S"] > s["sf2"]["S0"]
    assert all("S_each" in e for e in rep["steps"] if e["S_after"] is not None)


def test_renderer_reuses_a_recent_render(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        open(cmd[cmd.index("-o") + 1], "wb").close()
        return type("R", (), {"returncode": 0, "stdout": "", "stderr": ""})()
    monkeypatch.setattr(fit_replica.subprocess, "run", fake_run)
    r = fit_replica.Renderer("cpp", str(tmp_path), keep=2)
    a = r("a")
    assert r("a") == a and r.count == 1 and r.hits == 1
    r("b")
    r("c")                                   # "a" falls out of the cache and its files go
    assert not os.path.exists(a)
    r("a")
    assert r.count == 4 and len(calls) == 4
