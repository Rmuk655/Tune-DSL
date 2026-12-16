"""Tests for src/replica_parts.py (replica content fixer) on synthetic
audio and tunes: song_inputs/ is not in the repo."""
import numpy as np
import pytest

import reference as ref
import replica_parts as rp
from parser import parse
from semantic import analyze

SR = 44100

HEAD = "tempo 120\ntime 4/4\n"
DRUMS = "instrument drums = kit\n"
BEAT = """
pattern beat {
  hit [kick, hihat] : 1/2 @ 0.9  hit hihat : 1/2 @ 0.6
  hit [snare, hihat] : 1/2 @ 0.9  hit hihat : 1/2 @ 0.6
  hit [kick, hihat] : 1/2 @ 0.9  hit hihat : 1/2 @ 0.6
  hit [snare, hihat] : 1/2 @ 0.9  hit hihat : 1/2 @ 0.6
}
pattern plain {
  hit kick : 1 @ 0.9  hit snare : 1 @ 0.9  hit kick : 1 @ 0.9  hit snare : 1 @ 0.9
}
"""
BASS = """
instrument bass = triangle
pattern line { note A2 : 1  note C3 : 1  note E2 : 1  note G2 : 1 }
"""


def render(src: str) -> np.ndarray:
    buf = ref.render_program(analyze(parse(src)))
    return buf if buf.ndim == 1 else buf.mean(axis=1)


def clicks(n_bars: int, silent_bars=(), end_bar=None) -> np.ndarray:
    """Noise-burst clicks on every beat at 120 bpm (2 s bars)."""
    rng = np.random.default_rng(1)
    x = np.zeros(int(n_bars * 2.0 * SR))
    burst = rng.standard_normal(int(0.01 * SR)) * np.exp(-np.arange(int(0.01 * SR)) / (0.003 * SR))
    for beat in range(n_bars * 4):
        bar = beat // 4 + 1
        if bar in silent_bars or (end_bar is not None and bar > end_bar):
            continue
        i = int(beat * 0.5 * SR)
        x[i: i + len(burst)] += 0.5 * burst
    return x


def test_diagnose_finds_the_missing_bar_on_a_click_track():
    reference = clicks(8)
    render_ = clicks(8, silent_bars=(4,))
    bars = np.arange(9) * 2.0
    d = rp.diagnose(render_, reference, SR, bars)
    assert d["lag_frames"] == 0
    missing = [r for r in d["runs"] if r["kind"] == "missing"]
    assert missing and all(r["bars"] == [4, 4] for r in missing)
    assert {r["band"] for r in missing} >= {"high"}
    assert not [r for r in d["runs"] if r["kind"] == "extra"]


def test_diagnose_flags_extra_bars_and_play_after_the_reference_ends():
    reference = clicks(8, silent_bars=(2,), end_bar=6)
    render_ = clicks(8)
    d = rp.diagnose(render_, reference, SR, np.arange(9) * 2.0, lag_frames=0)
    kinds = {(r["kind"], tuple(r["bars"])) for r in d["runs"]}
    assert ("extra", (2, 2)) in kinds
    assert ("after_end", (7, 8)) in kinds


def test_pick_onsets_finds_each_click():
    f = rp.band_flux(clicks(4), SR)
    idx, strength = rp.pick_onsets(f[2])
    t = idx * rp.FEATURE_HOP_SEC + rp._frame_center_sec(SR)
    assert len(idx) >= 15                   # the click at 0 s may sit before frame 0
    assert np.all(np.abs(t - np.round(t / 0.5) * 0.5) < 0.04)
    assert np.all((strength > 0) & (strength <= 1))


def test_hat_fill_recovers_the_missing_hats():
    full = HEAD + DRUMS + BEAT + "play drums beat repeat 4\n"
    gap = HEAD + DRUMS + BEAT + "play drums beat repeat 2\nplay drums plain at 8 repeat 2\n"
    stem = render(full)
    result = analyze(parse(gap))
    beats, _ = rp.bar_grid(result, len(stem) / SR)
    block, info = rp.drum_fill(result, stem, SR, 0.0, beats, rp._pattern_names(gap))
    assert info["kit"] == "drums" and info["pieces"]["high"] == "hihat"
    assert info["bars"].get("high") == [3, 4]
    assert "low" not in info["bars"] and "mid" not in info["bars"]
    fixed = analyze(parse(gap + "\n" + block + "\n"))
    hats = sorted(e.start_beat for tr in fixed.tracks or [] for e in tr.events
                  if e.drum == "hihat" and e.start_beat >= 8)
    want = [8 + 0.5 * k for k in range(16)]
    hit = [b for b in hats if any(abs(b - w) < 1e-6 for w in want)]
    assert len(hit) >= 12                       # recall 3/4 of the 8th-note hats
    assert len(hit) == len(hats)                # nothing off the 8th grid


def test_drum_fill_skips_a_tune_without_a_kit():
    src = HEAD + BASS + "play bass line\n"
    result = analyze(parse(src))
    block, info = rp.drum_fill(result, clicks(2), SR, 0.0, np.array([0.0, 4.0, 8.0]), set())
    assert block == "" and info["skipped"]


def test_waveform_pick_finds_saw_for_a_saw_stem():
    tune = HEAD + BASS + "play bass line repeat 4\n"
    stem = render(tune.replace("instrument bass = triangle", "instrument bass = saw"))
    result = analyze(parse(tune))
    recs = rp.waveform_candidates(result, {"bass": stem}, SR, 0.0)
    assert len(recs) == 1 and recs[0]["current"] == "triangle"
    assert recs[0]["best"] == "saw"
    assert recs[0]["gain_db"] >= rp.MIN_WAVEFORM_GAIN_DB


def test_waveform_profiles_follow_the_harmonic_series():
    saw = rp.waveform_profile("saw")
    assert abs(saw[0] - 20 * np.log10(1 / 2)) < 0.2          # h2 of a saw: 1/2
    tri = rp.waveform_profile("triangle")
    assert tri[0] == rp.HARMONIC_FLOOR_DB                    # no even harmonics
    assert abs(tri[1] - 20 * np.log10(1 / 9)) < 0.2          # h3: 1/9
    assert rp.pick_waveform(saw)[0][0] == "saw"


def test_set_waveform_changes_only_that_instrument():
    src = "instrument a = sine gain 0.5\ninstrument ab = sine\n"
    out = rp.set_waveform(src, "a", "saw")
    assert out == "instrument a = saw gain 0.5\ninstrument ab = sine\n"


def test_missing_part_repeats_the_previous_bar():
    tune = HEAD + BASS + "play bass line repeat 2\n"
    stem = render(HEAD + BASS + "play bass line repeat 4\n")
    result = analyze(parse(tune))
    beats, secs = rp.bar_grid(result, len(stem) / SR)
    ext, gaps = rp.missing_parts(result, {"bass": stem}, SR, 0.0, beats, secs, set())
    assert gaps and gaps[0]["role"] == "bass" and gaps[0]["bars"][0] == 3
    assert gaps[0]["instrument"] == "bass" and gaps[0]["extended_bars"] >= 1
    fixed = analyze(parse(tune + "\n" + ext["bass"] + "\n"))
    notes = [e for tr in fixed.tracks or [] for e in tr.events if e.freq_hz is not None]
    assert any(abs(e.start_beat - 8.0) < 1e-6 for e in notes)


def _write_stems(tmp_path, parts: dict) -> str:
    d = tmp_path / "stems"
    d.mkdir()
    n = max(len(x) for x in parts.values())
    for name in ("drums", "bass", "other", "vocals"):
        x = parts.get(name, np.zeros(n))
        rp.write_wav(str(d / f"{name}.wav"), np.pad(x, (0, n - len(x))), SR, fmt="float32")
    return str(d)


def _stub_renderer(tmp_path):
    calls = []

    def render_fn(text: str) -> str:
        path = str(tmp_path / f"render_{len(calls)}.wav")
        calls.append(text)
        rp.write_wav(path, render(text), SR, fmt="float32")
        return path
    return render_fn, calls


def test_fit_parts_fills_the_hats_and_keeps_only_gains(tmp_path):
    drums_full = HEAD + DRUMS + BEAT + "play drums beat repeat 8\n"
    stems = {"drums": render(drums_full),
             "vocals": 0.3 * np.sin(2 * np.pi * 440 * np.arange(16 * SR) / SR)}
    stems_dir = _write_stems(tmp_path, stems)
    mix = str(tmp_path / "mix.wav")
    n = max(len(x) for x in stems.values())
    rp.write_wav(mix, np.sum([np.pad(x, (0, n - len(x))) for x in stems.values()], axis=0), SR,
                 fmt="float32")
    draft = HEAD + DRUMS + BEAT + "play drums beat repeat 2\nplay drums plain at 8 repeat 6\n"
    render_fn, calls = _stub_renderer(tmp_path)
    text, report = rp.fit_parts(draft, mix, stems_dir, render_fn)
    assert report["reference"] == "bgm"
    assert report["renders"] == len(calls)
    assert any(k.startswith("drums") for k in report["kept"])
    assert report["S_after"] > report["S_before"]
    for c in report["candidates"]:
        if c["kept"]:
            assert c["onset"] >= report["before"]["onset"] - rp.ONSET_MAX_DROP
    analyze(parse(text))
    assert "replica_parts: drum gap fill" in text
    # deterministic
    (tmp_path / "again").mkdir()
    render_fn2, _ = _stub_renderer(tmp_path / "again")
    text2, report2 = rp.fit_parts(draft, mix, stems_dir, render_fn2)
    assert text2 == text and report2["S_after"] == report["S_after"]


def test_kept_bar_subset_supersedes_the_kept_all_bars_candidate(tmp_path, monkeypatch):
    # the subset is built on the text before the all-bars fill, so once it is
    # kept the all-bars candidate is no longer in the result
    drums_full = HEAD + DRUMS + BEAT + "play drums beat repeat 8\n"
    stems_dir = _write_stems(tmp_path, {"drums": render(drums_full)})
    mix = str(tmp_path / "mix.wav")
    rp.write_wav(mix, render(drums_full), SR, fmt="float32")
    draft = HEAD + DRUMS + BEAT + "play drums beat repeat 2\nplay drums plain at 8 repeat 6\n"
    monkeypatch.setattr(rp, "gate", lambda *a, **k: "s")
    monkeypatch.setattr(rp, "select_bars_subset", lambda *a, **k: ([2], {"splices": []}))
    render_fn, _ = _stub_renderer(tmp_path)
    text, report = rp.fit_parts(draft, mix, stems_dir, render_fn)
    names = [c["name"] for c in report["candidates"]]
    assert "drums_all" in names and "drums_bars" in names
    assert "drums_bars" in report["kept"] and "drums_all" not in report["kept"]
    assert next(c for c in report["candidates"] if c["name"] == "drums_all")["superseded"] == "drums_bars"
    analyze(parse(text))


def test_fit_parts_keeps_nothing_when_the_render_does_not_change(tmp_path):
    drums_full = HEAD + DRUMS + BEAT + "play drums beat repeat 4\n"
    stems_dir = _write_stems(tmp_path, {"drums": render(drums_full)})
    draft = HEAD + DRUMS + BEAT + "play drums beat repeat 2\n"
    fixed_path = str(tmp_path / "fixed.wav")
    rp.write_wav(fixed_path, render(draft), SR, fmt="float32")
    text, report = rp.fit_parts(draft, fixed_path, stems_dir, lambda _t: fixed_path)
    assert text == draft
    assert report["kept"] == []
    assert report["S_after"] == report["S_before"]


LINE2 = "pattern line2 { note D2 : 1  note F2 : 1  note B1 : 1  note Gs2 : 1 }\n"


def test_missing_part_search_copies_a_matching_bar_from_anywhere():
    # bars 3-6 play another line, so repeating bar 6 does not match the gap
    body = HEAD + BASS + LINE2 + "play bass line repeat 2\nplay bass line2 at 8 repeat 4\n"
    stem = render(body + "play bass line at 24 repeat 2\n")
    result = analyze(parse(body))
    beats, secs = rp.bar_grid(result, len(stem) / SR)
    _, gaps0 = rp.missing_parts(result, {"bass": stem}, SR, 0.0, beats, secs, set(), search=False)
    assert gaps0 and gaps0[0]["bars"][0] == 7 and gaps0[0]["extended_bars"] == 0
    ext, gaps = rp.missing_parts(result, {"bass": stem}, SR, 0.0, beats, secs, set())
    g = gaps[0]
    assert g["bars"][0] == 7 and g["extended_bars"] >= 1
    assert all(src in (1, 2) for src in g["sources"].values())
    fixed = analyze(parse(body + "\n" + ext["bass"] + "\n"))
    notes = sorted(e.start_beat for tr in fixed.tracks or [] for e in tr.events
                   if e.freq_hz is not None and e.start_beat >= 24)
    assert notes[:4] == [24.0, 25.0, 26.0, 27.0]
    # only_bars writes only the chosen bars
    ext1, _ = rp.missing_parts(result, {"bass": stem}, SR, 0.0, beats, secs, set(), only_bars={7})
    one = analyze(parse(body + "\n" + ext1["bass"] + "\n"))
    late = [e.start_beat for tr in one.tracks or [] for e in tr.events
            if e.freq_hz is not None and e.start_beat >= 24]
    assert late and min(late) >= 28.0


def test_missing_part_search_transposes_a_source_bar():
    # the stem plays the line two semitones up in bars 3-4: no bar matches as it is
    up2 = "pattern up2 { note B2 : 1  note D3 : 1  note Fs2 : 1  note A2 : 1 }\n"
    body = HEAD + BASS + up2 + "play bass line repeat 2\n"
    stem = render(body + "play bass up2 at 8 repeat 2\n")
    result = analyze(parse(body))
    beats, secs = rp.bar_grid(result, len(stem) / SR)
    ext, gaps = rp.missing_parts(result, {"bass": stem}, SR, 0.0, beats, secs, set())
    g = gaps[0]
    assert g["bars"][0] == 3 and g["extended_bars"] == 2
    assert set(g["transpose"].values()) == {2}
    fixed = analyze(parse(body + "\n" + ext["bass"] + "\n"))
    late = sorted((e.start_beat, round(rp._ev_midi(e))) for tr in fixed.tracks or []
                  for e in tr.events if e.freq_hz is not None and e.start_beat >= 8)
    assert [m for _, m in late[:4]] == [47, 50, 42, 45]          # B2 D3 Fs2 A2


def test_chord_pitches_takes_the_strongest_pitch_classes():
    c = np.full(12, 0.1)
    c[[0, 4, 7]] = (1.0, 0.9, 0.8)
    assert rp.chord_pitches(c, 62.0, 3) == [60, 64, 67]
    assert rp.chord_pitches(c, 40.0, 1) == [36]
    assert rp.chord_pitches(np.ones(12), 60.0, 3) == []             # no pitch
    assert rp.chord_pitches(np.zeros(12), 60.0, 3) == []


def test_missing_part_chord_fills_the_bars_no_source_matches():
    held = "pattern held { note F2 : 4 }\n"
    body = HEAD + BASS + held + "play bass line repeat 2\n"
    stem = render(body + "play bass held at 8 repeat 2\n")
    result = analyze(parse(body))
    beats, secs = rp.bar_grid(result, len(stem) / SR)
    copy, gaps = rp.missing_parts(result, {"bass": stem}, SR, 0.0, beats, secs, set())
    assert "bass" not in copy and gaps[0]["reason"] == "stem chroma matches no source bar"
    ext, gaps = rp.missing_parts(result, {"bass": stem}, SR, 0.0, beats, secs, set(), fill="chord")
    assert gaps[0]["chords"] == {"3": ["F2"], "4": ["F2"]}
    assert "repeat 2" in ext["bass"]
    fixed = analyze(parse(body + "\n" + ext["bass"] + "\n"))
    late = [e for tr in fixed.tracks or [] for e in tr.events
            if e.freq_hz is not None and e.start_beat >= 8]
    assert {round(rp._ev_midi(e)) for e in late} == {41}


def test_drum_fill_only_bars_limits_the_fill():
    gap = HEAD + DRUMS + BEAT + "play drums beat repeat 2\nplay drums plain at 8 repeat 2\n"
    stem = render(HEAD + DRUMS + BEAT + "play drums beat repeat 4\n")
    result = analyze(parse(gap))
    beats, _ = rp.bar_grid(result, len(stem) / SR)
    _, info = rp.drum_fill(result, stem, SR, 0.0, beats, set())
    assert info["fill_bars"] == [2, 3]
    block, _ = rp.drum_fill(result, stem, SR, 0.0, beats, set(), only_bars={3})
    assert "rp_drums_b4" in block and "rp_drums_b3" not in block


@pytest.mark.parametrize("objective", rp.OBJECTIVES)
def test_gate_prices_onset_the_same_under_both_objectives(objective):
    assert rp.gate(1.01, 0.5, 1.0, 0.5, 1.0, objective) == "s"
    # a clear S gain pays for a little onset (the munbe_vaa sf2 drum fill)
    assert rp.gate(1.045, 0.483, 1.0, 0.5, 1.0, objective) == "s"
    assert rp.gate(1.002, 0.485, 1.0, 0.5, 1.0, objective) == ""      # J fell
    assert rp.gate(1.04, 0.47, 1.0, 0.5, 1.0, objective) == ""        # onset fell too far
    assert rp.gate(1.0, 0.5, 1.0, 0.5, 1.0, objective) == ""          # nothing gained


def test_gate_trades_s_for_onset_only_with_s_onset():
    assert rp.gate(0.999, 0.52, 1.0, 0.5, 0.99) == ""                # "s": S fell
    assert rp.gate(0.999, 0.52, 1.0, 0.5, 0.99, "s_onset") == "trade"
    assert rp.gate(0.999, 0.52, 1.0, 0.5, 1.0, "s_onset") == ""      # below the input's S
    assert rp.gate(0.995, 0.6, 1.0, 0.5, 0.9, "s_onset") == ""       # S fell more than eps
    assert rp.gate(0.999, 0.505, 1.0, 0.5, 0.9, "s_onset") == ""     # onset gain too small


def test_splice_takes_the_candidate_only_in_the_chosen_bars():
    sr = 1000
    base, cand = np.zeros(8000), np.ones(8000)
    out = rp.splice(base, cand, sr, np.arange(5) * 2.0, [1])
    assert out[100] == 0.0 and out[2100] == 1.0 and out[3900] == 1.0
    assert out[4000 + int(rp.SPLICE_TAIL_SEC * sr) + 50] == 0.0     # tail ends
    assert out[6500] == 0.0


def test_bar_gains_favour_the_bar_that_matches_the_reference():
    reference = clicks(4)
    base = clicks(4, silent_bars=(2, 3))
    cand = clicks(4, silent_bars=(3,))                 # fixes bar 2, not bar 3
    cand[int(4.0 * SR): int(4.3 * SR)] += 0.3 * np.sin(np.arange(int(0.3 * SR)) * 0.3)
    f = [rp.frame_features(x, SR) for x in (base, cand, reference)]
    g = rp.bar_gains(f[0], f[1], f[2], np.arange(5) * 2.0, 0, [1, 2])
    assert g[1] > 0 and g[1] > g[2]


def _saw_setup(tmp_path):
    tune = HEAD + BASS + "play bass line repeat 4\n"
    stem = render(tune.replace("instrument bass = triangle", "instrument bass = saw"))
    stems_dir = _write_stems(tmp_path, {"bass": stem})
    fixed = str(tmp_path / "fixed.wav")
    rp.write_wav(fixed, render(tune), SR, fmt="float32")
    return tune, stems_dir, fixed


def test_fit_parts_auto_mode_stops_when_the_renderer_ignores_the_waveform(tmp_path):
    tune, stems_dir, fixed = _saw_setup(tmp_path)
    text, report = rp.fit_parts(tune, fixed, stems_dir, lambda _t: fixed)
    assert [c["name"] for c in report["candidates"]] == ["waveform_bass"]
    assert report.get("waveform_blind") and text == tune


def test_fit_parts_sf2_mode_skips_the_waveform_step(tmp_path):
    tune, stems_dir, fixed = _saw_setup(tmp_path)
    _, report = rp.fit_parts(tune, fixed, stems_dir, lambda _t: fixed, mode="sf2")
    assert report["waveforms"] == [] and report["candidates"] == []
    assert report["renders"] == 1
    with pytest.raises(ValueError):
        rp.fit_parts(tune, fixed, stems_dir, lambda _t: fixed, mode="midi")


def test_set_program_replaces_or_adds_the_program():
    src = "instrument a = sine program 34 gain 0.9\ninstrument ab = sine # pad\n"
    out = rp.set_program(src, "a", 39)
    assert out.splitlines()[0] == "instrument a = sine program 39 gain 0.9"
    out = rp.set_program(src, "ab", 89)
    assert out.splitlines() == ["instrument a = sine program 34 gain 0.9",
                                "instrument ab = sine program 89 # pad"]


def _stub_program_profiles(monkeypatch, match: int):
    # program `match` sounds like a saw, every other program like a triangle
    monkeypatch.setattr(rp, "program_profile", lambda p, _m: rp.waveform_profile(
        "saw" if p == match else "triangle"))


def test_program_pick_ranks_the_closest_program_first(monkeypatch):
    tune = HEAD + BASS.replace("= triangle", "= triangle program 34") + "play bass line repeat 4\n"
    stem = render(HEAD + BASS.replace("= triangle", "= saw") + "play bass line repeat 4\n")
    _stub_program_profiles(monkeypatch, 39)
    recs = rp.program_candidates(analyze(parse(tune)), {"bass": stem}, SR, 0.0)
    assert len(recs) == 1 and recs[0]["current"] == 34
    assert recs[0]["ranked"] == [39] and recs[0]["gain_db"] >= rp.MIN_WAVEFORM_GAIN_DB


def test_fit_parts_sf2_mode_tries_the_closest_program(tmp_path, monkeypatch):
    tune, stems_dir, fixed = _saw_setup(tmp_path)
    tune = tune.replace("= triangle", "= triangle program 34")
    _stub_program_profiles(monkeypatch, 39)
    _, report = rp.fit_parts(tune, fixed, stems_dir, lambda _t: fixed, mode="sf2")
    assert [c["name"] for c in report["candidates"]] == ["program_bass_39"]
    assert report["programs"][0]["ranked"] == [39] and report["kept"] == []


def test_fit_parts_auto_mode_tries_programs_once_the_render_ignores_waveforms(tmp_path, monkeypatch):
    # a renderer whose output does not change with the waveform is a
    # SoundFont render: auto mode then goes on to the program step
    tune, stems_dir, fixed = _saw_setup(tmp_path)
    tune = tune.replace("= triangle", "= triangle program 34")
    _stub_program_profiles(monkeypatch, 39)
    _, report = rp.fit_parts(tune, fixed, stems_dir, lambda _t: fixed, mode="auto")
    assert report["waveform_blind"] is True
    assert [c["name"] for c in report["candidates"]][-1] == "program_bass_39"


@pytest.mark.parametrize("beat,text", [(8.0, "8"), (3.5, "3.5")])
def test_beat_format(beat, text):
    assert rp._fmt_beat(beat) == text
