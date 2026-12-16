import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
from audio_compare import compute_metrics, compare_files, render_report, AudioCompareError
import audio_compare
from reference import render_program, write_wav, SAMPLE_RATE
from semantic import analyze
from parser import parse


def _render_tmp_wav(tmp_path, source, name="out.wav"):
    result = analyze(parse(source))
    samples = render_program(result)
    path = os.path.join(tmp_path, name)
    write_wav(path, samples)
    return path


SIMPLE_SONG = """
tempo 120
instrument lead = sine
pattern melody {
  note C4 : 1/2
  note E4 : 1/2
  note G4 : 1
}
play lead melody
"""

DIFFERENT_SONG = """
tempo 120
instrument lead = square
pattern melody {
  note A2 : 1
  note B2 : 1
}
play lead melody
"""


def test_identical_files_score_near_100(tmp_path):
    path = _render_tmp_wav(tmp_path, SIMPLE_SONG)
    metrics = compare_files(path, path)
    assert metrics["similarity_score"] > 99.0
    assert metrics["waveform_correlation"] > 0.99
    assert metrics["rms_error"] < 0.01


def test_very_different_files_score_much_lower(tmp_path):
    path_a = _render_tmp_wav(tmp_path, SIMPLE_SONG, "a.wav")
    path_b = _render_tmp_wav(tmp_path, DIFFERENT_SONG, "b.wav")
    metrics = compare_files(path_a, path_b)
    same = compare_files(path_a, path_a)
    assert metrics["similarity_score"] < same["similarity_score"]


def test_duration_diff_reported(tmp_path):
    short = """
    tempo 120
    instrument lead = sine
    pattern p { note C4 : 1 }
    play lead p
    """
    long = """
    tempo 120
    instrument lead = sine
    pattern p { note C4 : 4 }
    play lead p
    """
    path_a = _render_tmp_wav(tmp_path, short, "short.wav")
    path_b = _render_tmp_wav(tmp_path, long, "long.wav")
    metrics = compare_files(path_a, path_b)
    assert metrics["duration_diff_sec"] > 0


def test_empty_buffer_raises():
    with pytest.raises(AudioCompareError):
        compute_metrics(np.array([]), np.array([1.0, 2.0]), SAMPLE_RATE)


def test_render_report_contains_key_fields(tmp_path):
    path = _render_tmp_wav(tmp_path, SIMPLE_SONG)
    metrics = compare_files(path, path)
    report = render_report(metrics, "expected.wav", "actual.wav")
    assert "similarity score" in report
    assert "expected.wav" in report
    assert "actual.wav" in report


def test_time_shifted_copy_still_scores_high_after_alignment(tmp_path):
    # a pure delay should be recoverable by the cross-correlation alignment
    # step -- this is the whole point of aligning before scoring. `actual`
    # here has 0.1s of silence prepended, so it lags `expected`, which
    # comes out as a NEGATIVE offset under this module's sign convention
    # (see _align_by_cross_correlation's docstring in src/audio_compare.py).
    path = _render_tmp_wav(tmp_path, SIMPLE_SONG)
    samples, sr = __import__("audio_io").load_wav_mono(path)
    padded = np.concatenate([np.zeros(int(0.1 * sr), dtype=np.float32), samples])
    shifted_path = os.path.join(tmp_path, "shifted.wav")
    write_wav(shifted_path, padded)
    metrics = compare_files(path, shifted_path)
    assert metrics["waveform_correlation"] > 0.95
    assert abs(metrics["alignment_offset_sec"] - (-0.1)) < 0.01
    assert metrics["similarity_score"] > 90

def test_compare_files_wraps_unreadable_input(tmp_path):
    good = _render_tmp_wav(tmp_path, SIMPLE_SONG)
    bad = tmp_path / "not_a.wav"
    bad.write_text("not audio")
    with pytest.raises(AudioCompareError, match="RIFF"):
        compare_files(str(bad), good)


def _raw_wav(path, data, rate=44100, tag=1, bits=16):
    import struct
    raw = data.tobytes()
    fmt = struct.pack("<HHIIHH", tag, 1, rate, (rate * bits // 8) & 0xFFFFFFFF, bits // 8, bits)
    path.write_bytes(b"RIFF" + struct.pack("<I", 36 + len(raw)) + b"WAVE" + b"fmt "
                     + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(raw)) + raw)
    return str(path)


@pytest.mark.parametrize("rate", [0, 4_000_000_000])
def test_absurd_sample_rate_is_a_clean_error(tmp_path, rate):
    # 0 Hz divided by zero; 4 GHz made resampling allocate ~30 GiB
    good = _raw_wav(tmp_path / "good.wav", np.zeros(1000, "<i2"))
    bad = _raw_wav(tmp_path / "bad.wav", np.zeros(1000, "<i2"), rate=rate)
    with pytest.raises(AudioCompareError, match="sample rate"):
        compare_files(good, bad)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_float_samples_are_a_clean_error(tmp_path, value):
    good = _raw_wav(tmp_path / "good.wav", np.zeros(1000, "<i2"))
    bad = _raw_wav(tmp_path / "bad.wav", np.array([value] * 10 + [0.5] * 990, "<f4"),
                   tag=3, bits=32)
    with pytest.raises(AudioCompareError, match="NaN or infinite"):
        compare_files(good, bad)


def test_compare_cli_unwritable_plot_errors_cleanly(tmp_path):
    pytest.importorskip("matplotlib")
    import subprocess
    good = _raw_wav(tmp_path / "good.wav", (np.sin(np.arange(4410) * 0.06) * 9000).astype("<i2"))
    root = os.path.join(os.path.dirname(__file__), "..")
    r = subprocess.run([sys.executable, os.path.join(root, "compare_audio.py"), good, good,
                        "--plot", str(tmp_path / "nodir" / "x.png")],
                       capture_output=True, text=True)
    assert r.returncode == 1
    assert "cannot write" in r.stderr and "Traceback" not in r.stderr


# ---- musical similarity: a re-recording is not a sample-exact copy ----

PROG_A = ["C4, E4, G4", "A3, C4, E4", "F3, A3, C4", "G3, B3, D4"]
PROG_B = ["B3, Ds4, Fs4", "Gs3, B3, Ds4", "E4, Gs4, B4", "Fs3, As3, Cs4"]
MEL_A = " ".join(f"note {n} : 1/2" for n in (
    "E4 G4 C5 G4 E4 G4 A4 C5 A4 E4 C4 F4 A4 C5 F4 A4 "
    "B4 D5 G4 B4 D5 G4 B4 D5 F4 E4 D4 C4 D4 E4 G4 C5").split())
MEL_B = " ".join(f"note {n} : {d}" for n, d in zip(
    "Fs4 B4 Ds5 Fs4 Cs5 B4 Gs4 Fs4 Ds4 E4 Gs4 B4 Cs5 Ds5 Fs5 B4".split(),
    ["1/4", "3/4", "1", "1/2", "1/2", "1", "1/4", "3/4"] * 2))


def _band(tempo, lead, pad, bass, prog, melody, vel=1.0):
    """Melody, chord pad and bass line, eight bars."""
    chords = " ".join(f"chord [{c}] : 4 @ {vel}" for c in prog)
    roots = " ".join(f"note {r} : 2  note {r} : 2"
                     for r in [c.split(",")[0].strip()[:-1] + "2" for c in prog])
    return (f"tempo {tempo}\ninstrument l = {lead}\ninstrument p = {pad} gain 0.5\n"
            f"instrument b = {bass} gain 0.7\n"
            f"pattern m {{ {melody} }}\npattern c {{ {chords} }}\npattern r {{ {roots} }}\n"
            "play l m repeat 2\nplay p c repeat 2\nplay b r repeat 2\n")


def _mono(source):
    out = render_program(analyze(parse(source)))
    return (out.mean(axis=1) if out.ndim == 2 else out).astype(np.float32)


TUNE_A = _band(110, "triangle", "saw", "sine", PROG_A, MEL_A)
TUNE_UNRELATED = _band(132, "square", "saw", "sine", PROG_B, MEL_B)


def test_musical_metrics_are_reported(tmp_path):
    path = _render_tmp_wav(tmp_path, SIMPLE_SONG)
    metrics = compare_files(path, path)
    for key in ("chroma_similarity", "onset_correlation", "loudness_correlation",
                "waveform_spectral_score"):
        assert metrics[key] > 0.99, key
    report = render_report(metrics, "a.wav", "b.wav")
    assert "chroma" in report.lower() and "onset" in report.lower()


def test_time_shift_keeps_a_high_musical_score():
    a = _mono(TUNE_A)
    shifted = np.concatenate([np.zeros(int(0.3 * SAMPLE_RATE), np.float32), a])
    assert compute_metrics(a, shifted, SAMPLE_RATE)["similarity_score"] >= 95


def test_rearranged_retake_scores_well_above_an_unrelated_tune():
    # same chords and melody, other instruments, softer and 4 bpm faster:
    # waveform correlation is near 0, but the music is the same
    a = _mono(TUNE_A)
    retake = _mono(_band(114, "square", "pulse", "triangle", PROG_A, MEL_A, vel=0.7))
    unrelated = _mono(TUNE_UNRELATED)
    m_retake = compute_metrics(a, retake, SAMPLE_RATE)
    m_unrelated = compute_metrics(a, unrelated, SAMPLE_RATE)
    assert m_retake["waveform_correlation"] < 0.5
    assert m_retake["chroma_similarity"] > 0.8
    assert m_unrelated["similarity_score"] < 10
    assert m_retake["similarity_score"] > 50
    assert m_retake["similarity_score"] > m_unrelated["similarity_score"] + 25


def test_white_noise_scores_low():
    a = _mono(TUNE_A)
    noise = np.random.default_rng(0).normal(0, 0.1, len(a)).astype(np.float32)
    m = compute_metrics(a, noise, SAMPLE_RATE)
    # flat chroma: the tonality gate drops the chroma, onset and loudness parts
    assert m["tonality_actual"] < 0.015 and m["tonality_gate"] == 0.0
    assert m["similarity_score"] < 10


def test_unrelated_tune_at_another_tempo_scores_low():
    a = _mono(TUNE_A)
    slow = _mono(_band(84, "triangle", "sine", "saw", PROG_B, MEL_B))
    assert compute_metrics(a, slow, SAMPLE_RATE)["similarity_score"] < 10


def test_melody_only_scores_between_unrelated_and_identical():
    # the melody alone shares the tune's notes and rhythm but not its chords
    a = _mono(TUNE_A)
    melody = _mono(TUNE_A.replace("play p c repeat 2\nplay b r repeat 2\n", ""))
    score = compute_metrics(a, melody, SAMPLE_RATE)["similarity_score"]
    assert 50 < score < 90


def test_tonality_separates_a_tone_from_noise():
    t = np.arange(3 * SAMPLE_RATE) / SAMPLE_RATE
    tone = audio_compare._music_features(np.sin(2 * np.pi * 440 * t), SAMPLE_RATE)
    noise = audio_compare._music_features(
        np.random.default_rng(1).normal(0, 0.1, len(t)), SAMPLE_RATE)
    lo, hi = audio_compare.TONALITY_GATE
    assert tone["tonality"] > hi and noise["tonality"] < lo


def test_score_calibration_maps_chance_to_zero_and_match_to_one():
    for chance, match in audio_compare.SCORE_CALIBRATION.values():
        assert 0.0 <= chance < match <= 1.0
    assert abs(sum(audio_compare.SCORE_WEIGHTS.values()) - 1.0) < 1e-9
    assert set(audio_compare.MUSICAL_PARTS) <= set(audio_compare.SCORE_WEIGHTS)


def test_same_tune_through_the_soundfont_backend_scores_high():
    sf2_render = pytest.importorskip("sf2_render")
    pytest.importorskip("tinysoundfont")
    if sf2_render.find_default_soundfont() is None:
        pytest.skip("no default soundfont installed")
    a = _mono(TUNE_A)
    def sf2(source):
        return sf2_render.render_sf2(analyze(parse(source))).mean(axis=1).astype(np.float32)
    same = compute_metrics(a, sf2(TUNE_A), SAMPLE_RATE)["similarity_score"]
    other = compute_metrics(a, sf2(TUNE_UNRELATED), SAMPLE_RATE)["similarity_score"]
    assert same >= 70
    assert other < 10


# ---- round 5: tempo precision, drum loops, chroma-gated rhythm ----

def _retake(bpm):
    return _mono(_band(bpm, "square", "pulse", "triangle", PROG_A, MEL_A, vel=0.7))


@pytest.mark.parametrize("bpm", [100, 104, 120])
def test_retake_within_10_bpm_scores_at_least_60(bpm):
    # the whole-frame beat period was off by up to 2 percent, so the
    # stretched retake drifted a beat out of line (-6 bpm scored 51)
    m = compute_metrics(_mono(TUNE_A), _retake(bpm), SAMPLE_RATE)
    assert abs(m["tempo_actual_bpm"] - bpm) < 1.0
    assert m["similarity_score"] >= 60


def test_beat_period_is_estimated_below_one_frame():
    hop = audio_compare.FEATURE_HOP_SEC
    for bpm in (97.0, 104.0, 131.0):
        onset = np.zeros(int(60 / hop))
        onset[np.round(np.arange(0, len(onset) - 1, 60.0 / bpm / hop)).astype(int)] = 1.0
        tempo, _, _ = audio_compare._beat_grid(onset, hop)
        assert abs(tempo - bpm) < 0.3, (bpm, tempo)


def test_period_refine_ignores_the_half_beat_peak_at_32_beats():
    # an onset autocorrelation with peaks on every half beat; the one at
    # 31.5 beats is a little higher than the one at 32 (8th-note hats did
    # this on a real song): the refined period must stay on the beat
    p = 28.57
    lags = np.arange(2048, dtype=float)
    ac = np.zeros_like(lags)
    for m in np.arange(0.5, 40.0, 0.5):
        h = 1.0 if m == int(m) else 0.3
        if m == 31.5:
            h = 1.02
        ac += h * np.exp(-0.5 * ((lags - m * p) / 1.5) ** 2)
    ac[0] = 2.0
    assert abs(audio_compare._refine_period(ac, 29) - p) < 0.05


def test_tempo_octave_errors_fold_to_the_same_beat():
    f = lambda t: {"tempo_bpm": t}
    assert audio_compare._tempo_ratio(f(110.0), f(220.0)) == pytest.approx(1.0)
    assert audio_compare._tempo_ratio(f(110.0), f(55.0)) == pytest.approx(1.0)
    assert audio_compare._tempo_ratio(f(110.0), f(0.0)) is None
    # the tune written at half the tempo still reads as the same tune
    assert compute_metrics(_mono(TUNE_A), _retake(55), SAMPLE_RATE)["similarity_score"] >= 60


def test_beat_chroma_survives_a_half_beat_grid_shift(monkeypatch):
    # a limiter or a softer attack can move the detected beat phase by
    # half a beat; the same audio must keep its chroma match
    x = _mono(TUNE_A)
    fe = audio_compare._music_features(x, SAMPLE_RATE)
    real = audio_compare._beat_grid

    def shifted(onset, hop_sec):
        tempo, period, phase = real(onset, hop_sec)
        return tempo, period, int(round(phase + period / 2)) % int(period)

    monkeypatch.setattr(audio_compare, "_beat_grid", shifted)
    fa = audio_compare._music_features(x, SAMPLE_RATE)
    one_grid = {k: v for k, v in fa.items() if k != "chroma_csum"}
    assert audio_compare._beat_chroma_similarity(fe, one_grid) < 0.97   # the shift hurts one grid
    assert audio_compare._beat_chroma_similarity(fe, fa) > 0.99


def test_beat_chroma_survives_a_three_halves_tempo_reading(monkeypatch):
    # a shuffle's tracker can pick 3/2 of the tempo in one take and not
    # the other (a real song read 164 against its render's 109.4); the
    # same audio must keep its chroma match
    x = _mono(TUNE_A)
    fe = audio_compare._music_features(x, SAMPLE_RATE)
    real = audio_compare._beat_grid

    def faster(onset, hop_sec):
        tempo, period, phase = real(onset, hop_sec)
        return tempo * 1.5, period / 1.5, phase

    monkeypatch.setattr(audio_compare, "_beat_grid", faster)
    fa = audio_compare._music_features(x, SAMPLE_RATE)
    one_grid = {k: v for k, v in fa.items() if k != "chroma_csum"}
    assert audio_compare._beat_chroma_similarity(fe, one_grid) < 0.9
    assert audio_compare._beat_chroma_similarity(fe, fa) > 0.99


def test_the_expected_grid_is_only_used_when_the_onsets_match():
    # onsets that do not line up (another song, or a take at another
    # speed) mean another timeline: cutting that take on the expected's
    # grid would only add chance chroma matches
    rng = np.random.default_rng(0)
    events = rng.random(1500) ** 8
    other = rng.random(1500) ** 8
    fe = {"hop_sec": 0.02, "onset": events}
    assert audio_compare._same_timeline(fe, {"hop_sec": 0.02, "onset": np.roll(events, 7)})
    assert not audio_compare._same_timeline(fe, {"hop_sec": 0.02, "onset": other})


BEAT_1 = "hit [kick, hihat] : 1/2 hit hihat : 1/2 hit [snare, hihat] : 1/2 hit hihat : 1/2 " * 2
BEAT_2 = ("hit kick : 1/4 hit kick : 1/4 hit hihat : 1/2 hit snare : 3/4 hit kick : 1/4 "
          "hit openhat : 1 hit snare : 1/2 hit snare : 1/2 ")
BEAT_3 = ("hit [kick, crash] : 1 hit hitom : 1/2 hit midtom : 1/2 hit lowtom : 1/2 "
          "hit [openhat, kick] : 1/2 hit clap : 1 ")


def _drums(body, tempo=100):
    return _mono(f"tempo {tempo}\ninstrument d = kit program 1\npattern b {{ {body} }}\n"
                 "play d b repeat 8\n")


def test_drum_loops_are_judged_by_pattern_not_kit():
    # same kit: chroma, spectrum and the plain onset pulse all match, so
    # another pattern used to score 59 to 89
    a = _drums(BEAT_1)
    m_same = compute_metrics(a, _drums(BEAT_1, 106), SAMPLE_RATE)
    assert m_same["percussive_weight"] == 1.0
    assert m_same["similarity_score"] >= 85
    assert compute_metrics(a, np.concatenate([np.zeros(SAMPLE_RATE // 5, np.float32), a]),
                           SAMPLE_RATE)["similarity_score"] >= 95
    for other in (BEAT_2, BEAT_3):
        assert compute_metrics(a, _drums(other), SAMPLE_RATE)["similarity_score"] < 40
    assert compute_metrics(_mono(TUNE_A), a, SAMPLE_RATE)["similarity_score"] < 10


def _lowpass(x, a):
    # one-pole low-pass
    out = np.empty_like(x)
    acc = 0.0
    for i in range(len(x)):
        acc += a * (x[i] - acc)
        out[i] = acc
    return out


def _noise_kit(pattern, seed, tempo=100.0, dur=12.0):
    """Acoustic-like kit with little pitch: low-passed noise kick, band-
    passed noise snare, high-passed noise hat, each with a faint decaying
    resonance; one entry of `pattern` per eighth note."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(0.4 * SAMPLE_RATE)) / SAMPLE_RATE
    x = np.zeros(int(dur * SAMPLE_RATE) + len(t))
    def hit(kind):
        nz = rng.normal(0, 1, len(t))
        if kind == "k":
            return (30 * _lowpass(_lowpass(nz, 0.01), 0.01) * np.exp(-t * 14)
                    + 0.2 * np.sin(2 * np.pi * 62 * t) * np.exp(-t * 12))
        if kind == "s":
            return ((_lowpass(nz, 0.3) - _lowpass(nz, 0.03)) * np.exp(-t * 16)
                    + 0.1 * np.sin(2 * np.pi * 185 * t) * np.exp(-t * 25))
        return 0.3 * np.diff(nz, prepend=0.0) * np.exp(-t * 40)
    step = 60.0 / tempo / 2
    for i in range(int(dur / step)):
        s = int(i * step * SAMPLE_RATE)
        for c in pattern[i % len(pattern)]:
            if c != ".":
                x[s:s + len(t)] += hit(c) * rng.uniform(0.85, 1.0)
    return (0.3 * x / np.abs(x).max()).astype(np.float32)


def test_low_tonality_drums_are_not_gated_as_noise():
    beat, other = ["kh", "h", "sh", "h"], ["k", "k", "h.", "s", "kh", ".", "s", "h"]
    a = _noise_kit(beat, 1)
    m_same = compute_metrics(a, _noise_kit(beat, 2, tempo=106.0), SAMPLE_RATE)
    # below the top of the tonality gate: these hits barely have a pitch
    assert m_same["tonality_expected"] < audio_compare.TONALITY_GATE[1]
    assert m_same["similarity_score"] >= 85
    assert compute_metrics(a, _noise_kit(other, 3), SAMPLE_RATE)["similarity_score"] < 40
    noise = np.random.default_rng(4).normal(0, 0.05, len(a)).astype(np.float32)
    assert compute_metrics(a, noise, SAMPLE_RATE)["similarity_score"] < 10


def test_loudness_dip_separates_drum_loops_from_music():
    lo, hi = audio_compare.PERCUSSIVE_DIP_DB
    music = audio_compare._music_features(_mono(TUNE_A), SAMPLE_RATE)["dip_db"]
    drums = audio_compare._music_features(_drums(BEAT_1), SAMPLE_RATE)["dip_db"]
    noise = audio_compare._music_features(
        np.random.default_rng(1).normal(0, 0.1, 3 * SAMPLE_RATE), SAMPLE_RATE)["dip_db"]
    assert music < lo and noise < lo and drums > hi


def test_rhythm_without_harmony_is_not_credited():
    # an unrelated tune on the same accompaniment rhythm, stretched to the
    # same tempo, has its onsets in the same places (onset correlation
    # about 0.5); the chroma part says it is other music
    m = compute_metrics(_mono(TUNE_A), _mono(TUNE_UNRELATED), SAMPLE_RATE)
    assert m["chroma_similarity"] < audio_compare.SCORE_CALIBRATION["chroma"][0]
    assert m["onset_correlation"] > audio_compare.SCORE_CALIBRATION["onset"][0]
    assert m["similarity_score"] < 5


# ---- round 6: drum timbre, drums in a mix ----


def test_another_drum_kit_scores_below_the_same_kit():
    # same pattern: the onset bands match, so the spectrum tells the kits apart
    beat = ["kh", "h", "sh", "h"]
    a = _drums(BEAT_1)
    same_kit = compute_metrics(a, _drums(BEAT_1, 106), SAMPLE_RATE)["similarity_score"]
    other_kit = compute_metrics(a, _noise_kit(beat, 1), SAMPLE_RATE)["similarity_score"]
    assert 50 < other_kit < same_kit - 15
    other_both = compute_metrics(a, _noise_kit(["k", "k", "h.", "s", "kh", ".", "s", "h"], 3),
                                 SAMPLE_RATE)["similarity_score"]
    assert other_both < 20


def test_drum_loop_against_a_mix_is_judged_on_the_drums():
    # the mix does not dip, the loop does: the pair is judged as drums,
    # so the loop is found in the mix by its pattern alone
    kit = "\ninstrument d = kit program 1\npattern dr { " + BEAT_1 + " }\nplay d dr repeat 9\n"
    mix = _mono(TUNE_A + kit)
    m_same = compute_metrics(_drums(BEAT_1, 110), mix, SAMPLE_RATE)
    assert m_same["percussive_weight"] == 1.0 and m_same["similarity_score"] > 50
    assert compute_metrics(_drums(BEAT_2, 110), mix, SAMPLE_RATE)["similarity_score"] < 10
