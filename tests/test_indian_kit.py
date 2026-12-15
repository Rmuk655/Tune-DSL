"""Indian percussion kit pieces (tabla and mridangam strokes): synthesis,
tuning, validation, MIDI mapping and C++/MLIR parity with the Python
reference. Pieces and recipes live in src/indian_kit.py."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import shutil
import subprocess
import wave
from typing import TYPE_CHECKING

import numpy as np
import pytest

from parser import parse, ParseError
from semantic import analyze, SemanticError, KIT_GM_NOTES, TUNED_KIT_PIECES
from indian_kit import INDIAN_KIT, KIT_DEFAULT_TUNE_HZ, BASS_HEAD_RATIO, NYQUIST_HZ, kit_recipe
from pitch import pitch_to_freq
import reference as ref

PIECES = sorted(INDIAN_KIT)
DAYAN_OPEN = ["tin", "tun", "dheem", "nam"]   # loudest partial = tune
SR = ref.SAMPLE_RATE

GXX = shutil.which("g++")
requires_gxx = pytest.mark.skipif(GXX is None, reason="g++ not available on this machine")
CXXFLAGS = ["-O3", "-march=native", "-ffast-math", "-flto", "-funroll-loops"]  # as tune.py
MLIR_TOOLS = ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")
requires_mlir = pytest.mark.skipif(
    any(shutil.which(t) is None for t in MLIR_TOOLS),
    reason="mlir-opt-21/mlir-translate-21/llc-21/gcc not all available on this machine")
if TYPE_CHECKING:
    import mido   # bound for pyright; tests using it skip when HAVE_MIDO is False
try:
    import mido
    HAVE_MIDO = True
except ImportError:
    HAVE_MIDO = False


def peak_hz(v, lo=40.0):
    n = 1 << 18
    mag = np.abs(np.fft.rfft(v * np.hanning(len(v)), n))
    f = np.fft.rfftfreq(n, 1.0 / SR)
    mag[f < lo] = 0.0
    return float(f[mag.argmax()])


def zero_cross_hz(v, a, b):
    """Mean frequency of v[a:b] from its rising zero crossings."""
    s = v[a:b]
    z = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    return (len(z) - 1) / ((z[-1] - z[0]) / SR)


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        return w.getnchannels(), np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


PATTERN = ("tempo 96\ninstrument tabla = kit tune D4 gain 0.9\n"
           "instrument mridangam = kit tune G3 pan 0.3\ninstrument drums = kit pan -0.3\n"
           "pattern theka { hit dha : 1/2  hit dhin : 1/2  hit [ka, tin] : 1/4  hit na : 1/4 @ 0.7\n"
           "  hit ge : 1/2  hit tun : 1/2 }\n"
           "pattern adi { hit tha : 1/4  hit thom : 1/4  hit nam : 1/4  hit dheem : 1/4\n"
           "  hit chapu : 1/2  hit [thom, nam] : 1/2 }\n"
           "pattern beat { hit [kick, hihat] : 1/2  hit [snare, ge] : 1/2 }\n"
           "play tabla theka repeat 2\nplay mridangam adi\nplay drums beat repeat 2\n")


# -- synthesis --

@pytest.mark.parametrize("piece", PIECES)
def test_piece_renders_nonzero_and_deterministic(piece):
    v = ref.kit_voice(piece)
    assert len(v) == int(round(INDIAN_KIT[piece][0] * SR))
    assert np.all(np.isfinite(v)) and np.max(np.abs(v)) > 0.5
    ref._KIT_CACHE.clear()
    assert np.array_equal(v, ref.kit_voice(piece))


def test_every_indian_piece_is_a_kit_piece():
    from codegen import KIT_PIECES
    from codegen_mlir import _KIT_LENGTH
    assert set(INDIAN_KIT) == TUNED_KIT_PIECES
    assert set(INDIAN_KIT) <= set(KIT_GM_NOTES) and set(INDIAN_KIT) <= set(KIT_PIECES)
    assert set(INDIAN_KIT) <= set(_KIT_LENGTH)
    assert 10 <= len(INDIAN_KIT) <= 12


@pytest.mark.parametrize("piece", DAYAN_OPEN)
def test_dayan_strokes_peak_at_the_tune(piece):
    for tune in (None, pitch_to_freq("D4"), pitch_to_freq("A3")):
        target = KIT_DEFAULT_TUNE_HZ if tune is None else tune
        got = peak_hz(ref.kit_voice(piece, tune_hz=tune))
        assert abs(got - target) / target < 0.01, (piece, tune, got)


def test_chapu_rings_on_an_upper_harmonic():
    got = peak_hz(ref.kit_voice("chapu"))
    assert abs(got / KIT_DEFAULT_TUNE_HZ - 3.0) < 0.03


def test_ge_bends_down():
    # the recorded Ge takes fall from about 97 Hz to 90 Hz over 0.3 s (C#4 kit)
    v = ref.kit_voice("ge")
    bass = KIT_DEFAULT_TUNE_HZ * BASS_HEAD_RATIO
    early = zero_cross_hz(v, 0, 2000)
    late = zero_cross_hz(v, 12000, 14000)
    assert early > late * 1.04, (early, late)
    assert abs(late - 0.81 * bass) / bass < 0.03            # settles at 0.81x the bass head


def test_thom_glides_down_and_tha_is_short():
    v = ref.kit_voice("thom")
    assert zero_cross_hz(v, 500, 2500) > zero_cross_hz(v, 12000, 14000)
    assert len(ref.kit_voice("tha")) < len(ref.kit_voice("thom")) / 3


def test_dha_layers_na_rim_and_a_falling_bayan():
    _, na_parts, _, _ = kit_recipe("na")
    _, dha_parts, dha_glide, _ = kit_recipe("dha")
    _, _, ge_glide, _ = kit_recipe("ge")
    assert dha_glide is not None and ge_glide is not None   # dha and ge both have a glide
    assert na_parts[0][0] == dha_parts[0][0]                # the na rim mode at 2 x tune
    assert dha_glide[0] > dha_glide[1] and ge_glide[0] > ge_glide[1]


# -- tabla strokes against the recorded takes (round 9) --
# Measured on the tabla_samples recordings at the C#4 kit tune (median over
# takes): share of the first 10 ms energy above 2 kHz, the dominant mode
# (ratio to the tune; None = unpitched) and its T60 in seconds.
RECORDED = {
    "na":   (0.309, 2.0, 0.79),
    "tin":  (0.092, 1.0, 1.83),
    "tun":  (0.076, 1.0, 3.0),
    "dha":  (0.098, 2.0, 0.91),
    "dhin": (0.093, 1.0, 2.5),
    "ge":   (0.021, None, 3.1),
    "ka":   (0.134, None, 0.7),
}
DOMINANT_LOW = {"ge": 0.324, "ka": 0.495}   # unpitched: settled bayan mode ratio to the tune
HF10_TOL = 0.25    # relative: the recordings spread far wider (na 0.21-0.45)
T60_TOL = 0.25     # relative


def hf10(v, cut=2000.0):
    """Share of the energy above cut in the first 10 ms (rectangular
    window, as measured on the recordings)."""
    p = np.abs(np.fft.rfft(v[:int(0.010 * SR)], 1 << 14)) ** 2
    f = np.fft.rfftfreq(1 << 14, 1.0 / SR)
    return float(p[f > cut].sum() / p.sum())


def mode_t60(v, hz):
    """T60 of the partial near hz: slope of its STFT magnitude (dB) from
    50 ms until it is 40 dB down."""
    win, hop = 4096, 512
    w = np.hanning(win)
    f = np.fft.rfftfreq(win, 1.0 / SR)
    band = np.abs(f - hz) <= max(0.03 * hz, 1.5 * SR / win)   # at least 3 bins
    frames = range(0, len(v) - win, hop)
    db = np.array([20 * np.log10(np.abs(np.fft.rfft(v[i:i + win] * w))[band].max() + 1e-12)
                   for i in frames])
    t = np.array(list(frames)) / SR
    keep = (t >= 0.05) & (db > db[t >= 0.05].max() - 40)
    slope = np.polyfit(t[keep], db[keep], 1)[0]
    return -60.0 / slope


@pytest.mark.parametrize("stroke", sorted(RECORDED))
def test_tabla_attack_energy_above_2k_matches_recordings(stroke):
    rec = RECORDED[stroke][0]
    got = hf10(ref.kit_voice(stroke))
    assert abs(got - rec) <= HF10_TOL * rec, (stroke, got, rec)


@pytest.mark.parametrize("stroke", [s for s in sorted(RECORDED) if RECORDED[s][1] is not None])
def test_tabla_dominant_dayan_mode_within_a_semitone(stroke):
    # na and dha ring on the rim mode an octave above the tune (pitch class
    # of the written note); dhin's dayan band is above 0.6 x tune (the
    # bayan below it is louder)
    ratio = RECORDED[stroke][1]
    for tune in (None, pitch_to_freq("D4"), pitch_to_freq("A3")):
        target = (KIT_DEFAULT_TUNE_HZ if tune is None else tune) * ratio
        v = ref.kit_voice(stroke, tune_hz=tune)
        got = peak_hz(v, lo=0.6 * target / ratio)
        cents = 1200 * np.log2(got / target)
        assert abs(cents) < 100, (stroke, tune, got, target)


@pytest.mark.parametrize("stroke", sorted(RECORDED))
def test_tabla_dominant_mode_decay_matches_recordings(stroke):
    rec_ratio = RECORDED[stroke][1]
    ratio = DOMINANT_LOW.get(stroke, rec_ratio)
    hz = KIT_DEFAULT_TUNE_HZ * ratio
    got = mode_t60(ref.kit_voice(stroke), hz)
    rec = RECORDED[stroke][2]
    assert abs(got - rec) <= T60_TOL * rec, (stroke, got, rec)


# Round 11, na and ka against the same takes (tabla_samples.stroke_voice at
# C#4, median over 3 takes x 3 velocity bands): seconds the fitted decay
# takes to fall 20 dB (tabla_samples.decay_time), the 500-1000 Hz share of
# the first 250 ms energy and the peak-to-RMS crest of the first 0.4 s (dB).
RECORDED_BODY = {
    "na": (0.729, 0.776, 19.8),
    "ka": (0.253, 0.244, 24.9),
}
BODY_TOL = 0.25    # relative, for the decay time and the band share
CREST_TOL_DB = 1.0


def band_share(v, lo=500.0, hi=1000.0, sec=0.25):
    p = np.abs(np.fft.rfft(v[:int(sec * SR)], 1 << 16)) ** 2
    f = np.fft.rfftfreq(1 << 16, 1.0 / SR)
    return float(p[(f >= lo) & (f < hi)].sum() / p.sum())


def crest_db(v, sec=0.4):
    x = v[:int(sec * SR)]
    return float(20 * np.log10(np.abs(x).max() / np.sqrt(np.mean(x * x))))


@pytest.mark.parametrize("stroke", sorted(RECORDED_BODY))
def test_tabla_decay_band_and_crest_match_recordings(stroke):
    from tabla_samples import decay_time
    d20, band, crest = RECORDED_BODY[stroke]
    v = ref.kit_voice(stroke)
    got = decay_time(v, SR)
    assert abs(got - d20) <= BODY_TOL * d20, (stroke, "d20", got, d20)
    got = band_share(v)
    assert abs(got - band) <= BODY_TOL * band, (stroke, "500-1000 Hz", got, band)
    got = crest_db(v)
    assert abs(got - crest) <= CREST_TOL_DB, (stroke, "crest", got, crest)


# Round 12: share of each window's energy in one band, at 30-100, 100-200
# and 200-400 ms (recorded: median over the same 3 takes x 3 velocity
# bands as RECORDED_BODY), with an absolute tolerance per band.
WINDOWS = ((0.03, 0.10), (0.10, 0.20), (0.20, 0.40))
RECORDED_WINDOWS = {
    # stroke: ((band lo Hz, band hi Hz, recorded shares per window, tolerance), ...)
    "na": ((0.0, 200.0, (0.008, 0.014, 0.049), 0.08),
           (200.0, 500.0, (0.035, 0.032, 0.119), 0.06),
           (500.0, 1000.0, (0.944, 0.923, 0.789), 0.03)),
    "dha": ((0.0, 200.0, (0.586, 0.644, 0.800), 0.2),
            (500.0, 1000.0, (0.357, 0.324, 0.183), 0.18)),
    "tin": ((500.0, 1000.0, (0.132, 0.049, 0.038), 0.025),),
    "dhin": ((200.0, 500.0, (0.059, 0.062, 0.157), 0.05),),
    "tun": ((1000.0, 22050.0, (0.005, 0.003, 0.001), 0.01),),
}


def window_shares(v, lo, hi):
    f = np.fft.rfftfreq(1 << 16, 1.0 / SR)
    out = []
    for a, b in WINDOWS:
        p = np.abs(np.fft.rfft(v[int(a * SR):int(b * SR)], 1 << 16)) ** 2
        out.append(float(p[(f >= lo) & (f < hi)].sum() / p.sum()))
    return out


@pytest.mark.parametrize("stroke", sorted(RECORDED_WINDOWS))
def test_tabla_window_band_shares_match_recordings(stroke):
    v = ref.kit_voice(stroke)
    for lo, hi, rec, tol in RECORDED_WINDOWS[stroke]:
        got = window_shares(v, lo, hi)
        for w, (g, r) in enumerate(zip(got, rec)):
            assert abs(g - r) <= tol, (stroke, lo, hi, WINDOWS[w], g, r)


def test_tuning_changes_pitch_and_only_indian_pieces():
    lo = peak_hz(ref.kit_voice("tin", tune_hz=pitch_to_freq("A3")))
    hi = peak_hz(ref.kit_voice("tin", tune_hz=pitch_to_freq("A4")))
    assert abs(hi / lo - 2.0) < 0.01
    assert np.array_equal(ref.kit_voice("kick", tune_hz=500.0), ref.kit_voice("kick"))


# -- Nyquist guard: partials at or above 22.05 kHz are left out --

def test_partials_at_or_above_nyquist_are_skipped():
    for piece in PIECES:
        for tune in ("C4", "C6", "C7", "C8"):
            _, parts, _, _ = kit_recipe(piece, pitch_to_freq(tune))
            assert all(f < NYQUIST_HZ for f, _, _ in parts), (piece, tune)
        # the tunes the examples use keep every partial
        assert len(kit_recipe(piece, pitch_to_freq("D4"))[1]) == len(INDIAN_KIT[piece][1])
    # tin's 12.6 x tune attack partial: 26.4 kHz at C7
    assert len(kit_recipe("tin", pitch_to_freq("C7"))[1]) < len(INDIAN_KIT["tin"][1])


def test_high_tune_does_not_fold_back():
    # without the guard, 12.6 x C7 = 26.4 kHz folds back to about 17.7 kHz
    v = ref.kit_voice("tin", tune_hz=pitch_to_freq("C7"))
    mag = np.abs(np.fft.rfft(v * np.hanning(len(v))))
    f = np.fft.rfftfreq(len(v), 1.0 / SR)
    assert mag[(f > 17000) & (f < 18500)].max() < 0.01 * mag.max()


# -- language --

def test_tune_option_sets_event_pitch():
    r = analyze(parse("instrument t = kit tune D4\npattern b { hit [na, kick] : 1 }\nplay t b\n"))
    assert r.instrument_info is not None
    assert r.instrument_info["t"].tune_hz == pitch_to_freq("D4")
    assert r.tracks is not None
    tunes = {ev.drum: ev.drum_tune for ev in r.tracks[0].events}
    assert tunes == {"na": pitch_to_freq("D4"), "kick": None}
    r = analyze(parse("instrument t = kit\npattern b { hit na : 1 }\nplay t b\n"))
    assert r.tracks is not None
    assert r.tracks[0].events[0].drum_tune is None        # default tune (C#4)


def test_unknown_stroke_reports_line():
    with pytest.raises(SemanticError, match=r"line 3: unknown kit piece 'dhaa'"):
        analyze(parse("instrument t = kit\npattern b {\n  hit [dha, dhaa] : 1\n}\nplay t b\n"))


def test_tune_errors():
    with pytest.raises(SemanticError, match="line 1: tune applies only to a kit"):
        analyze(parse("instrument s = sine tune D4\npattern m { note C4 : 1 }\nplay s m\n"))
    with pytest.raises(ParseError):
        parse("instrument t = kit tune 300\n")
    with pytest.raises(ParseError):
        parse("instrument t = kit tune D4 tune E4\n")


@pytest.mark.skipif(not HAVE_MIDO, reason="mido not installed")
def test_midi_notes_mapped(tmp_path):
    from midi_export import export_midi
    src = "instrument t = kit\npattern b {\n" + "".join(
        f"  hit {p} : 1/4\n" for p in PIECES) + "}\nplay t b\n"
    path = str(tmp_path / "t.mid")
    export_midi(analyze(parse(src)), path)
    notes = [m.note for tr in mido.MidiFile(path).tracks for m in tr
             if m.type == "note_on" and m.velocity > 0 and m.channel == 9]
    assert notes == [KIT_GM_NOTES[p] for p in PIECES]
    assert set(notes) <= set(range(41, 68))               # floor toms .. agogo


# -- backend parity --

def _cpp_vs_python(src, tmp_path):
    from codegen import generate_cpp
    result = analyze(parse(src))
    cpp = tmp_path / "prog.cpp"
    cpp.write_text(generate_cpp(result))
    exe = tmp_path / "prog"
    proc = subprocess.run(["g++", *CXXFLAGS, "-o", str(exe), str(cpp)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    subprocess.run([str(exe), str(tmp_path / "cpp.wav")], check=True, capture_output=True)
    ref.write_wav(str(tmp_path / "py.wav"), ref.render_program(result))
    (ca, a), (cb, b) = read_wav(tmp_path / "py.wav"), read_wav(tmp_path / "cpp.wav")
    assert ca == cb and len(a) == len(b)
    return int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max())


def _mlir_vs_python(src, tmp_path):
    from codegen_mlir import compile_and_run_mlir
    result = analyze(parse(src))
    ref.write_wav(str(tmp_path / "py.wav"), ref.render_program(result))
    compile_and_run_mlir(result, str(tmp_path / "mlir.wav"))
    (ca, a), (cb, b) = read_wav(tmp_path / "py.wav"), read_wav(tmp_path / "mlir.wav")
    assert ca == cb and len(a) == len(b)
    return int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max())


def _single(piece):
    return (f"instrument t = kit tune E4\npattern b {{ hit {piece} : 1/4  "
            f"hit {piece} : 1/2 @ 0.6 }}\nplay t b\n")


@requires_gxx
@pytest.mark.parametrize("piece", PIECES)
def test_cpp_parity_each_piece(tmp_path, piece):
    assert _cpp_vs_python(_single(piece), tmp_path) == 0


@requires_gxx
def test_cpp_parity_pattern(tmp_path):
    assert _cpp_vs_python(PATTERN, tmp_path) == 0


HIGH_TUNE = "instrument t = kit tune C7\npattern b { hit [tin, na] : 1/2  hit ka : 1/2 }\nplay t b\n"


@requires_gxx
def test_cpp_parity_above_nyquist_tune(tmp_path):
    assert _cpp_vs_python(HIGH_TUNE, tmp_path) == 0


@requires_mlir
def test_mlir_parity_above_nyquist_tune(tmp_path):
    assert _mlir_vs_python(HIGH_TUNE, tmp_path) == 0


@requires_mlir
@pytest.mark.parametrize("piece", PIECES)
def test_mlir_parity_each_piece(tmp_path, piece):
    assert _mlir_vs_python(_single(piece), tmp_path) == 0


@requires_mlir
def test_mlir_parity_pattern(tmp_path):
    assert _mlir_vs_python(PATTERN, tmp_path) == 0


def test_mlir_one_function_per_tuned_voice():
    from codegen_mlir import generate_mlir
    text, _, _ = generate_mlir(analyze(parse(PATTERN)))
    assert "func.func @kit_kick(" in text
    # ge in the untuned drums kit and, tuned to D4, in the tabla kit
    assert "func.func @kit_ge(" in text and text.count("func.func @kit_ge_") == 1
