"""Indian percussion kit pieces (tabla and mridangam strokes): synthesis,
tuning, validation, MIDI mapping and C++/MLIR parity with the Python
reference. Pieces and recipes live in src/indian_kit.py."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import shutil
import subprocess
import wave

import numpy as np
import pytest

from parser import parse, ParseError
from semantic import analyze, SemanticError, KIT_GM_NOTES, TUNED_KIT_PIECES
from indian_kit import INDIAN_KIT, KIT_DEFAULT_TUNE_HZ, BASS_HEAD_RATIO, kit_recipe
from pitch import pitch_to_freq
import reference as ref

PIECES = sorted(INDIAN_KIT)
DAYAN_OPEN = ["tin", "tun", "dhin", "dheem", "na", "nam"]   # loudest partial = tune
SR = ref.SAMPLE_RATE

GXX = shutil.which("g++")
requires_gxx = pytest.mark.skipif(GXX is None, reason="g++ not available on this machine")
CXXFLAGS = ["-O3", "-march=native", "-ffast-math", "-flto", "-funroll-loops"]  # as tune.py
MLIR_TOOLS = ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")
requires_mlir = pytest.mark.skipif(
    any(shutil.which(t) is None for t in MLIR_TOOLS),
    reason="mlir-opt-21/mlir-translate-21/llc-21/gcc not all available on this machine")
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


def test_ge_glides_upward():
    v = ref.kit_voice("ge")
    bass = KIT_DEFAULT_TUNE_HZ * BASS_HEAD_RATIO
    early = zero_cross_hz(v, 0, 2000)
    late = zero_cross_hz(v, 12000, 14000)
    assert late > early * 1.2, (early, late)               # the bayan "wah"
    assert abs(late - 1.2 * bass) / bass < 0.05            # settles at 1.2x the bass head


def test_thom_glides_down_and_tha_is_short():
    v = ref.kit_voice("thom")
    assert zero_cross_hz(v, 500, 2500) > zero_cross_hz(v, 12000, 14000)
    assert len(ref.kit_voice("tha")) < len(ref.kit_voice("thom")) / 3


def test_dha_layers_na_and_ge():
    _, na_parts, _, _ = kit_recipe("na")
    _, dha_parts, dha_glide, _ = kit_recipe("dha")
    _, _, ge_glide, _ = kit_recipe("ge")
    assert dha_parts == na_parts and dha_glide[:3] == ge_glide[:3]


def test_tuning_changes_pitch_and_only_indian_pieces():
    lo = peak_hz(ref.kit_voice("tin", tune_hz=pitch_to_freq("A3")))
    hi = peak_hz(ref.kit_voice("tin", tune_hz=pitch_to_freq("A4")))
    assert abs(hi / lo - 2.0) < 0.01
    assert np.array_equal(ref.kit_voice("kick", tune_hz=500.0), ref.kit_voice("kick"))


# -- language --

def test_tune_option_sets_event_pitch():
    r = analyze(parse("instrument t = kit tune D4\npattern b { hit [na, kick] : 1 }\nplay t b\n"))
    assert r.instrument_info["t"].tune_hz == pitch_to_freq("D4")
    tunes = {ev.drum: ev.drum_tune for ev in r.tracks[0].events}
    assert tunes == {"na": pitch_to_freq("D4"), "kick": None}
    r = analyze(parse("instrument t = kit\npattern b { hit na : 1 }\nplay t b\n"))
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


@requires_mlir
@pytest.mark.parametrize("piece", PIECES)
def test_mlir_parity_each_piece(tmp_path, piece):
    assert _mlir_vs_python(_single(piece), tmp_path) <= 3


@requires_mlir
def test_mlir_parity_pattern(tmp_path):
    assert _mlir_vs_python(PATTERN, tmp_path) <= 3


def test_mlir_one_function_per_tuned_voice():
    from codegen_mlir import generate_mlir
    text, _, _ = generate_mlir(analyze(parse(PATTERN)))
    assert "func.func @kit_kick(" in text
    # ge in the untuned drums kit and, tuned to D4, in the tabla kit
    assert "func.func @kit_ge(" in text and text.count("func.func @kit_ge_") == 1
