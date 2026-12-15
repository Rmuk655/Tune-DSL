"""MLIR backend parity with the python reference for the features ported in
the stem path: slide, per-instrument envelope, every drum-kit piece,
pan/stereo output, per-instrument effects, reverb (FFT convolution), plus
the bundled example programs.

Bound: every rendered int16 sample (both channels when stereo) must equal
the python backend's WAV (TOL = 0 LSB). Lengths and channel counts must
match exactly. Both the stem path and the legacy single-buffer path
normalize and quantize exactly as reference.py does (x / peak * 0.95 in
double, float32 cast, clip, * 32767 in float32, truncate)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import glob
import shutil
import wave

import numpy as np
import pytest

from parser import parse
from semantic import analyze
import reference as ref
from codegen_mlir import generate_mlir, compile_and_run_mlir

REPO = os.path.join(os.path.dirname(__file__), "..")
TOL = 0
MLIR_TOOLS = ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")
requires_mlir = pytest.mark.skipif(
    any(shutil.which(t) is None for t in MLIR_TOOLS),
    reason="mlir-opt-21/mlir-translate-21/llc-21/gcc not all available on this machine",
)


def read_wav(path):
    with wave.open(path, "rb") as w:
        return w.getnchannels(), np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def mlir_vs_python(tmp_path, src, samples=None):
    """Renders src through both backends; returns (channels, max |diff|).
    samples: the Python render of src, if already computed."""
    result = analyze(parse(src))
    py_path = str(tmp_path / "py.wav")
    mlir_path = str(tmp_path / "mlir.wav")
    ref.write_wav(py_path, ref.render_program(result) if samples is None else samples)
    compile_and_run_mlir(result, mlir_path)
    ch_a, a = read_wav(py_path)
    ch_b, b = read_wav(mlir_path)
    assert ch_a == ch_b, f"channel mismatch: {ch_a} vs {ch_b}"
    assert len(a) == len(b), f"length mismatch: {len(a)} vs {len(b)}"
    if len(a) == 0:
        return ch_a, 0
    return ch_a, int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max())


KIT_PIECES = ["kick", "snare", "rim", "clap", "hihat", "pedalhat", "openhat", "lowtom",
              "midtom", "hitom", "crash", "ride", "tambourine", "cowbell", "shaker"]
EFFECTS = {
    "lowpass": "effect lowpass 900",
    "highpass": "effect highpass 400",
    "distortion": "effect distortion 3",
    "tremolo": "effect tremolo 6 0.7",
    "delay": "effect delay 0.12 0.4",
    "reverb": "effect reverb 0.8 0.35",
}


# -- generation only (no external tools) --

def test_formerly_rejected_features_generate():
    src = ("effect reverb 0.5 0.3\neffect delay 0.1 0.3 on b\n"
           "instrument a = sine envelope 0.02 0.1 pan -0.4\n"
           "instrument b = saw pan 0.6\ninstrument d = kit\n"
           "pattern m { note C4 : 1/2  slide E4 : 1/2 }\n"
           "pattern h { hit [kick, hihat] : 1/2  hit snare : 1/2 }\n"
           "play a m\nplay b m\nplay d h\n")
    text, n, delays = generate_mlir(analyze(parse(src)))
    assert "func.func @fft" in text and "func.call @apply_reverb" in text
    assert "func.func @kit_kick" in text and "func.call @add_voice" in text
    assert "func.call @mix_into(%right" in text
    assert delays == [] and n > 0


def test_legacy_program_keeps_single_buffer_entry_point():
    src = "effect delay 0.2 0.3\ninstrument a = sine\npattern m { note C4 : 1 slide G4 : 1 }\nplay a m\n"
    text, _, delays = generate_mlir(analyze(parse(src)))
    assert "func.func @run_program(%buf: memref<?xf64>, %total: index)" in text
    assert delays == [[0.2, 0.3]] or delays == [(0.2, 0.3)]


# -- full pipeline parity --

@requires_mlir
@pytest.mark.parametrize("wave_name", ["sine", "saw", "square", "noise"])
def test_slide(tmp_path, wave_name):
    src = (f"instrument a = {wave_name}\n"
           "pattern m { note C4 : 1/2  slide G4 : 1/2  slide C3 : 1  slide E5 : 1/4 }\n"
           "play a m\n")
    assert mlir_vs_python(tmp_path, src)[1] <= TOL


@requires_mlir
@pytest.mark.parametrize("env", ["0.05 0.2", "0 0", "0.5 0.5", "0.0001 1"])
def test_envelope(tmp_path, env):
    src = (f"instrument a = triangle envelope {env}\n"
           "pattern m { note C4 : 1/4  note E4 : 1  note G4 : 1/16  chord [C4, E4] : 2 }\n"
           "play a m\n")
    assert mlir_vs_python(tmp_path, src)[1] <= TOL


@requires_mlir
def test_slide_and_envelope_in_stereo_stems(tmp_path):
    src = ("instrument a = sine envelope 0.03 0.3 pan -0.7\n"
           "instrument b = pulse envelope 0.001 0.05 gain 0.6 pan 0.4\n"
           "pattern m { note A3 : 1/2  slide A4 : 1  slide D4 : 1/2 }\n"
           "play a m\nplay b m\n")
    ch, d = mlir_vs_python(tmp_path, src)
    assert ch == 2 and d <= TOL


@requires_mlir
@pytest.mark.parametrize("piece", KIT_PIECES)
def test_kit_piece(tmp_path, piece):
    src = (f"tempo 140\ninstrument d = kit\n"
           f"pattern b {{ hit {piece} : 1/4  hit {piece} : 1/8 @ 0.5  hit {piece} : 1/2 @ 0.8 }}\n"
           f"play d b\n")
    assert mlir_vs_python(tmp_path, src)[1] <= TOL


@requires_mlir
@pytest.mark.parametrize("stroke", ["na", "tin", "tun", "ge", "ka", "dha", "dhin"])
def test_tuned_tabla_stroke(tmp_path, stroke):
    # each tabla stroke on a tuned kit, three velocities, overlapping rings
    src = (f"tempo 132\ninstrument d = kit tune C4 gain 0.8\n"
           f"pattern b {{ hit {stroke} : 1/4 @ 0.3  hit {stroke} : 1/4 @ 0.7  hit {stroke} : 1/2 }}\n"
           f"play d b\n")
    assert mlir_vs_python(tmp_path, src)[1] <= TOL


@requires_mlir
def test_kit_tail_past_song_end_grows_buffer(tmp_path):
    # a crash rings 1.2 s, far past the 1/16-beat song end
    src = "instrument d = kit gain 0.8\npattern b { hit [crash, kick] : 1/16 }\nplay d b\n"
    assert mlir_vs_python(tmp_path, src)[1] <= TOL


@requires_mlir
@pytest.mark.parametrize("pan", ["-1", "-0.3", "0.25", "1"])
def test_pan_stereo(tmp_path, pan):
    src = (f"instrument a = saw pan {pan}\ninstrument b = sine gain 0.5\n"
           "pattern m { note C4 : 1  note G3 : 1 }\nplay a m\nplay b m\n")
    ch, d = mlir_vs_python(tmp_path, src)
    assert ch == 2 and d <= TOL


@requires_mlir
@pytest.mark.parametrize("effect", sorted(EFFECTS))
def test_per_instrument_effect(tmp_path, effect):
    src = (f"{EFFECTS[effect]} on a\n"
           "instrument a = square gain 0.7\ninstrument b = sine\n"
           "pattern m { note C4 : 1/2  note E4 : 1/2  rest : 1/4  note G4 : 1 }\n"
           "play a m\nplay b m\n")
    assert mlir_vs_python(tmp_path, src)[1] <= TOL


@requires_mlir
def test_per_instrument_effect_chain_stereo(tmp_path):
    src = ("effect highpass 200 on a\neffect distortion 2 on a\neffect tremolo 4 0.5 on a\n"
           "effect delay 0.2 0.3 on a\neffect reverb 0.6 0.4 on a\neffect lowpass 1200 on b\n"
           "instrument a = saw pan -0.5\ninstrument b = pulse pan 0.5\n"
           "pattern m { note C4 : 1  note F4 : 1 }\nplay a m\nplay b m\n")
    ch, d = mlir_vs_python(tmp_path, src)
    assert ch == 2 and d <= TOL


@requires_mlir
@pytest.mark.parametrize("decay_mix", ["1 0.2", "0.05 1", "2.5 0.5"])
def test_master_reverb_mono(tmp_path, decay_mix):
    src = (f"effect reverb {decay_mix}\ninstrument a = sine\n"
           "pattern m { note C4 : 1/2  note E4 : 1/2  note G4 : 1 }\nplay a m\n")
    assert mlir_vs_python(tmp_path, src)[1] <= TOL


@requires_mlir
def test_master_effects_per_channel_stereo(tmp_path):
    src = ("effect lowpass 2000\neffect delay 0.15 0.3\neffect reverb 0.7 0.25\n"
           "instrument a = sine pan 0.8\ninstrument d = kit pan -0.6\n"
           "pattern m { note C5 : 1  note A4 : 1 }\npattern b { hit [kick, hihat] : 1/2  hit snare : 1/2 }\n"
           "play a m\nplay d b repeat 2\n")
    ch, d = mlir_vs_python(tmp_path, src)
    assert ch == 2 and d <= TOL


EXAMPLES = sorted(glob.glob(os.path.join(REPO, "examples", "features", "*.tune"))
                  + glob.glob(os.path.join(REPO, "examples", "eval", "*.tune"))
                  + [os.path.join(REPO, "examples", "songs", "kangal_irandal_full.tune")])


@requires_mlir
@pytest.mark.parametrize("path", EXAMPLES, ids=[os.path.relpath(p, REPO) for p in EXAMPLES])
def test_example_program(tmp_path, path, reference_render):
    with open(path) as f:
        src = f.read()
    assert mlir_vs_python(tmp_path, src, reference_render(src))[1] <= TOL


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
