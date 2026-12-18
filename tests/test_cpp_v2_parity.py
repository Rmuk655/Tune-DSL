"""C++ backend parity with the Python backend on slide, envelope, every kit
piece, pan/stereo, per-instrument effects (all five types plus reverb) and
global reverb. The bundled example programs are checked in test_codegen.py.

Each program is compiled with the CLI's g++ flags, run, and its 16-bit WAV
compared sample by sample with reference.render_program + write_wav.
Tolerance: TOL_LSB = 0 (the renderer matches the reference bit for bit)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import shutil
import subprocess
import wave

import numpy as np
import pytest

from parser import parse
from semantic import analyze, KIT_GM_NOTES
from codegen import generate_cpp, KIT_PIECES
import reference as ref

ROOT = os.path.join(os.path.dirname(__file__), "..")
GXX = shutil.which("g++")
requires_gxx = pytest.mark.skipif(GXX is None, reason="g++ not available on this machine")
CXXFLAGS = ["-O3", "-march=native", "-ffast-math", "-flto", "-funroll-loops"]  # as tune.py

TOL_LSB = 0


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return a.reshape(-1, ch)


def cpp_wav(cpp_src, tmp_path):
    cpp_path = tmp_path / "prog.cpp"
    cpp_path.write_text(cpp_src)
    exe = tmp_path / "prog"
    proc = subprocess.run(["g++", *CXXFLAGS, "-o", str(exe), str(cpp_path)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    out = tmp_path / "cpp.wav"
    run = subprocess.run([str(exe), str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return read_wav(out)


def py_wav(result, tmp_path):
    path = tmp_path / "py.wav"
    ref.write_wav(str(path), ref.render_program(result))
    return read_wav(path)


def pcm_diff(a, b):
    assert a.shape == b.shape, f"shape mismatch: python {a.shape} vs C++ {b.shape}"
    return np.abs(a.astype(np.int32) - b.astype(np.int32))


def assert_parity(result, tmp_path, cpp_src=None):
    py = py_wav(result, tmp_path)
    cpp = cpp_wav(cpp_src if cpp_src is not None else generate_cpp(result), tmp_path)
    diff = pcm_diff(py, cpp)
    assert diff.max() <= TOL_LSB, f"max diff {diff.max()} LSB at sample {int(diff.argmax())}"
    return py


# -- inline feature programs --

KIT_ALL = "instrument d = kit\npattern b {\n" + "".join(
    f"  hit {name} : 1/2\n" for name in sorted(KIT_PIECES)) + "}\nplay d b\n"

# every tabla stroke on a tuned kit, at three velocities, overlapping rings
TABLA = ("na", "tin", "tun", "ge", "ka", "dha", "dhin")
KIT_TABLA_TUNED = "tempo 132\ninstrument d = kit tune C4 gain 0.8\npattern b {\n" + "".join(
    f"  hit {name} : 1/4 @ {v}\n" for name in TABLA for v in (0.3, 0.7, 1.0)) + "}\nplay d b\n"

FEATURES = {
    "slide": "instrument a = saw\npattern m { note C4 : 1  slide G4 : 1  slide C3 : 1/2  slide A4 : 3 }\n"
             "play a m\n",
    "slide_square_envelope": "instrument a = square envelope 0.05 0.2\n"
                             "pattern m { note E3 : 1/2  slide B3 : 1  slide E2 : 2 }\nplay a m\n",
    "envelope": "instrument a = sine envelope 0.1 0.3\ninstrument b = triangle envelope 0 0\n"
                "pattern m { note C4 : 1  note E4 : 1/16  note G4 : 2 }\nplay a m\nplay b m\n",
    "envelope_clamped": "instrument a = pulse envelope 2 2\npattern m { note A3 : 1/8  note C4 : 1 }\n"
                        "play a m\n",
    "kit_all_pieces": KIT_ALL,
    "kit_tabla_tuned": KIT_TABLA_TUNED,
    "kit_velocity_gain": "instrument d = kit gain 0.6\ninstrument s = sine\n"
                         "pattern b { hit [kick, hihat] : 1/2 @ 0.5  hit [snare, crash] : 1/2 @ 0.9 }\n"
                         "pattern m { note C4 : 1 }\nplay d b\nplay s m\n",
    "kit_tail_past_end": "instrument d = kit\npattern b { rest : 1  hit [crash, ride] : 1/4 }\nplay d b\n",
    "pan": "instrument l = sine pan -1\ninstrument c = saw pan 0.3 gain 0.5\ninstrument r = square pan 1\n"
           "pattern m { note C4 : 1  note E4 : 1 }\nplay l m\nplay c m\nplay r m\n",
    "pan_center_only": "instrument a = sine pan 0\ninstrument b = noise pan 0.0001\n"
                       "pattern m { note A4 : 1 }\nplay a m\nplay b m\n",
    "fx_lowpass": "effect lowpass 500 on a\ninstrument a = saw\ninstrument b = sine\n"
                  "pattern m { note C4 : 1 }\nplay a m\nplay b m\n",
    "fx_highpass": "effect highpass 800 on a\ninstrument a = square\npattern m { note C3 : 1 }\nplay a m\n",
    "fx_delay": "effect delay 0.25 0.4 on a\ninstrument a = pulse\ninstrument b = sine\n"
                "pattern m { note G4 : 1/2 }\nplay a m\nplay b m\n",
    "fx_distortion": "effect distortion 3 on a\ninstrument a = sine gain 0.8\npattern m { note D4 : 1 }\n"
                     "play a m\n",
    "fx_tremolo": "effect tremolo 6 0.7 on a\ninstrument a = triangle\npattern m { note F4 : 2 }\nplay a m\n",
    "fx_reverb_on_instrument": "effect reverb 0.8 0.4 on a\ninstrument a = saw\ninstrument b = sine\n"
                               "pattern m { note C4 : 1/2  note G4 : 1/2 }\nplay a m\nplay b m\n",
    "fx_chain_all": "effect lowpass 2000 on a\neffect highpass 100 on a\neffect distortion 2 on a\n"
                    "effect tremolo 4 0.5 on a\neffect delay 0.1 0.3 on a\neffect reverb 0.5 0.25 on a\n"
                    "instrument a = saw pan -0.4\npattern m { note C4 : 1  note E4 : 1 }\nplay a m\n",
    "reverb_global": "effect reverb 1 0.2\ninstrument a = sine\npattern m { note C4 : 1  note G4 : 1 }\n"
                     "play a m\n",
    "reverb_global_stereo": "effect lowpass 3000\neffect reverb 1.5 0.3\ninstrument a = sine pan -0.7\n"
                            "instrument b = saw pan 0.7\npattern m { note C4 : 1  note G4 : 1 }\n"
                            "play a m\nplay b m\n",
    "global_fx_on_stems": "effect delay 0.2 0.3\neffect distortion 1.5\ninstrument d = kit\n"
                          "instrument a = sine\npattern b { hit kick : 1/2  hit snare : 1/2 }\n"
                          "pattern m { note A3 : 1 }\nplay d b\nplay a m\n",
}


def test_kit_table_matches_reference():
    assert set(KIT_PIECES) == set(KIT_GM_NOTES)
    for name, (length, _, _, _) in KIT_PIECES.items():
        assert int(round(length * ref.SAMPLE_RATE)) == len(ref.kit_voice(name)), name


@requires_gxx
def test_feature_program_compiles_without_warnings(tmp_path):
    cpp_path = tmp_path / "prog.cpp"
    cpp_path.write_text(generate_cpp(analyze(parse(FEATURES["fx_chain_all"] + KIT_ALL))))
    proc = subprocess.run(["g++", *CXXFLAGS, "-Wall", "-Wextra", "-c", str(cpp_path),
                           "-o", str(tmp_path / "prog.o")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "\n".join(l for l in proc.stderr.splitlines() if "is aliased to 512 bit" not in l).strip() == "", proc.stderr


@requires_gxx
@pytest.mark.parametrize("name", sorted(FEATURES))
def test_feature_matches_python(tmp_path, name):
    r = analyze(parse(FEATURES[name]))
    py = assert_parity(r, tmp_path)
    assert py.shape[1] == (2 if r.stereo else 1)
    assert np.abs(py).max() > 1000


@requires_gxx
@pytest.mark.parametrize("piece", sorted(KIT_PIECES))
def test_each_kit_piece_matches_python(tmp_path, piece):
    src = f"instrument d = kit\npattern b {{ hit {piece} : 1 @ 0.8 }}\nplay d b\n"
    assert_parity(analyze(parse(src)), tmp_path)


# -- bundled song --

def load(path):
    with open(path) as f:
        return analyze(parse(f.read()))


def test_kangal_full_renders_in_stereo():
    r = load(os.path.join(ROOT, "examples", "songs", "kangal_irandal_full.tune"))
    assert r.stereo and "static const int STEREO = 1;" in generate_cpp(r)
