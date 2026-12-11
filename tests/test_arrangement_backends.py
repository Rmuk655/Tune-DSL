"""C++ and MLIR backends on the Track L language features: parity with the
python reference for the backend-free features (tempo map, ties, tuplets,
transpose, sections/song, gain), and for the features that need the
per-track mix (kit, pan, track effects, reverb)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import shutil
import subprocess
import wave

import numpy as np
import pytest

from parser import parse
from semantic import analyze
from codegen import generate_cpp, CppBackendError
from codegen_mlir import generate_mlir, compile_and_run_mlir, MlirBackendError
import reference as ref

REPO = os.path.join(os.path.dirname(__file__), "..")
GXX = shutil.which("g++")
requires_gxx = pytest.mark.skipif(GXX is None, reason="g++ not available on this machine")
MLIR_TOOLS = ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")
requires_mlir = pytest.mark.skipif(
    any(shutil.which(t) is None for t in MLIR_TOOLS),
    reason="mlir-opt-21/mlir-translate-21/llc-21/gcc not all available on this machine",
)

# The C++ backend matches the reference to 1 LSB (in practice bit for bit);
# the MLIR backend stays inside a <= 3 LSB budget on these pitches.
TEMPO_MAP = """
tempo 120
tempo 90 at bar 3
instrument lead = sine
pattern m { note A4 : 1  note C4 : 1  note A3 : 1  note E4 : 1 }
play lead m repeat 4
"""

TIES_TUPLETS_SONG = """
instrument lead = triangle
instrument bass = saw
pattern riff { note C4 : 1 ~  note C4 : 1/2  triplet { note D4 : 1/2  note E4 : 1/2  note F4 : 1/2 }
  rest : 1/2 }
pattern low { use riff transpose -12 @ 0.6 }
section a { play lead riff  }
section b bars 2 { play bass low at bar 2 }
song {
  a
  a transpose 2
  b
}
play lead riff at bar 4 transpose 5
"""

GAIN = """
instrument a = sine gain 0.3
instrument b = square gain 0.8
pattern m { note A4 : 2 }
pattern n { note C4 : 1  note E4 : 1 }
play a m
play b n
"""

PARITY = {"tempo_map": TEMPO_MAP, "ties_tuplets_song": TIES_TUPLETS_SONG, "gain": GAIN}


def read_wav_pcm(path):
    with wave.open(path, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def diff_max(path_a, path_b):
    a, b = read_wav_pcm(path_a), read_wav_pcm(path_b)
    assert len(a) == len(b), f"length mismatch: {len(a)} vs {len(b)}"
    return int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max())


def compile_and_run_cpp(cpp_src, tmp_path):
    cpp_path = tmp_path / "prog.cpp"
    cpp_path.write_text(cpp_src)
    exe = tmp_path / "prog"
    proc = subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-flto", "-funroll-loops",
                           "-o", str(exe), str(cpp_path)], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    out = tmp_path / "cpp.wav"
    run = subprocess.run([str(exe), str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    return str(out)


def test_parity_programs_are_backend_free():
    for src in PARITY.values():
        r = analyze(parse(src))
        assert not r.stereo
        generate_cpp(r)
        generate_mlir(r)


@requires_gxx
@pytest.mark.parametrize("name", sorted(PARITY))
def test_cpp_matches_reference(tmp_path, name):
    r = analyze(parse(PARITY[name]))
    py_path = str(tmp_path / "py.wav")
    ref.write_wav(py_path, ref.render_program(r))
    assert diff_max(py_path, compile_and_run_cpp(generate_cpp(r), tmp_path)) <= 1


@requires_mlir
@pytest.mark.parametrize("name", sorted(PARITY))
def test_mlir_matches_reference(tmp_path, name):
    r = analyze(parse(PARITY[name]))
    py_path = str(tmp_path / "py.wav")
    mlir_path = str(tmp_path / "mlir.wav")
    ref.write_wav(py_path, ref.render_program(r))
    compile_and_run_mlir(r, mlir_path)
    assert diff_max(py_path, mlir_path) <= 3


UNSUPPORTED = {
    "kit": "instrument d = kit\npattern b { hit kick : 1 }\nplay d b\n",
    "pan": "instrument a = sine pan 0.5\npattern m { note C4 : 1 }\nplay a m\n",
    "track_effects": "effect lowpass 500 on a\ninstrument a = sine\npattern m { note C4 : 1 }\nplay a m\n",
    "reverb": "effect reverb 1 0.2\ninstrument a = sine\npattern m { note C4 : 1 }\nplay a m\n",
}


@requires_gxx
@pytest.mark.parametrize("feature", sorted(UNSUPPORTED))
def test_cpp_renders_formerly_unsupported_feature(tmp_path, feature):
    # the C++ full renderer ports kit, pan, track effects and reverb
    r = analyze(parse(UNSUPPORTED[feature]))
    py_path = str(tmp_path / "py.wav")
    ref.write_wav(py_path, ref.render_program(r))
    assert diff_max(py_path, compile_and_run_cpp(generate_cpp(r), tmp_path)) <= 1


@requires_mlir
@pytest.mark.parametrize("feature", sorted(UNSUPPORTED))
def test_mlir_renders_formerly_unsupported_feature(tmp_path, feature):
    # the MLIR backend ports kit, pan, track effects and reverb
    r = analyze(parse(UNSUPPORTED[feature]))
    py_path = str(tmp_path / "py.wav")
    mlir_path = str(tmp_path / "mlir.wav")
    ref.write_wav(py_path, ref.render_program(r))
    compile_and_run_mlir(r, mlir_path)
    assert diff_max(py_path, mlir_path) <= 3


@requires_gxx
@pytest.mark.parametrize("feature", ["kit", "pan"])
def test_cli_cpp_backend_renders_feature(tmp_path, feature):
    src = tmp_path / "song.tune"
    src.write_text(UNSUPPORTED[feature])
    out = tmp_path / "out.wav"
    proc = subprocess.run([sys.executable, os.path.join(REPO, "tune.py"), str(src),
                           "--backend", "cpp", "-o", str(out)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert out.exists() and out.stat().st_size > 44
