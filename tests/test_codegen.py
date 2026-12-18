"""C++ backend (codegen.generate_cpp): generated-source sanity, compile and
run, and sample-by-sample parity with the Python reference.

Every program goes through the one renderer, so every C++ comparison uses
the same bound: TOL_LSB = 0, bit for bit with the reference. The renderer
computes every sin/exp/tanh in the same order as reference.py, so the 16-bit
output is identical."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import glob
import re
import shutil
import subprocess
import wave

import numpy as np
import pytest

from parser import parse
from semantic import analyze
from codegen import generate_cpp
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


def compile_and_run(cpp_src, tmp_path, flags=CXXFLAGS):
    """Compiles cpp_src with the CLI's flags (plus -Wall -Wextra), runs it,
    and returns (wav path, stdout)."""
    cpp_path = tmp_path / "prog.cpp"
    cpp_path.write_text(cpp_src)
    exe = tmp_path / "prog"
    proc = subprocess.run(["g++", *flags, "-Wall", "-Wextra", "-o", str(exe), str(cpp_path)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"
    out = tmp_path / "cpp.wav"
    run = subprocess.run([str(exe), str(out)], capture_output=True, text=True)
    assert run.returncode == 0, f"run failed:\n{run.stderr}"
    return out, run.stdout


def max_diff(result, tmp_path, flags=CXXFLAGS, samples=None):
    """Largest per-sample int16 difference between the C++ and Python WAVs.
    samples: the Python render of result, if already computed."""
    py_path = tmp_path / "py.wav"
    ref.write_wav(str(py_path), ref.render_program(result) if samples is None else samples)
    py = read_wav(py_path)
    cpp = read_wav(compile_and_run(generate_cpp(result), tmp_path, flags)[0])
    assert py.shape == cpp.shape, f"shape mismatch: python {py.shape} vs C++ {cpp.shape}"
    if py.size == 0:
        return 0
    return int(np.abs(py.astype(np.int32) - cpp.astype(np.int32)).max())


def compile_src(src):
    return analyze(parse(src))


# -- generated source (no compiler needed) --

def test_generate_cpp_is_valid_looking_text():
    cpp = generate_cpp(compile_src("instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"))
    assert "int main" in cpp
    assert "static const int NUM_EVENTS = 1;" in cpp
    assert "261.6255653005986," in cpp  # C4 frequency, embedded exactly as a double
    assert not re.search(r"@[A-Z_]+@", cpp)  # every template slot substituted


def test_rest_emits_no_event_but_keeps_the_buffer_length():
    r = compile_src("instrument lead = sine\npattern m { rest : 1/4 }\nplay lead m\n")
    cpp = generate_cpp(r)
    assert "static const int NUM_EVENTS = 0;" in cpp
    assert f"static const long TOTAL_SAMPLES = {len(ref.render_program(r))};" in cpp


def test_no_events_gives_empty_buffer_like_reference():
    r = compile_src("instrument lead = sine\npattern m { note C4 : 1/4 }\n")  # no `play`
    cpp = generate_cpp(r)
    assert len(ref.render_program(r)) == 0
    assert "static const long TOTAL_SAMPLES = 0;" in cpp
    assert "int main" in cpp  # still a complete program


def test_start_sample_uses_python_rounding_not_naive_multiply():
    # regression test for the round-half-to-even vs llround (half away from
    # zero) mismatch: start samples are rounded in Python, so the second
    # note (beat 0.125 -> 0.0625 s @ 120 bpm -> sample 2756.25) starts at
    # round(2756.25) = 2756
    cpp = generate_cpp(compile_src(
        "instrument lead = sine\npattern m { note C4 : 1/8\n note C4 : 1/8 }\nplay lead m\n"))
    assert ", 2756, " in cpp


def test_shared_buffer_vs_per_track_choice_follows_reference():
    mono = generate_cpp(compile_src("instrument a = sine\npattern m { note C4 : 1 }\nplay a m\n"))
    assert "PER_TRACK = 0;" in mono and "STEREO = 0;" in mono
    stereo = generate_cpp(compile_src("instrument a = sine pan 0.5\npattern m { note C4 : 1 }\n"
                                      "play a m\n"))
    assert "PER_TRACK = 1;" in stereo and "STEREO = 1;" in stereo


# -- compiled binaries (need g++) --

@requires_gxx
def test_compiles_cleanly_with_no_warnings(tmp_path):
    cpp_path = tmp_path / "prog.cpp"
    cpp_path.write_text(generate_cpp(compile_src(
        "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n")))
    proc = subprocess.run(["g++", *CXXFLAGS, "-Wall", "-Wextra", "-c", str(cpp_path),
                           "-o", str(tmp_path / "prog.o")], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "\n".join(l for l in proc.stderr.splitlines() if "is aliased to 512 bit" not in l).strip() == "", f"unexpected warnings:\n{proc.stderr}"


@requires_gxx
def test_rest_only_produces_silence(tmp_path):
    r = compile_src("instrument lead = sine\npattern m { rest : 1 }\nplay lead m\n")
    pcm = read_wav(compile_and_run(generate_cpp(r), tmp_path)[0])
    assert len(pcm) == len(ref.render_program(r))
    assert np.max(np.abs(pcm)) == 0


@requires_gxx
def test_no_events_writes_an_empty_wav(tmp_path):
    r = compile_src("instrument lead = sine\npattern m { note C4 : 1/4 }\n")
    assert read_wav(compile_and_run(generate_cpp(r), tmp_path)[0]).size == 0


@requires_gxx
def test_reported_duration_reflects_effect_extended_buffer(tmp_path):
    # the printed "X sec" uses the final buffer size (after delay's tail
    # extension), not the pre-effects sample count
    r = compile_src("effect delay 0.2 0.3\ninstrument lead = sine\npattern m { note C4 : 1 }\n"
                    "play lead m\n")
    wav, stdout = compile_and_run(generate_cpp(r), tmp_path, ["-O3"])
    actual_sec = len(read_wav(wav)) / ref.SAMPLE_RATE
    m = re.search(r"([\d.]+) sec", stdout)
    assert m is not None
    assert abs(float(m.group(1)) - actual_sec) < 0.02


@requires_gxx
def test_hot_loop_vectorizes(tmp_path, capsys):
    # The note loop (synth_note) is the vectorization target. Whether GCC's
    # cost model takes it depends on the GCC version and the CPU features
    # -march=native detects, so the result is reported, not asserted;
    # correctness is covered by the parity tests, which hold either way.
    src = ("instrument a = sine\ninstrument b = square\ninstrument c = saw\n"
           "pattern m { note C4 : 2 }\nplay a m\nplay b m\nplay c m\n")
    cpp = generate_cpp(compile_src(src))
    cpp_path = tmp_path / "prog.cpp"
    cpp_path.write_text(cpp)
    proc = subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-fopt-info-vec-optimized",
                           "-c", str(cpp_path), "-o", str(tmp_path / "prog.o")],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    loop_line = next(i for i, l in enumerate(cpp.splitlines(), start=1)
                     if "for (int s = 0; s < hi; ++s)" in l)
    vectorized = f":{loop_line}:" in proc.stderr and "loop vectorized" in proc.stderr
    with capsys.disabled():
        print(f"\n[info] note loop (line {loop_line}) vectorized on this machine: {vectorized}")


# -- parity with the Python reference --

INLINE = {
    "single_note": "instrument lead = sine\npattern m { note A4 : 1 }\nplay lead m\n",
    "arpeggio": "instrument lead = sine\npattern m {\n"
                "  note C4 : 1/4\n  note E4 : 1/4\n  note G4 : 1/4\n  note C5 : 1/4\n}\nplay lead m\n",
    "square_with_sine": "instrument lead = sine\ninstrument bass = square\n"
                        "pattern hi { note E5 : 4 }\npattern lo { note A2 : 4 }\n"
                        "play lead hi\nplay bass lo\n",
    "chord": "instrument lead = sine\npattern m { chord [C4, E4, G4] : 1 }\nplay lead m\n",
    "pulse": "instrument p = pulse\npattern m { note C4 : 2 }\nplay p m\n",
    "triangle_saw": "instrument t = triangle\ninstrument s = saw\npattern m { note G3 : 2 }\n"
                    "play t m\nplay s m\n",
    "noise": "instrument n = noise\npattern m { note C4 : 2 }\nplay n m\n",
    "velocity": "instrument lead = sine\npattern m {\n  note C4 : 1/4 @ 0.5\n  note E4 : 1/4 @ 0.9\n}\n"
                "play lead m\n",
    "lowpass": "effect lowpass 800\ninstrument lead = square\npattern m { note C4 : 2 }\nplay lead m\n",
    "delay": "effect delay 0.15 0.4\ninstrument lead = sine\npattern m { note C4 : 1 }\nplay lead m\n",
    "highpass": "effect highpass 300\ninstrument lead = square\npattern m { note C4 : 1 }\nplay lead m\n",
    "distortion": "effect distortion 4\ninstrument lead = sine\npattern m { note C4 : 1 }\nplay lead m\n",
    "tremolo": "effect tremolo 6 0.8\ninstrument lead = sine\npattern m { note C4 : 1 }\nplay lead m\n",
    "lowpass_delay": "effect lowpass 1000\neffect delay 0.1 0.3\n"
                     "instrument lead = square\npattern m { note C4 : 1 }\nplay lead m\n",
    "all_five_effects": "effect highpass 300\neffect distortion 3\neffect tremolo 4 0.5\n"
                        "effect lowpass 4000\neffect delay 0.1 0.2\n"
                        "instrument lead = square\npattern m { note C4 : 1 }\nplay lead m\n",
    "extended_song": """
tempo 100
effect lowpass 1200
effect delay 0.2 0.35
instrument lead = sine
instrument bass = square
instrument perc = noise
pattern melody {
  note C4 : 1/4 @ 0.8
  note E4 : 1/4 @ 0.6
  chord [C4, E4, G4] : 1/2 @ 0.9
  repeat 2 {
    note G4 : 1/8 @ 0.4
  }
}
pattern bassline {
  note C3 : 1/2 @ 1.0
  note G2 : 1/2 @ 0.7
}
pattern hits {
  note C4 : 1/8 @ 0.3
  rest : 1/8
  note C4 : 1/8 @ 0.3
  rest : 1/8
}
play lead melody
play bass bassline
play perc hits
""",
}


@requires_gxx
@pytest.mark.parametrize("name", sorted(INLINE))
def test_inline_program_matches_python(tmp_path, name):
    assert max_diff(compile_src(INLINE[name]), tmp_path) <= TOL_LSB


@requires_gxx
def test_square_edge_matches_without_fast_math(tmp_path):
    # the square/saw edges (phase exactly on 0.5 or 0) used to flip by one
    # sample under -ffast-math; the note loop now rounds like numpy with or
    # without the flag
    r = compile_src(INLINE["square_with_sine"])
    assert max_diff(r, tmp_path, ["-O3", "-march=native"]) <= TOL_LSB


EXAMPLES = sorted(glob.glob(os.path.join(ROOT, "examples", "*.tune"))
                  + glob.glob(os.path.join(ROOT, "examples", "features", "*.tune"))
                  + glob.glob(os.path.join(ROOT, "examples", "eval", "*.tune"))
                  + glob.glob(os.path.join(ROOT, "examples", "songs", "*.tune")))
EXAMPLE_IDS = [os.path.relpath(p, ROOT).replace(os.sep, "/") for p in EXAMPLES]


def test_example_list_covers_every_group():
    groups = {i.split("/")[1] if i.count("/") > 1 else "." for i in EXAMPLE_IDS}
    assert {".", "features", "eval", "songs"} <= groups


@requires_gxx
@pytest.mark.parametrize("path", EXAMPLES, ids=EXAMPLE_IDS)
def test_example_matches_python(tmp_path, path, reference_render):
    with open(path) as f:
        src = f.read()
    r = analyze(parse(src))
    assert max_diff(r, tmp_path, samples=reference_render(src)) <= TOL_LSB


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
