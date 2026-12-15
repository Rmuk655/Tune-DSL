"""ARCH-005 regression: one pattern played by two different instruments.

Each player must render the pattern with its own waveform, envelope and
gain, in the legacy note_events view (keyed by (instrument, pattern)), in
the tracks and in the audio of all three backends. The audio check: the
shared-pattern program must render exactly like the same program with
the pattern duplicated under a second name, and each instrument's part
must carry its own timbre (sine: no 3rd harmonic; square: a strong one).

Backend parity tolerances follow the existing parity tests (C++ 1 LSB,
MLIR 3 LSB; both currently match at 0). C++ and MLIR tests skip when
their toolchain is missing."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import shutil
import subprocess
import wave

import numpy as np
import pytest

from parser import parse
from semantic import analyze, NoteEventsView
from codegen import generate_cpp
import reference as ref

CPP_TOL_LSB = 1
MLIR_TOL_LSB = 3
CXXFLAGS = ["-O3", "-march=native", "-ffast-math", "-flto", "-funroll-loops"]  # as tune.py
requires_gxx = pytest.mark.skipif(shutil.which("g++") is None,
                                  reason="g++ not available on this machine")
MLIR_TOOLS = ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")
requires_mlir = pytest.mark.skipif(
    any(shutil.which(t) is None for t in MLIR_TOOLS),
    reason="mlir-opt-21/mlir-translate-21/llc-21/gcc not all available on this machine")

DECLS = ("tempo 120\n"
         "instrument a = sine\n"
         "instrument b = square envelope 0.05 0.2 gain 0.5\n")
# a plays m on beats 0-2, b plays m on beats 4-6: the parts do not overlap
SHARED = DECLS + ("pattern m { note A4 : 1  note E5 : 1 }\n"
                  "play a m\nplay b m at 4\n")
DUPLICATED = DECLS + ("pattern m { note A4 : 1  note E5 : 1 }\n"
                      "pattern m2 { note A4 : 1  note E5 : 1 }\n"
                      "play a m\nplay b m2 at 4\n")


def _pcm(result):
    """int16 samples exactly as write_wav stores them."""
    return ref.render_program(result)


def _harmonic_ratio(seg, f0):
    """|3rd harmonic| / |fundamental| of a mono segment."""
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / ref.SAMPLE_RATE)
    def peak(f):
        band = (freqs > f * 0.97) & (freqs < f * 1.03)
        return spec[band].max()
    return peak(3 * f0) / peak(f0)


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return a.reshape(-1, ch)


def py_wav(result, tmp_path):
    path = tmp_path / "py.wav"
    ref.write_wav(str(path), ref.render_program(result))
    return read_wav(path)


def max_diff(a, b):
    assert a.shape == b.shape, f"shape mismatch: python {a.shape} vs backend {b.shape}"
    return int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max())


# -- semantic --

def test_note_events_keyed_by_instrument_and_pattern():
    r = analyze(parse(SHARED))
    assert isinstance(r.note_events, NoteEventsView)   # typed Dict[str, ...]; tuple keys need the view
    ea, eb = r.note_events[("a", "m")][0], r.note_events[("b", "m")][0]
    assert (ea.waveform, ea.attack_sec, ea.release_sec) == ("sine", None, None)
    assert (eb.waveform, eb.attack_sec, eb.release_sec) == ("square", 0.05, 0.2)
    # the bare pattern-name key stays the first player's view (legacy callers)
    assert r.note_events["m"] == r.note_events[("a", "m")]
    assert list(r.note_events) == ["m"]
    assert ("b", "m") in r.note_events and ("c", "m") not in r.note_events
    assert r.note_events.get(("b", "m")) == r.note_events[("b", "m")]
    assert r.tracks is not None
    ta, tb = r.tracks
    assert (ta.events[0].waveform, tb.events[0].waveform) == ("sine", "square")
    assert (tb.events[0].attack_sec, tb.events[0].release_sec) == (0.05, 0.2)


def test_shared_pattern_dce_counted_once():
    src = ("instrument a = sine\ninstrument b = square\n"
           "pattern m { note A4 : 1 @ 0  note C4 : 1 }\nplay a m\nplay b m\n")
    r = analyze(parse(src))
    assert r.dce_eliminated == 1
    assert isinstance(r.note_events, NoteEventsView)
    assert len(r.note_events[("a", "m")]) == len(r.note_events[("b", "m")]) == 1


# -- Python reference audio --

def test_python_shared_pattern_matches_duplicated_pattern():
    shared = _pcm(analyze(parse(SHARED)))
    dup = _pcm(analyze(parse(DUPLICATED)))
    assert shared.shape == dup.shape
    assert np.array_equal(shared, dup)


def test_python_each_instrument_keeps_its_own_timbre():
    pcm = _pcm(analyze(parse(SHARED))).astype(np.float64)
    if pcm.ndim > 1:
        pcm = pcm[:, 0]
    sr = ref.SAMPLE_RATE              # tempo 120: 1 beat = 0.5 s
    a_seg = pcm[int(0.1 * sr):int(0.4 * sr)]          # a's A4, beat 0
    b_seg = pcm[int(2.1 * sr):int(2.4 * sr)]          # b's A4, beat 4
    assert _harmonic_ratio(a_seg, 440.0) < 0.01       # sine: no 3rd harmonic
    assert _harmonic_ratio(b_seg, 440.0) > 0.2        # square: 1/3 amplitude
    # b's gain 0.5 halves its level against a (sine peak 1, square peak 1)
    assert np.abs(b_seg).max() < 0.75 * np.abs(a_seg).max()
    # b's 0.05 s attack: its first 10 ms are much quieter than a's
    n = int(0.01 * sr)
    assert np.abs(pcm[int(2.0 * sr):int(2.0 * sr) + n]).max() < \
        0.5 * np.abs(pcm[:n]).max()


# -- backend parity on the shared-pattern program --

@requires_gxx
def test_cpp_shared_pattern_parity(tmp_path):
    result = analyze(parse(SHARED))
    cpp_path = tmp_path / "prog.cpp"
    cpp_path.write_text(generate_cpp(result))
    exe = tmp_path / "prog"
    proc = subprocess.run(["g++", *CXXFLAGS, "-o", str(exe), str(cpp_path)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    out = tmp_path / "cpp.wav"
    run = subprocess.run([str(exe), str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert max_diff(py_wav(result, tmp_path), read_wav(out)) <= CPP_TOL_LSB


@requires_mlir
def test_mlir_shared_pattern_parity(tmp_path):
    from codegen_mlir import compile_and_run_mlir
    result = analyze(parse(SHARED))
    out = tmp_path / "mlir.wav"
    compile_and_run_mlir(result, str(out))
    assert max_diff(py_wav(result, tmp_path), read_wav(out)) <= MLIR_TOL_LSB
