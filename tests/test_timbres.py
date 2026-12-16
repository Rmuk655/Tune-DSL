"""Opt-in synth timbres (supersaw, warmpad, subbass, epiano): parity of the
C++ and MLIR backends with the Python reference (0 LSB), semantic checks,
spectral sanity, and the Nyquist guard on high kit tunes."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import shutil
import subprocess
import wave

import numpy as np
import pytest

from parser import parse
from semantic import analyze, SemanticError, WARMPAD_ENVELOPE
from indian_kit import INDIAN_KIT, NYQUIST_HZ, kit_recipe
from pitch import pitch_to_freq
import reference as ref

SR = ref.SAMPLE_RATE
GXX = shutil.which("g++")
requires_gxx = pytest.mark.skipif(GXX is None, reason="g++ not available on this machine")
CXXFLAGS = ["-O3", "-march=native", "-ffast-math", "-flto", "-funroll-loops"]  # as tune.py
MLIR_TOOLS = ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")
requires_mlir = pytest.mark.skipif(
    any(shutil.which(t) is None for t in MLIR_TOOLS),
    reason="mlir-opt-21/mlir-translate-21/llc-21/gcc not all available on this machine")

# plain notes, a slide, vibrato, a bend and a high quiet note
PROGRAM = ("tempo 120\ninstrument x = {wf} gain 0.8\npattern m {{\n"
           "  note C3 : 1\n  slide G3 : 1/2\n  note E3 : 1 vib 5 0.3\n"
           "  note A3 : 1/2 bend +2\n  note C5 : 1/2 @ 0.6\n}}\nplay x m\n")


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        return w.getnchannels(), np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def result_of(src, bandlimit=False):
    r = analyze(parse(src))
    if bandlimit:
        setattr(r, "bandlimit", True)   # optional flag, read with getattr
    return r


def lsb_diff(result, tmp_path, backend):
    ref.write_wav(str(tmp_path / "py.wav"), ref.render_program(result))
    out = tmp_path / f"{backend}.wav"
    if backend == "cpp":
        from codegen import generate_cpp
        cpp = tmp_path / "prog.cpp"
        cpp.write_text(generate_cpp(result))
        exe = tmp_path / "prog"
        proc = subprocess.run(["g++", *CXXFLAGS, "-o", str(exe), str(cpp)],
                              capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        subprocess.run([str(exe), str(out)], check=True, capture_output=True)
    else:
        from codegen_mlir import compile_and_run_mlir
        compile_and_run_mlir(result, str(out))
    (ca, a), (cb, b) = read_wav(tmp_path / "py.wav"), read_wav(out)
    assert ca == cb and len(a) == len(b)
    return int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max())


# -- backend parity --

@requires_gxx
@pytest.mark.parametrize("wf", ref.TIMBRES)
def test_cpp_parity(tmp_path, wf):
    assert lsb_diff(result_of(PROGRAM.format(wf=wf)), tmp_path, "cpp") == 0


@requires_mlir
@pytest.mark.parametrize("wf", ref.TIMBRES)
def test_mlir_parity(tmp_path, wf):
    assert lsb_diff(result_of(PROGRAM.format(wf=wf)), tmp_path, "mlir") == 0


@requires_gxx
def test_cpp_parity_bandlimited_supersaw(tmp_path):
    r = result_of(PROGRAM.format(wf="supersaw"), bandlimit=True)
    assert lsb_diff(r, tmp_path, "cpp") == 0


@requires_mlir
def test_mlir_parity_bandlimited_supersaw(tmp_path):
    r = result_of(PROGRAM.format(wf="supersaw"), bandlimit=True)
    assert lsb_diff(r, tmp_path, "mlir") == 0


# the harmonic stacks on the per-track (stem) path: own effects, eq, a
# send to a reverb bus, vibrato with a delay
STEM_PROGRAM = (
    "tempo 105\n"
    "instrument a = flute envelope 0.03 0.15 gain 0.8 vibrato 5.2 0.08 delay 0.2\n"
    "instrument b = bowed envelope 0.03 0.15 gain 0.4 pan -0.2\n"
    "instrument c = bowed envelope 0.06 0.25 gain 0.3 pan 0.2\n"
    "effect lowpass 2400 on b\neq highpass 200 on a\n"
    "bus room = reverb 1.2 1.0\nsend a to room -14 dB\nsend c to room -12 dB\n"
    "pattern m { note C5 : 1\n  slide G5 : 1/2\n  note Eb5 : 3/2 }\n"
    "play a m\nplay b m\nplay c m\n")


@requires_gxx
def test_cpp_parity_harmonic_stacks_on_stems(tmp_path):
    assert lsb_diff(result_of(STEM_PROGRAM), tmp_path, "cpp") == 0


@requires_mlir
def test_mlir_parity_harmonic_stacks_on_stems(tmp_path):
    assert lsb_diff(result_of(STEM_PROGRAM), tmp_path, "mlir") == 0


# -- semantics --

def _first_event(src: str):
    r = analyze(parse(src))
    assert r.tracks is not None
    return r.tracks[0].events[0]


def test_timbres_are_valid_waveforms():
    for wf in ref.TIMBRES:
        ev = _first_event(f"instrument x = {wf}\npattern m {{ note C4 : 1 }}\nplay x m\n")
        assert ev.waveform == wf


def test_unknown_timbre_suggests_the_closest_name():
    with pytest.raises(SemanticError, match="line 1: unknown waveform 'supersaws'.*"
                                            "did you mean 'supersaw'"):
        analyze(parse("instrument x = supersaws\npattern m { note C4 : 1 }\nplay x m\n"))
    with pytest.raises(SemanticError, match="unknown waveform 'qqq'") as e:
        analyze(parse("instrument x = qqq\npattern m { note C4 : 1 }\nplay x m\n"))
    assert "did you mean" not in str(e.value)


def test_timbre_rejects_kit_options():
    with pytest.raises(SemanticError, match="tune applies only to a kit"):
        analyze(parse("instrument x = epiano tune D4\npattern m { note C4 : 1 }\nplay x m\n"))


def test_warmpad_default_and_explicit_envelope():
    ev = _first_event("instrument p = warmpad\npattern m { note C4 : 4 }\nplay p m\n")
    assert (ev.attack_sec, ev.release_sec) == WARMPAD_ENVELOPE
    ev = _first_event("instrument p = warmpad envelope 0.01 0.02\n"
                      "pattern m { note C4 : 4 }\nplay p m\n")
    assert (ev.attack_sec, ev.release_sec) == (0.01, 0.02)
    with pytest.raises(SemanticError, match="attack must be non-negative"):
        analyze(parse("instrument p = warmpad envelope (-1) 0\n"))


# -- spectral sanity --

def note(wf, pitch="A2", beats=8):
    return ref.render_program(analyze(parse(
        f"tempo 120\ninstrument x = {wf}\npattern m {{ note {pitch} : {beats} }}\nplay x m\n"
    ))).astype(np.float64)


def rms(v):
    return float(np.sqrt(np.mean(v * v)))


def harmonic_share(v, f0, lo=5, hi=20, rel=0.002):
    """Share of the energy of harmonics lo..hi that sits within +-rel of
    the exact harmonic frequencies."""
    mag = np.abs(np.fft.rfft(v * np.hanning(len(v)))) ** 2
    f = np.fft.rfftfreq(len(v), 1.0 / SR)
    band = (f > (lo - 0.5) * f0) & (f < (hi + 0.5) * f0)
    k = np.round(f / f0)
    near = band & (np.abs(f - k * f0) <= rel * k * f0)
    return float(mag[near].sum() / mag[band].sum())


def test_supersaw_spreads_the_harmonics():
    f0 = pitch_to_freq("A2")
    assert harmonic_share(note("saw"), f0) > 0.9
    assert harmonic_share(note("supersaw"), f0) < 0.7


def test_warmpad_swells_in_and_is_darker_than_saw():
    v = note("warmpad", beats=4)
    assert rms(v[:int(0.03 * SR)]) < 0.2 * rms(v[int(0.5 * SR):int(1.0 * SR)])

    def centroid(x):
        mag = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        return float((np.fft.rfftfreq(len(x), 1.0 / SR) * mag).sum() / mag.sum())
    assert centroid(v) < 0.5 * centroid(note("saw", beats=4))


def test_subbass_has_a_sub_octave():
    f0 = pitch_to_freq("A2")
    v = note("subbass")
    mag = np.abs(np.fft.rfft(v * np.hanning(len(v))))
    f = np.fft.rfftfreq(len(v), 1.0 / SR)

    def level(hz):
        return float(mag[np.abs(f - hz) < 2.0].max())
    assert level(f0 / 2) > 0.3 * level(f0)
    assert level(4 * f0) < 0.05 * level(f0)        # no bright upper harmonics


def test_epiano_decays_and_mellows():
    v = note("epiano", pitch="A3", beats=6)
    head, tail = v[:int(0.25 * SR)], v[int(2.5 * SR):int(2.75 * SR)]
    assert rms(tail) < 0.1 * rms(head)
    f0 = pitch_to_freq("A3")

    def upper_share(x):
        mag = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        f = np.fft.rfftfreq(len(x), 1.0 / SR)
        return float(mag[f > 1.5 * f0].sum() / mag.sum())
    assert upper_share(tail) < 0.5 * upper_share(head)


@pytest.mark.parametrize("wf", sorted(ref.HARMONIC_TIMBRES))
def test_harmonic_stack_recurrence_is_the_direct_sum(wf):
    weights, gain = ref.HARMONIC_TIMBRES[wf]
    p = np.linspace(0.0, 1.0, 4001)[:-1]
    a = 2 * np.pi * p
    direct = np.sin(a) + sum(w * np.sin((k + 2) * a) for k, w in enumerate(weights))
    assert np.max(np.abs(ref.harmonic_stack(p, weights, gain) - gain * direct)) < 1e-12


@pytest.mark.parametrize("wf", sorted(ref.HARMONIC_TIMBRES))
def test_harmonic_stack_levels_match_the_weights(wf):
    """Each partial of a held note sits at its fitted level (re the
    fundamental) within 0.5 dB, and nothing sounds above the 8th."""
    weights, _ = ref.HARMONIC_TIMBRES[wf]
    f0 = pitch_to_freq("A3")
    v = note(wf, pitch="A3", beats=4)[int(0.2 * SR):int(1.8 * SR)]
    mag = np.abs(np.fft.rfft(v * np.hanning(len(v))))
    f = np.fft.rfftfreq(len(v), 1.0 / SR)

    def level(hz):
        return float(mag[np.abs(f - hz) < 3.0].max())
    h1 = level(f0)
    for k, w in enumerate(weights, start=2):
        assert abs(20 * np.log10(level(k * f0) / h1) - 20 * np.log10(w)) < 0.5
    assert level(9 * f0) < 1e-4 * h1 and level(10 * f0) < 1e-4 * h1


# -- Nyquist guard on the kit tune --

def test_kit_partials_stay_below_nyquist():
    for name in INDIAN_KIT:
        for tune in ("C4", "D4", "C6", "C8"):
            _, parts, _, _ = kit_recipe(name, pitch_to_freq(tune))
            assert all(p[0] < NYQUIST_HZ for p in parts)
        # the tunes the examples use keep every partial
        assert len(kit_recipe(name, pitch_to_freq("D4"))[1]) == len(INDIAN_KIT[name][1])
    assert len(kit_recipe("tin", pitch_to_freq("C7"))[1]) < len(INDIAN_KIT["tin"][1])


def test_high_kit_tune_has_no_folded_partials():
    # tin at C7: 12.6 x 2093 Hz = 26.4 kHz would fold back to about 17.7 kHz
    v = ref.kit_voice("tin", tune_hz=pitch_to_freq("C7"))
    mag = np.abs(np.fft.rfft(v * np.hanning(len(v))))
    f = np.fft.rfftfreq(len(v), 1.0 / SR)
    folded = mag[(f > 17000) & (f < 18500)].max()
    assert folded < 0.01 * mag.max()


@requires_gxx
def test_cpp_parity_high_kit_tune(tmp_path):
    src = "instrument t = kit tune C7\npattern b { hit [tin, na] : 1/2  hit ka : 1/2 }\nplay t b\n"
    assert lsb_diff(result_of(src), tmp_path, "cpp") == 0


@requires_mlir
def test_mlir_parity_high_kit_tune(tmp_path):
    src = "instrument t = kit tune C7\npattern b { hit [tin, na] : 1/2  hit ka : 1/2 }\nplay t b\n"
    assert lsb_diff(result_of(src), tmp_path, "mlir") == 0
