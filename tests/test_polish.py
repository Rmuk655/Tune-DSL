"""Release polish (src/polish.py, tune.py --polish) and the band-limited
(polyBLEP) oscillators (--bandlimit): loudness target, true-peak ceiling,
end fade, determinism, reverb width, aliasing drop, and bit-exact
equivalence of the band-limited oscillators on the C++ and MLIR backends."""
import math
import os
import shutil
import subprocess
import sys
import wave

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import mixing  # noqa: E402
import polish  # noqa: E402
import reference as ref  # noqa: E402
from codegen import generate_cpp  # noqa: E402
from parser import parse  # noqa: E402
from semantic import analyze  # noqa: E402

GXX = shutil.which("g++")
requires_gxx = pytest.mark.skipif(GXX is None, reason="g++ not available on this machine")
CXXFLAGS = ["-O3", "-march=native", "-ffast-math", "-flto", "-funroll-loops"]
MLIR_TOOLS = ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")
requires_mlir = pytest.mark.skipif(any(shutil.which(t) is None for t in MLIR_TOOLS),
                                   reason="MLIR toolchain not available on this machine")

SONG = ("tempo 110\ninstrument kit1 = kit\ninstrument bass = saw gain 0.7 pan -0.2\n"
        "instrument lead = square gain 0.4 pan 0.3\ninstrument pad = pulse gain 0.3\n"
        "pattern beat { repeat 2 { hit kick : 1/2  hit hihat : 1/2  hit snare : 1/2  hit hihat : 1/2 } }\n"
        "pattern b { note C2 : 1  note G1 : 1  note A1 : 1  note F1 : 1 }\n"
        "pattern l { note E5 : 1/2  note G5 : 1/2  note C6 : 1  slide A5 : 1  note G5 : 1 }\n"
        "pattern p { chord [C4, E4, G4] : 4 }\n"
        "play kit1 beat\nplay bass b\nplay lead l\nplay pad p\n")
MONO = "instrument a = saw\npattern p { note C4 : 1/2  note E4 : 1/2  note G4 : 1 }\nplay a p\n"
BL_SRC = ("instrument a = saw\ninstrument b = square pan -0.4\ninstrument c = pulse gain 0.5 pan 0.4\n"
          "instrument d = saw vibrato 5 0.3\n"
          "pattern m { note C4 : 1  slide C6 : 1  note A6 : 1/2  note E3 : 1/2 bend 2 }\n"
          "play a m\nplay b m\nplay c m\nplay d m\n")


def an(src, bandlimit=False):
    r = analyze(parse(src))
    if bandlimit:
        setattr(r, "bandlimit", True)   # optional flag, read with getattr; not a SemanticResult field
    return r


def chans(buf):
    buf = np.asarray(buf, dtype=np.float64)
    return [buf] if buf.ndim == 1 else [buf[:, i].copy() for i in range(buf.shape[1])]


def alias_db(wf, note, bandlimit):
    r = an(f"instrument a = {wf}\npattern p {{ note {note} : 4 }}\nplay a p\n", bandlimit)
    x = ref.render_program(r).astype(np.float64)
    assert r.tracks is not None
    f0 = r.tracks[0].events[0].freq_hz
    x = x[4410:4410 + 65536] * np.hanning(65536)
    s = np.abs(np.fft.rfft(x)) ** 2
    f = np.fft.rfftfreq(65536, 1.0 / 44100)
    h = np.round(f / f0)
    near = np.abs(f - h * f0) < 3 * 44100 / 65536
    return 10 * math.log10(s[~near].sum() / s[near & (h >= 1)].sum())


# -- polish stage --

@pytest.mark.parametrize("target", [-14.0, -9.0, -20.0])
def test_polish_hits_loudness_and_true_peak(target):
    out = polish.polish(chans(ref.render_program(an(SONG))),
                        polish.Polish(loudness_lufs=target))
    assert abs(mixing.integrated_lufs(out) - target) <= 0.5
    assert mixing.true_peak_db(out) <= -1.0 + 1e-6


def test_polish_peaky_drums_reach_target():
    # a bare drum loop: the limiter eats part of the gain; the re-aim loop
    # still lands on the target
    src = ("instrument d = kit\npattern b { repeat 4 { hit kick : 1/2  hit snare : 1/2 } }\n"
           "play d b\n")
    out = polish.polish(chans(ref.render_program(an(src))), polish.Polish())
    assert abs(mixing.integrated_lufs(out) - (-14.0)) <= 0.5
    assert mixing.true_peak_db(out) <= -1.0 + 1e-6


def test_polish_file_16bit_true_peak_and_loudness(tmp_path):
    path = str(tmp_path / "s.wav")
    ref.write_wav(path, ref.render_program(an(SONG)))
    polish.polish_file(path, polish.Polish())
    from audio_io import load_wav
    x, sr = load_wav(path)
    out = [x[:, i].astype(np.float64) for i in range(x.shape[1])]
    assert sr == 44100 and len(out) == 2
    assert abs(mixing.integrated_lufs(out) - (-14.0)) <= 0.5
    assert mixing.true_peak_db(out) <= -1.0 + 0.05      # dither: +-1 LSB


def test_polish_is_deterministic(tmp_path):
    src = str(tmp_path / "in.wav")
    ref.write_wav(src, ref.render_program(an(SONG)))
    a, b = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")
    polish.polish_file(src, polish.Polish(), out_path=a)
    polish.polish_file(src, polish.Polish(), out_path=b)
    assert open(a, "rb").read() == open(b, "rb").read()


def test_polish_24bit(tmp_path):
    path = str(tmp_path / "s.wav")
    ref.write_wav(path, ref.render_program(an(MONO)))
    polish.polish_file(path, polish.Polish(bits=24))
    with wave.open(path) as w:
        assert w.getsampwidth() == 3 and w.getnchannels() == 1


def test_polish_end_fade_and_tail():
    dry = chans(ref.render_program(an(MONO)))
    out = polish.polish(dry, polish.Polish())
    assert len(out[0]) > len(dry[0])                   # the reverb tail rings out
    assert abs(out[0][-1]) < 1e-9                       # faded to silence: no end click
    tail = out[0][-int(0.02 * 44100):]
    assert np.all(np.abs(np.diff(tail)) < 0.01)


def test_polish_reverb_widens_a_centered_mix():
    mono = chans(ref.render_program(an(MONO)))[0]
    out = polish.polish([mono, mono.copy()], polish.Polish())
    corr = float(np.dot(out[0], out[1]) / math.sqrt(np.dot(out[0], out[0]) * np.dot(out[1], out[1])))
    assert corr < 0.99
    dry = polish.polish([mono, mono.copy()], polish.Polish(reverb=0.0))
    assert np.array_equal(dry[0], dry[1])               # no reverb: stays centered


def test_reverb_ir_shape():
    ir = polish.reverb_ir(1.8, polish.REVERB_SEEDS[0])
    assert abs(float(np.sum(ir * ir)) - 1.0) < 1e-9
    pre = int(round(polish.REVERB_PREDELAY * 44100))
    assert np.all(ir[:pre] == 0.0)
    # 60 dB down by about the nominal decay (mid band); high band faster
    e = ir[pre:] ** 2
    early = e[:4410].mean()
    late = e[int(1.75 * 44100):int(1.85 * 44100)].mean()
    assert 10 * math.log10(late / early) < -40
    left, right = ir, polish.reverb_ir(1.8, polish.REVERB_SEEDS[1])
    assert abs(float(np.dot(left, right))) < 0.2       # decorrelated sides


def test_fft_convolve_matches_direct():
    rng = np.random.default_rng(1)
    x, h = rng.standard_normal(5000), rng.standard_normal(300)
    assert np.allclose(polish.fft_convolve(x, h), np.convolve(x, h), atol=1e-9)


def test_polish_respects_program_master():
    # a program with its own `master` keeps it (auto mode): loudness stays
    # at the program's target, not the polish default
    src = "master pop\n" + MONO
    out = polish.polish(chans(ref.render_program(an(src))), polish.Polish(reverb=0.0),
                        has_master=True)
    assert mixing.integrated_lufs(out) > -14.0 + 1.0
    forced = polish.polish(chans(ref.render_program(an(src))),
                           polish.Polish(reverb=0.0, master_mode="force"), has_master=True)
    assert abs(mixing.integrated_lufs(forced) - (-14.0)) <= 0.5


# -- band-limited oscillators --

def test_bandlimit_off_is_unchanged():
    r = an(BL_SRC)
    a = ref.render_program(r)
    setattr(r, "bandlimit", False)
    assert np.array_equal(a, ref.render_program(r))


@pytest.mark.parametrize("wf", ["saw", "square", "pulse"])
def test_bandlimit_cuts_aliasing(wf):
    for note in ("C4", "C6"):
        naive, bl = alias_db(wf, note, False), alias_db(wf, note, True)
        assert bl < naive - 10.0, (note, naive, bl)


def test_bandlimit_keeps_level_and_pitch():
    a = ref.render_program(an(MONO)).astype(np.float64)
    b = ref.render_program(an(MONO, True)).astype(np.float64)
    assert abs(np.sqrt(np.mean(a * a)) / np.sqrt(np.mean(b * b)) - 1.0) < 0.05
    assert np.corrcoef(a, b)[0, 1] > 0.98


def test_bandlimit_softens_the_jumps():
    # the naive saw jumps by 2 in one sample (a click per cycle); polyBLEP
    # spreads the step over two samples
    r = an("instrument a = saw\npattern p { note C5 : 2 }\nplay a p\n")
    naive = np.abs(np.diff(ref.render_program(r).astype(np.float64))).max()
    setattr(r, "bandlimit", True)
    bl = np.abs(np.diff(ref.render_program(r).astype(np.float64))).max()
    assert bl < 0.8 * naive


def test_blep_params():
    r = an("instrument a = saw\ninstrument b = sine\npattern p { note A4 : 1  slide A5 : 1 }\n"
           "play a p\nplay b p\n")
    assert r.tracks is not None
    saw, sine = r.tracks[0].events, r.tracks[1].events
    assert ref.blep_params(saw[0], False) is None
    assert ref.blep_params(sine[0], True) is None
    saw0 = ref.blep_params(saw[0], True)
    assert saw0 is not None
    dt, idt = saw0
    assert dt == 440.0 / 44100 and idt == 1.0 / dt
    saw1 = ref.blep_params(saw[1], True)
    assert saw1 is not None
    assert saw1[0] == max(saw[1].freq_hz, saw[1].slide_from_freq) / 44100


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        return w.getnchannels(), np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def max_diff(a, b):
    assert a[0] == b[0] and len(a[1]) == len(b[1])
    return int(np.abs(a[1].astype(np.int32) - b[1].astype(np.int32)).max())


def py_wav(r, tmp_path):
    path = tmp_path / "py.wav"
    ref.write_wav(str(path), ref.render_program(r))
    return read_wav(path)


@requires_gxx
@pytest.mark.parametrize("src", [BL_SRC, SONG, "master pop\n" + BL_SRC], ids=["notes", "song", "master"])
def test_bandlimit_cpp_parity(tmp_path, src):
    r = an(src, True)
    cpp = tmp_path / "p.cpp"
    cpp.write_text(generate_cpp(r))
    exe = tmp_path / "p"
    proc = subprocess.run(["g++", *CXXFLAGS, "-Wall", "-Wextra", "-o", str(exe), str(cpp)],
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "\n".join(l for l in proc.stderr.splitlines() if "is aliased to 512 bit" not in l).strip() == "", proc.stderr
    subprocess.run([str(exe), str(tmp_path / "c.wav")], check=True, capture_output=True)
    assert max_diff(py_wav(r, tmp_path), read_wav(tmp_path / "c.wav")) == 0


@requires_mlir
@pytest.mark.parametrize("src", [BL_SRC, SONG], ids=["notes", "song"])
def test_bandlimit_mlir_parity(tmp_path, src):
    from codegen_mlir import compile_and_run_mlir
    r = an(src, True)
    compile_and_run_mlir(r, str(tmp_path / "m.wav"))
    assert max_diff(py_wav(r, tmp_path), read_wav(tmp_path / "m.wav")) == 0


# -- CLI --

def run_cli(*args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "tune.py"), *args],
                          capture_output=True, text=True, cwd=ROOT)


def test_cli_polish(tmp_path):
    src = tmp_path / "s.tune"
    src.write_text(MONO)
    out = tmp_path / "s.wav"
    r = run_cli(str(src), "-o", str(out), "--polish")
    assert r.returncode == 0, r.stderr
    assert "polished" in r.stdout and "LUFS" in r.stdout
    with wave.open(str(out)) as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2


def test_cli_polish_knob_implies_polish(tmp_path):
    src = tmp_path / "s.tune"
    src.write_text(MONO)
    r = run_cli(str(src), "-o", str(tmp_path / "s.wav"), "--loudness", "-16", "--reverb", "0")
    assert r.returncode == 0, r.stderr
    assert "-16.0 LUFS" in r.stdout


@pytest.mark.parametrize("args", [("--loudness", "nan"), ("--loudness", "0"),
                                  ("--ceiling", "1"), ("--reverb", "2"),
                                  ("--reverb-time", "0")])
def test_cli_polish_rejects_bad_values(tmp_path, args):
    src = tmp_path / "s.tune"
    src.write_text(MONO)
    r = run_cli(str(src), "-o", str(tmp_path / "s.wav"), *args)
    assert r.returncode == 1 and "Traceback" not in r.stderr


@requires_gxx
def test_cli_polish_same_on_python_and_cpp(tmp_path):
    src = tmp_path / "s.tune"
    src.write_text(BL_SRC)
    a, b = tmp_path / "py.wav", tmp_path / "cpp.wav"
    assert run_cli(str(src), "-o", str(a), "--polish").returncode == 0
    r = run_cli(str(src), "-o", str(b), "--polish", "--backend", "cpp")
    assert r.returncode == 0, r.stderr
    assert a.read_bytes() == b.read_bytes()


# -- round 2: zero-mean pulse, per-sample step, width, tilt, clicks, GS --

def test_bandlimited_pulse_is_zero_mean():
    src = "instrument a = pulse\npattern p { note C3 : 4 }\nplay a p\n"
    r = an(src, True)
    assert r.tracks is not None
    ev = r.tracks[0].events[0]
    n = 44100
    phase = np.mod(ev.freq_hz * np.arange(n) / 44100, 1.0)
    bl = ref.waveform_sample("pulse", phase, None, ref.blep_params(ev, True))
    naive = ref.waveform_sample("pulse", phase)
    assert abs(float(bl.mean())) < 0.01 and abs(float(naive.mean()) + 0.5) < 0.01


def test_bandlimit_step_follows_the_pitch():
    # a slide: the per-sample step grows from f1/sr to f2/sr
    src = "instrument a = saw\npattern p { note C3 : 1  slide C6 : 2 }\nplay a p\n"
    r = an(src, True)
    assert r.tracks is not None
    ev = r.tracks[0].events[1]
    n = 1000
    t = np.arange(n) / 44100
    T = n / 44100
    f1, f2 = ev.slide_from_freq, ev.freq_hz
    dt, idt = ref.blep_step((f1 + ((f2 - f1) * t) / T) / 44100)
    assert abs(dt[0] - f1 / 44100) < 1e-15 and dt[-1] > 7.0 * dt[0]
    assert np.all(idt * dt > 0.999999)


def test_bandlimit_glide_aliases_less_than_a_fixed_step():
    # high glide: per-sample steps keep the corrections the right width
    src = "instrument a = saw\npattern p { note C4 : 1/16  slide C7 : 4 }\nplay a p\n"
    naive = ref.render_program(an(src)).astype(np.float64)
    bl = ref.render_program(an(src, True)).astype(np.float64)
    hi = lambda x: float(np.sum(np.abs(np.fft.rfft(x)[int(len(x) * 15000 / 44100):]) ** 2))
    assert hi(bl) < 0.5 * hi(naive)


def test_polish_mono_to_stereo_and_width():
    mono = chans(ref.render_program(an(MONO)))
    out = polish.polish(mono, polish.Polish(stereo=True))
    assert len(out) == 2
    corr = lambda o: float(np.corrcoef(o[0], o[1])[0, 1])
    narrow = polish.polish(mono, polish.Polish(stereo=True, width=1.0))
    assert corr(out) < corr(narrow) < 1.0
    assert len(polish.polish(mono, polish.Polish())) == 1     # mono stays mono by default


def test_tilt_eq_moves_toward_target():
    rng = np.random.default_rng(3)
    # noise 2 dB/oct brighter than the target: white noise is +3 dB per
    # octave band, and the spectral shape adds `want` dB/oct on top
    n = 44100 * 3
    f = np.fft.rfftfreq(n, 1.0 / 44100)
    want = polish.TILT_TARGET + 2.0 - 3.0
    shape = (np.maximum(f, 20.0) / 1000.0) ** (want / (20.0 * np.log10(2.0)))
    white = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * shape, n)
    before = polish.spectral_slope(white)
    after = polish.spectral_slope(polish.tilt_eq([white], 1.0)[0])
    assert before > polish.TILT_TARGET + 1.5 and abs(after - polish.TILT_TARGET) < 1.0
    half = polish.spectral_slope(polish.tilt_eq([white], 0.5)[0])
    assert after < half < before
    assert polish.tilt_eq([white], 0.0)[0] is white


def test_click_detector():
    n = 44100
    t = np.arange(n) / 44100
    tone = 0.5 * np.sin(2 * np.pi * 220 * t)
    assert polish.count_clicks([tone]) == 0
    clicked = tone.copy()
    clicked[20000:] *= -1.0                          # a sign flip: one hard click
    assert polish.count_clicks([clicked]) == 1
    # a naive saw buzzes at every period: no clicks, the edges are periodic
    saw = 0.5 * (2.0 * np.mod(110.0 * t, 1.0) - 1.0)
    assert polish.count_clicks([saw]) == 0
    # a drum loop has onsets, not clicks
    drums = ("instrument d = kit\npattern b { repeat 4 { hit kick : 1/2  hit hihat : 1/2  "
             "hit snare : 1/2  hit hihat : 1/2 } }\nplay d b\n")
    assert polish.count_clicks(chans(ref.render_program(an(drums)))) == 0


def test_polish_does_not_add_clicks():
    out = polish.polish(chans(ref.render_program(an(SONG))), polish.Polish())
    assert polish.count_clicks(out) == 0


def test_cli_gs_reverb_and_new_knobs(tmp_path):
    src = tmp_path / "s.tune"
    src.write_text(MONO)
    out = tmp_path / "s.wav"
    r = run_cli(str(src), "-o", str(out), "--reverb-preset", "gs", "--stereo",
                "--width", "1.5", "--tilt", "0.3")
    assert r.returncode == 0, r.stderr
    with wave.open(str(out)) as w:
        assert w.getnchannels() == 2
    for bad in (("--width", "3"), ("--tilt", "-1")):
        r = run_cli(str(src), "-o", str(out), *bad)
        assert r.returncode == 1 and "Traceback" not in r.stderr


def test_master_front_back_is_master_bus():
    # the polish loudness search runs master_front once and master_back
    # per try; together they must be master_bus, bit for bit
    rng = np.random.default_rng(4)
    for n in (5, 30000):
        x = [0.5 * rng.standard_normal(n), 0.4 * rng.standard_normal(n)]
        for name in ("default", "loud"):
            m = mixing.master_preset(name)
            whole = mixing.master_bus(x, m)
            split = mixing.master_back(mixing.master_front(list(x), m, consume=True), m)
            assert all(np.array_equal(a, b) for a, b in zip(whole, split))


def test_polish_consume_and_memory():
    import tracemalloc
    rng = np.random.default_rng(2)
    n = 44100 * 8
    x = [0.1 * rng.standard_normal(n), 0.1 * rng.standard_normal(n)]
    keep = [c.copy() for c in x]
    polish.polish([c[:4410] for c in x], polish.Polish())          # warm-up: imports, caches
    tracemalloc.start()
    out = polish.polish(x, polish.Polish(), consume=True)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert x == []                                     # the list was consumed
    assert all(np.array_equal(a, b) for a, b in zip(polish.polish(keep, polish.Polish()), out))
    # block-wise reverb, tilt, limiter, loudness and true-peak detector:
    # the whole stage stays within a few copies of the input
    assert peak < 4.5 * (2 * n * 8), peak / (2 * n * 8)


def test_octave_levels_blockwise_matches_full_spectrum():
    # long signals use summed block spectra (memory); the slope must stay
    # within 0.02 dB/oct of the single whole-signal spectrum
    rng = np.random.default_rng(7)
    white = rng.standard_normal(3 * polish.OCTAVE_BLOCK + 12345)
    for x in (white, np.cumsum(white) * 0.01):
        blockwise = polish.spectral_slope(x)
        saved = polish.OCTAVE_BLOCK
        try:
            polish.OCTAVE_BLOCK = len(x)
            full = polish.spectral_slope(x)
        finally:
            polish.OCTAVE_BLOCK = saved
        assert abs(blockwise - full) < 0.02
