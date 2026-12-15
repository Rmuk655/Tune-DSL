"""The mixing and mastering stage (src/mixing.py): eq, compress, duck and
master syntax and errors, the DSP building blocks against their analytic
behaviour (biquad response, compressor curve, limiter ceiling, BS.1770
loudness, mid/side width), and C++ / MLIR parity with the Python render
(C++ bit-exact, MLIR bit-exact too)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import math
import shutil
import subprocess
import wave

import numpy as np
import pytest

from parser import parse, ParseError
from semantic import analyze, SemanticError
from codegen import generate_cpp
from codegen_mlir import compile_and_run_mlir
import mixing
import reference as ref

SR = 44100
GXX = shutil.which("g++")
requires_gxx = pytest.mark.skipif(GXX is None, reason="g++ not available on this machine")
CXXFLAGS = ["-O3", "-march=native", "-ffast-math", "-flto", "-funroll-loops"]  # as tune.py
MLIR_TOOLS = ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")
requires_mlir = pytest.mark.skipif(
    any(shutil.which(t) is None for t in MLIR_TOOLS),
    reason="mlir-opt-21/mlir-translate-21/llc-21/gcc not all available on this machine")

BASE = """tempo 120
instrument drums = kit
instrument bass = saw gain 0.8
instrument keys = pulse gain 0.5 pan -0.3
pattern beat { hit [kick, hihat] : 1/2  hit hihat : 1/2  hit [snare, hihat] : 1/2  hit hihat : 1/2 }
pattern line { note C2 : 1  note G1 : 1 }
pattern stab { chord [E4, G4, C5] : 2 }
play drums beat repeat 2
play bass line repeat 2
play keys stab repeat 2
"""

MIXED = BASE + """
eq highpass 40 on bass
eq peak 220 gain -2 q 1.2 on bass
compress threshold -20 ratio 4 attack 5 ms release 100 ms makeup 2 on bass
duck from drums kick depth 6 on bass
eq highshelf 6000 gain 2 on keys
duck from drums depth 2 on keys
master pop
"""


def compile_src(src):
    return analyze(parse(src))


def render(src):
    return ref.render_program(compile_src(src))


# -- syntax and semantic errors --

def test_mixing_statements_fill_instrument_info():
    res = compile_src(MIXED)
    assert res.instrument_info is not None
    bass = res.instrument_info["bass"]
    assert [b.kind for b in bass.eq] == ["highpass", "peak"]
    assert bass.eq[1].gain_db == -2 and bass.eq[1].q == 1.2
    c = bass.compressor
    assert c is not None and bass.duck is not None
    assert (c.threshold_db, c.ratio, c.makeup_db) == (-20, 4, 2)
    assert c.attack_sec == pytest.approx(0.005) and c.release_sec == pytest.approx(0.1)
    assert bass.duck.key == "drums" and bass.duck.key_pieces == ("kick",)
    assert bass.duck.max_reduction_db == 6
    keys_duck = res.instrument_info["keys"].duck
    assert keys_duck is not None and keys_duck.key_pieces is None
    assert res.master is not None
    assert res.master.preset == "pop" and res.master.loudness_lufs == -11
    assert res.features is not None
    assert {"eq", "compress", "duck", "master"} <= res.features


def test_master_options_override_preset():
    res = compile_src(BASE + "master default loudness -12 ceiling -0.5 width 1.3 release 40 ms\n")
    m = res.master
    assert m is not None
    assert m.preset == "default" and m.loudness_lufs == -12 and m.ceiling_db == -0.5
    assert m.width == 1.3 and m.release_sec == pytest.approx(0.04)
    m = compile_src(BASE + "master\n").master
    assert m is not None and m.preset == "default"


def test_master_bus_eq_without_master_line_uses_clean():
    m = compile_src(BASE + "eq lowshelf 100 gain 1\n").master
    assert m is not None
    assert m.preset == "clean" and [b.kind for b in m.eq] == ["lowshelf"]


def test_no_mixing_means_no_master():
    res = compile_src(BASE)
    assert res.master is None
    assert res.instrument_info is not None
    assert not mixing.has_track_mixing(res.instrument_info["bass"])


@pytest.mark.parametrize("line,msg", [
    ("eq bell 100 gain 1 on bass", "unknown eq band"),
    ("eq peak 100 on bass", "needs a gain"),
    ("eq highpass 100 gain 3 on bass", "takes no gain"),
    ("eq peak 5 gain 1 on bass", "between 10 and 20000"),
    ("eq peak 100 gain 30 on bass", "between -24 and 24"),
    ("eq peak 100 gain 1 q 20 on bass", "q must be"),
    ("eq highpass 100 on nobody", "undeclared instrument"),
    ("compress ratio 0.5 on bass", "ratio must be between"),
    ("compress attack 5 on bass", "did you mean 5 ms?"),
    ("compress on bass\ncompress on bass", "more than once"),
    ("duck from nobody on bass", "undeclared instrument"),
    ("duck from bass on bass", "cannot duck from itself"),
    ("duck from keys kick on bass", "need a kit key"),
    ("duck from drums gong on bass", "unknown kit piece"),
    ("master huge", "unknown master preset"),
    ("master\nmaster", "only one master"),
    ("master loudness -3", "between -40 and -6"),
])
def test_semantic_errors(line, msg):
    with pytest.raises(SemanticError, match=msg):
        compile_src(BASE + line + "\n")


@pytest.mark.parametrize("line", [
    "eq highpass on bass",
    "duck drums on bass",
    "duck from drums",
    "compress ratio 2 ratio 3 on bass",
    "compress depth 3 on bass",
    "duck from drums makeup 2 on bass",
])
def test_parse_errors(line):
    with pytest.raises(ParseError):
        parse(BASE + line + "\n")


# -- DSP building blocks --

@pytest.mark.parametrize("band,checks", [
    (mixing.EqBand("highpass", 100.0), [(100.0, -3.0103), (20.0, None), (5000.0, 0.0)]),
    (mixing.EqBand("lowpass", 1000.0), [(1000.0, -3.0103), (20.0, 0.0)]),
    (mixing.EqBand("peak", 1000.0, 6.0, 1.0), [(1000.0, 6.0), (20.0, 0.0), (20000.0, 0.0)]),
    (mixing.EqBand("lowshelf", 200.0, 4.0), [(20.0, 4.0), (200.0, 2.0), (15000.0, 0.0)]),
    (mixing.EqBand("highshelf", 5000.0, -3.0), [(20.0, 0.0), (5000.0, -1.5), (20000.0, -3.0)]),
])
def test_biquad_response_matches_design(band, checks):
    co = mixing.biquad_coeffs(band, SR)
    for f, want in checks:
        got = mixing.biquad_response_db(co, f, SR)
        if want is None:
            assert got < -24
        else:
            assert got == pytest.approx(want, abs=0.25), (band, f, got)


def test_biquad_steady_state_gain_on_a_sine():
    co = mixing.biquad_coeffs(mixing.EqBand("peak", 1000.0, 6.0, 1.0), SR)
    t = np.arange(SR) / SR
    y = mixing.biquad(np.sin(2 * math.pi * 1000.0 * t), co)
    assert 20 * math.log10(np.abs(y[SR // 2:]).max()) == pytest.approx(6.0, abs=0.05)


def test_lfilter_path_matches_loop_bit_for_bit():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(20000)
    for band in (mixing.EqBand("highpass", 80.0), mixing.EqBand("peak", 900.0, -4.0, 2.0),
                 mixing.EqBand("highshelf", 8000.0, 3.0)):
        co = mixing.biquad_coeffs(band, SR)
        assert np.array_equal(mixing.biquad(x, co), mixing._biquad_py(x, co))


def _static_gain_db(level_db, comp):
    n = SR // 2
    x = np.full(n, 10 ** (level_db / 20.0))
    g = mixing.compress_gain([x], n, mixing.comp_constants(comp, SR))
    return 20 * math.log10(g[-1])


def test_compressor_static_curve():
    hard = mixing.Compressor(threshold_db=-20.0, ratio=4.0, knee_db=0.0,
                             attack_sec=0.001, release_sec=0.05)
    assert _static_gain_db(-30.0, hard) == pytest.approx(0.0, abs=1e-6)
    assert _static_gain_db(-8.0, hard) == pytest.approx(-9.0, abs=1e-3)      # 12 dB over / 4
    soft = mixing.Compressor(threshold_db=-20.0, ratio=4.0, knee_db=6.0,
                             attack_sec=0.001, release_sec=0.05)
    # in the knee middle (at threshold) the reduction is (1 - 1/R) * (W/2)^2 / (2W)
    assert _static_gain_db(-20.0, soft) == pytest.approx(-0.75 * 9 / 12, abs=1e-3)
    assert _static_gain_db(-8.0, soft) == pytest.approx(-9.0, abs=1e-3)
    mk = mixing.Compressor(threshold_db=-20.0, ratio=4.0, knee_db=0.0, makeup_db=3.0)
    assert _static_gain_db(-30.0, mk) == pytest.approx(3.0, abs=1e-6)


def test_duck_depth_caps_reduction():
    duck = mixing.Compressor(threshold_db=-40.0, ratio=20.0, knee_db=0.0,
                             attack_sec=0.001, release_sec=0.05, max_reduction_db=6.0)
    assert _static_gain_db(0.0, duck) == pytest.approx(-6.0, abs=1e-6)


def _fft_true_peak_db(chs, factor=8):
    """Independent true-peak meter: ideal (FFT brick-wall) 8x oversampling of
    each channel, zero-padded at both ends so the edges do not wrap."""
    peak = 0.0
    for c in chs:
        x = np.concatenate([np.zeros(1024), np.asarray(c, dtype=float), np.zeros(1024)])
        spec = np.fft.rfft(x)
        up = np.fft.irfft(spec, len(x) * factor) * factor
        peak = max(peak, float(np.abs(up).max()))
    return 20 * math.log10(peak) if peak > 0 else -math.inf


def _limiter(ceiling_db=-1.0):
    m = mixing.Master(ceiling_db=ceiling_db, lookahead_sec=0.005, release_sec=0.05)
    return mixing.limiter_constants(m, SR)


def test_limiter_holds_sample_and_true_peak_ceiling():
    rng = np.random.default_rng(7)
    n = SR * 2
    t = np.arange(n) / SR
    x = (0.6 * np.sin(2 * math.pi * 110 * t) + 0.5 * rng.standard_normal(n)
         + 0.8 * np.sin(2 * math.pi * SR / 4 * t + math.pi / 4))
    x[: SR // 10] *= 3.0                                     # loud start: no overshoot
    lk = _limiter(-1.0)
    out = mixing.tp_trim(mixing.limit([x, 0.9 * x], lk), lk)
    ceiling = 10 ** (-1 / 20)
    assert max(np.abs(c).max() for c in out) <= ceiling + 1e-12
    assert mixing.true_peak_db(out) <= -1.0
    assert _fft_true_peak_db(out) <= -1.0
    quiet = 0.1 * np.sin(2 * math.pi * 440 * t)              # under the ceiling: untouched
    assert np.allclose(mixing.limit([quiet], _limiter())[0], quiet, atol=1e-12)


def test_tp_kernels_unit_dc_and_detect_intersample_peak():
    for k in mixing.tp_kernels():
        assert math.fsum(k) == pytest.approx(1.0, abs=1e-12)
    t = np.arange(4096)
    x = np.sin(2 * math.pi * t / 4 + math.pi / 4)            # samples at +/-0.707, peaks at 1
    lvl = mixing.tp_level(x, mixing.tp_kernels())
    assert lvl[100:-100].max() == pytest.approx(1.0, abs=0.02)
    assert np.abs(x).max() == pytest.approx(math.sqrt(0.5))


def _sine(amp_db, sec, f=1000.0):
    t = np.arange(int(sec * SR)) / SR
    return 10 ** (amp_db / 20.0) * np.sin(2 * math.pi * f * t)


def test_lufs_of_stereo_sine_matches_ebu_3341():
    # EBU Tech 3341 cases 1 and 2: 1 kHz stereo sine at -23 / -33 dBFS reads -23 / -33 LUFS
    for db in (-23.0, -33.0):
        s = _sine(db, 20.0)
        assert mixing.integrated_lufs([s, s], SR) == pytest.approx(db, abs=0.1)


def test_lufs_gating():
    # relative gate (EBU case 3 style): the -36 dB parts are > 10 LU under, dropped
    a, b = _sine(-36.0, 10.0), _sine(-23.0, 20.0)
    s = np.concatenate([a, b, a])
    assert mixing.integrated_lufs([s, s], SR) == pytest.approx(-23.0, abs=0.1)
    # absolute gate: silence does not pull the reading down
    s = np.concatenate([np.zeros(SR * 10), _sine(-23.0, 10.0)])
    assert mixing.integrated_lufs([s, s], SR) == pytest.approx(-23.0, abs=0.1)
    assert mixing.integrated_lufs([np.zeros(SR)], SR) == mixing.NO_LOUDNESS
    assert mixing.integrated_lufs([np.ones(SR // 10)], SR) == mixing.NO_LOUDNESS   # < 400 ms


def test_width_keeps_the_mono_sum():
    rng = np.random.default_rng(1)
    l, r = rng.standard_normal(5000), rng.standard_normal(5000)
    for w in (0.0, 0.5, 1.15, 2.0):
        wl, wr = mixing.apply_width(l, r, w)
        assert np.allclose(wl + wr, l + r, atol=1e-12)
    wl, wr = mixing.apply_width(l, r, 0.0)
    assert np.allclose(wl, wr)


# -- whole renders --

def test_master_hits_loudness_target_and_ceiling():
    out = render(MIXED)
    chs = [out[:, 0], out[:, 1]]
    assert mixing.integrated_lufs(chs, SR) == pytest.approx(-11.0, abs=0.6)
    assert mixing.sample_peak_db(chs) <= -1.0 + 1e-6


MIXING_TUNE = os.path.join(os.path.dirname(__file__), "..", "examples", "features", "mixing.tune")


@pytest.mark.parametrize("name", ["full", "master_only_mono", "master_bus_eq_comp", "mixing.tune"])
def test_master_true_peak_under_ceiling(name):
    # the limiter's 8x detector, then the final true-peak check and trim:
    # no inter-sample overshoot on the 4x meter or an ideal 8x FFT meter
    if name == "mixing.tune":
        with open(MIXING_TUNE, encoding="utf-8") as f:
            src = f.read()
    else:
        src = PARITY[name]
    res = compile_src(src)
    out = ref.render_program(res)
    chs = [out[:, c] for c in range(out.shape[1])] if out.ndim == 2 else [out]
    assert res.master is not None
    ceiling = res.master.ceiling_db
    assert mixing.true_peak_db(chs) <= ceiling
    assert _fft_true_peak_db(chs) <= ceiling


def test_track_mixing_without_master_still_normalizes():
    out = render(BASE + "compress threshold -24 ratio 3 on bass\n")
    assert np.abs(out).max() == pytest.approx(0.95, abs=1e-9)


def test_programs_without_mixing_render_unchanged():
    # the mixing code paths are off without the new statements: same buffer as
    # a program whose only difference is the absence of a no-op comment
    a = render(BASE)
    b = render(BASE + "# no mixing here\n")
    assert np.array_equal(a, b) and np.abs(a).max() == pytest.approx(0.95, abs=1e-9)


def test_duck_reduces_the_ducked_track_on_the_kick():
    res = compile_src(BASE + "duck from drums kick depth 12 attack 1 ms on bass\n")
    assert res.instrument_info is not None
    duck = res.instrument_info["bass"].duck
    key = ref.render_key(res, duck, SR)                 # mono key buffer
    stem = np.full(len(key), 0.5)
    out = mixing.process_track([stem], res.instrument_info["bass"], key, SR)[0]
    # kick at beat 0: the bass is pulled down by up to the 12 dB depth, then recovers
    assert out[200:2000].min() < 0.5 * 10 ** (-6 / 20)
    assert out[200:2000].min() >= 0.5 * 10 ** (-12 / 20) - 1e-9
    assert out[int(0.95 * SR)] > out[200:2000].min() * 1.5          # recovered before the next kick


# -- backend parity --

def read_wav(path):
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return a.reshape(-1, ch)


def py_wav(result, tmp_path):
    path = tmp_path / "py.wav"
    ref.write_wav(str(path), ref.render_program(result))
    return read_wav(path)


PARITY = {
    "full": MIXED,
    "master_only_mono": "instrument a = saw\npattern m { note C3 : 1  note G3 : 1 }\n"
                        "play a m repeat 2\nmaster default\n",
    "track_only": BASE + "eq lowshelf 120 gain 3 on bass\ncompress ratio 3 on keys\n",
    "master_bus_eq_comp": BASE + "eq highshelf 8000 gain 2\ncompress threshold -12 ratio 2\n",
}


@requires_gxx
@pytest.mark.parametrize("name", sorted(PARITY))
def test_cpp_parity_bit_exact(name, tmp_path):
    result = compile_src(PARITY[name])
    cpp_path = tmp_path / "prog.cpp"
    cpp_path.write_text(generate_cpp(result))
    exe = tmp_path / "prog"
    proc = subprocess.run(["g++", *CXXFLAGS, "-o", str(exe), str(cpp_path)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    out = tmp_path / "cpp.wav"
    run = subprocess.run([str(exe), str(out)], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    a, b = py_wav(result, tmp_path), read_wav(out)
    assert a.shape == b.shape
    assert int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max()) == 0


@requires_mlir
@pytest.mark.parametrize("name", sorted(PARITY))
def test_mlir_parity(name, tmp_path):
    result = compile_src(PARITY[name])
    out = tmp_path / "mlir.wav"
    compile_and_run_mlir(result, str(out))
    a, b = py_wav(result, tmp_path), read_wav(out)
    assert a.shape == b.shape
    assert int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max()) == 0
