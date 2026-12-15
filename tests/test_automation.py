"""Volume automation, fades, send/return buses and the master polish
stages (soft saturation, 3-band Linkwitz-Riley multiband compressor,
`master loud`): syntax and semantic errors, DSP behaviour against the
documented formulas, and C++ / MLIR parity with the Python render (C++
bit-exact, MLIR bit-exact too)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import math
import shutil
import subprocess
import wave
from types import SimpleNamespace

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

ROOT = os.path.join(os.path.dirname(__file__), "..")
AUTOMATION_TUNE = os.path.join(ROOT, "examples", "features", "automation.tune")

BASE = """tempo 120
instrument bass = saw gain 0.8
instrument keys = pulse gain 0.5 pan -0.3
pattern line { note C2 : 1  note G1 : 1 }
pattern stab { chord [E4, G4, C5] : 2 }
play bass line repeat 2
play keys stab repeat 2
"""

MONO = """tempo 120
instrument bass = saw gain 0.8
instrument keys = pulse gain 0.5
pattern line { note C2 : 1  note G1 : 1 }
pattern stab { chord [E4, G4, C5] : 2 }
play bass line repeat 2
play keys stab repeat 2
"""


def compile_src(src):
    return analyze(parse(src))


def render(src):
    return ref.render_program(compile_src(src))


# -- syntax and semantic errors --

@pytest.mark.parametrize("line, msg", [
    ("automate pan [0: 0 dB] on keys", "only volume"),
    ("automate volume 0 dB on keys", "expected [<position>: <level>"),
    ("bus room = reverb 1 1\nsend keys to room -inf", "cannot be -inf"),
    ("fade sideways 2 bars", "'in' or 'out'"),
    ("fade in 2 lightyears", "needs a unit"),
])
def test_parse_errors(line, msg):
    with pytest.raises(ParseError) as e:
        compile_src(BASE + line + "\n")
    assert msg in str(e.value)


@pytest.mark.parametrize("line, msg", [
    ("send keys to nowhere -6 dB", "undeclared bus 'nowhere'"),
    ("bus room = reverb 1 1\nsend drums to room -6 dB", "undeclared instrument 'drums'"),
    ("bus room = reverb 1 1\nsend keys to room -70 dB", "between -60 and 12 dB"),
    ("bus room = reverb 1 1\nsend keys to room -6 dB\nsend keys to room -3 dB", "more than once"),
    ("bus room = reverb 1 1", "has no sends"),
    ("bus keys = reverb 1 1\nsend bass to keys", "name of an instrument"),
    ("bus room = reverb 1 1\nbus room = delay 0.2 0.3\nsend keys to room", "redeclared"),
    ("bus room = wobble 1\nsend keys to room", "unknown effect 'wobble'"),
    ("automate volume [bar 2: 0 dB, bar 1: -6 dB] on keys", "time order"),
    ("automate volume [0: 0 dB, 4: -6 dB] on keys\nfade out 2 beats at 2 on keys", "overlaps"),
    ("automate volume [0: 3 dB, 4: 0 dB]", "-96 and 0 dB on the master"),
    ("automate volume [0: 13 dB, 4: 0 dB] on keys", "-96 and 12 dB"),
    ("fade in 0 beats", "must be positive"),
    ("automate volume [0: 0 dB] on nobody", "undeclared instrument 'nobody'"),
    ("automate volume [bar 0: 0 dB] on keys", "1-based"),
    ("automate volume [-1 s: 0 dB] on keys", "non-negative"),
    ("master loud drive 30", "drive must be between 0 and 24"),
    ("master pop multiband 0.5", "0 (off) or 1 (on)"),
])
def test_semantic_errors(line, msg):
    with pytest.raises(SemanticError) as e:
        compile_src(BASE + line + "\n")
    assert msg in str(e.value)


def test_statements_fill_semantic_result():
    res = compile_src(BASE + "bus room = reverb 1.5 1.0\neffect lowpass 4000 on room\n"
                      "bus echo = delay 0.25 0.4\nsend keys to room -6 dB\n"
                      "send bass to echo -12 pre\nfade in 2 beats on keys\nfade out 1 bars\n")
    assert res.buses is not None
    assert [b.name for b in res.buses] == ["room", "echo"]
    assert res.buses[0].effects == [("reverb", [1.5, 1.0]), ("lowpass", [4000.0])]
    assert res.instrument_info is not None
    (b, g, pre), = res.instrument_info["keys"].sends
    assert b == 0 and g == pytest.approx(10 ** (-6 / 20)) and not pre
    assert res.instrument_info["bass"].sends[0][0] == 1 and res.instrument_info["bass"].sends[0][2]
    # fade in from 0 to beat 2 (1 s at 120 bpm), -inf to 0 dB
    assert res.instrument_info["keys"].volume == [(0.0, 1.0, None, 0.0)]
    # master fade out over the last bar (the song is one 4/4 bar, 2 s)
    assert res.master_volume == [(0.0, 2.0, 0.0, None)]
    assert res.features is not None
    assert {"automation", "bus"} <= res.features


def test_automation_positions_bars_beats_seconds():
    res = compile_src(BASE + "automate volume [bar 2: -6 dB, 6: 0 dB, 3.5 s: -3 dB, "
                             "3750 ms: -inf] on bass\n")
    assert res.instrument_info is not None
    assert res.instrument_info["bass"].volume == [
        (2.0, 3.0, -6.0, 0.0), (3.0, 3.5, 0.0, -3.0), (3.5, 3.75, -3.0, None)]


def test_master_options_drive_and_multiband():
    m = compile_src(BASE + "master loud\n").master
    assert m is not None
    assert m.drive_db == 12.0 and m.multiband is None and m.loudness_lufs == -9.0
    m = compile_src(BASE + "master pop multiband 1 drive 4\n").master
    assert m is not None and m.multiband is not None
    assert m.drive_db == 4.0 and len(m.multiband.bands) == 3
    m = compile_src(BASE + "master pop\n").master
    assert m is not None and m.drive_db == 0.0


# -- automation DSP --

def test_db_ramp_and_holds():
    # -12 dB at 1 s to 0 dB at 2 s: interpolated in dB, holds outside
    pieces = mixing.automation_pieces([(1.0, 2.0, -12.0, 0.0)], SR)
    g = mixing.automation_gain(pieces, 3 * SR)
    assert g[0] == pytest.approx(10 ** (-12 / 20)) and g[SR - 1] == g[0]
    assert g[SR + SR // 2] == pytest.approx(10 ** (-6 / 20), rel=1e-4)
    assert g[2 * SR] == pytest.approx(1.0) and g[-1] == pytest.approx(1.0)
    assert np.all(np.diff(g[SR:2 * SR]) > 0)


def test_ramp_to_silence_is_linear_in_gain():
    # a -inf end ramps the linear gain (a dB ramp would never reach 0)
    pieces = mixing.automation_pieces([(0.0, 1.0, 0.0, None)], SR)
    g = mixing.automation_gain(pieces, 2 * SR)
    assert g[0] == pytest.approx(1.0)
    assert g[SR // 2] == pytest.approx(0.5, abs=1e-4)
    assert np.all(g[SR:] == 0.0)


def test_fade_out_reaches_silence_and_fade_in_starts_silent():
    # a reverb bus gives a tail past the song end (4 beats = 2 s), which the
    # master fade (beats 2-4) holds at silence
    out = render(BASE + "bus room = reverb 1 1\nsend keys to room -6 dB\n"
                 "fade in 1 beats on bass\nfade in 1 beats on keys\nfade out 2 beats\n")
    n_song = 2 * SR
    assert len(out) > n_song
    assert np.abs(out[:20]).max() < 1e-3
    assert np.abs(out[n_song:]).max() == 0.0
    tail = np.abs(out[SR:n_song]).max(axis=1)
    assert tail[-200:].max() < tail[:2000].max() * 0.05


def test_pre_send_ignores_the_volume_automation():
    stem = np.ones(SR)
    info = SimpleNamespace(name="x", volume=[(0.0, 0.5, 0.0, None)],
                           sends=[(0, 0.5, True), (1, 0.5, False)])
    buses = [np.zeros(0), np.zeros(0)]
    out = ref._volume_and_sends(stem, info, buses, {}, SR)
    assert np.all(buses[0] == 0.5)                 # pre-fader: the stem before automation
    assert np.array_equal(buses[1], out * 0.5)     # post-fader: after it
    assert out[-1] == 0.0


def test_bus_delay_returns_echoes_only():
    x = np.zeros(SR); x[0] = 1.0
    y = ref.apply_bus_effects(x.copy(), [("delay", [0.1, 0.5])], SR)
    d = int(round(0.1 * SR))
    assert y[0] == 0.0                              # no dry signal
    assert y[d] == pytest.approx(0.5) and y[2 * d] == pytest.approx(0.25)


def test_send_bus_adds_the_return_and_keeps_the_dry_track():
    dry = render(BASE)
    wet = render(BASE + "bus room = reverb 1.2 1.0\nsend keys to room -6 dB\n")
    assert wet.shape[0] > dry.shape[0]              # the reverb tail
    assert np.abs(wet[dry.shape[0]:]).max() > 1e-4


# -- master polish DSP --

def _impulse(n=1 << 15):
    x = np.zeros(n); x[0] = 1.0
    return x


def test_linkwitz_riley_bands_sum_flat():
    mb = mixing.Multiband(200.0, 2500.0, [])
    low, mid, high = mixing.split_bands(_impulse(), mb, SR)
    h = np.abs(np.fft.rfft(low + mid + high))
    assert 20 * np.log10(h).max() < 1e-6 and 20 * np.log10(h).min() > -1e-6
    f = np.fft.rfftfreq(len(low), 1 / SR)
    db = lambda b, hz: 20 * np.log10(np.abs(np.fft.rfft(b))[np.argmin(np.abs(f - hz))])
    assert db(low, 200.0) == pytest.approx(-6.02, abs=0.05)    # LR4: -6 dB at the crossover
    assert db(low, 5000.0) < -40 and db(high, 100.0) < -60
    assert db(mid, 1000.0) > -1.0


def test_multiband_is_flat_when_not_compressing():
    quiet = [mixing.Compressor(threshold_db=0.0, ratio=4.0) for _ in range(3)]
    mb = mixing.Multiband(200.0, 2500.0, quiet)
    x = _impulse() * 0.01                            # far under 0 dB
    bands_out = mixing.multiband([x], mb, SR)
    assert bands_out is not None  # None only for a Multiband with no bands
    out = bands_out[0]
    low, mid, high = mixing.split_bands(x, mb, SR)
    assert np.array_equal(out, (low + mid) + high)
    h = np.abs(np.fft.rfft(out)) / 0.01
    assert np.max(np.abs(20 * np.log10(h))) < 1e-6


def test_saturation_curve():
    k = mixing.saturation_constants(mixing.Master(drive_db=12.0))
    x = np.linspace(-2.0, 2.0, 4001)
    y = mixing.saturate(x, k)
    assert np.array_equal(y, -mixing.saturate(-x, k))           # odd
    assert np.abs(y).max() <= k["ik"] + 1e-15                   # bounded by 1/k
    assert np.all(np.diff(y) >= 0)                              # monotonic
    small = np.array([1e-5])
    assert mixing.saturate(small, k)[0] == pytest.approx(1e-5, rel=1e-8)   # unity small-signal
    half = mixing.saturate(x, mixing.saturation_constants(
        mixing.Master(drive_db=12.0, drive_mix=0.5)))
    assert np.allclose(half, 0.5 * x + 0.5 * y)


def test_loud_preset_is_louder_with_less_crest_and_under_ceiling():
    src = BASE.replace("repeat 2", "repeat 8")
    out = {}
    for p in ("pop", "loud"):
        res = compile_src(src + f"master {p}\n")
        a = ref.render_program(res)
        chs = [a[:, 0], a[:, 1]]
        out[p] = (mixing.integrated_lufs(chs, SR), mixing.crest_factor_db(chs),
                  mixing.true_peak_db(chs))
        assert res.master is not None
        assert out[p][2] <= res.master.ceiling_db
    assert out["loud"][0] > out["pop"][0] + 1.0
    assert out["loud"][1] < out["pop"][1]


def test_new_master_stages_off_leave_master_unchanged():
    # drive 0 and no multiband are the old chain exactly
    a = render(BASE + "master pop\n")
    b = render(BASE + "master pop drive 0 multiband 0\n")
    assert np.array_equal(a, b)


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


def _example():
    with open(AUTOMATION_TUNE, encoding="utf-8") as f:
        return f.read()


PARITY = {
    "automation.tune": None,
    "mono_bus_fades": MONO + "bus room = reverb 1 1\nbus echo = delay 0.2 0.4\n"
                             "send keys to room -6 dB\nsend bass to echo -9 dB pre\n"
                             "automate volume [0: -inf, 2: 0 dB, 6: -6 dB] on keys\n"
                             "fade out 2 beats\n",
    "master_fade_no_master": BASE + "fade in 2 beats\n",
    "loud_multiband_mono": MONO + "master loud multiband 1 drive 9\n",
    "loud_stereo_sends": BASE + "bus room = reverb 1 1\nsend keys to room -8 dB\n"
                                "master loud multiband 1\nfade out 1 bars\n",
}


def _parity_src(name):
    return _example() if PARITY[name] is None else PARITY[name]


@requires_gxx
@pytest.mark.parametrize("name", sorted(PARITY))
def test_cpp_parity_bit_exact(name, tmp_path):
    result = compile_src(_parity_src(name))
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
    result = compile_src(_parity_src(name))
    out = tmp_path / "mlir.wav"
    compile_and_run_mlir(result, str(out))
    a, b = py_wav(result, tmp_path), read_wav(out)
    assert a.shape == b.shape
    assert int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max()) == 0


def test_true_peak_under_ceiling_with_saturation():
    res = compile_src(_example().replace("master pop", "master loud multiband 1"))
    out = ref.render_program(res)
    chs = [out[:, 0], out[:, 1]]
    assert res.master is not None
    assert mixing.true_peak_db(chs) <= res.master.ceiling_db
