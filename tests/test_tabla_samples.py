"""Recorded tabla strokes for the SoundFont renderer (src/tabla_samples.py).

Tests that need the Deolekar dataset (samples/tabla_deolekar/, downloaded
by setup.sh) skip when it is absent; nothing here uses the network."""

import os
import sys
import wave

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import tabla_samples as ts  # noqa: E402
from indian_kit import INDIAN_KIT, KIT_DEFAULT_TUNE_HZ  # noqa: E402

HAVE_SAMPLES = ts.available()
needs_samples = pytest.mark.skipif(not HAVE_SAMPLES, reason="tabla samples not installed")
TABLA = ("na", "tin", "tun", "ge", "ka", "dha", "dhin")
MRIDANGAM = ("tha", "thom", "nam", "dheem", "chapu")


def _peak_hz(x, rate, lo=60.0, hi=2000.0):
    n = 1 << 17
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n))
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    band = (freqs > lo) & (freqs < hi)
    i = int(np.argmax(np.where(band, spec, 0.0)))
    # parabolic interpolation on the log magnitude
    a, b, c = np.log(spec[i - 1:i + 2] + 1e-12)
    return freqs[i] + 0.5 * (a - c) / (a - 2 * b + c) * (freqs[1] - freqs[0])


# --- mapping -----------------------------------------------------------------

def test_mapping_covers_every_tabla_stroke():
    assert set(ts.STROKE_LAYERS) == set(TABLA)
    for layers in ts.STROKE_LAYERS.values():
        assert layers and all(cls in ts.CLASSES and w > 0 for cls, w in layers)


def test_mridangam_strokes_are_not_sampled():
    assert set(INDIAN_KIT) == set(TABLA) | set(MRIDANGAM)
    assert not ts.SAMPLED_STROKES & set(MRIDANGAM)


def test_ring_pitches_are_measured_values():
    assert 280.0 < ts.DATASET_TUNE_HZ < 320.0
    assert set(ts.CLASS_RING_HZ) <= set(ts.CLASSES)


# --- signal helpers (no samples needed) ----------------------------------------

@pytest.mark.parametrize("ratio", [0.75, 1.0, 1.26, 1.5])
def test_pitch_shift_moves_a_sine(ratio):
    rate = 44100
    t = np.arange(int(0.4 * rate)) / rate
    x = np.sin(2 * np.pi * 277.18 * t) * np.exp(-t / 0.15)
    y = ts.pitch_shift(x, rate, 48000, ratio)
    assert len(y) == pytest.approx(len(x) * 48000 / (rate * ratio), abs=1)
    assert _peak_hz(y, 48000) == pytest.approx(277.18 * ratio, rel=0.01)


def test_trim_drops_leading_and_trailing_silence():
    rate = 44100
    x = np.zeros(rate)
    x[10000:12000] = np.sin(np.arange(2000) * 0.1)
    y = ts.trim(x, rate)
    assert len(y) < 2300 and np.abs(y).max() > 0.9
    assert ts.trim(np.zeros(100), rate).size == 0


def test_disable_env(monkeypatch):
    monkeypatch.setenv(ts.ENV_TABLA, "0")
    assert not ts.enabled()
    monkeypatch.setenv(ts.ENV_TABLA, "1")
    assert ts.enabled()
    monkeypatch.delenv(ts.ENV_TABLA)
    assert ts.enabled()


def test_missing_folder_is_not_available(tmp_path):
    assert not ts.available(str(tmp_path))


def test_reads_16bit_pcm(tmp_path):
    path = tmp_path / "Na_Test01.wav"
    data = (np.array([[0, 16384], [-32768, 0]], dtype="<i2")).tobytes()
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        w.writeframes(data)
    x, rate = ts.read_wav_mono(str(path))
    assert rate == 44100 and np.allclose(x, [0.25, -0.5])


# --- with the dataset ---------------------------------------------------------

@needs_samples
@pytest.mark.parametrize("stroke", TABLA)
def test_every_stroke_builds_a_voice(stroke):
    v = ts.stroke_voice(stroke, 44100)
    assert 0.05 < len(v) / 44100 < 1.0
    assert np.max(np.abs(v)) == pytest.approx(1.0)
    assert np.all(np.isfinite(v))


@needs_samples
@pytest.mark.parametrize("tune_hz", [220.0, 293.66, 349.23])
def test_sample_pitch_follows_the_kit_tune(tune_hz):
    # "tun" (dataset class Di) rings at the dayan fundamental; its spectral
    # peak moves by the tune ratio and lands on the tune (within 2 %)
    base = ts.stroke_voice("tun", 44100, None)
    moved = ts.stroke_voice("tun", 44100, tune_hz)
    f0, f1 = _peak_hz(base, 44100), _peak_hz(moved, 44100)
    assert f1 / f0 == pytest.approx(tune_hz / KIT_DEFAULT_TUNE_HZ, rel=0.02)
    assert f1 == pytest.approx(tune_hz, rel=0.02)


@needs_samples
@pytest.mark.parametrize("stroke", ["tun", "dhin"])
def test_default_tune_puts_the_dayan_ring_on_c_sharp_4(stroke):
    # every round-robin take of the open strokes rings at the kit tune
    # (tin is left out: its 308 Hz and 324 Hz modes trade places per take)
    for k in range(ts.ROUND_ROBIN):
        v = ts.stroke_voice(stroke, 44100, None, k)
        seg = v[int(0.05 * 44100):int(0.35 * 44100)]
        assert _peak_hz(seg, 44100, 200.0, 400.0) == pytest.approx(KIT_DEFAULT_TUNE_HZ, rel=0.02)


@needs_samples
def test_take_order_and_voices_are_deterministic():
    order = ts.take_order("Na")
    assert sorted(order) == list(ts.TAKES)
    ts._order_cache.clear()
    ts._voice_cache.clear()
    assert ts.take_order("Na") == order
    a = ts.stroke_voice("dha", 48000, 300.0, 1).copy()
    ts._voice_cache.clear()
    assert np.array_equal(a, ts.stroke_voice("dha", 48000, 300.0, 1))


@needs_samples
def test_round_robin_cycles_takes():
    v = [ts.stroke_voice("na", 44100, None, k) for k in range(ts.ROUND_ROBIN + 1)]
    assert not np.array_equal(v[0], v[1])
    assert np.array_equal(v[0], v[ts.ROUND_ROBIN])


# --- through the sf2 renderer --------------------------------------------------

def _sf2_or_skip():
    pytest.importorskip("tinysoundfont")
    import sf2_render
    if sf2_render.find_default_soundfont() is None:
        pytest.skip("no soundfont installed")
    return sf2_render


def _compile(src):
    from parser import parse
    from semantic import analyze
    return analyze(parse(src))


TABLA_SRC = """tempo 120
instrument t = kit tune D4
pattern p {
  hit dha : 1/2 @ 1.0
  hit na : 1/2 @ 0.8
  hit tin : 1/2 @ 0.8
  hit ge : 1/2 @ 0.9
}
play t p repeat 2
"""


def test_sf2_without_samples_keeps_gm(monkeypatch, capsys):
    sf2 = _sf2_or_skip()
    result = _compile(TABLA_SRC)
    off = sf2.render_sf2(result, tabla_samples_on=False)
    monkeypatch.setattr(ts, "SAMPLE_DIR", "/nonexistent/tabla")
    missing = sf2.render_sf2(result)
    assert np.array_equal(off, missing)
    assert "tabla samples not installed" in capsys.readouterr().err


@needs_samples
def test_sf2_plays_samples_deterministically(monkeypatch):
    sf2 = _sf2_or_skip()
    result = _compile(TABLA_SRC)
    on = sf2.render_sf2(result)
    assert np.array_equal(on, sf2.render_sf2(result))
    off = sf2.render_sf2(result, tabla_samples_on=False)
    assert not np.array_equal(on[:len(off)], off[:len(on)])
    monkeypatch.setenv(ts.ENV_TABLA, "0")
    assert np.array_equal(sf2.render_sf2(result), off)


@needs_samples
def test_sf2_non_tabla_program_is_unchanged():
    sf2 = _sf2_or_skip()
    result = _compile("tempo 120\ninstrument k = kit\ninstrument m = kit\n"
                      "pattern p {\n  hit kick : 1\n  hit snare : 1\n}\n"
                      "pattern q {\n  hit nam : 1\n  hit thom : 1\n}\n"
                      "play k p\nplay m q\n")
    assert np.array_equal(sf2.render_sf2(result, tabla_samples_on=True),
                          sf2.render_sf2(result, tabla_samples_on=False))
