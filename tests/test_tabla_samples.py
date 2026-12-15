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
    assert set(ts.RING_BANDS) <= set(ts.CLASSES)
    for lo, hi, mode in ts.RING_BANDS.values():
        assert 200.0 <= lo / mode < 307.0 < hi / mode <= 400.0


def test_band_takes_windows():
    pool = tuple(range(1, 8))
    assert ts.band_takes(pool, 0.1) == (1, 2, 3)
    assert ts.band_takes(pool, 0.5) == (3, 4, 5)
    assert ts.band_takes(pool, 0.9) == (5, 6, 7)
    assert ts.band_takes(pool, 1.0) == ts.band_takes(pool, 2.0) == (5, 6, 7)
    assert ts.band_takes(pool, -1.0) == (1, 2, 3)
    assert ts.band_takes((4, 9), 0.5) == (4, 9)


def _decaying_sine(rate, t20, sec=1.0):
    t = np.arange(int(sec * rate)) / rate
    return np.sin(2 * np.pi * 300.0 * t) * 10 ** (-20.0 * t / t20 / 20.0)


def test_fix_decay_restores_the_decay_rate():
    rate = 44100
    x = _decaying_sine(rate, 0.4)
    assert ts.decay_time(x, rate) == pytest.approx(0.4, rel=0.03)
    for ratio in (0.7, 1.5):
        y = ts.pitch_shift(x, rate, rate, ratio)
        assert ts.decay_time(y, rate) == pytest.approx(0.4 / ratio, rel=0.03)
        r_eff = 2 ** (np.sign(np.log(ratio)) * ts.DECAY_SHIFT_ST / 12)
        fixed = ts.fix_decay(y, rate, ratio)
        # (within 5 %: the fit stops at the 1 s end of the test tone)
        assert ts.decay_time(fixed, rate) == pytest.approx(0.4 / r_eff, rel=0.05)
        assert np.max(np.abs(fixed)) == pytest.approx(np.max(np.abs(y)), rel=0.01)  # attack kept
    small = ts.pitch_shift(x, rate, rate, 1.03)
    assert ts.fix_decay(small, rate, 1.03) is small                      # under the threshold


def test_extend_tail_continues_a_cut_off_ring():
    # a two-mode ring cut off at 0.3 s, 12 dB down: the continuation keeps
    # both frequencies and the decay rate, with no step at the junction
    rate = 44100
    t = np.arange(int(1.5 * rate)) / rate
    full = (np.sin(2 * np.pi * 300.0 * t) * np.exp(-t / 0.25)
            + 0.5 * np.sin(2 * np.pi * 790.0 * t) * np.exp(-t / 0.15))
    cut = full[:int(0.3 * rate)]
    y = ts.extend_tail(cut, rate)
    assert len(y) > 3 * len(cut)
    assert np.array_equal(y[:len(cut) - int(0.01 * rate)], cut[:len(cut) - int(0.01 * rate)])
    n = min(len(y), len(full))
    assert np.max(np.abs(y[:n] - full[:n])) < 0.02
    assert ts.decay_time(y, rate) == pytest.approx(ts.decay_time(full, rate), rel=0.05)


def test_extend_tail_leaves_a_finished_take_alone():
    rate = 44100
    t = np.arange(int(0.5 * rate)) / rate
    x = np.sin(2 * np.pi * 300.0 * t) * np.exp(-t / 0.03)     # -145 dB at the end
    assert ts.extend_tail(x, rate) is x


def _power_db(x):
    return 10 * np.log10(np.mean(x ** 2) + 1e-30)


def test_extend_tail_keeps_the_noise_part_of_a_ring():
    # a ring that is half partials, half decaying noise, cut off at 0.3 s:
    # the continuation carries both, so the level does not step down at
    # the junction (partials alone lost the noise's 3 dB), and it is the
    # same on every call (fixed seed)
    rate = 44100
    t = np.arange(int(0.3 * rate)) / rate
    noise = np.random.default_rng(1).standard_normal(len(t)) * np.sqrt(0.5)
    cut = (np.sin(2 * np.pi * 300.0 * t) + noise) * np.exp(-t / 0.15)
    y = ts.extend_tail(cut, rate)
    m, xf = int(0.03 * rate), int(0.01 * rate)
    n = len(cut)
    step = _power_db(y[n:n + m]) - _power_db(cut[n - xf - m:n - xf]) + 20 * np.log10(np.e) * (m + xf) / rate / 0.15
    assert abs(step) < 1.0
    assert np.array_equal(y, ts.extend_tail(cut, rate))


def test_end_at_floor_cuts_the_ring_at_the_floor():
    rate = 44100
    t = np.arange(int(3.0 * rate)) / rate
    x = np.sin(2 * np.pi * 300.0 * t) * 10 ** (-40.0 * t / 20.0)      # -40 dB/s
    y = ts.end_at_floor(x, rate, floor_db=-60.0)
    assert len(y) / rate == pytest.approx(1.5, abs=0.02)
    assert np.array_equal(y, x[:len(y)])
    assert ts.end_at_floor(x[:rate], rate, floor_db=-60.0).size == rate   # above the floor: kept


def test_highpass_takes_out_only_the_rumble():
    rate = 44100
    t = np.arange(rate) / rate
    rumble, bass = np.sin(2 * np.pi * 15.0 * t), np.sin(2 * np.pi * 100.0 * t)
    y = ts.highpass(rumble + bass, rate)
    mid = slice(rate // 4, 3 * rate // 4)

    def level(ref):      # amplitude of y's component along a unit sine
        return 2 * np.mean(y[mid] * ref[mid])
    assert level(bass) == pytest.approx(1.0, abs=0.01)    # 100 Hz kept
    assert abs(level(rumble)) < 0.1                        # 15 Hz: -24 dB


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
    trim = 10 ** (ts.TRIM_DB / 20)
    for velocity in (0.2, 0.5, 1.0):
        v = ts.stroke_voice(stroke, 44100, velocity=velocity)
        # the continued ring (extend_tail) lasts up to TAIL_MAX_SEC before the shift
        assert 0.05 < len(v) / 44100 < 1.2 * ts.TAIL_MAX_SEC
        assert 1 / trim - 1e-9 <= np.max(np.abs(v)) <= trim + 1e-9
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


def _cents(f, ref):
    return 1200 * np.log2(f / ref)


@needs_samples
@pytest.mark.parametrize("stroke", ["tin", "tun", "dhin"])
@pytest.mark.parametrize("tune_hz", [220.0, 261.63, KIT_DEFAULT_TUNE_HZ, 293.66, 440.0])
def test_dayan_ring_lands_on_the_tune(stroke, tune_hz):
    # every take of every velocity band rings at the kit tune over 50-350 ms
    # (before: tin up to 10 cents off at C4, -20..+108 at A3). The ring is
    # looked for within 3 % of the tune: tin's takes also carry a 1.06x
    # mode (326 Hz in the recording) that is strongest in their first
    # 250 ms, and at A3 the shift stretches it over most of the window
    for velocity in (0.2, 0.5, 1.0):
        for k in range(ts.ROUND_ROBIN):
            v = ts.stroke_voice(stroke, 44100, tune_hz, k, velocity=velocity)
            seg = v[int(0.05 * 44100):int(0.35 * 44100)]
            ring = _peak_hz(seg, 44100, tune_hz / ts.RING_SEARCH, tune_hz * ts.RING_SEARCH)
            assert abs(_cents(ring, tune_hz)) < 2.0


@needs_samples
def test_na_rim_mode_follows_the_tune():
    # na is pitched by its rim mode, placed on the octave of the tune
    # nearest the recorded mode (2 x C#4 here): before the correction its
    # takes sat 21-23 cents off
    for velocity in (0.2, 1.0):
        for k in range(ts.ROUND_ROBIN):
            take = ts.band_takes(ts.take_pool("Na"), velocity)[k]
            mode_hz = ts.take_info("Na", take)["ring"] * ts.RIM_RATIO
            target = ts.mode_target("Na", KIT_DEFAULT_TUNE_HZ, mode_hz)
            assert target == pytest.approx(2 * KIT_DEFAULT_TUNE_HZ)
            v = ts.stroke_voice("na", 44100, None, k, velocity=velocity)
            seg = v[int(0.05 * 44100):int(0.35 * 44100)]
            rim = _peak_hz(seg, 44100, target / ts.RING_SEARCH, target * ts.RING_SEARCH)
            assert abs(_cents(rim, target)) < 2.0


@needs_samples
@pytest.mark.parametrize("stroke", ["na", "tin", "tun", "dha", "dhin"])
@pytest.mark.parametrize("tune_hz", [196.0, 261.63, KIT_DEFAULT_TUNE_HZ, 349.23, 440.0])
def test_dominant_partial_is_the_written_pitch(stroke, tune_hz):
    # the strongest dayan partial (whole voice, above the bayan) of every
    # take is within 1 semitone of the written pitch class. Before: a C4 na
    # peaked at 688 Hz (F5: tune * RIM_RATIO), some tin takes at 449 Hz
    # (A4, the Tin class's 1.73x mode) or 673 Hz, with C4 itself 5-11 dB lower
    n = 1 << 18
    freqs = np.fft.rfftfreq(n, 1.0 / 44100)
    band = (freqs > 0.75 * tune_hz) & (freqs < 2000.0)
    for velocity in (0.1, 0.5, 0.9):
        for k in range(ts.ROUND_ROBIN):
            v = ts.stroke_voice(stroke, 44100, tune_hz, k, velocity=velocity)
            f = freqs[np.argmax(np.where(band, np.abs(np.fft.rfft(v, n)), 0.0))]
            st = 12 * np.log2(f / tune_hz)
            assert abs(st - 12 * round(st / 12)) < 1.0, (velocity, k, f)


@needs_samples
@pytest.mark.parametrize("tune_hz", [196.0, 261.63, 440.0])
def test_rim_shift_stays_within_half_an_octave(tune_hz):
    for cls in ("Na", "Da"):
        for t in ts.take_pool(cls):
            assert abs(12 * np.log2(ts.shift_ratio(cls, t, tune_hz))) <= 6.0


@needs_samples
def test_pools_skip_clipped_and_mode_swapped_takes():
    for cls in {c for layers in ts.STROKE_LAYERS.values() for c, _ in layers}:
        pool = ts.take_pool(cls)
        assert len(pool) >= ts.ROUND_ROBIN
        assert all(ts.take_info(cls, t)["ok"] for t in pool)
        assert all(ts.take_info(cls, t)["clipped"] <= ts.CLIP_LIMIT for t in pool)
        # one recording session per pool
        assert any(set(pool) <= set(g) for g in ts.sessions(cls))


@needs_samples
def test_velocity_bands_go_soft_to_hard():
    # the recorded loudness and strike transient of the bands rise with
    # velocity (before: na's bands measured -24.1, -22.1, -22.2 dB)
    for cls in ("Na", "N", "Di", "Ge", "Ka", "Da", "Dh"):
        pool = ts.take_pool(cls)
        bands = [ts.band_takes(pool, v) for v in (0.1, 0.5, 0.95)]
        for key in ("loud_db", "attack_db"):
            lv = [np.mean([ts.take_info(cls, t)[key] for t in b]) for b in bands]
            assert lv[0] < lv[1] < lv[2], (cls, key)


@needs_samples
@pytest.mark.parametrize("stroke", TABLA)
def test_hit_loudness_rises_with_velocity(stroke):
    # what a hit plays (velocity * voice, as sf2_render scales it): the RMS
    # of its first 50 ms, averaged over the round robin, rises at every
    # velocity step, also across band boundaries (before: tin fell 1 dB)
    hit = []
    for v in np.linspace(0.05, 1.0, 20):
        voices = [ts.stroke_voice(stroke, 44100, 220.0, k, velocity=v) for k in range(3)]
        hit.append(np.mean([20 * np.log10(v * np.sqrt(np.mean(x[:2205] ** 2))) for x in voices]))
    assert np.all(np.diff(hit) > 0.0)


@needs_samples
@pytest.mark.parametrize("stroke", ["dha", "dhin"])
def test_timbre_does_not_jump_between_tunes(stroke):
    # one session at every tune: before, the pool switched sessions at
    # 291-292 Hz and dhin's spectral centroid (first 100 ms) jumped 59 %.
    # Now it moves smoothly, at most 0.9 % per Hz over 284-299 Hz (dhin
    # plays Dh takes 01-05, ringing at 287 Hz)
    def centroid(hz):
        c = []
        for v in (0.1, 0.5, 0.95):
            for k in range(ts.ROUND_ROBIN):
                x = ts.stroke_voice(stroke, 44100, hz, k, velocity=v)[:4410]
                p = np.abs(np.fft.rfft(x, 1 << 14)) ** 2
                c.append((p * np.fft.rfftfreq(1 << 14, 1 / 44100)).sum() / p.sum())
        return np.mean(c)
    assert centroid(292.0) / centroid(291.0) == pytest.approx(1.0, abs=0.015)


@needs_samples
@pytest.mark.parametrize("stroke", TABLA)
@pytest.mark.parametrize("tune_hz", [220.0, 261.63, 440.0])
def test_decay_stays_near_the_recording(stroke, tune_hz):
    # up to 7.5 semitones of tape-speed shift scale the decay by 1 / ratio;
    # fix_decay maps it back to the decay the take would have shifted by
    # at most DECAY_SHIFT_ST (the expected value below). The recording is
    # measured with its ring continued (extend_tail) as the voice is, so
    # the fit spans the same 40 dB. Hard band, mean over the round robin:
    # 0.946-1.017 of expected at these tunes (before: tin at A3 0.77 of the recording;
    # this test allowed 0.88-1.10 of the recording)
    cls = ts.STROKE_LAYERS[stroke][0][0]
    takes = ts.band_takes(ts.take_pool(cls), 1.0)

    def expected(t):
        y = ts.trim(*ts.read_take(ts.take_path(cls, t)), fade=False)
        rec = ts.decay_time(ts.extend_tail(y / np.max(np.abs(y)), 44100), 44100)
        st = np.clip(12 * np.log2(ts.shift_ratio(cls, t, tune_hz)),
                     -ts.DECAY_SHIFT_ST, ts.DECAY_SHIFT_ST)
        return rec / 2 ** (st / 12)
    ratio = np.mean([ts.decay_time(ts.stroke_voice(stroke, 44100, tune_hz, k), 44100)
                     / expected(t) for k, t in enumerate(takes)])
    assert 0.92 < ratio < 1.04


@needs_samples
@pytest.mark.parametrize("cls", ["Ka", "Na"])
def test_continued_ring_joins_the_recording_without_a_step(cls):
    # power of the 30 ms after the junction vs the 30 ms ahead of the
    # crossfade, corrected by the recording's own slope over its last
    # 100 ms. Ka's and Na's tails are 35-80 % noise-like; with partials
    # only they stepped down 2.6-5.2 dB (Ka, mean 3.7) and 1.5-3.5 dB (Na).
    # The metric itself scatters about 3.5 dB on Ka's recorded tails
    rate = 44100
    m, xf = int(0.03 * rate), int(0.01 * rate)
    steps = []
    for t in ts.take_pool(cls):
        y = ts.trim(*ts.read_take(ts.take_path(cls, t)), fade=False)
        y = y / np.max(np.abs(y))
        n = len(y)
        i = np.arange(n - min(int(0.1 * rate), n // 3), n)
        slope = np.polyfit(i / rate, ts.envelope_db(y, rate)[i], 1)[0]
        out = ts.extend_tail(y, rate)
        if len(out) >= n + m:
            steps.append(_power_db(out[n:n + m]) - _power_db(y[n - xf - m:n - xf]) - slope * (m + xf) / rate)
    assert steps
    assert abs(np.mean(steps)) < 1.5
    assert max(abs(s) for s in steps) < 3.5


@needs_samples
@pytest.mark.parametrize("stroke", ["tin", "ge", "ka"])
@pytest.mark.parametrize("tune_hz", [220.0, 440.0])
def test_voice_ends_at_the_tail_floor(stroke, tune_hz):
    # the ring is continued deep enough for any shift and then cut where it
    # reaches TAIL_FLOOR_DB (before: at A4 voices were cut 33-44 dB down;
    # at A3 they ran up to 0.85 s past -60 dB, 3.95 s long)
    rate = 44100
    for k in range(ts.ROUND_ROBIN):
        v = ts.stroke_voice(stroke, rate, tune_hz, k)
        e = ts.envelope_db(v, rate)
        assert e[-int(0.02 * rate)] - e.max() == pytest.approx(ts.TAIL_FLOOR_DB, abs=4.0)
        assert len(v) / rate < 1.1 * ts.TAIL_MAX_SEC


@needs_samples
def test_take_order_and_voices_are_deterministic():
    order = ts.take_order("Na")
    assert sorted(order) == list(ts.TAKES)
    ts._order_cache.clear()
    ts._voice_cache.clear()
    assert ts.take_order("Na") == order
    a = ts.stroke_voice("dha", 48000, 300.0, 1, velocity=0.4).copy()
    ts._voice_cache.clear()
    ts._pool_cache.clear()
    ts._info_cache.clear()
    assert np.array_equal(a, ts.stroke_voice("dha", 48000, 300.0, 1, velocity=0.4))


@needs_samples
def test_round_robin_cycles_takes():
    for velocity in (0.2, 0.9):
        v = [ts.stroke_voice("na", 44100, None, k, velocity=velocity)
             for k in range(ts.ROUND_ROBIN + 1)]
        assert not np.array_equal(v[0], v[1])
        assert np.array_equal(v[0], v[ts.ROUND_ROBIN])
    assert not np.array_equal(ts.stroke_voice("na", 44100, None, 0, velocity=0.2),
                              ts.stroke_voice("na", 44100, None, 0, velocity=0.9))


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


def test_sf2_gm_drum_level_is_linear_in_midi_velocity():
    # the GM hand drum a sampled stroke replaces plays at MIDI velocity / 127
    # of its full level (tinysoundfont applies no SF2 velocity curve to these
    # one-layer drums), so sampled hits scale by _midi_velocity(v) / 127 too
    sf2 = _sf2_or_skip()
    result = _compile("tempo 60\ninstrument t = kit tune D4\npattern p {\n"
                      "  hit na : 2 @ 1.0\n  hit na : 2 @ 0.5\n}\nplay t p\n")
    out = sf2.render_sf2(result, tabla_samples_on=False).astype(np.float64)
    rms = lambda seg: np.sqrt(np.mean(seg ** 2))
    ratio = rms(out[2 * 44100:2 * 44100 + 17640]) / rms(out[:17640])
    assert ratio == pytest.approx(sf2._midi_velocity(0.5) / 127, rel=0.01)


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


MRIDANGAM_SRC = """tempo 100
instrument m = kit tune D4
pattern p {
  hit thom : 1/2 @ 1.0
  hit nam : 1/2 @ 0.8
  hit dheem : 1/2 @ 0.9
  hit chapu : 1/4 @ 0.7
  hit tha : 1/4 @ 0.6
}
play m p repeat 2
"""


def test_sf2_mridangam_plays_synth_voices(monkeypatch):
    sf2 = _sf2_or_skip()
    result = _compile(MRIDANGAM_SRC)
    on = sf2.render_sf2(result)
    assert np.array_equal(on, sf2.render_sf2(result))
    off = sf2.render_sf2(result, mridangam_synth_on=False)
    assert on.shape == off.shape and not np.array_equal(on, off)
    monkeypatch.setenv(sf2.ENV_MRIDANGAM, "0")
    assert np.array_equal(sf2.render_sf2(result), off)


def test_sf2_mridangam_voice_is_the_synth_voice():
    # one nam at full velocity and gain, no other sound: the stem is the
    # synth backend's voice * MRIDANGAM_LEVEL, panned centre, normalized
    sf2 = _sf2_or_skip()
    import reference
    result = _compile("tempo 120\ninstrument m = kit tune D4\n"
                      "pattern p {\n  hit nam : 1 @ 1.0\n}\nplay m p\n")
    out = sf2.render_sf2(result)
    assert result.instrument_info is not None   # SemanticResult.__post_init__ fills it
    v = reference.kit_voice("nam", reference.SAMPLE_RATE, result.instrument_info["m"].tune_hz)
    left = out[:len(v), 0].astype(np.float64)
    assert np.corrcoef(left, v)[0, 1] > 0.9999
    assert np.array_equal(out[:, 0], out[:, 1])


def test_sf2_thom_keeps_its_gm_note():
    sf2 = _sf2_or_skip()
    assert "thom" not in sf2.MRIDANGAM_SYNTH
    result = _compile("tempo 120\ninstrument m = kit\npattern p {\n  hit thom : 1\n}\nplay m p\n")
    assert np.array_equal(sf2.render_sf2(result, mridangam_synth_on=True),
                          sf2.render_sf2(result, mridangam_synth_on=False))


@needs_samples
def test_sf2_non_tabla_program_is_unchanged():
    sf2 = _sf2_or_skip()
    result = _compile("tempo 120\ninstrument k = kit\ninstrument m = kit\n"
                      "pattern p {\n  hit kick : 1\n  hit snare : 1\n}\n"
                      "pattern q {\n  hit nam : 1\n  hit thom : 1\n}\n"
                      "play k p\nplay m q\n")
    assert np.array_equal(sf2.render_sf2(result, tabla_samples_on=True),
                          sf2.render_sf2(result, tabla_samples_on=False))


def _band_db(x, rate, lo, hi):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1.0 / rate)
    return 20 * np.log10(np.sqrt(np.sum(spec[(f > lo) & (f < hi)] ** 2)) + 1e-12)


def test_choke_damps_only_the_bayan_part():
    # a 100 Hz "bayan" ring under a 300 Hz "dayan" ring, choked at 0.3 s:
    # the bayan ring falls at CHOKE_DB_PER_SEC, the dayan ring is kept, and
    # nothing before the choke changes
    rate = 44100
    t = np.arange(int(1.0 * rate)) / rate
    bayan, dayan = 0.5 * np.sin(2 * np.pi * 100.0 * t), 0.5 * np.sin(2 * np.pi * 300.0 * t)
    start = int(0.3 * rate)
    out = ts.choke(bayan + dayan, start, rate, "low", 300.0)
    assert np.array_equal(out[:start], (bayan + dayan)[:start])
    late = slice(int(0.6 * rate), int(0.9 * rate))           # 0.3 s after: -105 dB
    assert _band_db(out[late], rate, 80, 120) - _band_db(bayan[late], rate, 80, 120) < -50
    assert _band_db(out[late], rate, 280, 320) == pytest.approx(
        _band_db(dayan[late], rate, 280, 320), abs=0.1)


def test_choke_reaches_bayan_partials_up_to_the_dayan_ring():
    # at an A4 kit a 290 Hz bayan partial sits under the 440 Hz ring: the
    # edge (0.8 x tune, a third of an octave wide) chokes it fully and keeps
    # the ring (the old 200 Hz cap left it ringing)
    rate = 44100
    assert ts.choke_cutoff(440.0) * 2.0 ** (1.0 / 6.0) < 440.0 * 0.95
    t = np.arange(int(1.0 * rate)) / rate
    bayan, dayan = 0.5 * np.sin(2 * np.pi * 290.0 * t), 0.5 * np.sin(2 * np.pi * 440.0 * t)
    out = ts.choke(bayan + dayan, int(0.3 * rate), rate, "low", 440.0)
    late = slice(int(0.6 * rate), int(0.9 * rate))
    assert _band_db(out[late], rate, 270, 310) - _band_db(bayan[late], rate, 270, 310) < -40
    assert _band_db(out[late], rate, 420, 460) == pytest.approx(
        _band_db(dayan[late], rate, 420, 460), abs=0.1)


def test_choke_of_a_whole_voice_has_no_step():
    rate = 44100
    t = np.arange(int(0.5 * rate)) / rate
    v = np.sin(2 * np.pi * 120.0 * t) * np.exp(-t / 0.4)
    start = int(0.1 * rate)
    out = ts.choke(v, start, rate, "all", 293.66)
    assert np.array_equal(out[:start], v[:start])
    # no click: the largest sample-to-sample jump stays that of the ring
    assert np.max(np.abs(np.diff(out))) <= np.max(np.abs(np.diff(v))) + 1e-12
    # 57 ms after the choke the ring stands 20 dB lower than unchoked
    i = start + int(0.057 * rate)
    i += int(np.argmax(np.abs(v[i:i + 400])))
    assert 20 * np.log10(out[i] / v[i]) == pytest.approx(
        -ts.CHOKE_DB_PER_SEC * (i - start) / rate, abs=0.01)
    assert ts.CHOKE_DB_PER_SEC * 0.057 == pytest.approx(20.0)
    assert ts.choke(v, len(v), rate, "all", 293.66).tolist() == v.tolist()


@needs_samples
@pytest.mark.parametrize("first, choked", [("ge", True), ("dhin", True), ("tin", False),
                                           ("na", False)])
def test_sf2_ka_chokes_the_bayan_ring_only(monkeypatch, first, choked):
    # ka (a closed bayan stroke) after an open bayan stroke damps its ring;
    # after a dayan-only stroke it changes nothing
    sf2 = _sf2_or_skip()
    result = _compile(f"tempo 120\ninstrument t = kit\npattern p {{\n"
                      f"  hit {first} : 1/2\n  hit ka : 2\n}}\nplay t p\n")
    on = sf2.render_sf2(result)[:, 0].astype(np.float64)
    monkeypatch.setattr(ts, "CHOKING_STROKES", frozenset())
    off = sf2.render_sf2(result)[:, 0].astype(np.float64)
    ka = int(0.25 * 44100)
    # the render is peak-normalized, so the two may differ by one scale
    on *= np.dot(on[:ka], off[:ka]) / np.dot(on[:ka], on[:ka])
    assert np.allclose(on[:ka], off[:ka], rtol=0, atol=1e-5 * np.max(np.abs(off)))
    late = slice(ka + int(0.15 * 44100), ka + int(0.6 * 44100))
    drop = _band_db(on[late], 44100, 40, 180) - _band_db(off[late], 44100, 40, 180)
    if choked:
        assert drop < -10.0
    else:
        assert np.array_equal(on, off)
