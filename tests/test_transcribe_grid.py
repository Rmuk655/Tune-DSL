"""Beat grid, mono segment merging and drum onset checks for the audio
transcriber: STEADY_SHORT, CONST_GRID_TIES, MONO_MERGE, DRUM_KICK_LOW,
DRUM_KICK_ONSET, DRUM_HAT_THRESH and CQT_MAX_MIDI."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

import transcribe_poly as tp

SR = tp.ANALYSIS_SR
FPS = tp.ONSET_FPS


def _pulse(bpm, sec, width=0):
    env = np.zeros(int(FPS * sec))
    for t in np.arange(0, len(env) - 1, 60.0 / bpm * FPS):
        i = int(round(t))
        env[max(0, i - width):i + width + 1] = 1.0
    return env


def test_steady_tempo_on_a_short_clip(monkeypatch):
    # a 20 s clip is under two STEADY_WIN_SEC windows: without the short
    # window it never gets the steady grid
    env = _pulse(100, 20.0, width=2)
    monkeypatch.setattr(tp, "STEADY_SHORT", True)
    assert tp._steady_tempo(env, 100.0)
    monkeypatch.setattr(tp, "STEADY_SHORT", False)
    assert not tp._steady_tempo(env, 100.0)


def test_short_clip_with_a_tempo_change_is_not_steady(monkeypatch):
    # 100 bpm, then 75 (a 4/3 ratio, which also fits a dotted-accent
    # polyrhythm): the 75 half has nothing at the 100 bpm period
    env = np.concatenate([_pulse(100, 10.0, width=2), _pulse(75, 10.0, width=2)])
    monkeypatch.setattr(tp, "STEADY_SHORT", True)
    assert not tp._steady_tempo(env, 100.0)


def test_constant_grid_takes_the_middle_of_tied_tempos(monkeypatch):
    # beat strength reads the envelope peak within a frame either side, so
    # a 3-frame wide pulse ties a band of tempos; the middle one is 100
    env = _pulse(100, 24.0, width=1)
    tracked = np.arange(0, len(env) - 1, 60.0 / 100 * FPS)
    monkeypatch.setattr(tp, "CONST_GRID_TIES", True)
    frames = tp._constant_grid(env, 100.0, tracked)
    assert frames is not None
    bpm = 60.0 * FPS / np.diff(frames).mean()
    assert abs(bpm / 100.0 - 1) < 0.0006, bpm
    monkeypatch.setattr(tp, "CONST_GRID_TIES", False)
    frames = tp._constant_grid(env, 100.0, tracked)
    assert frames is not None
    assert abs(60.0 * FPS / np.diff(frames).mean() / 100.0 - 1) > 0.001


def _tone(sec, trem=0.0, f=440.0):
    t = np.arange(int(sec * SR)) / SR
    return np.sin(2 * np.pi * f * t) * (1.0 - trem * (0.5 + 0.5 * np.cos(2 * np.pi * 5 * t)))


def test_merge_mono_splits_joins_tremolo_pulses_only(monkeypatch):
    monkeypatch.setattr(tp, "MONO_MERGE", True)
    # a held note with 5 Hz tremolo, split on every pulse (200 ms)
    y = _tone(2.0, trem=0.3)
    notes = [tp.RawNote(0.2 * k, 0.2 * (k + 1), 69, 0.5) for k in range(10)]
    out = tp._merge_mono_splits(y, SR, notes)
    assert len(out) == 1 and out[0].offset == 2.0
    # re-played notes 250 ms apart with a silent gap: kept
    y = np.concatenate([np.concatenate([_tone(0.22), np.zeros(int(0.03 * SR))]) for _ in range(4)])
    notes = [tp.RawNote(0.25 * k, 0.25 * k + 0.22, 69, 0.5) for k in range(4)]
    assert len(tp._merge_mono_splits(y, SR, notes)) == 4
    # same pitch 400 ms apart with no dip (a decaying re-attack): over
    # MONO_MERGE_MAX, kept (a constant level over the split would be one
    # held note: MONO_MERGE_RISE joins that)
    t = np.arange(int(0.4 * SR)) / SR
    y = np.tile(_tone(0.4) * np.exp(-t / 0.12), 4)
    notes = [tp.RawNote(0.4 * k, 0.4 * (k + 1), 69, 0.5) for k in range(4)]
    assert len(tp._merge_mono_splits(y, SR, notes)) == 4
    # different pitches are never merged
    notes = [tp.RawNote(0.2 * k, 0.2 * (k + 1), 69 + k % 2, 0.5) for k in range(4)]
    assert len(tp._merge_mono_splits(_tone(0.8), SR, notes)) == 4


_rng = np.random.default_rng(0)


def _kick():
    # a SoundFont-like kick: a short click, then a body that builds over
    # 50 ms (its activation peaks late)
    t = np.arange(int(0.35 * SR)) / SR
    f = 50 + 90 * np.exp(-t / 0.03)
    body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.15) * np.minimum(1.0, t / 0.05)
    return body + 0.8 * _rng.standard_normal(len(t)) * np.exp(-t / 0.004)


def _snare():
    # noise plus a strong 190 Hz body, which also excites the kick template
    t = np.arange(int(0.25 * SR)) / SR
    return 0.6 * _rng.standard_normal(len(t)) * np.exp(-t / 0.05) \
        + 1.2 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.08)


def _hat(gain):
    t = np.arange(int(0.06 * SR)) / SR
    return gain * np.diff(_rng.standard_normal(len(t)), prepend=0.0) * np.exp(-t / 0.015)


def _kit(hat_gain=0.25):
    y = np.zeros(int(16 * SR))
    kicks, snares, hats = [], [], []
    for b in range(32):
        t0 = 0.5 + b * 0.45
        i = int(t0 * SR)
        if b % 2 == 0:
            y[i:i + int(0.35 * SR)] += _kick()
            kicks.append(t0)
        else:
            y[i:i + int(0.25 * SR)] += _snare()
            snares.append(t0)
        j = int((t0 + 0.225) * SR)
        y[j:j + int(0.06 * SR)] += _hat(hat_gain)
        hats.append(t0 + 0.225)
    return y.astype(np.float32), np.array(kicks), np.array(snares), np.array(hats)


def _kicks(y):
    return np.array([h.onset for h in tp.detect_drums(y, SR) if h.piece == "kick"])


def test_kick_on_a_snare_body_is_dropped(monkeypatch):
    y, kicks, snares, _ = _kit()
    monkeypatch.setattr(tp, "DRUM_KICK_LOW", 0.0)
    off = _kicks(y)
    monkeypatch.setattr(tp, "DRUM_KICK_LOW", 1.0)
    on = _kicks(y)
    on_snare = lambda k: sum(np.abs(snares - t).min() < 0.03 for t in k)
    assert on_snare(off) >= 8 and on_snare(on) == 0
    hit = lambda k: sum(np.abs(k - t).min() < 0.05 for t in kicks) if len(k) else 0
    assert hit(on) == hit(off) >= 8


def test_kick_onset_moves_to_the_click(monkeypatch):
    y, kicks, _, _ = _kit()

    def median_err():
        k = _kicks(y)
        return float(np.median([t - kicks[np.abs(kicks - t).argmin()] for t in k]))

    monkeypatch.setattr(tp, "DRUM_KICK_ONSET", False)
    late = median_err()
    monkeypatch.setattr(tp, "DRUM_KICK_ONSET", True)
    fixed = median_err()
    assert late > 0.02 and abs(fixed) < 0.015, (late, fixed)


def test_quiet_hihats_use_the_lower_threshold(monkeypatch):
    y, _, _, hats = _kit(hat_gain=0.12)

    def recall():
        hh = np.array([h.onset for h in tp.detect_drums(y, SR) if h.piece == "hihat"])
        return np.mean([np.abs(hh - t).min() < 0.03 for t in hats]) if len(hh) else 0.0

    monkeypatch.setattr(tp, "DRUM_HAT_THRESH", tp.DRUM_THRESH)
    base = recall()
    monkeypatch.setattr(tp, "DRUM_HAT_THRESH", 0.2)
    assert recall() > base + 0.3


def test_cqt_drops_notes_above_the_cap(monkeypatch):
    # a distorted guitar's upper partials read as notes at midi 91-105
    t = np.arange(int(1.5 * SR)) / SR
    y = np.sin(2 * np.pi * 440 * 2 ** ((100 - 69) / 12) * t).astype(np.float32)
    monkeypatch.setattr(tp, "CQT_MAX_MIDI", 0)
    assert [n.midi for n in tp.detect_cqt(y, SR)] == [100]
    monkeypatch.setattr(tp, "CQT_MAX_MIDI", 96)
    assert tp.detect_cqt(y, SR) == []
