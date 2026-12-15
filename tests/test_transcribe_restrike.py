"""Re-strike splits and re-onset joins in the basic-pitch path
(transcribe_poly._split_restrikes, _join_reonsets)."""
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np

import transcribe_poly as tp

SR = tp.ANALYSIS_SR


def _hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def _tone(midi, dur, strikes=(), level=0.3):
    """A sine at `midi`; each strike time restarts a decaying envelope."""
    t = np.arange(int(dur * SR)) / SR
    env = np.full_like(t, level * 0.2)
    for s in strikes:
        after = t >= s
        env[after] = np.maximum(env[after], level * np.exp(-(t[after] - s) * 4.0))
    return env * np.sin(2 * np.pi * _hz(midi) * t)


def _rise(e, sec):
    j = int(round(sec * SR / tp._BP_HOP))
    return max(e[k + 1:k + 4].mean() / max(e[k - 4:k - 1].mean(), 1e-12) for k in range(j - 3, j + 4))


def test_pitch_energy_rises_at_a_strike_only():
    y = _tone(60, 2.0, strikes=(0.0, 1.0))
    e = tp._pitch_energy(y, 60)
    assert _rise(e, 1.0) > 3.0
    steady = 0.3 * np.sin(2 * np.pi * _hz(60) * np.arange(2 * SR) / SR)
    assert _rise(tp._pitch_energy(steady, 60), 1.0) < 1.05


def _posteriors(n, onset_marks):
    frames = np.zeros((n, 88))
    onsets = np.zeros((n, 88))
    for midi, frame in onset_marks:
        onsets[frame, midi - tp._BP_MIDI_OFFSET] = 0.8
    return frames, onsets


def test_split_restrike_under_a_higher_note():
    n = int(2.0 * tp._BP_FPS)
    times = tp._bp_frame_times(n + 1)
    k = int(np.argmin(np.abs(times - 1.0)))
    y = _tone(60, 2.0, strikes=(0.0, 1.0)) + _tone(76, 2.0, strikes=(0.0,))
    frames, onsets = _posteriors(n, [(60, k)])
    held = (0, n - 2, 60, 0.5)
    top = (0, n - 2, 76, 0.5)
    out = tp._split_restrikes([held, top], frames, onsets, y, times, 5)
    starts = sorted(a for a, b, m, _ in out if m == 60)
    assert len(starts) == 2 and abs(starts[1] - k) <= 2
    # the same re-strike in the top line (nothing above it) is left alone
    out = tp._split_restrikes([held], frames, onsets, y, times, 5)
    assert len(out) == 1


def test_split_needs_the_onset_peak():
    n = int(2.0 * tp._BP_FPS)
    times = tp._bp_frame_times(n + 1)
    y = _tone(60, 2.0, strikes=(0.0, 1.0)) + _tone(76, 2.0, strikes=(0.0,))
    frames, onsets = _posteriors(n, [])
    out = tp._split_restrikes([(0, n - 2, 60, 0.5), (0, n - 2, 76, 0.5)], frames, onsets, y, times, 5)
    assert len(out) == 2


def test_join_reonset_without_a_rise():
    steady = 0.3 * np.sin(2 * np.pi * _hz(72) * np.arange(2 * SR) / SR)
    parts = [tp.RawNote(0.0, 0.98, 72, 0.5), tp.RawNote(1.0, 2.0, 72, 0.5)]
    out = tp._join_reonsets(parts, steady)
    assert len(out) == 1 and out[0].onset == 0.0 and out[0].offset == 2.0


def test_join_keeps_a_struck_note():
    y = _tone(72, 2.0, strikes=(0.0, 1.0))
    parts = [tp.RawNote(0.0, 0.98, 72, 0.5), tp.RawNote(1.0, 2.0, 72, 0.5)]
    assert len(tp._join_reonsets(parts, y)) == 2


def test_join_leaves_notes_under_the_top_line():
    steady = 0.3 * np.sin(2 * np.pi * _hz(60) * np.arange(2 * SR) / SR)
    parts = [tp.RawNote(0.0, 0.98, 60, 0.5), tp.RawNote(1.0, 2.0, 60, 0.5),
             tp.RawNote(0.0, 2.0, 76, 0.5)]
    assert len(tp._join_reonsets(parts, steady)) == 3


def test_join_is_on_for_the_melody_register_only():
    assert tp.REONSET_JOIN and tp.REONSET_MIN_MIDI == 66
    # a steady top-line note below the floor (a guitar chord tone) keeps its restart
    steady = 0.3 * np.sin(2 * np.pi * _hz(64) * np.arange(2 * SR) / SR)
    parts = [tp.RawNote(0.0, 0.98, 64, 0.5), tp.RawNote(1.0, 2.0, 64, 0.5)]
    assert len(tp._join_reonsets(parts, steady)) == 2
