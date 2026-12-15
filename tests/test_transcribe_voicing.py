"""Voice split and tempo choice in transcribe_poly: the lead-melody path
(lead_path), the octave-below echo filter (_drop_sub_octaves), the
partials-only chord part filter (drop_ghost_chords) and the
beat-tracker check on the tempo (_trackable_tempo). All inputs are
built by hand, so the tests need no audio model."""
import os
import sys
from fractions import Fraction as F

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np

import transcribe_poly as tp


def _q(start, dur, midi, vel, voice="chords"):
    return tp.QNote(F(start), F(dur), midi, vel, voice)


def _lead_with_partials():
    """A lead line (G4 A4 B4 C5) whose upper partial (+19) the model also
    reports, quieter, plus a low accompaniment note under each beat."""
    notes = []
    for i, m in enumerate((67, 69, 71, 72)):
        notes.append(_q(i, 1, m, 0.8))
        notes.append(_q(i, 1, m + 19, 0.4))
        notes.append(_q(i, 1, 57, 0.6))
    return notes


def test_lead_path_takes_the_lead_not_its_partials():
    path = tp.lead_path(_lead_with_partials())
    assert [q.midi for q in path] == [67, 69, 71, 72]


def test_split_voices_melody_follows_the_path(monkeypatch):
    notes = tp.split_voices(_lead_with_partials(), bass=False)
    assert sorted(q.midi for q in notes if q.voice == "melody") == [67, 69, 71, 72]
    # the per-onset skyline takes the partials instead
    monkeypatch.setattr(tp, "MELODY_PATH", False)
    notes = tp.split_voices(_lead_with_partials(), bass=False)
    assert sorted(q.midi for q in notes if q.voice == "melody") == [86, 88, 90, 91]


def test_lead_path_skips_a_note_under_a_held_lead():
    # E5 held 2 beats; a chord tone C4 starts under it one beat later
    notes = [_q(0, 2, 76, 0.8), _q(1, 1, 60, 0.9), _q(2, 1, 77, 0.8)]
    assert [q.midi for q in tp.lead_path(notes)] == [76, 77]


def test_lead_path_avoids_an_octave_excursion():
    # the lead steps E5 D5 E5; a louder chord tone an octave and more
    # below starts with the middle note
    notes = [_q(0, 1, 76, 0.6), _q(1, 1, 74, 0.5), _q(1, 1, 60, 0.9), _q(2, 1, 76, 0.6)]
    assert [q.midi for q in tp.lead_path(notes)] == [76, 74, 76]


def test_lead_path_empty_without_candidates():
    assert tp.lead_path([]) == []
    assert tp.lead_path([_q(0, 1, 40, 1.0)]) == []     # below MELODY_MIN_MIDI


def test_drop_sub_octaves_removes_a_short_echo_only():
    echo = _q(0, 1, 48, 0.8)
    held = _q(0, 4, 60, 0.8)
    doubled_lo, doubled_hi = _q(4, 4, 50, 0.8), _q(4, 4, 62, 0.8)
    quiet_hi = _q(8, 4, 64, 0.4)
    loud_lo = _q(8, 1, 52, 0.8)
    mel_lo = _q(12, 1, 55, 0.8, "melody")
    mel_hi = _q(12, 4, 67, 0.8)
    out = tp._drop_sub_octaves([echo, held, doubled_lo, doubled_hi, quiet_hi, loud_lo,
                                mel_lo, mel_hi])
    assert echo not in out and held in out
    assert doubled_lo in out and doubled_hi in out      # played octave, held alike
    assert loud_lo in out                               # the octave above is much quieter
    assert mel_lo in out                                # only chord notes are dropped


def test_split_voices_drops_sub_octave_echo(monkeypatch):
    notes = [_q(0, 1, 48, 0.8), _q(0, 4, 60, 0.8), _q(0, 4, 64, 0.7), _q(0, 4, 36, 1.0)]
    out = tp.split_voices(list(notes))
    assert 48 not in [q.midi for q in out] and len(out) == 3
    monkeypatch.setattr(tp, "DROP_SUB_OCTAVES", False)
    assert len(tp.split_voices(list(notes))) == 4


def _ghost_part(chord_offsets):
    """A bass line (C2 D2 E2 F2) and a lead line (G4 A4 B4 C5), one note a
    beat, plus a chords note on each beat at chord_offsets[i] over the bass."""
    notes = []
    for i, (b, m) in enumerate(zip((36, 38, 40, 41), (67, 69, 71, 72))):
        notes += [_q(i, 1, b, 0.9, "bass"), _q(i, 1, m, 0.8, "melody"),
                  _q(i, 1, b + chord_offsets[i], 0.4)]
    return notes


def test_drop_ghost_chords_drops_a_part_made_of_partials(monkeypatch):
    out = tp.drop_ghost_chords(_ghost_part((12, 19, 24, 12)))
    assert [q.voice for q in out].count("chords") == 0 and len(out) == 8
    monkeypatch.setattr(tp, "GHOST_CHORDS", False)
    assert len(tp.drop_ghost_chords(_ghost_part((12, 19, 24, 12)))) == 12


def test_drop_ghost_chords_keeps_a_real_chord_part():
    # thirds and sixths over the bass are no partials: the part stays whole
    notes = _ghost_part((16, 21, 15, 12))
    assert tp.drop_ghost_chords(list(notes)) == notes


def test_drop_ghost_chords_keeps_a_power_chord_part():
    # a played power chord (root, fifth, octave) an octave over the bass
    # sits on the bass's 2nd, 3rd and 4th harmonics, but it is played as
    # loud and held as long as the bass: it is not a partial
    notes = []
    for i, (b, m) in enumerate(zip((36, 38, 40, 41), (67, 69, 71, 72))):
        notes += [_q(i, 1, b, 0.9, "bass"), _q(i, 1, m, 0.8, "melody")]
        notes += [_q(i, 1, b + k, 0.8) for k in (12, 19, 24)]
    assert tp.drop_ghost_chords(list(notes)) == notes


def _clicks(bpms, secs, fps=tp.ONSET_FPS):
    """Onset envelope of click tracks: secs[i] seconds at bpms[i]."""
    env, t = [], 0.0
    total = int(sum(secs) * fps)
    env = np.zeros(total)
    for bpm, s in zip(bpms, secs):
        end = t + s
        while t < end - 1e-9:
            env[min(total - 1, int(round(t * fps)))] = 1.0
            t += 60.0 / bpm
        t = end
    return env


def test_off_period_share_is_low_on_a_steady_click_track():
    env = _clicks([100], [20])
    assert tp._off_period_share(env, 100) < tp.TRACK_GOOD


def test_trackable_tempo_swaps_an_unheld_tempo(monkeypatch):
    share = {108.0: 0.34, 72.0: 0.0, 54.0: 0.0}
    monkeypatch.setattr(tp, "_off_period_share", lambda env, b, fps=tp.ONSET_FPS: share[b])
    ranked = [(1.0, 108.0), (0.55, 72.0), (0.2, 54.0)]
    assert tp._trackable_tempo(None, 108.0, ranked) == 72.0
    # an alternative with too little autocorrelation support is not taken
    assert tp._trackable_tempo(None, 108.0, [(1.0, 108.0), (0.2, 54.0)]) == 108.0


def test_trackable_tempo_keeps_the_winner_when_all_drift(monkeypatch):
    # a tempo change makes every candidate drift: the winner stays
    share = {100.0: 0.5, 80.0: 0.5}
    monkeypatch.setattr(tp, "_off_period_share", lambda env, b, fps=tp.ONSET_FPS: share[b])
    assert tp._trackable_tempo(None, 100.0, [(1.0, 100.0), (0.9, 80.0)]) == 100.0
    share[100.0] = 0.1           # held well enough: no swap
    share[80.0] = 0.0
    assert tp._trackable_tempo(None, 100.0, [(1.0, 100.0), (0.9, 80.0)]) == 100.0


def test_estimate_tempo_keeps_a_tempo_change_reading():
    env = _clicks([100, 80], [12, 12])
    est = tp.estimate_tempo(env)
    assert min(abs(est / 100 - 1), abs(est / 80 - 1)) <= 0.03, est
