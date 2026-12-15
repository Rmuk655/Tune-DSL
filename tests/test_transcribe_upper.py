"""Upper-band lead pass in transcribe_poly: the FFT high-pass, the
lead_only candidates (upper_band_candidates, quantize, split_voices,
upper_split), the onset-only basic-pitch decode and the salience level
scaling (_level_scores). The detector is replaced by hand-built notes,
so the tests need no audio model."""
import os
import sys
from fractions import Fraction as F

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np

import transcribe_poly as tp

SR = tp.ANALYSIS_SR


def _sine(hz, sec=1.0):
    t = np.arange(int(SR * sec)) / SR
    return np.sin(2 * np.pi * hz * t).astype(np.float32)


def _rms(y):
    return float(np.sqrt(np.mean(y[2000:-2000] ** 2)))


def test_highpass_keeps_the_lead_and_cuts_the_band_under_it():
    low, high = _sine(130.8), _sine(1046.5)           # C3 under, C6 lead
    out_low = tp.highpass(low, SR, 600.0)
    out_high = tp.highpass(high, SR, 600.0)
    assert _rms(out_low) < 0.01 * _rms(low)
    assert abs(_rms(out_high) / _rms(high) - 1.0) < 0.02
    assert out_high.dtype == np.float32 and len(out_high) == len(high)


def _q(start, dur, midi, vel, voice="chords", lead_only=False):
    return tp.QNote(F(start), F(dur), midi, vel, voice, lead_only)


def test_split_voices_keeps_a_lead_only_note_only_on_the_melody():
    # the lead C6-D6-E6, its middle note found only by the upper pass;
    # a lead_only partial under a chord stays out of the output
    notes = [_q(0, 1, 84, 0.8), _q(1, 1, 86, 0.6, lead_only=True), _q(2, 1, 88, 0.8),
             _q(0, 1, 60, 0.9), _q(0, 1, 72, 0.3, lead_only=True)]
    out = tp.split_voices(notes, bass=False)
    assert sorted(q.midi for q in out if q.voice == "melody") == [84, 86, 88]
    assert 72 not in [q.midi for q in out]
    assert 60 in [q.midi for q in out]


def _beats(n=16, bpm=120.0):
    return np.arange(n) * 60.0 / bpm


def test_quantize_lead_only_notes_do_not_vote_for_triplets():
    bt = _beats()
    main = [tp.RawNote(1.0, 1.4, 72, 0.8), tp.RawNote(1.5, 1.9, 74, 0.8)]
    # an upper-band onset a third of a beat in would make beat 2 a triplet beat
    extra = [tp.RawNote(1.0 + 0.5 / 3, 1.4, 84, 0.6, lead_only=True)]
    _notes, trip = tp.quantize(main + extra, bt, 4, "auto")
    assert not trip
    notes, _ = tp.quantize(main + [tp.RawNote(1.0 + 0.5 / 3, 1.4, 84, 0.6)], bt, 4, "auto")
    by = {q.midi: q for q in notes}
    assert not by[72].lead_only and not by[84].lead_only
    q84 = [q for q in tp.quantize(main + extra, bt, 4, "auto")[0] if q.midi == 84][0]
    assert q84.lead_only


def test_quantize_merge_with_a_first_pass_note_clears_lead_only():
    bt = _beats()
    notes, _ = tp.quantize([tp.RawNote(1.0, 1.5, 84, 0.8),
                            tp.RawNote(1.01, 1.4, 84, 0.6, lead_only=True)], bt, 4)
    assert len(notes) == 1 and not notes[0].lead_only


def test_upper_band_candidates_filters_and_flags(monkeypatch):
    seen = {}

    def fake_detect(y, sr, onset_notes_only=False, frame_thresh=0.3):
        seen["onset_only"] = onset_notes_only
        seen["frame"] = frame_thresh
        return [tp.RawNote(0.0, 0.4, 84, 0.5),     # the first pass has it
                tp.RawNote(0.2, 0.3, 79, 0.5),     # inside a held first-pass G5
                tp.RawNote(0.5, 0.9, 86, 0.5),     # new: kept
                tp.RawNote(0.5, 0.9, 60, 0.5)]     # under the lead's register

    def fake_highpass(y, sr, fc, order=tp.UPPER_BAND_ORDER):
        seen["fc"] = fc
        return y
    monkeypatch.setattr(tp, "detect_basic_pitch", fake_detect)
    monkeypatch.setattr(tp, "highpass", fake_highpass)
    raw = [tp.RawNote(0.02, 0.4, 84, 0.6), tp.RawNote(0.0, 1.0, 79, 0.6)]
    out = tp.upper_band_candidates(np.zeros(SR, np.float32), SR, "basic-pitch", raw, 79)
    assert [(r.midi, r.lead_only) for r in out] == [(86, True)]
    assert seen["onset_only"] and seen["frame"] == tp.UPPER_BAND_FRAME
    corner = 440.0 * 2 ** ((79 - tp.UPPER_BAND_BELOW - 69) / 12)
    assert abs(seen["fc"] - corner) < 1e-6


def _lead_line():
    """First-pass notes: a C6 lead on every beat but beat 2, with a C4
    accompaniment note under each beat."""
    raw = []
    for i in range(8):
        t = i * 0.5
        if i != 2:
            raw.append(tp.RawNote(t, t + 0.45, 84 if i % 2 == 0 else 83, 0.7))
        raw.append(tp.RawNote(t, t + 0.45, 60, 0.9))
    return raw


def test_upper_split_adds_the_missing_lead_note(monkeypatch):
    calls = []

    def fake_candidates(y, sr, method, raw, low_midi):
        calls.append(low_midi)
        return [tp.RawNote(1.0, 1.45, 86, 0.5, lead_only=True),
                tp.RawNote(1.5, 1.95, 96, 0.2, lead_only=True)]   # a stray partial
    monkeypatch.setattr(tp, "upper_band_candidates", fake_candidates)
    bt = _beats()
    notes, _ = tp.upper_split(_lead_line(), bt, 4, "off", bass=False,
                              upper=(np.zeros(SR, np.float32), SR, "basic-pitch"))
    assert calls == [83]
    mel = [(q.start, q.midi) for q in notes if q.voice == "melody"]
    assert (F(2), 86) in mel
    # the lead_only notes the path did not take are gone
    assert all(q.voice == "melody" for q in notes if q.lead_only)


def test_upper_split_skips_a_low_lead_and_the_switch(monkeypatch):
    calls = []
    monkeypatch.setattr(tp, "upper_band_candidates",
                        lambda *a: calls.append(a) or [])
    bt = _beats()
    up = (np.zeros(SR, np.float32), SR, "basic-pitch")
    low = [tp.RawNote(i * 0.5, i * 0.5 + 0.45, 60 + (i % 3), 0.7) for i in range(8)]
    tp.upper_split(low, bt, 4, "off", bass=False, upper=up)
    assert calls == []                      # lead under UPPER_BAND_MIN_MIDI + BELOW
    monkeypatch.setattr(tp, "UPPER_BAND", False)
    tp.upper_split(_lead_line(), bt, 4, "off", bass=False, upper=up)
    assert calls == []
    monkeypatch.setattr(tp, "UPPER_BAND", True)
    tp.upper_split(_lead_line(), bt, 4, "off", bass=False, upper=None)
    assert calls == []


def test_bp_decode_without_melodia_keeps_onset_notes_only():
    n = 60
    frames = np.zeros((n, 88))
    onsets = np.zeros((n, 88))
    frames[5:30, 40] = 0.8          # a note with an onset peak
    onsets[5, 40] = 0.9
    # activation that rises slowly (no onset peak, none inferred) and holds
    frames[35:51, 50] = np.linspace(0.05, 0.8, 16)
    frames[51:58, 50] = 0.8
    with_m = tp._bp_decode(frames, onsets, min_note_len=3)
    without = tp._bp_decode(frames, onsets, min_note_len=3, melodia=False)
    assert sorted(e[2] for e in with_m) == [40 + 21, 50 + 21]
    assert [e[2] for e in without] == [40 + 21]


def test_level_scores_scales_only_faint_songs(monkeypatch):
    cands = [_q(i, 1, 76, 0.5) for i in range(10)]
    faint = {id(q): 0.02 + 0.01 * i for i, q in enumerate(cands)}
    out = tp._level_scores(dict(faint), cands)
    gain = out[id(cands[0])] / faint[id(cands[0])]
    assert gain > 1.0 and all(v <= 1.0 for v in out.values())
    # order is kept
    assert sorted(out, key=out.__getitem__) == sorted(faint, key=faint.__getitem__)
    loud = {id(q): 0.7 + 0.03 * i for i, q in enumerate(cands)}
    assert tp._level_scores(dict(loud), cands) == loud
    monkeypatch.setattr(tp, "SAL_LEVEL", False)
    assert tp._level_scores(dict(faint), cands) == faint


def test_rank_weight_lets_a_heard_lead_under_a_faint_partial_win():
    # the lead E5 G5 E5, a partial C6 the model does not hear above the
    # middle note (a chord tone's upper partial, not the lead's)
    lead = [_q(0, 1, 76, 0.6), _q(1, 1, 79, 0.5), _q(2, 1, 76, 0.6)]
    partial = _q(1, 1, 84, 0.7)
    notes = lead + [partial]
    score = {id(q): 0.4 for q in lead}
    score[id(partial)] = 0.02
    assert tp._rank_weight(partial, lead[1], score) < 0.5
    assert tp._rank_weight(partial, lead[1], None) == 1.0
    assert tp._rank_weight(lead[1], partial, score) == 1.0     # never more than 1
    assert [q.midi for q in tp.lead_path(notes, score=score)] == [76, 79, 76]
