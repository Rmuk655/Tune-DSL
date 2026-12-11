"""
Tune DSL -- transcription accuracy metrics (numpy only).

Note-level scoring follows mir_eval.transcription's onset-only mode:
precision_recall_f1_overlap(..., offset_ratio=None, onset_tolerance=0.05)
with exact (semitone) pitch. A reference and an estimated note match
when their MIDI pitches are equal and their onsets differ by at most
onset_tol seconds; each note matches at most once.

Matching is done per pitch: both onset lists are sorted and a greedy
two-pointer pass pairs them. For one pitch with a symmetric tolerance
window this greedy pass is a maximum matching (intervals on a line), so
the counts equal mir_eval's bipartite matching. tests/test_transcribe_eval.py
cross-checks this against mir_eval when it is installed.

Ground truth comes straight from the compiler: SemanticResult.tracks
events (start_sec, midi_note), pitched events only -- rests, drum hits
and noise-waveform instruments are excluded, and a unison doubling
(same pitch, same onset, two instruments) counts as one note.
"""

import math
from collections import defaultdict

import numpy as np


def match_notes(ref, est, onset_tol: float = 0.05):
    """ref, est: lists of (onset_s, midi). Returns a list of
    (ref_index, est_index) pairs."""
    by_pitch_r, by_pitch_e = defaultdict(list), defaultdict(list)
    for i, (t, m) in enumerate(ref):
        by_pitch_r[int(m)].append((float(t), i))
    for j, (t, m) in enumerate(est):
        by_pitch_e[int(m)].append((float(t), j))
    pairs = []
    eps = 5e-8   # mir_eval rounds onset distances to 7 decimals before its <= check
    for m, rs in by_pitch_r.items():
        es = by_pitch_e.get(m)
        if not es:
            continue
        rs.sort()
        es.sort()
        i = j = 0
        while i < len(rs) and j < len(es):
            d = rs[i][0] - es[j][0]
            if abs(d) <= onset_tol + eps:
                pairs.append((rs[i][1], es[j][1]))
                i += 1
                j += 1
            elif d > 0:
                j += 1       # estimate too early to match this or any later ref
            else:
                i += 1
    return pairs


def prf(ref, est, onset_tol: float = 0.05):
    """(precision, recall, F1) of est against ref, onset-only, exact pitch.
    Empty-list conventions follow mir_eval: 0.0 when either side is empty."""
    if not ref or not est:
        return 0.0, 0.0, 0.0
    n = len(match_notes(ref, est, onset_tol))
    p, r = n / len(est), n / len(ref)
    f = 0.0 if n == 0 else 2 * p * r / (p + r)
    return p, r, f


def tempo_error(ref_bpm: float, est_bpm: float):
    """(relative error, octave_error). octave_error is True when the
    estimate is off by more than 4% but within 4% of 2x, 1/2x, 3x or 1/3x
    the reference -- the classic metrical-level confusion."""
    rel = abs(float(est_bpm) - ref_bpm) / ref_bpm
    octave = rel > 0.04 and any(abs(est_bpm - ref_bpm * k) / (ref_bpm * k) <= 0.04
                                for k in (2.0, 0.5, 3.0, 1.0 / 3.0))
    return float(rel), bool(octave)


def ground_truth(result, instruments=None):
    """[(onset_s, midi)] of the pitched notes in a SemanticResult's tracks.
    instruments: optional set of instrument names to keep (stems)."""
    notes = []
    for track in result.tracks:
        if instruments is not None and track.instrument not in instruments:
            continue
        for ev in track.events:
            if ev.freq_hz is None or getattr(ev, "drum", None) is not None:
                continue
            if ev.waveform in ("noise", "kit") or ev.velocity <= 0:
                continue
            notes.append((float(ev.start_sec), int(ev.midi_note)))
    # a unison doubling (two instruments starting the same pitch together)
    # is one note in the audio: count it once
    out = []
    for t, m in sorted(notes):
        if not any(m == m2 and t - t2 < 1e-3 for t2, m2 in out[-8:]):
            out.append((t, m))
    return out


# Drum pieces scored as one class: the transcriber tells kick, snare,
# hihat, openhat and crash apart; the rest fall into the nearest of those.
DRUM_CLASS = {
    "kick": "kick", "lowtom": "kick", "midtom": "kick",
    "snare": "snare", "rim": "snare", "clap": "snare", "hitom": "snare",
    "hihat": "hihat", "pedalhat": "hihat", "shaker": "hihat", "tambourine": "hihat",
    "cowbell": "hihat",
    "openhat": "openhat",
    "crash": "crash", "ride": "crash",
}
_CLASS_ID = {c: i for i, c in enumerate(dict.fromkeys(DRUM_CLASS.values()))}


def drum_ground_truth(result):
    """[(onset_s, piece)] of the drum hits in a SemanticResult's tracks
    (velocity > 0); one entry per piece per onset."""
    hits = set()
    for track in result.tracks:
        for ev in track.events:
            if getattr(ev, "drum", None) is None or ev.velocity <= 0:
                continue
            hits.add((round(float(ev.start_sec), 6), ev.drum))
    return sorted(hits)


def drum_prf(ref, est, onset_tol: float = 0.05, classes: bool = True):
    """(precision, recall, F1) of drum hits: onset within onset_tol and
    the same class (DRUM_CLASS); with classes=False, any piece matches.
    ref, est: [(onset_s, piece)]."""
    def key(piece):
        return _CLASS_ID[DRUM_CLASS.get(piece, "hihat")] if classes else 0
    return prf([(t, key(p)) for t, p in ref], [(t, key(p)) for t, p in est], onset_tol)


def triplet_beats(result, instruments=None):
    """Beats (ints) of the ground truth that hold an onset on a triplet
    position (1/3 or 2/3 of the beat)."""
    beats = set()
    for track in result.tracks:
        if instruments is not None and track.instrument not in instruments:
            continue
        for ev in track.events:
            if ev.freq_hz is None:
                continue
            frac = ev.start_beat - math.floor(ev.start_beat + 1e-6)
            if min(abs(frac - 1 / 3), abs(frac - 2 / 3)) < 1e-3:
                beats.add(int(math.floor(ev.start_beat + 1e-6)))
    return beats


def summarize(rows):
    """Mean F1 over rows (dicts with an 'f1' key), ignoring None."""
    vals = [r["f1"] for r in rows if r.get("f1") is not None]
    return float(np.mean(vals)) if vals else None
