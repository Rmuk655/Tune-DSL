"""The mono method on a mix (MONO_BANDS), on stems (STEM_PITCH_MONO), the
lowpass helper, the min_hz search limit and the cqt 7th/8th-harmonic
ghost rule, on synthetic tones."""
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import numpy as np
import pytest

import audio_transcribe as at
import transcribe_eval as te
import transcribe_poly as tp

SR = tp.ANALYSIS_SR
BASS = [40, 43, 45, 38]                      # E2 G2 A2 D2, quarters at 120 bpm
LEAD = [64, 67, 69, 71, 72, 71, 69, 67]      # E4 .. C5, eighths


def _hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _tone(midi, dur, kind):
    t = np.arange(int(dur * SR)) / SR
    ph = (t * _hz(midi)) % 1.0
    y = 2 * ph - 1 if kind == "saw" else np.where(ph < 0.5, 1.0, -1.0)
    env = np.minimum(1.0, np.minimum(t / 0.005, (dur - t) / 0.02))
    return (y * np.maximum(env, 0.0)).astype(np.float32)


def _line(notes, dur, kind, reps):
    return np.concatenate([_tone(m, dur, kind) for _ in range(reps) for m in notes])


def _truth(notes, dur, reps):
    return [(i * dur, m) for i, m in enumerate(notes * reps)]


@pytest.fixture(scope="module")
def riff():
    bass = 0.5 * _line(BASS, 0.5, "saw", 4)
    lead = 0.3 * _line(LEAD, 0.25, "square", 4)
    n = min(len(bass), len(lead))
    return bass[:n], lead[:n]


def _f1(truth, raw):
    return te.prf(truth, [(r.onset, r.midi) for r in raw])[2]


def test_lowpass_keeps_low_and_cuts_high():
    t = np.arange(SR) / SR
    low, high = np.sin(2 * np.pi * 100 * t), np.sin(2 * np.pi * 2000 * t)
    out = tp.lowpass((low + high).astype(np.float32), SR, 300.0)
    assert abs(np.std(out) - np.std(low)) < 0.05 * np.std(low)
    assert np.allclose(tp.lowpass(low.astype(np.float32), SR, 300.0), low, atol=0.05)


def test_min_hz_limits_the_period_search():
    t = np.arange(2048) / SR
    frame = np.sin(2 * np.pi * 100 * t)
    f0 = at._detect_pitch_autocorrelation(frame, SR)
    assert f0 is not None and abs(f0 / 100 - 1) < 0.03
    f = at._detect_pitch_autocorrelation(frame, SR, min_hz=150.0)
    assert f is None or f >= 150.0


def test_mono_on_a_mix_reads_bass_and_lead(riff, monkeypatch):
    bass, lead = riff
    mix = bass + lead
    truth_bass, truth_lead = _truth(BASS, 0.5, 4), _truth(LEAD, 0.25, 4)
    raw = tp.detect_mono(mix, SR, bands=True)
    lo = [r for r in raw if r.midi <= tp.BASS_MAX_MIDI + 2]
    hi = [r for r in raw if r.midi > tp.BASS_MAX_MIDI + 2]
    assert _f1(truth_bass, lo) >= 0.9
    assert _f1(truth_lead, hi) >= 0.9
    # without the band split, one f0 per frame: the lead is mostly lost
    monkeypatch.setattr(tp, "MONO_BANDS", False)
    one = tp.detect_mono(mix, SR, bands=True)
    assert _f1(truth_lead, [r for r in one if r.midi > tp.BASS_MAX_MIDI + 2]) < 0.5


def test_mono_bass_band_reads_under_a_low_pad(riff, monkeypatch):
    # a held sine pad at E3 sits inside the bass band (under
    # MONO_BAND_LOW_HZ) and pulls the bass reading off; the second, lower
    # band (MONO_BASS_ALT_HZ) reads the bass notes under C3 again
    roots = [48, 43, 45, 40]                  # C3 G2 A2 E2
    bass = 0.5 * _line(roots, 0.5, "saw", 4)
    _bass, lead = riff
    t = np.arange(len(bass)) / SR
    pad = 0.25 * np.sin(2 * np.pi * _hz(52) * t) + 0.25 * np.sin(2 * np.pi * _hz(59) * t)
    n = min(len(bass), len(lead))
    mix = (bass + pad)[:n] + lead[:n]
    truth = _truth(roots, 0.5, 4)

    def bass_f1():
        raw = tp.detect_mono(mix.astype(np.float32), SR, bands=True)
        return _f1(truth, [r for r in raw if r.midi <= tp.BASS_MAX_MIDI + 2])
    full = bass_f1()
    # the alt band on its own (no own-energy check, no octave hold)
    monkeypatch.setattr(tp, "MONO_BASS_OWN_MIN", 0.0)
    monkeypatch.setattr(tp, "MONO_BASS_OCTAVE_HOLD", False)
    with_alt = bass_f1()
    monkeypatch.setattr(tp, "MONO_BASS_ALT_HZ", 0.0)
    without = bass_f1()
    assert full >= 0.9 and with_alt >= 0.6 and without < 0.4   # 0.97, 0.71, 0.24; E2 under the E3 pad is an octave, left alone


def _kick(dur):
    # a short drum-machine kick: a sine falling from 120 to 45 Hz, 80 ms decay
    t = np.arange(int(dur * SR)) / SR
    f = 45.0 + 75.0 * np.exp(-t / 0.03)
    return (np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.08)).astype(np.float32)


def test_mono_bass_pitch_skips_a_kick_on_the_attack(riff, monkeypatch):
    # a loud kick on every bass attack reads as a low note when the f0 is
    # read from the segment's start; MONO_BASS_PITCH_SKIP reads it after
    # the kick (a kick that rings 150 ms or more still wins: see
    # TRANSCRIPTION.md)
    bass, lead = riff
    kicks = np.concatenate([np.pad(_kick(0.3), (0, int(0.5 * SR) - int(0.3 * SR)))
                            for _ in range(len(BASS) * 4)])
    n = min(len(bass), len(lead), len(kicks))
    mix = (bass[:n] + 2.5 * kicks[:n] + lead[:n]).astype(np.float32)
    truth = _truth(BASS, 0.5, 4)

    def bass_f1():
        raw = tp.detect_mono(mix, SR, bands=True)
        return _f1(truth, [r for r in raw if r.midi <= tp.BASS_MAX_MIDI + 2])
    with_skip = bass_f1()
    monkeypatch.setattr(tp, "MONO_BASS_PITCH_SKIP", 0.0)
    assert with_skip >= 0.6 and bass_f1() < 0.45   # 0.67 and 0.39


def test_mono_stems_reads_other_as_a_mix_without_a_bass_stem(riff):
    # Demucs leaves a synth render all in "other": with no bass stem the
    # mono method reads "other" as a mix and splits the bass band out
    bass, lead = riff
    tr = tp.transcribe_stems({"other": (bass + lead, SR)}, method="mono", tempo_bpm=120,
                             drums=False)
    lo = [r for r in tr.raw_notes if r.midi <= tp.BASS_MAX_MIDI + 2]
    assert _f1(_truth(BASS, 0.5, 4), lo) >= 0.9


def test_mono_bands_leaves_a_lone_melody_alone(riff):
    _bass, lead = riff
    assert tp._mono_bands(lead, SR) is None


def test_mono_stems_reads_each_stem(riff, monkeypatch):
    bass, lead = riff
    stems = {"bass": (bass, SR), "other": (lead, SR)}
    truth_lead = _truth(LEAD, 0.25, 4)
    tr = tp.transcribe_stems(stems, method="mono", tempo_bpm=120, drums=False)
    lead_raw = [r for r in tr.raw_notes if r.midi > tp.BASS_MAX_MIDI + 2]
    assert _f1(truth_lead, lead_raw) >= 0.9
    assert any(r.midi <= tp.BASS_MAX_MIDI for r in tr.raw_notes)
    # the summed stems give one f0 detector the bass and lead at once
    monkeypatch.setattr(tp, "STEM_PITCH_MONO", "")
    monkeypatch.setattr(tp, "STEM_PITCH", "sum")
    monkeypatch.setattr(tp, "MONO_BANDS", False)
    tr2 = tp.transcribe_stems(stems, method="mono", tempo_bpm=120, drums=False)
    assert _f1(truth_lead, [r for r in tr2.raw_notes if r.midi > tp.BASS_MAX_MIDI + 2]) < 0.5


def test_mono_stem_bass_reads_with_the_pitch_skip(riff, monkeypatch):
    # mono on a bass stem skips MONO_STEM_BASS_PITCH_SKIP of each
    # segment's attack (the stem keeps the kick's attack); 0 turns it off
    bass, lead = riff
    stems = {"bass": (bass, SR), "other": (lead, SR)}
    real = tp.detect_mono
    skips = []

    def spy(y, sr, *a, **kw):
        skips.append(kw.get("pitch_skip", 0.0))
        return real(y, sr, *a, **kw)
    monkeypatch.setattr(tp, "detect_mono", spy)
    tr = tp.transcribe_stems(stems, method="mono", tempo_bpm=120, drums=False)
    assert tp.MONO_STEM_BASS_PITCH_SKIP > 0
    assert tp.MONO_STEM_BASS_PITCH_SKIP in skips
    lo = [r for r in tr.raw_notes if r.midi <= tp.BASS_MAX_MIDI + 2]
    assert _f1(_truth(BASS, 0.5, 4), lo) >= 0.9     # a clean bass keeps every note
    skips.clear()
    monkeypatch.setattr(tp, "MONO_STEM_BASS_PITCH_SKIP", 0.0)
    tp.transcribe_stems(stems, method="mono", tempo_bpm=120, drums=False)
    assert skips and not any(skips)


AMP78 = 0.4   # 7th/8th partials of the test tone: under 1/3 of the fundamental's salience


def _bright(midi, dur):
    """A tone with weak low partials and strong 7th and 8th harmonics."""
    t = np.arange(int(dur * SR)) / SR
    f = _hz(midi)
    amps = {1: 1.0, 2: 0.4, 3: 0.3, 7: AMP78, 8: AMP78}
    y = sum(a * np.sin(2 * np.pi * k * f * t) for k, a in amps.items())
    env = np.minimum(1.0, np.minimum(t / 0.005, (dur - t) / 0.02))
    return (0.2 * y * env).astype(np.float32)


def test_cqt_drops_7th_and_8th_harmonic_ghosts(monkeypatch):
    notes = [45, 48, 50, 52]                         # A2 C3 D3 E3
    y = np.concatenate([_bright(m, 0.5) for m in notes])

    def ghosts(raw):
        return [r for r in raw if any(r.midi - m in (34, 36) for m in notes)]

    monkeypatch.setattr(tp, "CQT_HIGH_GHOSTS", ())
    assert ghosts(tp.detect_cqt(y, SR)), "the test tone gives no 7th/8th harmonic notes"
    monkeypatch.setattr(tp, "CQT_HIGH_GHOSTS", (34, 36))
    raw = tp.detect_cqt(y, SR)
    assert not ghosts(raw)
    assert sorted({r.midi for r in raw if r.midi in notes}) == notes


def _partials(midi, dur, amps):
    t = np.arange(int(dur * SR)) / SR
    y = sum(a * np.sin(2 * np.pi * k * _hz(midi) * t) for k, a in amps.items())
    env = np.minimum(1.0, np.minimum(t / 0.005, (dur - t) / 0.02))
    return (0.2 * y * env).astype(np.float32)


WEAK_ROOT = {1: 0.45, 2: 1.0, 3: 0.6, 4: 0.3, 5: 0.2}   # a guitar-like tone: 2nd harmonic on top


def test_cqt_weak_fundamental_with_third_harmonic(monkeypatch):
    notes = [52, 55, 57, 59]                         # E3 G3 A3 B3
    y = np.concatenate([_partials(m, 0.5, WEAK_ROOT) for m in notes])
    monkeypatch.setattr(tp, "CQT_OWN_LOW", 0.0)
    off = {r.midi for r in tp.detect_cqt(y, SR)}
    monkeypatch.setattr(tp, "CQT_OWN_LOW", 0.2)
    on = {r.midi for r in tp.detect_cqt(y, SR)}
    assert set(notes) <= on
    assert not set(notes) <= off, "the test tone passes the plain own-energy gate"


def test_cqt_low_gate_keeps_rejecting_subharmonics(monkeypatch):
    # a tone with its whole harmonic series: no note an octave (or a 12th) below
    notes = [64, 67, 69]
    y = np.concatenate([_partials(m, 0.5, {1: 1.0, 2: 0.5, 3: 0.33, 4: 0.25}) for m in notes])
    monkeypatch.setattr(tp, "CQT_OWN_LOW", 0.2)
    got = {r.midi for r in tp.detect_cqt(y, SR)}
    assert set(notes) <= got
    assert not any(m - 12 in got or m - 19 in got for m in notes)


def _sines(midis, dur):
    t = np.arange(int(dur * SR)) / SR
    return np.asarray(0.2 * sum(np.sin(2 * np.pi * _hz(m) * t) for m in midis)).astype(np.float32)


def test_fill_fundamental_lifts_a_missing_fundamental():
    # A2 + E3 repeat at A1, which nothing plays: the A1 reading moves to A2
    y = _sines([45, 52], 0.5)
    assert abs(tp._fill_fundamental(y, SR, _hz(33), 0.04) - _hz(45)) < 0.5
    # a played note keeps its f0, with or without upper partials
    assert tp._fill_fundamental(_sines([45], 0.5), SR, _hz(45), 0.04) == _hz(45)
    assert tp._fill_fundamental(_partials(45, 0.5, WEAK_ROOT), SR, _hz(45), 0.04) == _hz(45)
    # off on short chunks
    assert tp._fill_fundamental(y[:1000], SR, _hz(33), 0.04) == _hz(33)


def test_segment_pitch_low_keeps_the_fading_fundamental():
    # E2 whose fundamental fades: the later probes read E3, the median too
    y = np.concatenate([_sines([40], 0.2), _sines([52], 0.4)])
    assert abs(tp._segment_pitch_low(y, SR, _hz(52)) - _hz(40)) / _hz(40) < 0.03
    # a move that is not an octave is a new note: the reading stays
    y = np.concatenate([_sines([45], 0.2), _sines([52], 0.4)])
    assert tp._segment_pitch_low(y, SR, _hz(52)) == _hz(52)


def test_pitch_splits_octave_cuts():
    y = np.concatenate([_sines([40], 0.5), _sines([52], 0.5)])
    assert len(tp._pitch_splits(y, SR, 0, len(y))) == 2
    assert tp._pitch_splits(y, SR, 0, len(y), octave_cuts=False) == [(0, len(y))]
    # a non-octave change still splits with octave_cuts off
    y = np.concatenate([_sines([40], 0.5), _sines([47], 0.5)])
    assert len(tp._pitch_splits(y, SR, 0, len(y), octave_cuts=False)) == 2


def _bass_notes(roots, dur):
    return [tp.RawNote(onset=i * dur, offset=(i + 1) * dur, midi=m, amp=0.5)
            for i, m in enumerate(roots)]


def test_lead_band_takes_the_smoother_line_over_a_chord_part(monkeypatch):
    # square strums (C4-F4) over the lead band's corner and a louder saw
    # lead at E5-E6: the first corner reads chord tones, a higher one the lead
    roots = [48, 43, 45, 40] * 2
    lead = [76, 79, 81, 83, 84, 83, 81, 79] * 2
    chords = [[60, 64, 67], [59, 62, 67], [60, 64, 69], [59, 64, 68]] * 2
    strum = np.concatenate([sum(0.25 * _tone(m, 1.0, "square") for m in c) for c in chords])
    mel = 0.5 * _line(lead, 0.5, "saw", 1)
    n = min(len(strum), len(mel))
    y = (strum[:n] + mel[:n]).astype(np.float32)
    bass = _bass_notes(roots, 1.0)
    truth = _truth(lead, 0.5, 1)
    monkeypatch.setattr(tp, "MONO_LEAD_CORNERS", ())
    off = _f1(truth, tp._lead_band(y, SR, bass))
    monkeypatch.setattr(tp, "MONO_LEAD_CORNERS", (1.3, 1.7, 2.2))
    on = _f1(truth, tp._lead_band(y, SR, bass))
    assert on >= 0.8 and off < 0.5   # 1.0 and 0.0


def test_lead_band_keeps_a_clean_lead(riff, monkeypatch):
    _bass, lead = riff
    bass = _bass_notes(BASS * 4, 0.5)
    monkeypatch.setattr(tp, "MONO_LEAD_CORNERS", ())
    off = [(r.onset, r.midi) for r in tp._lead_band(lead, SR, bass)]
    monkeypatch.setattr(tp, "MONO_LEAD_CORNERS", (1.3, 1.7, 2.2))
    on = [(r.onset, r.midi) for r in tp._lead_band(lead, SR, bass)]
    assert on == off


# the corner set moved by -0.2 and +0.2 (the round-2 fixed factor broke
# songs at 1.5 and 2.0): the choice must not hang on the exact grid
SHIFTED_CORNERS = [(1.1, 1.5, 2.0), (1.5, 1.9, 2.4)]


def _strum_and_lead():
    roots = [48, 43, 45, 40] * 2
    lead = [76, 79, 81, 83, 84, 83, 81, 79] * 2
    chords = [[60, 64, 67], [59, 62, 67], [60, 64, 69], [59, 64, 68]] * 2
    strum = np.concatenate([sum(0.25 * _tone(m, 1.0, "square") for m in c) for c in chords])
    mel = 0.5 * _line(lead, 0.5, "saw", 1)
    n = min(len(strum), len(mel))
    return (strum[:n] + mel[:n]).astype(np.float32), _bass_notes(roots, 1.0), _truth(lead, 0.5, 1)


@pytest.mark.parametrize("corners", SHIFTED_CORNERS)
def test_lead_band_choice_survives_a_shifted_corner_grid(corners, monkeypatch):
    y, bass, truth = _strum_and_lead()
    monkeypatch.setattr(tp, "MONO_LEAD_CORNERS", corners)
    assert _f1(truth, tp._lead_band(y, SR, bass)) >= 0.8


@pytest.mark.parametrize("corners", SHIFTED_CORNERS)
def test_lead_band_keeps_a_clean_lead_on_a_shifted_grid(riff, corners, monkeypatch):
    _bass, lead = riff
    bass = _bass_notes(BASS * 4, 0.5)
    monkeypatch.setattr(tp, "MONO_LEAD_CORNERS", ())
    off = [(r.onset, r.midi) for r in tp._lead_band(lead, SR, bass)]
    monkeypatch.setattr(tp, "MONO_LEAD_CORNERS", corners)
    assert [(r.onset, r.midi) for r in tp._lead_band(lead, SR, bass)] == off


def test_lead_band_tolerance_prefers_the_lower_corner(monkeypatch):
    # a higher corner must beat the lower reads by MONO_LEAD_TOL; at a
    # tolerance of 1 every read ties and the first corner is kept
    y, bass, _truth_notes = _strum_and_lead()
    monkeypatch.setattr(tp, "MONO_LEAD_CORNERS", ())
    base = [(r.onset, r.midi) for r in tp._lead_band(y, SR, bass)]
    monkeypatch.setattr(tp, "MONO_LEAD_CORNERS", (1.3, 1.7, 2.2))
    monkeypatch.setattr(tp, "MONO_LEAD_TOL", 1.0)
    assert [(r.onset, r.midi) for r in tp._lead_band(y, SR, bass)] == base
    monkeypatch.setattr(tp, "MONO_LEAD_TOL", 0.2)
    assert [(r.onset, r.midi) for r in tp._lead_band(y, SR, bass)] != base


def test_mono_merge_joins_a_late_split_with_no_level_rise():
    # a held A4 split 0.5 s in (past MONO_MERGE_MAX): with no rise in level
    # at the split it is one held note; with the level jumping up there it
    # is a re-played note and stays two
    sr = 8000
    t = np.arange(sr) / sr
    tone = np.sin(2 * np.pi * 440 * t)
    lead = 1024 / 44100

    def run(y):
        notes = [tp.RawNote(0.0, 0.5, 69, 0.8), tp.RawNote(0.5 + lead, 1.0, 69, 0.8)]
        return tp._merge_mono_splits(y, sr, notes)

    held = run(0.5 * tone)
    assert len(held) == 1 and held[0].offset == 1.0
    assert len(run(np.where(t < 0.5, 0.2, 0.8) * tone)) == 2
