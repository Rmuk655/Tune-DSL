"""Lead melody from the Deep Salience melody2 model (src/melody_salience.py):
the HCQT input, the convolution code, the weight layout, the f0 and note
decoding, and the fallback to the note-path melody when the weights are
missing. Tests that need the weights file skip without it; none use the
network."""
import os
import sys
from fractions import Fraction as F

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import melody_salience as ms  # noqa: E402
import transcribe_poly as tp  # noqa: E402

SR = ms.SR


def _tone(freq, sec=2.0, partials=(1.0, 0.5, 0.25)):
    t = np.arange(int(SR * sec)) / SR
    return sum(a * np.sin(2 * np.pi * freq * (k + 1) * t) for k, a in enumerate(partials)) * 0.3


def _have_weights():
    return ms.available()


needs_weights = pytest.mark.skipif(not _have_weights(), reason="melody2.h5 not downloaded")


# --- HCQT -------------------------------------------------------------------

def test_hcqt_shape_and_range():
    y = _tone(440.0, sec=1.0)
    h = ms.hcqt(y, SR)
    assert h.shape == (6, 360, 1 + len(y) // ms.HOP)
    assert h.dtype == np.float32
    assert h.min() >= 0.0 and h.max() == pytest.approx(1.0)


def test_hcqt_peaks_at_the_tone_in_every_harmonic_channel():
    # channel h has fmin 32.7 * h: A4 (MIDI 69, bin 225 at h = 1) sits
    # 60 * log2(h) bins lower in channel h
    h = ms.hcqt(_tone(440.0, sec=1.5, partials=(1.0,)), SR)
    mid = h.shape[2] // 2
    for i, harm in enumerate(ms.HARMONICS):
        want = 225 - 60 * np.log2(harm)
        if 0 <= want < 360:
            assert abs(int(h[i, :, mid].argmax()) - want) <= 1, harm


def test_hcqt_resamples_other_rates():
    y = _tone(440.0, sec=1.0)
    from audio_io import resample
    h44 = ms.hcqt(resample(y.astype(np.float32), SR, 44100), 44100)
    h22 = ms.hcqt(y, SR)
    n = min(h44.shape[2], h22.shape[2])
    mid = n // 2
    assert int(h44[1, :, mid].argmax()) == int(h22[1, :, mid].argmax())


def test_bin_midi_mapping():
    assert ms.bin_to_midi(0) == pytest.approx(24.0, abs=0.01)     # 32.7 Hz = C1
    assert ms.bin_to_midi(225) == pytest.approx(69.0, abs=0.01)
    assert ms.midi_to_bin(69) == pytest.approx(225.0, abs=0.05)


# --- convolution and chunking (random weights, no model file) -----------------

def _conv_ref(x, kern, bias):
    """Plain Keras-style "same" correlation (padding (k-1)//2 before)."""
    kf, kt, _cin, cout = kern.shape
    xp = np.pad(x, (((kf - 1) // 2, kf - 1 - (kf - 1) // 2),
                    ((kt - 1) // 2, kt - 1 - (kt - 1) // 2), (0, 0)))
    out = np.zeros(x.shape[:2] + (cout,), dtype=np.float64)
    for i in range(kf):
        for j in range(kt):
            out += np.einsum("ftc,co->fto", xp[i:i + x.shape[0], j:j + x.shape[1]], kern[i, j])
    return out + bias


@pytest.mark.parametrize("shape", [(5, 5, 3, 4), (3, 3, 40, 6), (10, 3, 5, 2), (1, 1, 4, 1)])
def test_conv_matches_reference(shape):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((20, 9, shape[2])).astype(np.float32)
    k = rng.standard_normal(shape).astype(np.float32)
    b = rng.standard_normal(shape[3]).astype(np.float32)
    ht = (shape[1] - 1) // 2
    got = ms._conv_np(x, k, b, (ht, shape[1] - 1 - ht))
    np.testing.assert_allclose(got, _conv_ref(x, k, b), rtol=1e-4, atol=1e-4)


def _random_layers(rng):
    layers = []
    for kind, shape, act in ms.ARCH:
        if kind == "bn":
            n = shape
            layers.append(("bn", rng.uniform(0.5, 1.5, n).astype(np.float32),
                           rng.normal(0, 0.1, n).astype(np.float32)))
        else:
            kf, kt, cin, cout = shape
            # small channel counts keep the test fast; the time widths are
            # the real ones, so the chunk context is exercised
            cin = 6 if cin == 6 else 4
            cout = 1 if cout == 1 else 4
            k = rng.normal(0, 0.3, (min(kf, 12), kt, cin, cout)).astype(np.float32)
            layers.append(("conv", k, rng.normal(0, 0.1, cout).astype(np.float32), act))
    # BN sizes follow the shrunk channel counts
    fixed, cin = [], 6
    for layer in layers:
        if layer[0] == "bn":
            fixed.append(("bn", layer[1][:cin], layer[2][:cin]))
        else:
            fixed.append(layer)
            cin = layer[1].shape[3]
    return fixed


def test_chunked_forward_equals_one_pass():
    rng = np.random.default_rng(2)
    layers = _random_layers(rng)
    h = rng.uniform(0, 1, (6, 24, 50)).astype(np.float32)
    whole = ms._predict_np(h, layers, chunk=1000)
    for chunk in (7, 16, 49):
        np.testing.assert_allclose(ms._predict_np(h, layers, chunk=chunk), whole,
                                   rtol=1e-5, atol=1e-5)


# --- weights (skip without the file) -------------------------------------------

@needs_weights
def test_weights_layout():
    layers = ms.load_weights()
    assert [layer[0] for layer in layers] == [k for k, _s, _a in ms.ARCH]
    convs = [layer for layer in layers if layer[0] == "conv"]
    assert [c[1].shape for c in convs] == [s for k, s, _a in ms.ARCH if k == "conv"]
    assert [c[3] for c in convs] == ["relu"] * 5 + ["sigmoid"]
    bns = [layer for layer in layers if layer[0] == "bn"]
    assert [b[1].shape[0] for b in bns] == [6, 128, 64, 64, 64, 8]
    assert all(np.all(np.isfinite(b[1])) for b in bns)


@needs_weights
def test_salience_of_a_tone_peaks_at_its_pitch():
    y = _tone(440.0, sec=1.5)
    sal = ms.predict(ms.hcqt(y, SR), backend="numpy")
    mid = sal.shape[1] // 2
    assert sal.shape == (360, 1 + len(y) // ms.HOP)
    assert abs(int(sal[:, mid].argmax()) - 225) <= 1
    assert sal[:, mid].max() > 0.5


@needs_weights
def test_torch_and_numpy_forward_agree():
    torch = pytest.importorskip("torch")
    del torch
    h = ms.hcqt(_tone(330.0, sec=0.6), SR)
    a = ms.predict(h, backend="numpy")
    b = ms.predict(h, backend="torch")
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_missing_weights_raise(tmp_path, monkeypatch):
    monkeypatch.setenv("TUNE_SALIENCE_WEIGHTS", str(tmp_path / "none.h5"))
    assert not ms.available()
    pytest.importorskip("h5py")
    with pytest.raises(ms.SalienceError):
        ms.load_weights()


# --- decoding --------------------------------------------------------------

def _sal_map(track, n_t, width=2, peak=0.8, distractor=None):
    """Synthetic salience: a Gaussian ridge along `track` (MIDI per frame,
    None = silent) plus an optional constant distractor (midi, level)."""
    sal = np.full((ms.N_BINS, n_t), 0.01, dtype=np.float32)
    bins = np.arange(ms.N_BINS)
    for t, m in enumerate(track):
        if m is not None:
            sal[:, t] = np.maximum(sal[:, t], peak * np.exp(-0.5 * ((bins - ms.midi_to_bin(m)) / width) ** 2))
    if distractor:
        m, lev = distractor
        sal = np.maximum(sal, (lev * np.exp(-0.5 * ((bins - ms.midi_to_bin(m)) / width) ** 2))[:, None])
    return sal


def test_decode_follows_the_ridge_and_voicing():
    track = [None] * 20 + [67] * 40 + [None] * 30 + [72] * 40 + [None] * 10
    path = ms.decode_f0(_sal_map(track, len(track)))
    midi = np.where(path >= 0, np.round(ms.bin_to_midi(np.maximum(path, 0))), -1)
    assert np.all(midi[25:55] == 67) and np.all(midi[95:125] == 72)
    assert np.all(midi[:15] == -1) and np.all(midi[65:85] == -1)


def test_decode_ignores_one_frame_jumps():
    # a single frame where another pitch is a bit stronger does not break the line
    track = [69] * 60
    sal = _sal_map(track, 60)
    b = int(round(float(ms.midi_to_bin(81))))
    sal[b, 30] = 0.85
    path = ms.decode_f0(sal)
    assert np.all(np.round(ms.bin_to_midi(path[5:55])) == 69)


def test_decode_respects_the_range():
    # a strong ridge below MIN_MIDI (a bass line) is not the lead
    track = [40] * 50
    path = ms.decode_f0(_sal_map(track, 50))
    assert np.all(path == -1)


def test_f0_notes_segments_by_pitch():
    hop = ms.HOP / ms.SR
    track = [None] * 10 + [64] * 30 + [67] * 30 + [None] * 10
    sal = _sal_map(track, len(track))
    notes = ms.f0_notes(ms.decode_f0(sal), sal)
    assert [n[2] for n in notes] == [64, 67]
    assert notes[0][0] == pytest.approx(10 * hop, abs=2 * hop)
    assert notes[1][0] == pytest.approx(40 * hop, abs=2 * hop)


def test_f0_notes_splits_repeated_notes():
    hop = ms.HOP / ms.SR
    track = [None] * 5 + [64] * 60 + [None] * 5
    sal = _sal_map(track, len(track))
    # a re-attack at frame 35: salience dips there
    sal[:, 34:36] *= 0.3
    notes = ms.f0_notes(ms.decode_f0(sal), sal)
    assert [n[2] for n in notes] == [64, 64]
    # a detector onset at the same pitch also splits a held run
    sal = _sal_map(track, len(track))
    notes = ms.f0_notes(ms.decode_f0(sal), sal, onsets=[(5 * hop, 64), (40 * hop, 64), (20 * hop, 70)])
    assert [n[2] for n in notes] == [64, 64]
    assert notes[1][0] == pytest.approx(40 * hop, abs=1e-9)


def test_f0_notes_drops_short_blips():
    track = [None] * 5 + [64] * 30 + [65] * 3 + [64] * 30 + [None] * 5
    sal = _sal_map(track, len(track))
    path = ms.decode_f0(sal)
    notes = ms.f0_notes(path, sal)
    assert [n[2] for n in notes] == [64]


# --- pipeline: lead replacement and fallback --------------------------------

def _raw(on, off, m, a=0.8):
    return tp.RawNote(on, off, m, a)


def test_split_with_lead_drops_duplicates_and_labels_melody():
    beats = np.arange(0, 20) * 0.5            # 120 bpm
    raw = [_raw(0.0, 0.5, 72), _raw(0.0, 1.0, 48), _raw(0.5, 1.0, 60), _raw(1.0, 1.5, 76)]
    lead = [_raw(0.02, 0.5, 72), _raw(1.0, 1.5, 76)]
    notes, _trip = tp.split_with_lead(raw, lead, beats, 4, "off")
    mel = [(q.start, q.midi) for q in notes if q.voice == "melody"]
    assert mel == [(F(0), 72), (F(2), 76)]
    assert sum(1 for q in notes if q.midi == 72) == 1          # the duplicate is gone
    assert [q.midi for q in notes if q.voice == "bass"] == [48]
    assert [q.midi for q in notes if q.voice == "chords"] == [60]


def test_salience_scores_read_the_note_pitch():
    beats = np.arange(0, 20) * 0.5            # 120 bpm
    fps = ms.SR / ms.HOP
    n_t = int(5 * fps)
    track = [72 if t < 1.0 * fps else (76 if t < 2.0 * fps else None) for t in range(n_t)]
    sal = _sal_map(track, n_t)
    notes = [tp.QNote(F(0), F(2), 72, 0.8), tp.QNote(F(0), F(2), 67, 0.8),
             tp.QNote(F(2), F(2), 76, 0.8), tp.QNote(F(6), F(1), 76, 0.8),
             tp.QNote(F(0), F(2), 60, 0.8)]
    sc = tp.salience_scores(ms, sal, notes, beats)
    assert sc[id(notes[0])] > 0.7 and sc[id(notes[2])] > 0.7
    assert sc[id(notes[1])] < 0.05 and sc[id(notes[3])] < 0.05
    # an octave off the ridge gets SAL_OCTAVE_CREDIT of it
    assert sc[id(notes[4])] == pytest.approx(tp.SAL_OCTAVE_CREDIT * sc[id(notes[0])], abs=0.05)


def test_salience_steers_the_lead_path():
    # two notes at one onset: the higher wins the plain path; salience on
    # the lower one makes it the lead
    hi, lo = tp.QNote(F(0), F(1), 79, 0.8), tp.QNote(F(0), F(1), 72, 0.8)
    hi2, lo2 = tp.QNote(F(1), F(1), 81, 0.8), tp.QNote(F(1), F(1), 74, 0.8)
    notes = [hi, lo, hi2, lo2]
    assert set(map(id, tp.lead_path(notes))) == {id(hi), id(hi2)}
    score = {id(hi): 0.0, id(hi2): 0.0, id(lo): 0.9, id(lo2): 0.9}
    assert set(map(id, tp.lead_path(notes, score=score))) == {id(lo), id(lo2)}


def test_unknown_melody_model_is_an_error():
    with pytest.raises(tp.TranscribeError):
        tp._salience_module("nope")


def test_fallback_to_the_path_without_weights(tmp_path, monkeypatch):
    monkeypatch.setenv("TUNE_SALIENCE_WEIGHTS", str(tmp_path / "none.h5"))
    monkeypatch.setattr(tp, "_salience_warned", [True])     # keep stderr quiet
    sr = tp.ANALYSIS_SR
    t = np.arange(int(sr * 3.0)) / sr
    y = np.zeros_like(t)
    for i, f in enumerate((392.0, 440.0, 494.0, 523.3, 587.3, 659.3)):
        seg = (t >= i * 0.5) & (t < i * 0.5 + 0.45)
        y += seg * 0.4 * np.sin(2 * np.pi * f * t)
    a = tp.transcribe_samples(y.astype(np.float32), sr, "cqt", tempo_bpm=120, melody_model="salience")
    b = tp.transcribe_samples(y.astype(np.float32), sr, "cqt", tempo_bpm=120, melody_model="path")
    assert a.melody_source == "path"
    assert [(q.start, q.midi, q.voice) for q in a.notes] == [(q.start, q.midi, q.voice) for q in b.notes]
