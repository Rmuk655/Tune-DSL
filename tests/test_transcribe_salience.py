"""Lead melody from the Deep Salience melody2 model (src/melody_salience.py):
the HCQT input, the convolution code, the weight layout, the f0 and note
decoding, and the fallback to the note-path melody when the weights are
missing. Tests that need the weights file skip without it; they run the
network on short tones, and the torch-vs-NumPy check also on one rendered
eval song (torch tests skip where torch is not installed)."""
import os
import sys
from fractions import Fraction as F
from typing import cast

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import melody_salience as ms  # noqa: E402
import transcribe_poly as tp  # noqa: E402

SR = ms.SR


def _tone(freq, sec=2.0, partials=(1.0, 0.5, 0.25)) -> np.ndarray:
    t = np.arange(int(SR * sec)) / SR
    # cast: sum() starts from int 0, so pyright types it as a scalar
    return cast(np.ndarray, sum(a * np.sin(2 * np.pi * freq * (k + 1) * t) for k, a in enumerate(partials))) * 0.3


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
            assert isinstance(shape, tuple)   # ARCH: int for "bn", a 4-tuple for convs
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


@needs_weights
def test_torch_forward_keeps_tf32_off_and_restores_the_flag():
    """On a GPU cuDNN would run the convolutions in TF32 (about 2e-4 off
    the NumPy map); the torch forward turns that off for its own pass only."""
    torch = pytest.importorskip("torch")
    before = torch.backends.cudnn.allow_tf32
    seen = []
    real_conv2d = torch.nn.functional.conv2d

    def spy(*args, **kwargs):
        seen.append(torch.backends.cudnn.allow_tf32)
        return real_conv2d(*args, **kwargs)

    torch.nn.functional.conv2d = spy
    try:
        ms.predict(ms.hcqt(_tone(220.0, sec=0.3), SR), backend="torch")
    finally:
        torch.nn.functional.conv2d = real_conv2d
    assert seen and not any(seen)
    assert torch.backends.cudnn.allow_tf32 == before


@needs_weights
def test_torch_and_numpy_agree_on_an_eval_song():
    """A whole rendered eval song (19 s, one melody line): the maps agree
    within 1e-4 and decode to the same notes."""
    pytest.importorskip("torch")
    from audio_io import resample
    from parser import parse
    from semantic import analyze
    import reference as ref
    with open(os.path.join(ROOT, "examples", "eval", "g1_mono_melody.tune")) as f:
        y = ref.render_program(analyze(parse(f.read())))
    y = resample(np.asarray(y, np.float32), ref.SAMPLE_RATE, SR)
    h = ms.hcqt(y, SR)
    a = ms.predict(h, backend="numpy")
    b = ms.predict(h, backend="torch")
    np.testing.assert_allclose(a, b, atol=1e-4)
    na = ms.f0_notes(ms.decode_f0(a), a)
    nb = ms.f0_notes(ms.decode_f0(b), b)
    assert len(na) > 10
    assert [n[:3] for n in na] == [n[:3] for n in nb]
    np.testing.assert_allclose([n[3] for n in na], [n[3] for n in nb], atol=1e-4)


def _forward_ref(h, layers):
    """Whole-input forward in float64: BN as its own step, every conv the
    plain "same" correlation of _conv_ref (zero padding)."""
    x = h.transpose(1, 2, 0).astype(np.float64)
    for layer in layers:
        if layer[0] == "bn":
            x = x * layer[1] + layer[2]
            continue
        x = _conv_ref(x, layer[1].astype(np.float64), layer[2].astype(np.float64))
        x = np.maximum(x, 0) if layer[3] == "relu" else 1.0 / (1.0 + np.exp(-x))
    return x[:, :, 0]


@pytest.mark.parametrize("blas", ["scipy", "numpy"])
def test_folded_forward_matches_plain_forward(blas, monkeypatch):
    # BN folded into the next conv (padding with -shift/scale), the tall
    # kernel by FFT, GEMM paths (with and without scipy's sgemm),
    # chunking and threads against the plain net
    if blas == "numpy":
        monkeypatch.setattr(ms, "_sgemm", lambda: None)
    rng = np.random.default_rng(3)
    layers = _random_layers(rng)
    # 12 channels into the second conv: 5 * 5 * 12 taps take the
    # per-tap GEMM path, not the single im2col GEMM
    layers[1] = ("conv", rng.normal(0, 0.3, (5, 5, 6, 12)).astype(np.float32),
                 rng.normal(0, 0.1, 12).astype(np.float32), "relu")
    layers[2] = ("bn", rng.uniform(0.5, 1.5, 12).astype(np.float32),
                 rng.normal(0, 0.1, 12).astype(np.float32))
    layers[3] = ("conv", rng.normal(0, 0.1, (5, 5, 12, 4)).astype(np.float32)) + layers[3][2:]
    h = rng.uniform(0, 1, (6, 24, 40)).astype(np.float32)
    ref = _forward_ref(h, layers)
    for chunk, workers in ((1000, 1), (9, 1), (9, 3)):
        got = ms._predict_np(h, layers, chunk=chunk, workers=workers)
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_zero_bn_scale_is_not_folded():
    rng = np.random.default_rng(4)
    layers = _random_layers(rng)
    bn = layers[2]
    scale = bn[1].copy()
    scale[0] = 0.0
    layers[2] = ("bn", scale, bn[2])
    h = rng.uniform(0, 1, (6, 24, 30)).astype(np.float32)
    np.testing.assert_allclose(ms._predict_np(h, layers, chunk=11), _forward_ref(h, layers),
                               rtol=1e-5, atol=1e-5)


@needs_weights
def test_forward_matches_plain_forward_on_the_real_weights():
    # the full 128/64-channel net (the GEMM and FFT paths at their real
    # sizes) against the float64 reference, 1e-4 on the salience
    y = _tone(392.0, sec=0.35) + _tone(130.8, sec=0.35, partials=(1.0, 0.3))
    h = ms.hcqt(y, SR)
    layers = ms.load_weights()
    ref = _forward_ref(h, layers)
    got = ms._predict_np(h, layers, chunk=12, workers=2)
    assert np.abs(got - ref).max() < 1e-4


def _hcqt_ref(y):
    """The HCQT computed bin by bin: each band's inverse FFT at full
    length, read at every HOP-th point (no folding)."""
    y = np.asarray(y, dtype=np.float64)
    n_frames = 1 + len(y) // ms.HOP
    q = 1.0 / (2.0 ** (1.0 / ms.BINS_PER_OCTAVE) - 1.0)
    p = ms._next_fast(int(np.ceil((len(y) + q * SR / (ms.FMIN * 0.5) + 2 * ms.HOP) / ms.HOP)))
    n = p * ms.HOP
    spec = np.fft.rfft(y, n)
    out = np.zeros((len(ms.HARMONICS), ms.N_BINS, n_frames))
    for hi, harm in enumerate(ms.HARMONICS):
        for k, f in enumerate(ms.cqt_frequencies(ms.FMIN * harm)):
            length = q * SR / f
            kc = f * n / SR
            lo = max(1, int(np.floor(kc - 4.0 * n / length)))
            hi_b = min(len(spec) - 1, int(np.ceil(kc + 4.0 * n / length)))
            if hi_b <= lo:
                continue
            j = np.arange(lo, hi_b + 1)
            band = spec[lo:hi_b + 1] * 2.0 * length * ms._hann_ft((j - kc) * length / n) / np.sqrt(length)
            r = 1
            while p * r < len(j) + 1:
                r *= 2
            buf = np.zeros(p * r, dtype=np.complex128)
            buf[(j - int(round(kc))) % (p * r)] = band
            out[hi, k] = np.abs(np.fft.ifft(buf) * (p * r / n))[: n_frames * r: r][:n_frames]
    db = 10.0 * np.log10(np.maximum(1e-10, out ** 2)) - 10.0 * np.log10(max(1e-10, out.max() ** 2))
    db = np.maximum(db, db.max() - 80.0)
    return (db / 80.0 + 1.0).astype(np.float32)


def test_hcqt_folded_bands_match_the_full_inverse_ffts():
    y = _tone(523.3, sec=0.3) + _tone(98.0, sec=0.3, partials=(1.0,))
    np.testing.assert_allclose(ms.hcqt(y, SR), _hcqt_ref(y), atol=1e-5)


def test_salience_memo_runs_the_net_once(monkeypatch):
    calls = []
    fake = np.linspace(0, 1, 360 * 5, dtype=np.float32).reshape(360, 5)

    def predict(h):
        calls.append(1)
        return fake.copy()
    monkeypatch.setattr(ms, "predict", predict)
    monkeypatch.setattr(ms, "hcqt", lambda y, sr: None)
    monkeypatch.setattr(ms, "_MEMO", {})
    monkeypatch.setenv("TUNE_SALIENCE_MEMO_MB", "64")
    y = np.random.default_rng(5).standard_normal(1000).astype(np.float32)
    a = ms.salience(y, SR)
    a[:] = -1                                     # callers own their copy
    b = ms.salience(y, SR)
    assert len(calls) == 1 and np.array_equal(b, fake)
    ms.salience(y[:-1], SR)                       # other audio: a new run
    assert len(calls) == 2
    monkeypatch.setenv("TUNE_SALIENCE_MEMO_MB", "0")
    ms.salience(y, SR)
    assert len(calls) == 3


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
