"""
Tune DSL -- lead melody from the Deep Salience "melody2" model.

Bittner, McFee, Salamon, Li, Bello, "Deep Salience Representations for F0
Estimation in Polyphonic Music", ISMIR 2017
(https://github.com/rabitt/ismir2017-deepsalience, MIT licence, copyright
2017 Rachel Bittner; the licence text is kept next to the weights in
models/deepsalience/LICENSE).

The network is a small fully convolutional net over a harmonic CQT (HCQT).
Only its trained weights are used: the file melody2.h5 is read with h5py as
plain arrays (no Keras model loading, no pickle), and the forward pass is
written here, in PyTorch when torch is importable and in NumPy otherwise.
Both give the same numbers.

  input  HCQT, 6 harmonics (0.5, 1, 2, 3, 4, 5) x 360 bins (60 per octave,
         6 octaves from 32.7 Hz) x frames (hop 256 at 22050 Hz), each
         magnitude in dB against the global maximum, clipped at -80 dB and
         mapped to 0..1 (db / 80 + 1), as the original predict_on_audio.py
  net    BN, conv 5x5 128 relu, BN, conv 5x5 64 relu, BN, conv 3x3 64 relu,
         BN, conv 3x3 64 relu, BN, conv 70x3 8 relu, BN, conv 1x1 1 sigmoid
         (Keras "same" padding; BN epsilon 1e-3)
  output melody salience, 360 bins x frames, 0..1

The salience map is decoded into one f0 track (Viterbi over the pitch bins
plus an unvoiced state) and then into notes (pitch-stable runs, split at
re-attacks). transcribe_poly uses the notes as the lead melody
(--melody-model salience); without the weights file it keeps its own
melody path.

Download the weights (about 1.7 MB) once with
    python -m src.melody_salience --download
or  python src/melody_salience.py --download
"""

import hashlib
import os
import sys
import threading
from typing import Any, Callable, List, Optional, Tuple, cast

import numpy as np

SR = 22050
HOP = 256
FMIN = 32.7
BINS_PER_OCTAVE = 60
N_OCTAVES = 6
N_BINS = BINS_PER_OCTAVE * N_OCTAVES
HARMONICS = (0.5, 1, 2, 3, 4, 5)
BN_EPS = 1e-3                      # Keras 2 BatchNormalization default
FMIN_MIDI = 69 + 12 * np.log2(FMIN / 440.0)   # 23.996: bin 0 is C1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "models", "deepsalience")
WEIGHTS_NAME = "melody2.h5"
REPO_RAW = "https://raw.githubusercontent.com/rabitt/ismir2017-deepsalience/master/"
WEIGHTS_URL = REPO_RAW + "predict/weights/melody2.h5"
LICENSE_URL = REPO_RAW + "LICENSE"
WEIGHTS_SHA256 = "96ccbfb713f62ded590de4c08ae49a4bd2bfd6c3450e9f85fee51ccae4054fb0"

# (kind, kernel shape or channel count, activation) in network order
ARCH = (
    ("bn", 6, None),
    ("conv", (5, 5, 6, 128), "relu"),
    ("bn", 128, None),
    ("conv", (5, 5, 128, 64), "relu"),
    ("bn", 64, None),
    ("conv", (3, 3, 64, 64), "relu"),
    ("bn", 64, None),
    ("conv", (3, 3, 64, 64), "relu"),
    ("bn", 64, None),
    ("conv", (70, 3, 64, 8), "relu"),
    ("bn", 8, None),
    ("conv", (1, 1, 8, 1), "sigmoid"),
)
# frames of context the net needs on each side (time half-widths 2+2+1+1+1)
TIME_CONTEXT = 7

# decoding (see decode_f0 / f0_notes)
VOICING_THRESH = 0.3       # the original melody2 threshold
MIN_MIDI = 55              # lowest lead pitch (transcribe_poly.MELODY_MIN_MIDI)
MAX_MIDI = 96
JUMP_COST = 0.12           # log-score per semitone of pitch change between frames
JUMP_COST_MAX = 2.0        # cap: a big leap costs no more than this
VOICE_SWITCH_COST = 1.0    # entering or leaving the unvoiced state
MIN_NOTE_SEC = 0.07
REATTACK_DIP = 0.6         # same-pitch split where salience falls under this share of both sides
ONSET_SNAP_SEC = 0.07      # move a note onset to a detector onset at its pitch this close
BACKTRACK_SEC = 0.12       # a note start moves back at most this far ...
BACKTRACK_FRAC = 0.5       # ... while its own salience is at least this share of its level


class SalienceError(Exception):
    pass


def weights_path() -> str:
    return os.environ.get("TUNE_SALIENCE_WEIGHTS") or os.path.join(MODEL_DIR, WEIGHTS_NAME)


def available() -> bool:
    """True when the weights file and h5py are both there."""
    if not os.path.isfile(weights_path()):
        return False
    try:
        import h5py  # noqa: F401
    except ImportError:
        return False
    return True


# ---------------------------------------------------------------------------
# weights

def load_weights(path: Optional[str] = None):
    """Read melody2.h5 with h5py as arrays, in network order. Returns a
    list of ("bn", scale, shift) and ("conv", kernel, bias, activation);
    kernels stay in the Keras layout (k_freq, k_time, c_in, c_out)."""
    try:
        import h5py
    except ImportError as e:
        raise SalienceError("reading the salience weights needs h5py: pip install h5py") from e
    path = path or weights_path()
    if not os.path.isfile(path):
        raise SalienceError(f"salience weights not found at {path}; "
                            "run: python -m src.melody_salience --download")
    layers = []
    with h5py.File(path, "r") as f:
        g = f["model_weights"] if "model_weights" in f else f
        assert isinstance(g, h5py.Group)  # a Keras weights file: a group of layer groups
        # attrs values are arrays of names; the h5py stubs also allow Empty
        names = [n.decode() if isinstance(n, bytes) else n
                 for n in cast(np.ndarray, g.attrs["layer_names"])]
        for name in names:
            grp = g[name]
            assert isinstance(grp, h5py.Group)  # one group per layer
            wnames = [w.decode() if isinstance(w, bytes) else w
                      for w in cast(np.ndarray, grp.attrs["weight_names"])]
            if not wnames:
                continue      # input and lambda layers carry no weights
            arrs = {w.split("/")[-1].split(":")[0]: np.asarray(grp[w], dtype=np.float32)
                    for w in wnames}
            if "kernel" in arrs:
                layers.append(["conv", arrs["kernel"], arrs["bias"]])
            elif "moving_variance" in arrs:
                scale = arrs["gamma"] / np.sqrt(arrs["moving_variance"] + BN_EPS)
                shift = arrs["beta"] - arrs["moving_mean"] * scale
                layers.append(["bn", scale.astype(np.float32), shift.astype(np.float32)])
            else:
                raise SalienceError(f"unexpected layer {name} with weights {sorted(arrs)}")
    if len(layers) != len(ARCH):
        raise SalienceError(f"expected {len(ARCH)} weighted layers, found {len(layers)}")
    for layer, (kind, shape, act) in zip(layers, ARCH):
        if layer[0] != kind:
            raise SalienceError(f"layer order mismatch: {layer[0]} where {kind} expected")
        got = layer[1].shape if kind == "conv" else layer[1].shape[0]
        if got != shape:
            raise SalienceError(f"{kind} layer has shape {got}, expected {shape}")
        if kind == "conv":
            layer.append(act)
    return [tuple(x) for x in layers]


# ---------------------------------------------------------------------------
# HCQT

def _next_fast(n: int) -> int:
    try:
        from scipy.fft import next_fast_len
        # the scipy stub is a `pass` placeholder (inferred None); it returns an int
        return int(cast(int, next_fast_len(int(n))))
    except ImportError:
        return int(2 ** int(np.ceil(np.log2(max(1, n)))))


def _fft() -> Tuple[Callable[..., Any], Callable[..., Any]]:
    # Any: the scipy.fft stubs type rfft/ifft results as Dispatchable tuples
    try:
        import scipy.fft as f
        return (lambda a, n=None: f.rfft(a, n, workers=-1),
                lambda a, axis=-1: f.ifft(a, axis=axis, workers=-1))
    except ImportError:
        return np.fft.rfft, np.fft.ifft


def _hann_ft(x):
    """Fourier transform of a Hann window of length L, divided by L, at
    x = frequency offset times L (cycles per window length)."""
    return 0.5 * np.sinc(x) + 0.25 * np.sinc(x - 1) + 0.25 * np.sinc(x + 1)


def cqt_frequencies(fmin: float = FMIN, n_bins: int = N_BINS,
                    bins_per_octave: int = BINS_PER_OCTAVE) -> np.ndarray:
    return fmin * 2.0 ** (np.arange(n_bins) / bins_per_octave)


def hcqt(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """Harmonic CQT, shape (6, 360, frames), values 0..1 as the model
    expects. Each channel is a CQT with the librosa.cqt definition the
    model was trained on (Hann windows of length Q * sr / f, Q =
    1 / (2^(1/60) - 1), each filter's window divided by its mean and the
    response by sqrt(length), frame t centred on sample t * hop),
    computed in the frequency domain: one FFT of the signal, then per
    bin its band (shifted to baseband) folded onto the frame grid, and
    batched inverse FFTs over the bins.

    The frames are every HOP-th sample, so with n = p * HOP signal FFT
    points frame t of a bin is (1 / n) * sum_k B[k] exp(2 pi i k t / p)
    over its shifted band B: only k modulo p matters. Folding the band to
    p points (adding the entries that meet) and one length-p inverse FFT
    give the frames exactly; an inverse FFT over the whole band read at
    every HOP-th point is the same sum."""
    if sr != SR:
        from audio_io import resample
        y = resample(np.asarray(y, dtype=np.float32), sr, SR)
    y = np.asarray(y, dtype=np.float64)
    n_frames = 1 + len(y) // HOP
    q = 1.0 / (2.0 ** (1.0 / BINS_PER_OCTAVE) - 1.0)
    l_max = q * SR / (FMIN * min(HARMONICS))
    p = _next_fast(int(np.ceil((len(y) + l_max + 2 * HOP) / HOP)))
    n = p * HOP
    rfft, ifft = _fft()
    spec = rfft(y, n)
    nyq_bin = len(spec) - 1
    out = np.zeros((len(HARMONICS), N_BINS, n_frames), dtype=np.float64)
    block = 60                                             # bins per batched inverse FFT
    buf = np.empty((block, p), dtype=np.complex128)
    for hi, h in enumerate(HARMONICS):
        freqs = cqt_frequencies(FMIN * h)
        for k0 in range(0, N_BINS, block):
            buf[:] = 0
            for k in range(k0, min(N_BINS, k0 + block)):
                f = freqs[k]
                length = q * SR / f
                half = 4.0 * n / length                    # band: 4 window-lengths each side
                kc = f * n / SR
                lo, hi_b = max(1, int(np.floor(kc - half))), min(nyq_bin, int(np.ceil(kc + half)))
                if hi_b <= lo:
                    continue
                j = np.arange(lo, hi_b + 1)
                # filter response: window / mean(window) -> 2 * L * hann_ft
                resp = 2.0 * length * _hann_ft((j - kc) * length / n)
                band = spec[lo:hi_b + 1] * resp / np.sqrt(length)
                idx = (j - int(round(kc))) % p
                if len(j) <= p:
                    buf[k - k0, idx] = band                # consecutive indices: no overlap
                else:
                    buf[k - k0] = np.bincount(idx, band.real, p) + 1j * np.bincount(idx, band.imag, p)
            sig = ifft(buf[:min(N_BINS, k0 + block) - k0], axis=1)
            out[hi, k0:k0 + len(sig)] = np.abs(sig[:, :n_frames]) * (p / n)
    ref = out.max()
    if ref <= 0:
        return np.zeros(out.shape, dtype=np.float32)
    # librosa.amplitude_to_db(ref=np.max): power dB with amin 1e-10, top_db 80
    db = 10.0 * np.log10(np.maximum(1e-10, out ** 2)) - 10.0 * np.log10(max(1e-10, ref ** 2))
    db = np.maximum(db, db.max() - 80.0)
    return (db / 80.0 + 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# forward pass

def _buf(ws, key, shape):
    """An uninitialised float32 array, reused from the workspace dict ws
    when it already holds one of this shape (fresh pages cost a page
    fault each, a large share of a copy into them)."""
    if ws is None:
        return np.empty(shape, np.float32)
    b = ws.get(key)
    if b is None or b.shape != shape:
        b = ws[key] = np.empty(shape, np.float32)
    return b


def _pad(x, kf, pad_t, fill=None, ws=None):
    """x (F, T, Cin) -> (F + kf - 1, T + pad_t[0] + pad_t[1], Cin): Keras
    "same" rows in frequency ((kf-1)//2 before, the rest after) and
    pad_t frames in time, all holding `fill` (per input channel; zeros
    when None)."""
    nf, n_in, cin = x.shape
    top = (kf - 1) // 2
    pl, pr = pad_t
    fill = np.zeros(cin, np.float32) if fill is None else fill
    xp = _buf(ws, ("pad", kf, cin), (nf + kf - 1, n_in + pl + pr, cin))
    xp[:top] = fill
    xp[top + nf:] = fill
    xp[top:top + nf, :pl] = fill
    xp[top:top + nf, pl + n_in:] = fill
    xp[top:top + nf, pl:pl + n_in] = x
    return xp


def _stack_taps(x, kf, kt, pad_t, fill=None, ws=None):
    """x (F, T, Cin) -> (F + kf - 1, nt, kt * Cin): row f holds input row
    f - (kf-1)//2 with its kt time taps side by side, nt = T + pad_t[0] +
    pad_t[1] - kt + 1, padded as _pad does. A frequency tap i of the conv
    is then the contiguous row slice [i, i + F)."""
    nf, n_in, cin = x.shape
    top = (kf - 1) // 2
    pl, pr = pad_t
    nt = n_in + pl + pr - kt + 1
    fill = np.zeros(cin, np.float32) if fill is None else fill
    if pl or pr:
        x = _pad(x, 1, pad_t, fill, ws)
    xs = _buf(ws, ("stack", kf, kt, cin), (nf + kf - 1, nt, kt, cin))
    xs[:top] = fill
    xs[top + nf:] = fill
    for j in range(kt):
        xs[top:top + nf, :, j, :] = x[:, j:j + nt, :]
    return xs.reshape(nf + kf - 1, nt, kt * cin)


def _sgemm():
    try:
        from scipy.linalg import blas
        return getattr(blas, "sgemm")  # generated at import: not in the scipy stubs
    except ImportError:
        return None


def _conv_np(x, kern, bias, pad_t, fill=None, kern_fft=None, ws=None):
    """x (F, T, Cin) -> (F, T + pad_t[0] + pad_t[1] - kt + 1, Cout).
    Keras "same" in frequency (pad (kf-1)//2 before, the rest after);
    pad_t frames in time (the rest is "valid", the caller brings context).
    Padding is zeros, or `fill` per input channel (see _plan). kern_fft
    is the precomputed kernel spectrum of the tall-kernel path; ws a
    dict of work buffers kept between calls (the result may live in it,
    under a key of this kernel's shape: copy it out before the next call
    with the same shape)."""
    kf, kt, cin, cout = kern.shape
    nf = x.shape[0]
    nt = x.shape[1] + pad_t[0] + pad_t[1] - kt + 1
    kk = kt * cin
    if kf > 8:
        # tall kernel (70 bins): correlation along frequency by FFT of the
        # padded input; a time tap is a frame shift of its spectrum
        rfft, irfft = _rfft_pair()
        nfft = _tall_nfft(nf, kf)
        if kern_fft is None:
            kern_fft = _kernel_fft(kern, nfft)
        kj = kern_fft.reshape(kern_fft.shape[0], kt, cin, cout)
        xf = rfft(_pad(x, kf, pad_t, fill, ws), nfft, axis=0)       # (W, T', cin), complex64
        yf = np.matmul(xf[:, 0:nt], kj[:, 0])                        # (W, nt, cout)
        for j in range(1, kt):
            yf += np.matmul(xf[:, j:j + nt], kj[:, j])
        out = irfft(yf, nfft, axis=0)[:nf].astype(np.float32, copy=False)
        out += bias
        return out
    xs = _stack_taps(x, kf, kt, pad_t, fill, ws)             # (Fp, nt, kt*cin)
    out = _buf(ws, ("out", kf, kt, cin, cout), (nf * nt, cout))
    if kf * kk <= 256:
        # few input channels: one GEMM over every tap
        cols = _buf(ws, ("cols", kf, kt, cin), (nf, nt, kf, kk))
        for i in range(kf):
            cols[:, :, i, :] = xs[i:i + nf]
        np.matmul(cols.reshape(-1, kf * kk), kern.reshape(kf * kk, cout), out=out)
        out += bias
        return out.reshape(nf, nt, cout)
    sgemm = _sgemm()
    if sgemm is not None:
        # one GEMM per frequency tap (a row shift of the stack), each
        # added into the output by BLAS (beta = 1); the row-major arrays
        # are handed over as their Fortran-order transposes
        w = kern.reshape(kf, kk, cout)
        out[:] = bias
        for i in range(kf):
            r = sgemm(1.0, w[i].T, xs[i:i + nf].reshape(-1, kk).T, 1.0, out.T, overwrite_c=1)
            if not np.may_share_memory(r, out):
                out[:] = r.T                                 # a copy came back
        return out.reshape(nf, nt, cout)
    # without scipy: one GEMM against every frequency tap at once (kf *
    # cout columns), then the taps' outputs summed along their row shift
    w = kern.reshape(kf, kk, cout).transpose(1, 0, 2).reshape(kk, kf * cout)
    y = _buf(ws, ("wide", kf, kt, cin, cout), ((nf + kf - 1) * nt, kf * cout))
    np.matmul(xs.reshape(-1, kk), w, out=y)
    m = nf * nt
    np.add(y[0:m, 0:cout], bias, out=out)
    for i in range(1, kf):
        out += y[i * nt:i * nt + m, i * cout:(i + 1) * cout]
    return out.reshape(nf, nt, cout)


def _tall_nfft(nf, kf):
    return 1 << int(np.ceil(np.log2(nf + kf - 1)))


def _kernel_fft(kern, nfft):
    kf, kt, cin, cout = kern.shape
    rfft, _irfft = _rfft_pair()
    return np.conj(rfft(kern.reshape(kf, kt * cin, cout), nfft, axis=0)).astype(np.complex64)


def _rfft_pair() -> Tuple[Callable[..., Any], Callable[..., Any]]:
    # Any: the scipy.fft stubs type rfft/irfft results as Dispatchable tuples
    try:
        import scipy.fft as f
        return (lambda a, n, axis: f.rfft(a, n, axis=axis, workers=-1),
                lambda a, n, axis: f.irfft(a, n, axis=axis, workers=-1))
    except ImportError:
        return np.fft.rfft, np.fft.irfft


def _plan(layers, n_freq):
    """Fold every batch norm into the conv after it. With s, b the BN
    scale and shift, conv(pad0(s*x + b)) equals conv'(pad_v(x)) + c where
    conv' has the kernel scaled by s per input channel, pad_v pads with
    v = -b/s (so s*v + b = 0, the zero the net pads with) and c is the
    kernel summed against b over all taps. Needs s != 0; a BN with a zero
    scale stays a separate step. Returns (kern, bias, act, fill, bn,
    kern_fft) per conv."""
    steps, pending = [], None
    for layer in layers:
        if layer[0] == "bn":
            pending = layer
            continue
        _kind, kern, bias, act = layer
        kern = np.asarray(kern, np.float32)
        bias = np.asarray(bias, np.float32)
        fill, bn = None, None
        if pending is not None:
            s, b = pending[1].astype(np.float64), pending[2].astype(np.float64)
            if np.all(s != 0):
                k64 = kern.astype(np.float64)
                bias = (bias + np.einsum("ijco,c->o", k64, b)).astype(np.float32)
                kern = (k64 * s[None, None, :, None]).astype(np.float32)
                fill = (-b / s).astype(np.float32)
            else:
                bn = pending
            pending = None
        kf = kern.shape[0]
        kfft = _kernel_fft(kern, _tall_nfft(n_freq, kf)) if kf > 8 else None
        steps.append((kern, bias, act, fill, bn, kfft))
    if pending is not None:
        raise SalienceError("network ends in a batch norm")
    return steps


def _predict_np(h, layers, chunk=256, workers=None):
    """h (6, 360, T) -> salience (360, T), in time chunks with TIME_CONTEXT
    frames of context; at the true start and end of the signal each layer
    pads with zeros in time, as one Keras pass over the whole input does.
    Chunks run on `workers` threads (env TUNE_SALIENCE_THREADS, default
    2): the copies and sums between the BLAS calls are single
    threaded, so a few chunks at once keep the cores busy. Every chunk
    is computed the same way whatever the thread count."""
    x_all = np.ascontiguousarray(h.transpose(1, 2, 0), dtype=np.float32)   # (F, T, C)
    n_t = x_all.shape[1]
    steps = _plan(layers, x_all.shape[0])
    out = np.zeros((x_all.shape[0], n_t), dtype=np.float32)

    local = threading.local()

    def run(s):
        ws = local.__dict__.setdefault("ws", {})
        e = min(n_t, s + chunk)
        a, b = max(0, s - TIME_CONTEXT), min(n_t, e + TIME_CONTEXT)
        x = x_all[:, a:b, :]
        left, right = s - a, b - e           # context frames still to be consumed
        for kern, bias, act, fill, bn, kfft in steps:
            if bn is not None:
                x = x * bn[1] + bn[2]
            ht = (kern.shape[1] - 1) // 2
            # at the true start/end each layer zero pads ("same"); inside
            # the signal it is "valid" and eats ht frames of context
            pl = ht if a == 0 else 0
            pr = ht if b == n_t else 0
            x = _conv_np(x, kern, bias, (pl, pr), fill, kfft, ws)
            left -= 0 if pl else ht
            right -= 0 if pr else ht
            if act == "relu":
                np.maximum(x, 0, out=x)
            else:
                x = 1.0 / (1.0 + np.exp(-x))
        out[:, s:e] = x[:, left: x.shape[1] - right, 0]

    if workers is None:
        workers = int(os.environ.get("TUNE_SALIENCE_THREADS") or min(2, os.cpu_count() or 1))
    workers = max(1, workers)
    if workers > 1:
        # a multiple of `workers` chunks of at most `chunk` frames, so no
        # thread idles at the end
        n_chunks = -(-n_t // chunk)
        n_chunks = -(-n_chunks // workers) * workers
        chunk = max(1, -(-n_t // n_chunks))
    starts = list(range(0, n_t, chunk))
    workers = min(workers, len(starts))
    if workers == 1:
        for s in starts:
            run(s)
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(run, starts))
    return out


def _torch():
    if os.environ.get("TUNE_SALIENCE_BACKEND", "").lower() == "numpy":
        return None
    try:
        import torch
        return torch
    except Exception:
        return None


def _predict_torch(torch, h, layers):
    import torch.nn.functional as F
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # cuDNN runs float32 convolutions in TF32 by default on Ampere and
    # newer GPUs (10-bit mantissa): the map then drifts about 2e-4 from the
    # float32 NumPy forward. Full float32 keeps it within 1e-5.
    cudnn = torch.backends.cudnn
    with torch.no_grad(), cudnn.flags(enabled=cudnn.enabled, benchmark=cudnn.benchmark,
                                      deterministic=cudnn.deterministic, allow_tf32=False):
        x = torch.from_numpy(np.ascontiguousarray(h)).to(dev)[None]   # (1, 6, F, T)
        for layer in layers:
            if layer[0] == "bn":
                sc = torch.from_numpy(layer[1]).to(dev)[None, :, None, None]
                sh = torch.from_numpy(layer[2]).to(dev)[None, :, None, None]
                x = x * sc + sh
                continue
            _kind, kern, bias, act = layer
            kf, kt = kern.shape[:2]
            # Keras/TF "same": the odd pixel of padding goes after
            x = F.pad(x, ((kt - 1) // 2, kt - 1 - (kt - 1) // 2, (kf - 1) // 2, kf - 1 - (kf - 1) // 2))
            w = torch.from_numpy(np.ascontiguousarray(kern.transpose(3, 2, 0, 1))).to(dev)
            x = F.conv2d(x, w, torch.from_numpy(bias).to(dev))
            x = torch.relu(x) if act == "relu" else torch.sigmoid(x)
        return x[0, 0].cpu().numpy().astype(np.float32)


def predict(h: np.ndarray, layers=None, backend: str = "auto") -> np.ndarray:
    """Salience (360, frames) from an HCQT (6, 360, frames)."""
    layers = layers if layers is not None else _cached_layers()
    torch = _torch() if backend in ("auto", "torch") else None
    if backend == "torch" and torch is None:
        raise SalienceError("backend 'torch' asked for but torch is not importable")
    if torch is not None:
        return _predict_torch(torch, h, layers)
    return _predict_np(h, layers)


_LAYERS = {}


def _cached_layers():
    p = weights_path()
    if p not in _LAYERS:
        _LAYERS[p] = load_weights(p)
    return _LAYERS[p]


_MEMO = {}                 # in-process maps by audio key, oldest first


def _memo_budget() -> int:
    """Bytes of salience maps kept in memory (env TUNE_SALIENCE_MEMO_MB,
    default 256; 0 turns the memo off). A 3-minute track takes 23 MB."""
    try:
        return int(float(os.environ.get("TUNE_SALIENCE_MEMO_MB", "256")) * 2 ** 20)
    except ValueError:
        return 256 * 2 ** 20


def salience(y: np.ndarray, sr: int, cache_dir: Optional[str] = None) -> np.ndarray:
    """Melody salience (360, frames) of a signal. cache_dir (or env
    TUNE_SALIENCE_CACHE) keeps maps by audio hash on disk (float16). In
    one process the maps are also kept in memory (see _memo_budget), so
    the same audio never runs through the net twice; a repeat call
    returns what it would without the memo (with a cache_dir, the
    float16 map the cache file holds)."""
    cache_dir = cache_dir or os.environ.get("TUNE_SALIENCE_CACHE")
    a = np.ascontiguousarray(np.asarray(y, dtype=np.float32))
    key = hashlib.sha1(a.tobytes() + str(sr).encode() + WEIGHTS_SHA256.encode()).hexdigest()[:20]
    budget = _memo_budget()
    mkey = (key, weights_path(), cache_dir or "")
    if budget > 0 and mkey in _MEMO:
        _MEMO[mkey] = _MEMO.pop(mkey)                      # most recently used last
        return _MEMO[mkey].copy()
    sal = keep = None
    if cache_dir:
        p = os.path.join(cache_dir, key + ".npy")
        if os.path.isfile(p):
            sal = keep = np.load(p)
    if sal is None:
        sal = keep = predict(hcqt(y, sr))
        if cache_dir:
            # a later call reads the float16 file; the memo keeps the same
            keep = sal.astype(np.float16)
            os.makedirs(cache_dir, exist_ok=True)
            np.save(os.path.join(cache_dir, key + ".npy"), keep)
    if budget > 0 and keep is not None and keep.nbytes <= budget:
        _MEMO[mkey] = keep.copy()
        while sum(v.nbytes for v in _MEMO.values()) > budget:
            _MEMO.pop(next(iter(_MEMO)))
    return sal


# ---------------------------------------------------------------------------
# decoding

def bin_to_midi(b):
    return FMIN_MIDI + np.asarray(b, dtype=float) / (BINS_PER_OCTAVE / 12)


def midi_to_bin(m):
    return (np.asarray(m, dtype=float) - FMIN_MIDI) * (BINS_PER_OCTAVE / 12)


def decode_f0(sal: np.ndarray, thresh: float = VOICING_THRESH, min_midi: float = MIN_MIDI,
              max_midi: float = MAX_MIDI) -> np.ndarray:
    """One f0 track through a salience map (bins x frames): Viterbi over
    the bins from min_midi to max_midi plus an unvoiced state. A voiced
    frame scores log(salience), an unvoiced one log(thresh); a pitch
    change costs JUMP_COST per semitone (at most JUMP_COST_MAX), a
    voicing change VOICE_SWITCH_COST. Returns the bin per frame, -1 when
    unvoiced."""
    lo = max(0, int(np.ceil(midi_to_bin(min_midi) - 2)))
    hi = min(sal.shape[0], int(np.floor(midi_to_bin(max_midi) + 2)) + 1)
    s = np.clip(sal[lo:hi].astype(np.float64), 1e-4, 1.0)
    n_b, n_t = s.shape
    if n_t == 0 or n_b == 0:
        return np.full(n_t, -1, dtype=int)
    emit = np.log(s)
    emit_u = np.log(thresh)
    d = np.abs(np.arange(n_b)[:, None] - np.arange(n_b)[None, :]) / (BINS_PER_OCTAVE / 12)
    trans = -np.minimum(JUMP_COST * d, JUMP_COST_MAX)          # (to, from)
    v = emit[:, 0].copy()
    vu = emit_u
    back = np.zeros((n_t, n_b), dtype=np.int32)
    back_u = np.zeros(n_t, dtype=np.int32)                     # -1 from unvoiced, else bin
    for t in range(1, n_t):
        cand = v[None, :] + trans
        arg = np.argmax(cand, axis=1)
        best = cand[np.arange(n_b), arg]
        from_u = vu - VOICE_SWITCH_COST
        use_u = from_u > best
        back[t] = np.where(use_u, -1, arg)
        nv = np.where(use_u, from_u, best) + emit[:, t]
        jb = int(np.argmax(v))
        if vu >= v[jb] - VOICE_SWITCH_COST:
            nvu, back_u[t] = vu + emit_u, -1
        else:
            nvu, back_u[t] = v[jb] - VOICE_SWITCH_COST + emit_u, jb
        v, vu = nv, nvu
    path = np.full(n_t, -1, dtype=int)
    state = -1 if vu >= v.max() else int(np.argmax(v))
    for t in range(n_t - 1, -1, -1):
        path[t] = state
        if t == 0:
            break
        state = int(back_u[t]) if state == -1 else int(back[t, state])
    return np.where(path >= 0, path + lo, -1)


def f0_notes(path: np.ndarray, sal: np.ndarray, onsets=None, hop_sec: float = HOP / SR,
             min_sec: float = MIN_NOTE_SEC) -> List[Tuple[float, float, int, float]]:
    """Notes (onset_s, offset_s, midi, amp) from an f0 bin path. A note is
    a voiced run at one rounded MIDI pitch (a change shorter than min_sec
    is smoothed away); a run is split again at a re-attack: a salience dip
    under REATTACK_DIP of both sides, or an onset from `onsets` (pairs
    (time_s, midi) from a note detector) at that pitch. A note onset moves
    to a detector onset at its pitch within ONSET_SNAP_SEC. amp is the
    mean salience."""
    n_t = len(path)
    voiced = path >= 0
    midi = np.where(voiced, np.round(bin_to_midi(np.maximum(path, 0))).astype(int), -1)
    min_fr = max(1, int(round(min_sec / hop_sec)))
    # smooth short pitch blips: a run shorter than min_fr takes its neighbour's pitch
    runs = _runs(midi)
    for i, (a, b, m) in enumerate(runs):
        if m >= 0 and b - a < min_fr:
            prev = runs[i - 1][2] if i > 0 else -1
            nxt = runs[i + 1][2] if i + 1 < len(runs) else -1
            if prev >= 0 and (nxt < 0 or abs(prev - m) <= abs(nxt - m)):
                midi[a:b] = prev
            elif nxt >= 0:
                midi[a:b] = nxt
    sal_path = np.where(voiced, sal[np.maximum(path, 0), np.arange(n_t)], 0.0)
    ons = {}
    for t, m in (onsets or []):
        ons.setdefault(int(m), []).append(float(t))
    notes = []
    for a, b, m in _runs(midi):
        if m < 0 or b - a < min_fr:
            continue
        cuts = [a]
        # salience dips (decay then re-attack at the same pitch)
        for t in range(a + min_fr, b - min_fr):
            left = sal_path[max(a, t - min_fr):t].max()
            right = sal_path[t + 1:min(b, t + 1 + min_fr)].max()
            if (sal_path[t] < REATTACK_DIP * min(left, right) and sal_path[t] <= sal_path[t - 1]
                    and sal_path[t] <= sal_path[t + 1] and t - cuts[-1] >= min_fr):
                cuts.append(t)
        # detector onsets at this pitch inside the run
        for ts in ons.get(int(m), []):
            t = int(round(ts / hop_sec))
            if a + min_fr <= t <= b - min_fr and all(abs(t - c) >= min_fr for c in cuts):
                cuts.append(t)
        cuts = sorted(cuts) + [b]
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            if c1 - c0 < min_fr:
                continue
            start = c0
            if c0 == a and notes and notes[-1][2] != m:
                # a new pitch takes over the path only once the old note's
                # tail has decayed: start where its own salience rose
                start = _rise(sal, m, c0, max(int(round(notes[-1][0] / hop_sec)) + min_fr,
                                               c0 - int(round(BACKTRACK_SEC / hop_sec))))
            on = start * hop_sec
            near = [ts for ts in ons.get(int(m), []) if abs(ts - on) <= ONSET_SNAP_SEC]
            if near:
                on = min(near, key=lambda ts: abs(ts - on))
            amp = float(np.mean(sal_path[c0:c1])) if c1 > c0 else 0.0
            notes.append((on, c1 * hop_sec, int(m), amp))
    return notes


def _rise(sal, midi, c0, lo):
    """Earliest frame >= lo from which the salience at `midi` (within a
    semitone band) stays at least BACKTRACK_FRAC of its level at c0..c0+3."""
    b = int(round(float(midi_to_bin(midi))))
    band = sal[max(0, b - 2):b + 3].max(axis=0)
    ref = float(band[c0:c0 + 4].max()) if c0 < len(band) else 0.0
    t = c0
    while t - 1 >= max(0, lo) and band[t - 1] >= BACKTRACK_FRAC * ref:
        t -= 1
    return t


def _runs(labels):
    out, a = [], 0
    for t in range(1, len(labels) + 1):
        if t == len(labels) or labels[t] != labels[a]:
            out.append((a, t, int(labels[a])))
            a = t
    return out


def melody_notes(y: np.ndarray, sr: int, onsets=None, cache_dir: Optional[str] = None,
                 min_midi: float = MIN_MIDI):
    """Lead-melody notes (onset_s, offset_s, midi, amp) and the voiced
    share of salience peaks (a confidence) for a signal."""
    sal = salience(y, sr, cache_dir)
    path = decode_f0(sal, min_midi=min_midi)
    notes = f0_notes(path, sal, onsets)
    return notes, sal, path


# ---------------------------------------------------------------------------
# download

def download(dest: str = MODEL_DIR, log=print) -> str:
    """Fetch melody2.h5 and the repository's LICENSE into dest; the
    weights are checked against WEIGHTS_SHA256."""
    import urllib.request
    os.makedirs(dest, exist_ok=True)
    wpath = os.path.join(dest, WEIGHTS_NAME)
    for url, path in ((LICENSE_URL, os.path.join(dest, "LICENSE")), (WEIGHTS_URL, wpath)):
        req = urllib.request.Request(url, headers={"User-Agent": "tune-dsl"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if path == wpath:
            got = hashlib.sha256(data).hexdigest()
            if got != WEIGHTS_SHA256:
                raise SalienceError(f"melody2.h5 checksum mismatch: {got}")
        with open(path, "wb") as f:
            f.write(data)
        log(f"wrote {path} ({len(data)} bytes)")
    return wpath


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Deep Salience melody2 weights and salience maps")
    ap.add_argument("--download", action="store_true", help=f"download the weights into {MODEL_DIR}")
    ap.add_argument("--check", action="store_true", help="load the weights and print the layer shapes")
    a = ap.parse_args(argv)
    if a.download:
        download()
    if a.check or not a.download:
        for layer in load_weights():
            print(layer[0], layer[1].shape, layer[3] if layer[0] == "conv" else "")
    return 0


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.exit(main())
