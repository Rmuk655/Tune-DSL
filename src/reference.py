"""
Tune DSL — reference synthesizer (Python/numpy).

This is intentionally the simplest-possible correct implementation of
"note events -> samples". It exists to be the ground truth we numerically
diff the generated C++ output against, so a C++ bug that compiles and
runs but produces subtly wrong audio doesn't slip through silently.

No cleverness here on purpose: straightforward per-sample loops via
numpy vectorized ops, one waveform at a time, summed into a buffer.
"""

import math

import numpy as np

from indian_kit import INDIAN_KIT, kit_recipe, kit_seed
import mixing

SAMPLE_RATE = 44100
WAVEFORMS = ("sine", "square", "saw", "triangle", "pulse", "noise")


def _libm(fn, x: np.ndarray) -> np.ndarray:
    """fn (a math-module function) applied elementwise. math calls the C
    library like the C++ (std::tanh, std::exp2) and MLIR (--convert-math-to-libm)
    backends do; numpy's own SIMD tanh and exp2 differ from libm in the last
    bit for some inputs, which made the backends agree only by rounding luck."""
    return np.fromiter(map(fn, x.ravel().tolist()), dtype=np.float64, count=x.size).reshape(x.shape)


def _hash_u32(x: np.ndarray) -> np.ndarray:
    """Deterministic avalanche hash (triple32), used for the noise waveform.
    Same algorithm and same uint32 wraparound semantics must be replicated
    exactly in codegen.py's C++ output for the two backends to match.
    """
    x = x.astype(np.uint32)
    x = (x ^ (x >> np.uint32(16))) & np.uint32(0xFFFFFFFF)
    x = (x * np.uint32(0x7feb352d)) & np.uint32(0xFFFFFFFF)
    x = (x ^ (x >> np.uint32(15))) & np.uint32(0xFFFFFFFF)
    x = (x * np.uint32(0x846ca68b)) & np.uint32(0xFFFFFFFF)
    x = (x ^ (x >> np.uint32(16))) & np.uint32(0xFFFFFFFF)
    return x


# Band-limited (polyBLEP) oscillators, on with SemanticResult.bandlimit
# (tune.py --bandlimit / --polish). The naive saw, square and pulse jump
# by 2 within one sample, which folds harmonics above Nyquist back into
# the audio band (aliasing: about -21 dB under the harmonics at C4,
# -12 dB at C7). polyBLEP subtracts a two-sample polynomial step residual
# at every jump. The C++ (codegen.py) and MLIR (codegen_mlir.py) backends
# give these waveforms ids 6 / 7 / 8 and run the same operations in the
# same order; dt and 1/dt are per-note constants computed here once.
BANDLIMITED = ("saw", "square", "pulse")


def blep_step(step):
    """Per-sample (dt, 1/dt) from the per-sample phase step (frequency /
    sample rate) of a note whose pitch moves; dt at most 0.5."""
    dt = np.minimum(step, 0.5)
    return dt, 1.0 / dt


def blep_params(ev, bandlimit, sample_rate: int = SAMPLE_RATE):
    """(dt, 1/dt) of a band-limited note, or None (naive waveform). dt is
    the phase step per sample at the note's highest base frequency (the
    slide start or the target), at most 0.5. Notes whose pitch moves
    (slide, vibrato, bend) replace it by the per-sample step (blep_step)
    in _mix_events."""
    if not bandlimit or getattr(ev, "waveform", None) not in BANDLIMITED + ("supersaw",) \
            or ev.freq_hz is None:
        return None
    f = float(ev.freq_hz)
    sf = getattr(ev, "slide_from_freq", None)
    if sf is not None and float(sf) > f:
        f = float(sf)
    dt = min(f / sample_rate, 0.5)
    return dt, 1.0 / dt


def poly_blep(t: np.ndarray, dt: float, idt: float) -> np.ndarray:
    """The polyBLEP residual of a unit upward step at phase 0:
        t < dt      x = t/dt:      (x + x - x*x) - 1
        t > 1 - dt  x = (t-1)/dt:  ((x*x + x) + x) + 1
        otherwise   0
    (1/dt is passed in, so every backend multiplies by the same constant)."""
    x1 = t * idt
    a = ((x1 + x1) - x1 * x1) - 1.0
    x2 = (t - 1.0) * idt
    b = ((x2 * x2 + x2) + x2) + 1.0
    return np.where(t < dt, a, np.where(t > 1.0 - dt, b, 0.0))


# Opt-in synth timbres (`instrument lead = supersaw`). Each is a pure
# function of the note's unwrapped phase `raw` (cycles since the note
# start), its wrapped phase and the time t since the note start, so a
# slide, vibrato or bend moves every partial together. Detuned voices
# run at raw * ratio + offset. The C++ (codegen.py) and MLIR
# (codegen_mlir.py) backends give them ids 9 / 10 / 11 / 12 (13 / 14
# for the harmonic stacks below) and repeat the same operations in the
# same order.
TIMBRES = ("supersaw", "warmpad", "subbass", "epiano", "flute", "bowed")
_K60 = -6.907755278982137        # ln(1e-3): exponential decay to -60 dB

# Harmonic-stack timbres: the fundamental plus harmonics 2..8 at fixed
# weights, then one gain. The weights were fitted to the Demucs stems of a
# recording, per harmonic, as median levels over every note of the part
# (docs/architecture/SOUNDFONT.md, "Melodic timbres"). The gain is
# 1 / sqrt(1 + sum of w^2), so a held note has the RMS of a sine:
#   flute  a soft lead fitted to a sung line: harmonics 2-5 at -21 to
#          -25 dB, falling to -40 dB by the 8th
#   bowed  a bright string lead: -6 dB at the 2nd, about -7 dB per
#          harmonic after it
# sin(k a) comes from the Chebyshev recurrence s_k = 2 cos(a) s_(k-1) -
# s_(k-2), so one sin and one cos per sample give all eight partials.
HARMONIC_TIMBRES = {
    # name: ((w2, w3, w4, w5, w6, w7, w8), gain)
    "flute": ((0.0881, 0.0617, 0.0653, 0.0501, 0.0221, 0.0163, 0.0082), 0.9906),
    "bowed": ((0.3936, 0.1659, 0.0776, 0.0407, 0.024, 0.0126, 0.0176), 0.9162),
}


def harmonic_stack(phase: np.ndarray, weights, gain: float) -> np.ndarray:
    """sin a + w2 sin 2a + ... + w8 sin 8a, times gain (a = 2 pi phase)."""
    a = 2 * np.pi * phase
    s1 = np.sin(a)
    c = np.cos(a)
    c2 = c + c
    prev = s1
    cur = c2 * s1
    acc = s1 + weights[0] * cur
    for w in weights[1:]:
        nxt = c2 * cur - prev
        prev = cur
        cur = nxt
        acc = acc + w * cur
    return acc * gain


def _frac(raw: np.ndarray, ratio: float, offset: float) -> np.ndarray:
    q = raw * ratio + offset
    return q - np.floor(q)


def _soft_voice(p: np.ndarray) -> np.ndarray:
    """warmpad voice: fundamental with weak 2nd and 3rd harmonics (sin 2a
    and sin 3a from sin a and cos a), a gently low-passed spectrum."""
    s = np.sin(2 * np.pi * p)
    c = np.cos(2 * np.pi * p)
    h2 = (s + s) * c
    h3 = s * (3.0 - 4.0 * (s * s))
    return (s + 0.25 * h2) + 0.08 * h3


def timbre_sample(waveform: str, raw: np.ndarray, phase: np.ndarray, t: np.ndarray,
                  blep=None) -> np.ndarray:
    """One of TIMBRES. blep = (dt, 1/dt) (--bandlimit) makes the supersaw's
    three saws band-limited with the note's step."""
    if waveform == "supersaw":
        # three saws: centre, +12 cents and -12 cents, fixed start phases
        ps = (phase, _frac(raw, 1.007, 0.31), _frac(raw, 0.993, 0.67))
        saws = [2.0 * p - 1.0 for p in ps]
        if blep is not None:
            saws = [s - poly_blep(p, blep[0], blep[1]) for s, p in zip(saws, ps)]
        return ((saws[0] + 0.7 * saws[1]) + 0.7 * saws[2]) * 0.42
    if waveform == "warmpad":
        # three soft voices, +-7 cents apart: a slow chorus
        v0 = _soft_voice(phase)
        v1 = _soft_voice(_frac(raw, 1.004, 0.23))
        v2 = _soft_voice(_frac(raw, 0.996, 0.61))
        return ((v0 + 0.4 * v1) + 0.4 * v2) * 0.5
    if waveform == "subbass":
        # sine fundamental, a sine one octave below, weak 2nd and 3rd harmonics
        s = np.sin(2 * np.pi * phase)
        c = np.cos(2 * np.pi * phase)
        sub = np.sin(2 * np.pi * _frac(raw, 0.5, 0.0))
        h2 = (s + s) * c
        h3 = s * (3.0 - 4.0 * (s * s))
        return (((s + 0.5 * sub) + 0.3 * h2) + 0.15 * h3) * 0.7
    if waveform == "epiano":
        # two-operator FM, ratio 1: the index falls from 1.9 to 0.3 (bright
        # attack, mellow tail) and the tone decays to -60 dB in 3 s
        a = 2 * np.pi * phase
        index = 0.3 + 1.6 * np.exp(_K60 * t / 0.8)
        return np.sin(a + index * np.sin(a)) * np.exp(_K60 * t / 3.0)
    if waveform in HARMONIC_TIMBRES:
        weights, gain = HARMONIC_TIMBRES[waveform]
        return harmonic_stack(phase, weights, gain)
    raise ValueError(f"unknown timbre {waveform!r}")


def waveform_sample(waveform: str, phase: np.ndarray, idx: "np.ndarray | None" = None,
                    blep=None, raw: "np.ndarray | None" = None,
                    t: "np.ndarray | None" = None) -> np.ndarray:
    """phase is in [0, 1) per-sample, representing position within one cycle.
    idx (absolute sample index) is only used by "noise", which ignores phase.
    blep = (dt, 1/dt) from blep_params makes saw / square / pulse band-limited.
    The TIMBRES also need raw (unwrapped phase) and t (seconds into the note)."""
    if waveform in TIMBRES:
        assert raw is not None and t is not None, "timbres need raw phase and time"
        return timbre_sample(waveform, raw, phase, t, blep)
    if blep is not None and waveform in BANDLIMITED:
        dt, idt = blep
        if waveform == "saw":
            return (2.0 * phase - 1.0) - poly_blep(phase, dt, idt)
        off = 0.5 if waveform == "square" else 0.75
        naive = waveform_sample(waveform, phase)
        q = phase + off
        q = q - np.floor(q)
        v = (naive + poly_blep(phase, dt, idt)) - poly_blep(q, dt, idt)
        if waveform == "pulse":
            # the 25 % pulse averages -0.5: lift it to zero mean, so notes
            # do not start and stop with a DC step (a low thump)
            v = v + 0.5
        return v
    if waveform == "sine":
        return np.sin(2 * np.pi * phase)
    if waveform == "square":
        return np.where(phase < 0.5, 1.0, -1.0)
    if waveform == "saw":
        return 2.0 * phase - 1.0
    if waveform == "triangle":
        return 2.0 * np.abs(2.0 * phase - 1.0) - 1.0
    if waveform == "pulse":  # fixed 25% duty cycle
        return np.where(phase < 0.25, 1.0, -1.0)
    if waveform == "noise":
        assert idx is not None, "noise needs absolute sample indices"
        h = _hash_u32(idx)
        return (h.astype(np.float64) / 4294967295.0) * 2.0 - 1.0
    raise ValueError(f"unknown waveform {waveform!r}")


def beats_to_seconds(beats: float, tempo_bpm: float) -> float:
    # 1 beat = 1 quarter note by convention; tempo_bpm = quarter notes / min
    return beats * (60.0 / tempo_bpm)


def apply_lowpass(buffer: np.ndarray, cutoff_hz: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Simple one-pole IIR low-pass filter: y[n] = y[n-1] + a*(x[n]-y[n-1]).
    Inherently sequential (each output depends on the previous), so this
    can't be vectorized with numpy ops -- a plain loop is used, matching
    exactly what the C++ side does (same recurrence, same order)."""
    if cutoff_hz <= 0 or len(buffer) == 0:
        return buffer
    dt = 1.0 / sample_rate
    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    alpha = dt / (rc + dt)
    if buffer.dtype == np.float64:
        # float64 buffers (every render path) loop over plain Python floats:
        # the same IEEE double ops as numpy scalars, so bit-identical, but
        # several times faster. scipy's lfilter is not used: its different
        # operation order would change the bits that the C++/MLIR parity
        # and the saved example WAVs rely on.
        vals = buffer.tolist()
        prev = 0.0
        for i, x in enumerate(vals):
            prev = prev + alpha * (x - prev)
            vals[i] = prev
        return np.array(vals, dtype=np.float64)
    out = np.empty_like(buffer)
    prev = 0.0
    for i in range(len(buffer)):
        prev = prev + alpha * (buffer[i] - prev)
        out[i] = prev
    return out


def apply_delay(buffer: np.ndarray, delay_sec: float, feedback: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Feedback delay line: y[n] = x[n] + feedback*y[n - delay_samples].
    Extends the buffer to let the delay tail ring out."""
    delay_samples = int(round(delay_sec * sample_rate))
    if delay_samples <= 0 or len(buffer) == 0:
        return buffer
    tail = delay_samples * 4  # let a few repeats ring out audibly
    out = np.zeros(len(buffer) + tail, dtype=np.float64)
    out[:len(buffer)] = buffer
    # y[n] only reads y[n - d], so each block of d samples depends only on
    # the block before it: vectorize block-wise. Per element this is the
    # same x + y[n-d]*feedback as the sample loop, so it is exact.
    out[:delay_samples] += 0.0
    for lo in range(delay_samples, len(out), delay_samples):
        hi = min(lo + delay_samples, len(out))
        out[lo:hi] = out[lo:hi] + out[lo - delay_samples:hi - delay_samples] * feedback
    return out


def apply_highpass(buffer: np.ndarray, cutoff_hz: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """One-pole high-pass: y[n] = alpha*(y[n-1] + x[n] - x[n-1]).
    Sequential recurrence, same reasoning as apply_lowpass -- a plain loop,
    matched exactly by the C++ side."""
    if cutoff_hz <= 0 or len(buffer) == 0:
        return buffer
    dt = 1.0 / sample_rate
    rc = 1.0 / (2.0 * np.pi * cutoff_hz)
    alpha = rc / (rc + dt)
    if buffer.dtype == np.float64:
        vals = buffer.tolist()      # plain-float loop, as in apply_lowpass
        prev_y = 0.0
        prev_x = vals[0]
        for i, x in enumerate(vals):
            prev_y = alpha * (prev_y + x - prev_x)
            vals[i] = prev_y
            prev_x = x
        return np.array(vals, dtype=np.float64)
    out = np.empty_like(buffer)
    prev_y = 0.0
    prev_x = buffer[0]
    for i in range(len(buffer)):
        x = buffer[i]
        prev_y = alpha * (prev_y + x - prev_x)
        out[i] = prev_y
        prev_x = x
    return out


def apply_distortion(buffer: np.ndarray, drive: float) -> np.ndarray:
    """Soft-clipping saturation via tanh, normalized so an input at exactly
    +/-1 maps to output +/-1 (peak-preserving soft clip). Purely elementwise
    (no history needed), so -- unlike lowpass/delay/highpass -- this
    vectorizes trivially and so does its C++ equivalent (no sequential
    dependency between samples)."""
    if drive <= 0 or len(buffer) == 0:
        return buffer
    norm = math.tanh(drive)
    if norm < 1e-9:
        return buffer
    return _libm(math.tanh, drive * buffer) / norm


def apply_tremolo(buffer: np.ndarray, rate_hz: float, depth: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Amplitude modulation by a slow sine LFO: y[n] = x[n] * (1 - depth*(0.5+0.5*sin(2*pi*rate*t))).
    depth=0 is a no-op, depth=1 fully pulses down to silence at the LFO's
    trough. Elementwise like distortion -- no sequential dependency."""
    if rate_hz <= 0 or depth <= 0 or len(buffer) == 0:
        return buffer
    depth = min(depth, 1.0)
    t = np.arange(len(buffer), dtype=np.float64) / sample_rate
    lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * rate_hz * t)
    return buffer * (1.0 - depth * lfo)


def _noise(n: int, seed: int) -> np.ndarray:
    """Deterministic white noise in [-1, 1] from the triple32 hash."""
    idx = np.arange(n, dtype=np.int64) + seed
    return (_hash_u32(idx).astype(np.float64) / 4294967295.0) * 2.0 - 1.0


# The reverb FFT is the same algorithm, in the same operation order, as the
# C++ (codegen.fx_reverb) and MLIR (@apply_reverb) backends, so all three give
# bit-identical doubles by construction rather than by rounding luck:
#   - twiddles cos/-sin of (2*pi*k)/n from the C library (math.cos/math.sin,
#     which call libm like std::cos and the MLIR math.cos lowering);
#   - forward: radix-2 decimation in frequency, natural order in,
#     bit-reversed order out, butterfly a' = u + v, b' = (u - v) * w;
#   - spectra multiplied in bit-reversed order, (a*c - b*d, a*d + b*c);
#   - inverse: radix-2 decimation in time with conjugate twiddles,
#     bit-reversed order in, natural order out, then times 1/n;
#   - the IR energy is summed left to right (np.cumsum, not np.sum's
#     pairwise sum) and the envelope uses math.exp.
# numpy.fft (pocketfft) uses other factorizations and summation orders, so its
# result differs from the backends in the last bits.
_TWIDDLES = {}


def _twiddles(n: int):
    """(cos, -sin) of (2*pi*k)/n for k < n/2, cached for the last few sizes."""
    tw = _TWIDDLES.get(n)
    if tw is None:
        ang = (6.283185307179586 * np.arange(n // 2, dtype=np.float64)) / float(n)
        tw = (np.array([math.cos(a) for a in ang.tolist()]),
              -np.array([math.sin(a) for a in ang.tolist()]))
        if len(_TWIDDLES) >= 4:
            _TWIDDLES.clear()
        _TWIDDLES[n] = tw
    return tw


def _dif_butterflies(ur, vr, ui, vi, w_r, w_i, t1, t2, t3):
    """a' = u + v, b' = ((u-v).re*w.re - (u-v).im*w.im,
    (u-v).re*w.im + (u-v).im*w.re), in place, as the C++ dif_stage."""
    dr = np.subtract(ur, vr, out=t1)
    di = np.subtract(ui, vi, out=t2)
    np.add(ur, vr, out=ur)
    np.add(ui, vi, out=ui)
    np.multiply(dr, w_r, out=vr)
    np.multiply(di, w_i, out=t3)
    np.subtract(vr, t3, out=vr)
    np.multiply(dr, w_i, out=vi)
    np.multiply(di, w_r, out=t3)
    np.add(vi, t3, out=vi)


def _dit_butterflies(ur, xr, ui, xi, w_r, w_i, t1, t2, t3):
    """v = (x.re*w.re + x.im*w.im, x.im*w.re - x.re*w.im), a' = u + v,
    b' = u - v, in place, as the C++ dit_stage."""
    vr = np.multiply(xr, w_r, out=t1)
    vi = np.multiply(xi, w_r, out=t2)
    np.multiply(xi, w_i, out=t3)
    np.add(vr, t3, out=vr)
    np.multiply(xr, w_i, out=t3)
    np.subtract(vi, t3, out=vi)
    np.subtract(ur, vr, out=xr)
    np.subtract(ui, vi, out=xi)
    np.add(ur, vr, out=ur)
    np.add(ui, vi, out=ui)


_FFT_BLOCK = 1 << 14  # stages with a span up to this run block by block


def _stage_list(re, im, spans, butterflies, wr, wi, buf, n):
    for span in spans:
        half = span >> 1
        r = re.reshape(-1, span)
        i = im.reshape(-1, span)
        w_r = wr[::n // span]
        w_i = wi[::n // span]
        if half >= 64:
            m = len(re) // 2
            t1, t2, t3 = (b[:m].reshape(-1, half) for b in buf)
            butterflies(r[:, :half], r[:, half:], i[:, :half], i[:, half:], w_r, w_i, t1, t2, t3)
        else:
            m = len(re) // span
            t1, t2, t3 = buf[0, :m], buf[1, :m], buf[2, :m]
            for j in range(half):
                butterflies(r[:, j], r[:, half + j], i[:, j], i[:, half + j],
                            w_r[j], w_i[j], t1, t2, t3)


def _fft_stages(re: np.ndarray, im: np.ndarray, spans, butterflies) -> None:
    """Runs one radix-2 stage per span over re/im in place. A stage is
    whole-array numpy ops on (blocks, half) views, so every element sees the
    same IEEE double ops as the C++ loop; with a short half the views are
    taken one column at a time instead (long strided rows are much faster
    in numpy than many short ones; the arithmetic is the same). A stage
    whose span fits in _FFT_BLOCK only mixes values inside one aligned
    block, so those stages run block by block while the block is in cache;
    the order of independent butterflies does not change any result."""
    n = len(re)
    wr, wi = _twiddles(n)
    buf = np.empty((3, n // 2))
    big = [s for s in spans if s > _FFT_BLOCK]
    small = [s for s in spans if s <= _FFT_BLOCK]
    first_big = bool(spans) and spans[0] > _FFT_BLOCK
    if first_big:
        _stage_list(re, im, big, butterflies, wr, wi, buf, n)
    if small:
        b = min(n, _FFT_BLOCK)
        for c in range(0, n, b):
            _stage_list(re[c:c + b], im[c:c + b], small, butterflies, wr, wi, buf, n)
    if not first_big:
        _stage_list(re, im, big, butterflies, wr, wi, buf, n)


def _fft_dif(re: np.ndarray, im: np.ndarray) -> None:
    """In-place forward FFT (e^{-2 pi i k t / n}): radix-2 decimation in
    frequency, natural order in, bit-reversed order out."""
    n = len(re)
    _fft_stages(re, im, [n >> s for s in range(n.bit_length() - 1)], _dif_butterflies)


def _ifft_dit(re: np.ndarray, im: np.ndarray) -> None:
    """In-place unscaled inverse FFT: radix-2 decimation in time with
    conjugate twiddles, bit-reversed order in, natural order out."""
    n = len(re)
    _fft_stages(re, im, [2 << s for s in range(n.bit_length() - 1)], _dit_butterflies)


def apply_reverb(buffer: np.ndarray, decay_sec: float, mix: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Convolution reverb: y = (1-mix)*dry + mix*(dry * IR). The impulse
    response is deterministic hash noise under an exponential envelope that
    falls 60 dB over decay_sec, scaled to unit energy. FFT convolution with
    the radix-2 FFT above; the buffer grows by decay_sec so the tail rings out."""
    n_ir = int(round(decay_sec * sample_rate))
    if n_ir <= 0 or len(buffer) == 0:
        return buffer
    t = np.arange(n_ir, dtype=np.float64) / sample_rate
    env = np.array([math.exp(a) for a in (-6.907755278982137 * t / decay_sec).tolist()])
    ir = _noise(n_ir, 0x5EED) * env
    ir = ir / np.sqrt(np.cumsum(ir * ir)[-1])
    out_len = len(buffer) + n_ir
    nfft = 1 << (out_len - 1).bit_length()
    xr = np.zeros(nfft)
    xr[:len(buffer)] = buffer
    xi = np.zeros(nfft)
    hr = np.zeros(nfft)
    hr[:n_ir] = ir
    hi = np.zeros(nfft)
    _fft_dif(xr, xi)
    _fft_dif(hr, hi)
    yr = xr * hr - xi * hi
    yi = xr * hi + xi * hr
    _ifft_dit(yr, yi)
    wet = yr[:out_len] * (1.0 / nfft)
    dry = np.zeros(out_len, dtype=np.float64)
    dry[:len(buffer)] = buffer
    return (1.0 - mix) * dry + mix * wet


def apply_effects(buffer: np.ndarray, effects, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    for name, args in effects:
        if name == "lowpass":
            buffer = apply_lowpass(buffer, args[0], sample_rate)
        elif name == "delay":
            buffer = apply_delay(buffer, args[0], args[1], sample_rate)
        elif name == "highpass":
            buffer = apply_highpass(buffer, args[0], sample_rate)
        elif name == "distortion":
            buffer = apply_distortion(buffer, args[0])
        elif name == "tremolo":
            buffer = apply_tremolo(buffer, args[0], args[1], sample_rate)
        elif name == "reverb":
            buffer = apply_reverb(buffer, args[0], args[1], sample_rate)
        else:
            raise ValueError(f"unknown effect {name!r}")
    return buffer


def apply_bus_effects(buffer: np.ndarray, effects, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """A send bus's chain: apply_effects, except that a delay returns its
    echoes only (y - x: the dry signal already reaches the mix through
    the track), so the first echo comes back at the feedback level."""
    for name, args in effects:
        if name == "delay":
            dry = buffer
            buffer = apply_delay(buffer, args[0], args[1], sample_rate)
            if buffer is not dry:
                buffer[:len(dry)] = buffer[:len(dry)] - dry
            else:
                buffer = buffer - dry
        else:
            buffer = apply_effects(buffer, [(name, args)], sample_rate)
    return buffer


def bus_return_gains(stereo: bool):
    """A bus return is centered: the equal-power pan gains at pan 0
    (as a track with pan 0), or 1 in a mono mix."""
    if not stereo:
        return None
    angle = (0.0 + 1.0) * np.pi / 4.0
    return np.cos(angle), np.sin(angle)


def _sweep(t: np.ndarray, f_start: float, f_end: float, sweep_sec: float, sample_rate: int) -> np.ndarray:
    """sin of a pitch sweep that glides exponentially from f_start toward
    f_end (phase = running integral of the frequency)."""
    freq = f_end + (f_start - f_end) * np.exp(-t / sweep_sec)
    phase = np.cumsum(freq) / sample_rate
    return np.sin(2 * np.pi * (phase - freq[0] / sample_rate))


def _decay(t: np.ndarray, length_sec: float) -> np.ndarray:
    # exponential decay to -60 dB at length_sec
    return np.exp(-6.907755278982137 * t / length_sec)


_KIT_CACHE = {}

def _tonal_voice(name, tune_hz, n, t, noise, sample_rate):
    """An INDIAN_KIT stroke: damped partials, then the glide, then the
    noise transient, summed in that order (the backends repeat it)."""
    _, partials, glide, nz = kit_recipe(name, tune_hz)
    wave = np.zeros(n)
    for f, amp, dec in partials:
        wave = wave + amp * np.sin(2 * np.pi * f * t) * _decay(t, dec)
    if glide is not None:
        f0, f1, sweep_sec, amp, dec = glide
        wave = wave + amp * _sweep(t, f0, f1, sweep_sec, sample_rate) * _decay(t, dec)
    if nz is not None:
        amp, dec, cutoff, lp = nz
        h = apply_highpass(noise, cutoff, sample_rate) if cutoff > 0 else noise
        if lp > 0:
            h = apply_lowpass(h, lp, sample_rate)
        wave = wave + amp * h * _decay(t, dec)
    return wave


def kit_voice(name: str, sample_rate: int = SAMPLE_RATE, tune_hz=None) -> np.ndarray:
    """Synthesized drum voice for one kit piece, at full velocity. Fully
    deterministic (hash noise, fixed seeds) and cached. A hit rings for
    the voice's natural length, not its notated duration. tune_hz moves
    the Indian pieces (INDIAN_KIT); the other pieces ignore it."""
    if name not in INDIAN_KIT:
        tune_hz = None
    key = (name, sample_rate, tune_hz)
    if key in _KIT_CACHE:
        return _KIT_CACHE[key]
    length = INDIAN_KIT[name][0] if name in INDIAN_KIT else {
        "kick": 0.35, "snare": 0.18, "rim": 0.04, "clap": 0.2, "hihat": 0.05,
        "pedalhat": 0.08, "openhat": 0.35, "lowtom": 0.4, "midtom": 0.35,
        "hitom": 0.3, "crash": 1.2, "ride": 1.2, "tambourine": 0.25,
        "cowbell": 0.3, "shaker": 0.12}[name]
    n = int(round(length * sample_rate))
    t = np.arange(n, dtype=np.float64) / sample_rate
    seed = kit_seed(name)
    noise = _noise(n, seed)
    env = _decay(t, length)
    if name in INDIAN_KIT:
        wave = _tonal_voice(name, tune_hz, n, t, noise, sample_rate)
    elif name == "kick":
        wave = _sweep(t, 150.0, 50.0, 0.05, sample_rate) * env
    elif name == "snare":
        wave = 0.5 * np.sin(2 * np.pi * 185.0 * t) * _decay(t, 0.1) \
            + 0.7 * apply_highpass(noise, 1500.0, sample_rate) * env
    elif name == "rim":
        wave = (0.6 * np.sin(2 * np.pi * 1700.0 * t)
                + 0.4 * apply_highpass(noise, 3000.0, sample_rate)) * env
    elif name == "clap":
        bursts = np.zeros(n)
        for start in (0.0, 0.011, 0.022):         # three quick bursts, then the tail
            tt = t - start
            bursts += np.where(tt >= 0, _decay(np.maximum(tt, 0.0), 0.02), 0.0)
        wave = apply_highpass(noise, 1000.0, sample_rate) * np.maximum(bursts, 0.3 * env)
    elif name in ("hihat", "pedalhat", "openhat", "shaker"):
        cutoff = 5000.0 if name == "shaker" else 7000.0
        wave = apply_highpass(noise, cutoff, sample_rate) * env
    elif name in ("lowtom", "midtom", "hitom"):
        f0, f1 = {"lowtom": (110.0, 80.0), "midtom": (150.0, 110.0),
                  "hitom": (200.0, 150.0)}[name]
        wave = _sweep(t, f0, f1, 0.08, sample_rate) * env
    elif name in ("crash", "ride"):
        squares = np.asarray(sum(np.where(np.mod(f * t, 1.0) < 0.5, 1.0, -1.0)
                                 for f in (296.0, 383.0, 517.0, 673.0, 811.0)))
        noise_amt = 0.8 if name == "crash" else 0.35
        wave = (noise_amt * apply_highpass(noise, 4000.0, sample_rate)
                + 0.1 * apply_highpass(squares, 2000.0, sample_rate)) * env
    elif name == "tambourine":
        jingle = 0.5 + 0.5 * np.sin(2 * np.pi * 18.0 * t)
        wave = apply_highpass(noise, 6000.0, sample_rate) * env * jingle
    elif name == "cowbell":
        wave = 0.5 * (np.where(np.mod(540.0 * t, 1.0) < 0.5, 1.0, -1.0)
                      + np.where(np.mod(800.0 * t, 1.0) < 0.5, 1.0, -1.0)) * env
    else:
        raise ValueError(f"unknown kit piece {name!r}")
    peak = np.max(np.abs(wave))
    if peak > 0:
        wave = wave / peak
    wave[:min(n, 22)] *= np.linspace(0.0, 1.0, min(n, 22))   # 0.5 ms click guard
    _KIT_CACHE[key] = wave
    return wave


def _event_seconds(ev, tempo_bpm):
    """(start_sec, dur_sec): the tempo-map values when the analyzer set
    them, else the legacy beats * (60 / tempo). With one tempo both are
    bit-identical (see semantic._beat_to_sec)."""
    start_sec = getattr(ev, "start_sec", None)
    dur_sec = getattr(ev, "dur_sec", None)
    if start_sec is None or dur_sec is None:
        start_sec = beats_to_seconds(ev.start_beat, tempo_bpm)
        dur_sec = beats_to_seconds(ev.duration_beats, tempo_bpm)
    return start_sec, dur_sec


def mod_phase(ev, n: int, sample_rate: int, slide_from=None, with_step=False,
              unwrapped=False):
    """Phase of a note whose pitch moves (vibrato and/or a bend curve,
    optionally on top of a slide). Pitch offset in semitones at t:
        bend(u), u = t/T: piecewise linear through the note's points
        vib(t) = depth*sin(2*pi*rate*(t - delay)) once t >= delay
    f(t) = base(t) * 2**((bend + vib)/12), base = f or the slide ramp.
    Phase is the running sum of f/sr (the integral of frequency), added
    sample by sample in order so the C++ and MLIR backends can repeat
    the exact same additions."""
    from semantic import bend_segments
    t = np.arange(n, dtype=np.float64) / sample_rate
    T = n / sample_rate
    u = t / T
    bend = getattr(ev, "bend", None)
    if bend is not None:
        segs = bend_segments(bend)
        semis = np.full(n, segs[0][1])
        for x, y, slope in segs:
            semis = np.where(u >= x, y + slope * (u - x), semis)
    else:
        semis = np.zeros(n)
    vib = getattr(ev, "vibrato", None)
    if vib is not None:
        rate, depth, delay = vib
        w = 2.0 * np.pi * rate
        semis = semis + np.where(t >= delay, depth * np.sin(w * (t - delay)), 0.0)
    if slide_from is not None:
        base = slide_from + (ev.freq_hz - slide_from) * u
    else:
        base = np.full(n, ev.freq_hz)
    freq = base * _libm(math.exp2, semis / 12.0)
    step = freq / sample_rate
    raw = np.empty(n, dtype=np.float64)
    raw[0] = 0.0
    raw[1:] = np.cumsum(step[:-1])
    if unwrapped:
        # (unwrapped phase, per-sample phase step): the timbres use both
        return raw, step
    if with_step:
        # (phase, per-sample phase step): the step feeds polyBLEP
        return np.mod(raw, 1.0), step
    return np.mod(raw, 1.0)


def _mix_events(buffer: np.ndarray, note_events, tempo_bpm: float, sample_rate: int,
                gains=None, bandlimit=False) -> np.ndarray:
    """Adds every event into buffer (returned; it grows only for drum-hit
    tails). gains maps instrument name -> gain; amplitude is velocity*gain.
    bandlimit: polyBLEP saw / square / pulse (blep_params)."""
    for ev in note_events:
        gain = 1.0
        if gains is not None:
            gain = gains.get(getattr(ev, "instrument", None), 1.0)
        drum = getattr(ev, "drum", None)
        if drum is not None:
            start_sec, _ = _event_seconds(ev, tempo_bpm)
            start_sample = int(round(start_sec * sample_rate))
            voice = kit_voice(drum, sample_rate, getattr(ev, "drum_tune", None)) \
                * (ev.velocity * gain)
            end_sample = start_sample + len(voice)
            if end_sample > len(buffer):
                buffer = np.concatenate([buffer, np.zeros(end_sample - len(buffer))])
            buffer[start_sample:end_sample] += voice
            continue
        if ev.freq_hz is None:
            continue  # rest: contributes silence, nothing to add
        start_sec, dur_sec = _event_seconds(ev, tempo_bpm)
        start_sample = int(round(start_sec * sample_rate))
        n = int(round(dur_sec * sample_rate))
        if n <= 0:
            continue
        t = np.arange(n, dtype=np.float64) / sample_rate

        slide_from = getattr(ev, "slide_from_freq", None)
        blep = blep_params(ev, bandlimit, sample_rate)
        raw = None
        if getattr(ev, "vibrato", None) is not None or getattr(ev, "bend", None) is not None:
            if ev.waveform in TIMBRES:
                raw, step = mod_phase(ev, n, sample_rate, slide_from, unwrapped=True)
                phase = np.mod(raw, 1.0)
                if blep is not None:
                    blep = blep_step(step)
            elif blep is not None:
                phase, step = mod_phase(ev, n, sample_rate, slide_from, with_step=True)
                blep = blep_step(step)
            else:
                phase = mod_phase(ev, n, sample_rate, slide_from)
        elif slide_from is not None:
            # Frequency ramps linearly from f1 to f2 over the note's
            # actual duration T: f(t) = f1 + (f2-f1)*(t/T). Phase is the
            # PHYSICAL integral of frequency over time, not frequency
            # itself times t (that shortcut would silently produce a
            # discontinuous, audibly wrong glide) --
            #   phase(t) = integral_0^t f(u) du
            #            = f1*t + (f2-f1)*t^2/(2T)
            f1 = slide_from
            f2 = ev.freq_hz
            T = n / sample_rate  # actual rendered duration, matches sample count exactly
            phase_raw = f1 * t + (f2 - f1) * (t * t) / (2.0 * T)
            phase = np.mod(phase_raw, 1.0)
            raw = phase_raw
            if blep is not None:
                # instantaneous frequency f1 + (f2-f1)*t/T, per sample
                blep = blep_step((f1 + ((f2 - f1) * t) / T) / sample_rate)
        else:
            raw = ev.freq_hz * t
            phase = np.mod(raw, 1.0)

        idx = start_sample + np.arange(n, dtype=np.int64)
        assert isinstance(phase, np.ndarray)
        wave = waveform_sample(ev.waveform, phase, idx, blep, raw, t)

        # envelope: per-instrument attack/release override if given,
        # otherwise the default short 5ms fade (click prevention). Each
        # side is independently clamped to half the note length.
        default_fade = int(0.005 * sample_rate)
        attack_sec = getattr(ev, "attack_sec", None)
        release_sec = getattr(ev, "release_sec", None)
        attack_samples = int(round(attack_sec * sample_rate)) if attack_sec is not None else default_fade
        release_samples = int(round(release_sec * sample_rate)) if release_sec is not None else default_fade
        attack_samples = min(attack_samples, n // 2)
        release_samples = min(release_samples, n // 2)

        env = np.ones(n, dtype=np.float64)
        if attack_samples > 0:
            env[:attack_samples] = np.linspace(0.0, 1.0, attack_samples)
        if release_samples > 0:
            env[-release_samples:] = np.linspace(1.0, 0.0, release_samples)
        wave = wave * env

        velocity = getattr(ev, "velocity", 1.0)
        # gain folds into the amplitude (x * 1.0 is exact, so gain-free
        # programs keep their bits)
        wave = wave * (velocity * gain if gain != 1.0 else velocity)

        end_sample = start_sample + n
        if end_sample > len(buffer):
            end_sample = len(buffer)
            wave = wave[: end_sample - start_sample]
        buffer[start_sample:end_sample] += wave
    return buffer


def _normalize(buffer: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(buffer)) if buffer.size else 0.0
    if peak > 1e-9:
        buffer = buffer / peak * 0.95  # normalize, leave a little headroom
    return buffer.astype(np.float32)


def render(note_events, tempo_bpm: float, sample_rate: int = SAMPLE_RATE, effects=None) -> np.ndarray:
    """note_events: list of NoteEvent(freq_hz, start_beat, duration_beats, waveform, velocity).
    Uses ev.start_sec/dur_sec when set (tempo map), else beats at tempo_bpm.
    Returns a 1-D float32 numpy array of samples in [-1, 1] (post-normalization).
    """
    if not note_events:
        return np.zeros(0, dtype=np.float32)

    if all(getattr(ev, "start_sec", None) is not None and getattr(ev, "dur_sec", None) is not None
           for ev in note_events):
        total_sec = max(ev.start_sec + ev.dur_sec for ev in note_events)
    else:
        total_beats = max(ev.start_beat + ev.duration_beats for ev in note_events)
        total_sec = beats_to_seconds(total_beats, tempo_bpm)
    total_samples = int(np.ceil(total_sec * sample_rate)) + 1
    buffer = np.zeros(total_samples, dtype=np.float64)
    buffer = _mix_events(buffer, note_events, tempo_bpm, sample_rate)

    if effects:
        buffer = apply_effects(buffer, effects, sample_rate)
    return _normalize(buffer)


class _NoInfo:
    # a hand-built SemanticResult may play an instrument it never declared
    gain, pan, effects, is_drums = 1.0, 0.0, [], False
    eq, compressor, duck = [], None, None


def _info(result, name):
    return result.instrument_info.get(name) or _NoInfo


def _track_total_samples(result, events, sample_rate):
    # end of the last event (trailing rests included), through the tempo
    # map; with one tempo this is the legacy beats * (60 / tempo)
    from semantic import beat_to_sec
    total_beats = max(ev.start_beat + ev.duration_beats for ev in events)
    return int(np.ceil(beat_to_sec(result, total_beats) * sample_rate)) + 1


def _pad_to(buf: np.ndarray, n: int) -> np.ndarray:
    if len(buf) >= n:
        return buf
    pad = np.zeros((n - len(buf),) + buf.shape[1:], dtype=np.float64)
    return np.concatenate([buf, pad])


def render_track_stem(result, track_index: int, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """One track alone, before pan and master effects: synth at amplitude
    velocity*gain, then the instrument's own effects. Float64, mono,
    unnormalized; its length covers the whole song."""
    events = [ev for t in result.tracks for ev in t.events]
    total = _track_total_samples(result, events, sample_rate)
    track = result.tracks[track_index]
    info = _info(result, track.instrument)
    stem = np.zeros(total, dtype=np.float64)
    stem = _mix_events(stem, track.events, result.tempo_bpm, sample_rate,
                       {track.instrument: info.gain}, getattr(result, "bandlimit", False))
    effects = track_effects(result, track)
    if effects:
        stem = apply_effects(stem, effects, sample_rate)
    return stem


def track_effects(result, track) -> list:
    """A track's effect chain: its instrument's effects, then the effects
    scoped to its pattern and play (`with`)."""
    scoped = getattr(track, "effects", None) or []
    return list(_info(result, track.instrument).effects) + list(scoped)


def render_key(result, duck, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """A duck's sidechain key: the key instrument's events (only the
    listed kit pieces, if any) synthesized at velocity*gain, no effects.
    Float64, mono; covers the song plus any drum tail."""
    events = [ev for t in result.tracks for ev in t.events]
    key = np.zeros(_track_total_samples(result, events, sample_rate), dtype=np.float64)
    return _mix_events(key, mixing.key_events(result, duck), result.tempo_bpm, sample_rate,
                       {duck.key: _info(result, duck.key).gain},
                       getattr(result, "bandlimit", False))


def _finish(channels, result, sample_rate):
    """The output stage: the master bus when the program has one, else
    the master volume automation (if any) and the peak normalize to 0.95.
    channels: list of float64 arrays."""
    mv = getattr(result, "master_volume", None)
    volume = mixing.automation_pieces(mv, sample_rate) if mv else None
    if getattr(result, "master", None) is not None:
        channels = mixing.master_bus(channels, result.master, sample_rate, volume)
        if len(channels) == 1:
            return channels[0].astype(np.float32)
        return np.stack(channels, axis=1).astype(np.float32)
    if volume:
        channels = [mixing.apply_automation(c, volume) for c in channels]
    if len(channels) == 1:
        return _normalize(channels[0])
    return _normalize(np.stack(channels, axis=1))


def _add_send(bus, x, g):
    n = max(len(bus), len(x))
    return _pad_to(bus, n) + _pad_to(x * g, n)


def _volume_and_sends(stem, info, bus_in, pieces, sample_rate):
    """After the studio chain: pre-fader sends, the volume automation,
    post-fader sends (into bus_in, in send order). Returns the stem."""
    sends = getattr(info, "sends", None) or []
    for b, g, pre in sends:
        if pre:
            bus_in[b] = _add_send(bus_in[b], stem, g)
    if getattr(info, "volume", None):
        if info.name not in pieces:
            pieces[info.name] = mixing.automation_pieces(info.volume, sample_rate)
        stem = mixing.apply_automation(stem, pieces[info.name])
    for b, g, pre in sends:
        if not pre:
            bus_in[b] = _add_send(bus_in[b], stem, g)
    return stem


def render_tracks(result, sample_rate: int = SAMPLE_RATE, stereo=None) -> np.ndarray:
    """Render SemanticResult.tracks. Returns float32 (N,) mono, or (N, 2)
    stereo when result.stereo (any pan) or stereo=True.

    Mono with no drum kit and no per-instrument effects is the legacy path:
    one shared buffer, master effects, normalize -- bit-identical to the
    old render_program. Otherwise each track renders as its own stem
    (synth at velocity*gain, then its own effects), is equal-power panned
    (L = cos((p+1)*pi/4), R = sin((p+1)*pi/4)) when stereo, and the stems
    are summed; master effects then run on each channel, and the mix is
    peak-normalized to 0.95."""
    stereo = result.stereo if stereo is None else stereo
    events = [ev for t in result.tracks for ev in t.events]
    if not events:
        return np.zeros((0, 2) if stereo else 0, dtype=np.float32)
    gains = {name: info.gain for name, info in result.instrument_info.items()}
    used = {t.instrument for t in result.tracks}
    per_track = stereo or mixing.has_bus_or_automation(result) or any(
        _info(result, name).effects or _info(result, name).is_drums
        or mixing.has_track_mixing(_info(result, name)) for name in used) or any(
        getattr(t, "effects", None) for t in result.tracks)

    if not per_track:
        buffer = np.zeros(_track_total_samples(result, events, sample_rate), dtype=np.float64)
        buffer = _mix_events(buffer, events, result.tempo_bpm, sample_rate, gains,
                             getattr(result, "bandlimit", False))
        if result.effects:
            buffer = apply_effects(buffer, result.effects, sample_rate)
        if getattr(result, "master", None) is not None:
            return _finish([buffer], result, sample_rate)
        return _normalize(buffer)

    mix = np.zeros((0, 2) if stereo else 0, dtype=np.float64)
    keys = {}
    buses = getattr(result, "buses", None) or []
    bus_in = [np.zeros(0, dtype=np.float64) for _ in buses]
    pieces = {}
    for index, track in enumerate(result.tracks):
        stem = render_track_stem(result, index, sample_rate)
        info = _info(result, track.instrument)
        if mixing.has_track_mixing(info):
            # studio chain after the instrument's effects, before the pan
            key = None
            if info.duck is not None:
                kid = (info.duck.key, info.duck.key_pieces)
                if kid not in keys:
                    keys[kid] = render_key(result, info.duck, sample_rate)
                key = keys[kid]
            stem = mixing.process_track([stem], info, key, sample_rate)[0]
            stem = _volume_and_sends(stem, info, bus_in, pieces, sample_rate)
        if stereo:
            angle = (_info(result, track.instrument).pan + 1.0) * np.pi / 4.0
            stem = np.stack([stem * np.cos(angle), stem * np.sin(angle)], axis=1)
        n = max(len(mix), len(stem))
        mix = _pad_to(mix, n) + _pad_to(stem, n)
    gains = bus_return_gains(stereo)
    for bus, x in zip(buses, bus_in):
        if len(x) == 0:
            continue
        wet = apply_bus_effects(x, bus.effects, sample_rate)
        if gains is not None:  # stereo
            wet = np.stack([wet * gains[0], wet * gains[1]], axis=1)
        n = max(len(mix), len(wet))
        mix = _pad_to(mix, n) + _pad_to(wet, n)
    if result.effects:
        if stereo:
            left = apply_effects(mix[:, 0].copy(), result.effects, sample_rate)
            right = apply_effects(mix[:, 1].copy(), result.effects, sample_rate)
            n = max(len(left), len(right))
            mix = np.stack([_pad_to(left, n), _pad_to(right, n)], axis=1)
        else:
            mix = apply_effects(mix, result.effects, sample_rate)
    if getattr(result, "master", None) is not None or getattr(result, "master_volume", None):
        return _finish([mix[:, 0].copy(), mix[:, 1].copy()] if stereo else [mix],
                       result, sample_rate)
    return _normalize(mix)


def render_program(result, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Mix every track (one per `play`, at its scheduled start) into a
    single timeline; see render_tracks. Plain `play` lines all start at
    beat 0 and overlap (layered), as before."""
    return render_tracks(result, sample_rate)


def write_wav(path: str, samples: np.ndarray, sample_rate: int = SAMPLE_RATE):
    """Hand-rolled 16-bit PCM WAV writer (no external deps beyond numpy).
    A 1-D array is written mono; an (N, 2) array is written stereo
    (interleaved L, R)."""
    import struct

    pcm = np.clip(samples, -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    data_bytes = np.ascontiguousarray(pcm16).astype("<i2").tobytes()

    num_channels = 2 if pcm16.ndim == 2 else 1
    if pcm16.ndim == 2 and pcm16.shape[1] != 2:
        raise ValueError(f"write_wav expects (N,) or (N, 2) samples, got {pcm16.shape}")
    bits_per_sample = 16
    byte_rate = sample_rate * num_channels * bits_per_sample // 8
    block_align = num_channels * bits_per_sample // 8

    with open(path, "wb") as f:
        f.write(b"RIFF")
        f.write(struct.pack("<I", 36 + len(data_bytes)))
        f.write(b"WAVE")
        f.write(b"fmt ")
        f.write(struct.pack("<I", 16))  # PCM fmt chunk size
        f.write(struct.pack("<H", 1))   # PCM format
        f.write(struct.pack("<H", num_channels))
        f.write(struct.pack("<I", sample_rate))
        f.write(struct.pack("<I", byte_rate))
        f.write(struct.pack("<H", block_align))
        f.write(struct.pack("<H", bits_per_sample))
        f.write(b"data")
        f.write(struct.pack("<I", len(data_bytes)))
        f.write(data_bytes)
