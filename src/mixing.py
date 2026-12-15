"""
Tune DSL — mixing and mastering stage (reference DSP, NumPy).

Opt-in studio processing between the synthesized stems and the WAV:

  per instrument  eq bands (biquads) -> compressor -> sidechain duck
                  -> [pre-fader sends] -> volume automation
                  -> [post-fader sends] -> pan
  send buses      sum of the sends -> the bus's effects -> return
                  (centered), added to the mix before the master
  master bus      trim to -20 LUFS -> eq bands -> glue compressor
                  -> stereo width (mid/side) -> loudness gain
                  -> lookahead brickwall limiter -> volume automation
                  -> true-peak trim

The master stage replaces the plain peak normalize to 0.95, and only
when a program uses it (a `master` statement or a master-bus `eq` /
`compress`). Programs without the new statements render bit for bit as
before.

Every operation is written so the C++ (codegen.py) and MLIR
(codegen_mlir.py) backends can repeat it exactly:
  * all coefficients (biquads, K-weighting, envelope constants) are
    computed here once, in Python floats, and passed to the backends as
    constants;
  * recurrences (biquad, envelope follower, limiter release) run in plain
    sample order with a fixed order of operations;
  * transcendental calls per sample (log10, pow) go through Python's
    math module, which calls the same libm the compiled backends link;
  * sums are sequential (numpy.cumsum / plain loops, never pairwise
    numpy.sum), and minima are exact in any order.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

SAMPLE_RATE = 44100

EQ_BANDS = ("highpass", "lowpass", "lowshelf", "highshelf", "peak")
EQ_HAS_GAIN = {"lowshelf", "highshelf", "peak"}
DEFAULT_Q = 0.7071067811865476            # 1/sqrt(2): Butterworth / shelf slope 1

TRIM_LUFS = -20.0                          # master input gain staging reference
NO_LOUDNESS = -1000.0                      # "not measurable" (silence or < 400 ms)
LUFS_SEGMENT_SEC = 0.1                     # BS.1770: 400 ms blocks, 75 % overlap
LOUDNESS_PASSES = 4                        # limiter runs; the gain is re-aimed at the target after each
TP_HALF = 64                               # true-peak interpolator: 2*TP_HALF taps per phase
TP_PHASES = (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)   # 8x oversampling: 7 points between samples
TP_MARGIN_DB = 0.4                         # final true-peak trim aims this far under the ceiling


@dataclass
class EqBand:
    kind: str                              # one of EQ_BANDS
    freq: float                            # Hz
    gain_db: float = 0.0                   # shelves and peak only
    q: float = DEFAULT_Q


@dataclass
class Compressor:
    """Feed-forward compressor; with `key` set it is a sidechain duck."""
    threshold_db: float = -18.0
    ratio: float = 3.0
    attack_sec: float = 0.010
    release_sec: float = 0.100
    makeup_db: float = 0.0
    knee_db: float = 6.0
    max_reduction_db: float = 200.0        # duck depth; 200 dB = unlimited
    key: Optional[str] = None              # duck: key instrument
    key_pieces: Optional[Tuple[str, ...]] = None   # duck: only these kit pieces of the key


@dataclass
class Multiband:
    """3-band compressor: Linkwitz-Riley 4th-order crossovers at lo_hz and
    hi_hz split the signal into low / mid / high; each band has its own
    compressor (linked over the channels); the bands sum back."""
    lo_hz: float = 200.0
    hi_hz: float = 2500.0
    bands: List[Compressor] = field(default_factory=list)   # low, mid, high


@dataclass
class Master:
    preset: str = "default"
    eq: List[EqBand] = field(default_factory=list)
    compressor: Optional[Compressor] = None
    width: float = 1.0
    loudness_lufs: float = -14.0
    ceiling_db: float = -1.0
    lookahead_sec: float = 0.005
    release_sec: float = 0.080
    multiband: Optional[Multiband] = None
    drive_db: float = 0.0                  # soft saturation drive; 0 = off
    drive_mix: float = 1.0                 # saturated share of the output


@dataclass
class Bus:
    """A send/return bus (`bus <name> = <effect> <args>`): the sends sum
    into one buffer, the effects run on it in order, and the result
    returns to the mix centered."""
    name: str
    effects: list = field(default_factory=list)   # [(name, [float])]
    line: int = 0


# A volume automation curve is a list of segments (t0, t1, v0, v1):
# seconds from the song start, levels in dB or None for -inf (silence).
# Segments are sorted and do not overlap. Before the first segment the
# first level holds, between segments the previous segment's last level
# holds, after the last one its last level holds.
AUTOMATION_MIN_DB = -96.0
AUTOMATION_MAX_DB = 12.0


# -- presets (`master <name>`) --

def _preset_default():
    return Master(
        preset="default",
        eq=[EqBand("highpass", 25.0)],
        compressor=Compressor(threshold_db=-16.0, ratio=1.5, attack_sec=0.030,
                              release_sec=0.250, knee_db=6.0),
        width=1.0, loudness_lufs=-14.0, ceiling_db=-1.0)


def _preset_pop():
    return Master(
        preset="pop",
        eq=[EqBand("highpass", 30.0),
            EqBand("lowshelf", 90.0, 1.5),
            EqBand("peak", 300.0, -1.5, 1.0),
            EqBand("peak", 3000.0, 1.0, 0.8),
            EqBand("highshelf", 10000.0, 2.0)],
        compressor=Compressor(threshold_db=-14.0, ratio=2.0, attack_sec=0.020,
                              release_sec=0.150, knee_db=6.0),
        width=1.15, loudness_lufs=-11.0, ceiling_db=-1.0, release_sec=0.060)


def default_multiband():
    """The bands `multiband 1` switches on: crossovers at 200 Hz and
    2.5 kHz; thresholds sit about 4-10 dB over each band's level in a mix
    trimmed to TRIM_LUFS, so only the loudest passages compress (the low
    band slowest, the high band fastest)."""
    return Multiband(200.0, 2500.0, [
        Compressor(threshold_db=-24.0, ratio=3.0, attack_sec=0.030, release_sec=0.200, knee_db=6.0),
        Compressor(threshold_db=-28.0, ratio=2.0, attack_sec=0.015, release_sec=0.150, knee_db=6.0),
        Compressor(threshold_db=-30.0, ratio=2.0, attack_sec=0.005, release_sec=0.100, knee_db=6.0)])


def _preset_loud():
    """pop's tone and glue plus the soft saturator ahead of the limiter,
    aimed at commercial loudness (about -9.5 LUFS measured). The saturator
    rounds the peaks off, so the limiter needs far less gain reduction
    than pop pushed to the same loudness. The multiband compressor is
    off: on the test songs it changed loudness and crest by under
    0.05 dB and added limiter gain reduction (`multiband 1` turns it on)."""
    m = _preset_pop()
    m.preset = "loud"
    m.drive_db = 12.0
    m.drive_mix = 1.0
    m.loudness_lufs = -9.0
    return m


def _preset_clean():
    return Master(preset="clean", eq=[], compressor=None, width=1.0,
                  loudness_lufs=-14.0, ceiling_db=-1.0)


MASTER_PRESETS = {"default": _preset_default, "pop": _preset_pop, "loud": _preset_loud,
                  "clean": _preset_clean}


def master_preset(name: str) -> Master:
    return MASTER_PRESETS[name]()


# -- coefficient design (shared by every backend) --

def biquad_coeffs(band: EqBand, sample_rate: int = SAMPLE_RATE):
    """(b0, b1, b2, a1, a2), normalized by a0: the Audio EQ Cookbook
    (R. Bristow-Johnson) biquads, Q used directly for every band."""
    A = 10.0 ** (band.gain_db / 40.0)
    w0 = 2.0 * math.pi * band.freq / sample_rate
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2.0 * band.q)
    k = band.kind
    if k == "highpass":
        b0, b1, b2 = (1.0 + cw) / 2.0, -(1.0 + cw), (1.0 + cw) / 2.0
        a0, a1, a2 = 1.0 + alpha, -2.0 * cw, 1.0 - alpha
    elif k == "lowpass":
        b0, b1, b2 = (1.0 - cw) / 2.0, 1.0 - cw, (1.0 - cw) / 2.0
        a0, a1, a2 = 1.0 + alpha, -2.0 * cw, 1.0 - alpha
    elif k == "allpass":                   # crossover phase match (not an eq band)
        b0, b1, b2 = 1.0 - alpha, -2.0 * cw, 1.0 + alpha
        a0, a1, a2 = 1.0 + alpha, -2.0 * cw, 1.0 - alpha
    elif k == "peak":
        b0, b1, b2 = 1.0 + alpha * A, -2.0 * cw, 1.0 - alpha * A
        a0, a1, a2 = 1.0 + alpha / A, -2.0 * cw, 1.0 - alpha / A
    elif k == "lowshelf":
        sa = 2.0 * math.sqrt(A) * alpha
        b0 = A * ((A + 1.0) - (A - 1.0) * cw + sa)
        b1 = 2.0 * A * ((A - 1.0) - (A + 1.0) * cw)
        b2 = A * ((A + 1.0) - (A - 1.0) * cw - sa)
        a0 = (A + 1.0) + (A - 1.0) * cw + sa
        a1 = -2.0 * ((A - 1.0) + (A + 1.0) * cw)
        a2 = (A + 1.0) + (A - 1.0) * cw - sa
    elif k == "highshelf":
        sa = 2.0 * math.sqrt(A) * alpha
        b0 = A * ((A + 1.0) + (A - 1.0) * cw + sa)
        b1 = -2.0 * A * ((A - 1.0) + (A + 1.0) * cw)
        b2 = A * ((A + 1.0) + (A - 1.0) * cw - sa)
        a0 = (A + 1.0) - (A - 1.0) * cw + sa
        a1 = 2.0 * ((A - 1.0) - (A + 1.0) * cw)
        a2 = (A + 1.0) - (A - 1.0) * cw - sa
    else:
        raise ValueError(f"unknown eq band {k!r}")
    return (b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)


def biquad_response_db(coeffs, freq: float, sample_rate: int = SAMPLE_RATE) -> float:
    """Analytic magnitude |H(e^jw)| in dB of one biquad at freq Hz."""
    b0, b1, b2, a1, a2 = coeffs
    z1 = complex(math.cos(-2.0 * math.pi * freq / sample_rate),
                 math.sin(-2.0 * math.pi * freq / sample_rate))
    num = b0 + b1 * z1 + b2 * z1 * z1
    den = 1.0 + a1 * z1 + a2 * z1 * z1
    return 20.0 * math.log10(abs(num / den))


def kweight_coeffs(sample_rate: int = SAMPLE_RATE):
    """ITU-R BS.1770 K-weighting as two biquads (pre-filter high shelf,
    RLB high-pass), from the analog parameters by the bilinear transform
    (the libebur128 design; equals the standard's 48 kHz coefficients)."""
    f0, G, Q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    K = math.tan(math.pi * f0 / sample_rate)
    Vh = math.pow(10.0, G / 20.0)
    Vb = math.pow(Vh, 0.4996667741545416)
    a0 = 1.0 + K / Q + K * K
    shelf = ((Vh + Vb * K / Q + K * K) / a0, 2.0 * (K * K - Vh) / a0,
             (Vh - Vb * K / Q + K * K) / a0,
             2.0 * (K * K - 1.0) / a0, (1.0 - K / Q + K * K) / a0)
    f0, Q = 38.13547087602444, 0.5003270373238773
    K = math.tan(math.pi * f0 / sample_rate)
    d = 1.0 + K / Q + K * K
    hp = (1.0, -2.0, 1.0, 2.0 * (K * K - 1.0) / d, (1.0 - K / Q + K * K) / d)
    return [shelf, hp]


def comp_constants(c: Compressor, sample_rate: int = SAMPLE_RATE) -> dict:
    """Per-sample constants of the compressor kernel (see compress_gain)."""
    att = math.exp(-1.0 / (c.attack_sec * sample_rate)) if c.attack_sec > 0 else 0.0
    rel = math.exp(-1.0 / (c.release_sec * sample_rate)) if c.release_sec > 0 else 0.0
    knee = float(c.knee_db)
    return {
        "thr": float(c.threshold_db),
        "nslope": 1.0 - 1.0 / c.ratio,        # gain reduction per dB over threshold
        "knee": knee,
        "half_knee": knee / 2.0,
        "two_knee": 2.0 * knee,
        "lin_lo": math.pow(10.0, (c.threshold_db - knee / 2.0) / 20.0),
        "att": att, "oma": 1.0 - att,
        "rel": rel, "omr": 1.0 - rel,
        "makeup": float(c.makeup_db),
        "maxgr": float(c.max_reduction_db),
    }


def tp_kernels() -> list:
    """Interpolation kernels of the limiter's true-peak detector: for
    each phase p in TP_PHASES, taps h[j] (j = 0 .. 2*TP_HALF-1) so that
    x(i + p) ~ sum_j h[j] * x[i - TP_HALF + 1 + j]: a Hann-windowed sinc,
    normalized to unit DC gain."""
    out = []
    span = 2 * TP_HALF
    for p in TP_PHASES:
        taps = []
        for j in range(span):
            t = p - (j - TP_HALF + 1)                      # distance to the tap
            sinc = 1.0 if t == 0 else math.sin(math.pi * t) / (math.pi * t)
            w = 0.5 + 0.5 * math.cos(math.pi * t / TP_HALF)
            taps.append(sinc * w)
        total = math.fsum(taps)
        out.append([v / total for v in taps])
    return out


def limiter_constants(m: Master, sample_rate: int = SAMPLE_RATE) -> dict:
    rel = math.exp(-1.0 / (m.release_sec * sample_rate)) if m.release_sec > 0 else 0.0
    return {
        "ceiling": math.pow(10.0, m.ceiling_db / 20.0),
        "tp_ceiling": math.pow(10.0, (m.ceiling_db - TP_MARGIN_DB) / 20.0),
        "la": max(1, int(round(m.lookahead_sec * sample_rate))),
        "rel": rel, "omr": 1.0 - rel,
        "tp": tp_kernels(),
    }


def crossover_coeffs(freq: float, sample_rate: int = SAMPLE_RATE):
    """(lowpass, highpass, allpass) Butterworth biquads at freq: two
    lowpass (highpass) stages in series make the Linkwitz-Riley 4th-order
    low (high) band, and low + high equals the allpass."""
    return tuple(biquad_coeffs(EqBand(k, freq), sample_rate)
                 for k in ("lowpass", "highpass", "allpass"))


def saturation_constants(m: Master) -> dict:
    k = math.pow(10.0, m.drive_db / 20.0)
    return {"k": k, "ik": 1.0 / k, "wet": m.drive_mix, "dry": 1.0 - m.drive_mix}


def width_side_gain(width: float) -> float:
    return 0.5 * width


def db_to_gain(db: float) -> float:
    return math.pow(10.0, db / 20.0)


# -- DSP kernels --

def _biquad_py(x: np.ndarray, coeffs) -> np.ndarray:
    """Transposed direct form II, in scipy.signal.lfilter's operation
    order (the compiled backends repeat it):
        y  = z1 + b0*x
        z1 = (z2 + x*b1) - y*a1
        z2 = x*b2 - y*a2"""
    b0, b1, b2, a1, a2 = coeffs
    vals = x.tolist()
    z1 = z2 = 0.0
    for i, v in enumerate(vals):
        y = z1 + b0 * v
        z1 = (z2 + v * b1) - y * a1
        z2 = v * b2 - y * a2
        vals[i] = y
    return np.array(vals, dtype=np.float64)


_LFILTER = None


def _fast_lfilter():
    """scipy.signal.lfilter when it is bit-identical to _biquad_py on this
    machine (checked once on random data), else None. Only a speed-up:
    the result is the same either way."""
    global _LFILTER
    if _LFILTER is None:
        _LFILTER = False
        try:
            from scipy.signal import lfilter
            rng = np.random.default_rng(7)
            x = rng.standard_normal(4096)
            c = biquad_coeffs(EqBand("peak", 1000.0, 4.0, 1.3))
            got = lfilter([c[0], c[1], c[2]], [1.0, c[3], c[4]], x)
            if np.array_equal(got, _biquad_py(x, c)):
                _LFILTER = lfilter
        except Exception:
            pass
    return _LFILTER or None


def biquad(x: np.ndarray, coeffs) -> np.ndarray:
    if len(x) == 0:
        return np.asarray(x, dtype=np.float64)
    lf = _fast_lfilter()
    if lf is not None:
        b0, b1, b2, a1, a2 = coeffs
        y = lf([b0, b1, b2], [1.0, a1, a2], np.asarray(x, dtype=np.float64))
        assert isinstance(y, np.ndarray)  # lfilter returns a (y, zf) tuple only when zi is given
        return y
    return _biquad_py(np.asarray(x, dtype=np.float64), coeffs)


def apply_eq(x: np.ndarray, bands, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    for band in bands:
        x = biquad(x, biquad_coeffs(band, sample_rate))
    return x


def _level(dets, n: int) -> list:
    """Detector level per sample: max |d| over the detector channels,
    0 past a detector's end (a key may be shorter than the stem)."""
    return _level_array(dets, n).tolist()


def _level_array(dets, n: int) -> np.ndarray:
    lvl = None
    for d in dets:
        a = np.zeros(n, dtype=np.float64)
        m = min(n, len(d))
        np.abs(d[:m], out=a[:m])
        lvl = a if lvl is None else np.maximum(lvl, a, out=lvl)
    assert lvl is not None, "no detector channels"
    return lvl


SCAN_BLOCK = 65536          # per-sample Python loops walk the signal in lists this long


def compress_gain(dets, n: int, k: dict) -> np.ndarray:
    """Gain per sample of the compressor (one value for every channel).
    For each sample, with level = max |detector|:
        target reduction r (dB, >= 0, capped at maxgr):
          level <= lin_lo                -> 0
          over = 20*log10(level) - thr
          soft knee, over < knee/2       -> nslope*(over + knee/2)^2 / (2*knee)
          otherwise                      -> nslope*over   (0 if over <= 0)
        smoothed y: r > y ? att*y + (1-att)*r : rel*y + (1-rel)*r
        gain = 10^((makeup - y) / 20)"""
    out = _level_array(dets, n)                  # overwritten in place
    thr, nslope, knee = k["thr"], k["nslope"], k["knee"]
    half_knee, two_knee, lin_lo = k["half_knee"], k["two_knee"], k["lin_lo"]
    att, oma, rel, omr = k["att"], k["oma"], k["rel"], k["omr"]
    makeup, maxgr = k["makeup"], k["maxgr"]
    log10, pw = math.log10, math.pow
    y = 0.0
    for b0 in range(0, n, SCAN_BLOCK):
      blk = out[b0:b0 + SCAN_BLOCK].tolist()
      for i, a in enumerate(blk):
        if a <= lin_lo:
            r = 0.0
        else:
            over = 20.0 * log10(a) - thr
            if knee > 0.0 and over < half_knee:
                t = over + half_knee
                r = nslope * (t * t) / two_knee if t > 0.0 else 0.0
            else:
                r = nslope * over if over > 0.0 else 0.0
            if r > maxgr:
                r = maxgr
        if r > y:
            y = att * y + oma * r
        else:
            y = rel * y + omr * r
        blk[i] = pw(10.0, (makeup - y) / 20.0)
      out[b0:b0 + len(blk)] = blk
    return out


def compress(chs, dets, k: dict):
    """Applies the compressor gain to every channel in chs; dets are the
    detector channels (chs itself, or a sidechain key)."""
    n = len(chs[0])
    if n == 0:
        return chs
    g = compress_gain(dets, n, k)
    return [c * g for c in chs]


def split_bands(x: np.ndarray, mb: Multiband, sample_rate: int = SAMPLE_RATE):
    """Linkwitz-Riley 3-band split: low = AP(hi) LP(lo) LP(lo) x,
    rest = HP(lo) HP(lo) x, mid = LP(hi) LP(hi) rest,
    high = HP(hi) HP(hi) rest. The allpass on the low band gives it the
    phase the mid + high pair has, so low + mid + high is an allpass of
    x: flat magnitude when no band compresses."""
    lp1, hp1, _ = crossover_coeffs(mb.lo_hz, sample_rate)
    lp2, hp2, ap2 = crossover_coeffs(mb.hi_hz, sample_rate)
    low = biquad(biquad(biquad(x, lp1), lp1), ap2)
    rest = biquad(biquad(x, hp1), hp1)
    mid = biquad(biquad(rest, lp2), lp2)
    high = biquad(biquad(rest, hp2), hp2)
    return low, mid, high


def multiband(chs, mb: Multiband, sample_rate: int = SAMPLE_RATE):
    """Each band compressed on its own (linked over the channels), then
    out = (low + mid) + high per channel."""
    split = [split_bands(c, mb, sample_rate) for c in chs]
    out = None
    for b, comp in enumerate(mb.bands):
        band = compress([s[b] for s in split], [s[b] for s in split],
                        comp_constants(comp, sample_rate))
        out = band if out is None else [o + v for o, v in zip(out, band)]
    return out


def saturate(x: np.ndarray, k: dict) -> np.ndarray:
    """Deterministic soft saturation, a cubic soft clipper:
        u = clamp(x*k, -1.5, 1.5)
        s = u - (4/27)*(u*u*u)
        y = x*dry + (s*ik)*wet       (ik = 1/k)
    Small signals pass at unity gain; the curve reaches its maximum
    (|s| = 1, slope 0) at |u| = 1.5, so the output never exceeds ik.
    No oversampling: the cubic adds 3rd harmonics, which fold back for
    content above sample_rate/6 (7.35 kHz). master_bus follows the
    saturator with a Butterworth lowpass at SAT_LP_HZ, which removes the
    harmonics and folded products near Nyquist (the band where a true-peak
    meter's interpolator and the limiter's detector disagree most)."""
    u = np.clip(x * k["k"], -1.5, 1.5)
    s = u - SAT_C3 * (u * u * u)
    return x * k["dry"] + (s * k["ik"]) * k["wet"]


SAT_C3 = 4.0 / 27.0
SAT_LP_HZ = 18000.0                        # lowpass after the saturator


def apply_width(left: np.ndarray, right: np.ndarray, width: float):
    """Mid/side width: M = (L+R)*0.5, S = (L-R)*(0.5*width),
    L' = M + S, R' = M - S. L'+R' = L+R, so the mono sum is unchanged."""
    sg = width_side_gain(width)
    mid = (left + right) * 0.5
    side = (left - right) * sg
    return mid + side, mid - side


def _forward_min(x: np.ndarray, w: int) -> np.ndarray:
    """h[i] = min(x[i : i+w]), 1.0 past the end (van Herk / Gil-Werman;
    minima are exact, so any algorithm gives the same values)."""
    n = len(x)
    m = -(-(n + w - 1) // w) * w
    pad = np.ones(m, dtype=np.float64)
    pad[:n] = x
    blocks = pad.reshape(-1, w)
    suf = np.empty(m, dtype=np.float64)
    np.minimum.accumulate(blocks[:, ::-1], axis=1, out=suf.reshape(-1, w)[:, ::-1])
    np.minimum.accumulate(blocks, axis=1, out=blocks)     # prefix minima, in pad
    k = min(n, m - (w - 1))
    np.minimum(suf[:k], pad[w - 1:w - 1 + k], out=suf[:k])
    np.minimum(suf[k:n], 1.0, out=suf[k:n])
    return suf[:n]


TP_BLOCK = 16384                           # tp_level works on blocks of this many samples


def _tp_block(pad: np.ndarray, kernels, lo: int, hi: int, peak: np.ndarray) -> None:
    """tp_level on samples lo..hi-1, in place into peak. The block's
    buffers stay in cache; every element still gets its taps added one
    by one in tap order, so the values match the whole-array loop."""
    m = hi - lo
    span = 2 * TP_HALF
    acc = np.empty(m, dtype=np.float64)
    tmp = np.empty(m, dtype=np.float64)
    out = peak[lo:hi]
    for h in kernels:
        acc.fill(0.0)
        for j in range(span):
            np.multiply(pad[lo + j:hi + j], h[j], out=tmp)
            np.add(acc, tmp, out=acc)
        np.abs(acc, out=acc)
        np.maximum(out, acc, out=out)


def tp_level(x: np.ndarray, kernels, into=None) -> np.ndarray:
    """Per sample i: max(|x[i]|, |x(i + p)|) over the interpolated points
    p in TP_PHASES (samples outside the buffer count as 0). Each point is
    a sequential sum over the taps, as the compiled backends compute it.
    The samples are independent, so the work runs block by block with
    the buffers in cache (about 6x faster than whole-array passes); the
    result does not depend on the block size. into: an array of len(x)
    to max the result into (peak_level over channels)."""
    n = len(x)
    span = 2 * TP_HALF
    if into is None:
        peak = np.abs(x)
    else:
        peak = into
        for lo in range(0, n, TP_BLOCK):
            np.maximum(peak[lo:lo + TP_BLOCK], np.abs(x[lo:lo + TP_BLOCK]),
                       out=peak[lo:lo + TP_BLOCK])
    # the zero-padded input is built one block at a time (pad[j] is
    # x[j - (TP_HALF - 1)], 0 outside x), not as a full copy
    for lo in range(0, n, TP_BLOCK):
        hi = min(n, lo + TP_BLOCK)
        a = lo - (TP_HALF - 1)
        blk = np.zeros(hi - lo + span, dtype=np.float64)
        xa, xb = max(a, 0), min(a + len(blk), n)
        blk[xa - a:xb - a] = x[xa:xb]
        _tp_block(blk, kernels, 0, hi - lo, peak[lo:hi])
    return peak


def peak_level(chs, kernels) -> np.ndarray:
    """Max over the channels of tp_level: the limiter's detector."""
    peak = tp_level(chs[0], kernels)
    for c in chs[1:]:
        tp_level(c, kernels, into=peak)          # max is exact: same values
    return peak


def limit(chs, lk: dict, level=None, gain: float = 1.0):
    """Lookahead brickwall limiter on (chs * gain), linked over the channels:
        peak[i] = level[i] * gain, level = peak_level(chs) (sample and
                  inter-sample peaks; computed here when not given)
        need[i] = ceiling / peak[i] if peak[i] > ceiling else 1
        h[i]    = min(need[i .. i+la-1])          (lookahead hold)
        r[i]    = min(h[i], rel*r[i-1] + (1-rel)*h[i]),  r[-1] = 1
        g[i]    = mean(r[i-la+1 .. i]),  r = r[0] before the start
    Every r averaged into g[i] is <= need[i] (r[0] <= need[0 .. la-1]),
    so |x*g| <= ceiling up to rounding and the interpolation estimate; a
    final clip to +/-ceiling makes the sample peak strict. tp_trim then
    makes the true peak strict."""
    n = len(chs[0])
    if n == 0:
        return [c * gain for c in chs]
    ceiling, la = lk["ceiling"], lk["la"]
    if level is None:
        level = peak_level(chs, lk["tp"])
    need = level * gain                       # peak, turned into need in place
    over = need > ceiling
    np.divide(ceiling, need, out=need, where=over)
    need[~over] = 1.0
    del over
    h = _forward_min(need, la)
    del need
    rel, omr = lk["rel"], lk["omr"]
    r = 1.0
    for b0 in range(0, n, SCAN_BLOCK):
        blk = h[b0:b0 + SCAN_BLOCK].tolist()
        for i, v in enumerate(blk):
            s = rel * r + omr * v
            r = v if v < s else s
            blk[i] = r
        h[b0:b0 + len(blk)] = blk
    q = np.empty(n + la - 1, dtype=np.float64)
    q[:la - 1] = h[0]
    q[la - 1:] = h
    del h
    S = np.cumsum(q, out=q)
    del q
    g = np.empty(n, dtype=np.float64)
    g[0] = S[la - 1] - 0.0
    g[1:] = S[la:] - S[:n - 1]
    del S
    g /= float(la)
    out = []
    for c in chs:
        y = c * gain
        y *= g
        np.maximum(y, -ceiling, out=y)
        np.minimum(y, ceiling, out=y)
        out.append(y)
    return out


def tp_trim(chs, lk: dict, inplace: bool = False):
    """The true-peak check after the limiter: tp = max peak_level of the
    output; if tp > tp_ceiling (ceiling - TP_MARGIN_DB) every sample is
    scaled by tp_ceiling / tp. This absorbs the limiter's gain ripple and
    clip edges, which the detector on its input cannot see. inplace=True
    scales the given arrays (when the caller owns them)."""
    if len(chs[0]) == 0:
        return chs
    tp = float(peak_level(chs, lk["tp"]).max())
    tpc = lk["tp_ceiling"]
    if tp > tpc:
        s = tpc / tp
        if inplace:
            for c in chs:
                c *= s
        else:
            chs = [c * s for c in chs]
    return chs


LUFS_BLOCK_SEGS = 100       # integrated_lufs filters this many segments at a time


def _kweighted_segment_sums(c, kw, seg: int, nseg: int) -> np.ndarray:
    """Sum of the squared K-weighted signal per segment (sequential sums).
    With scipy's lfilter the two biquads run block by block with their
    state carried over (the same operations in the same order as one
    whole-array pass), so a long song needs no full-length copies."""
    lf = _fast_lfilter()
    if lf is None:
        y = biquad(biquad(c, kw[0]), kw[1])[:nseg * seg]
        np.multiply(y, y, out=y)
        sq = y.reshape(nseg, seg)
        return np.cumsum(sq, axis=1, out=sq)[:, -1].copy()
    c = np.asarray(c, dtype=np.float64)
    ba = [([k[0], k[1], k[2]], [1.0, k[3], k[4]]) for k in kw]
    zs = [np.zeros(2), np.zeros(2)]
    out = np.empty(nseg, dtype=np.float64)
    step = LUFS_BLOCK_SEGS * seg
    for s0 in range(0, nseg * seg, step):
        y = c[s0:min(s0 + step, nseg * seg)]
        for j, (b, a) in enumerate(ba):
            y, zs[j] = lf(b, a, y, zi=zs[j])
        np.multiply(y, y, out=y)
        sq = y.reshape(-1, seg)
        out[s0 // seg:s0 // seg + len(sq)] = np.cumsum(sq, axis=1, out=sq)[:, -1]
    return out


def integrated_lufs(chs, sample_rate: int = SAMPLE_RATE) -> float:
    """Integrated loudness (ITU-R BS.1770-4): K-weighting, 400 ms blocks
    with 75 % overlap (built from 100 ms segment sums), absolute gate
    -70 LUFS, relative gate -10 LU. Channel weights 1 (L, R; a mono
    program counts as one channel). NO_LOUDNESS when nothing is measurable.
    Sums are sequential so the compiled backends repeat them exactly."""
    seg = int(round(LUFS_SEGMENT_SEC * sample_rate))
    n = len(chs[0])
    nseg = n // seg
    if nseg < 4:
        return NO_LOUDNESS
    kw = kweight_coeffs(sample_rate)
    power = None
    denom = float(4 * seg)
    for c in chs:
        s = _kweighted_segment_sums(c, kw, seg, nseg)
        z = (((s[:-3] + s[1:-2]) + s[2:-1]) + s[3:]) / denom
        power = z if power is None else power + z
    assert power is not None, "no channels"
    p = power.tolist()
    log10 = math.log10
    loud = [-0.691 + 10.0 * log10(v) if v > 0.0 else NO_LOUDNESS for v in p]
    total, count = 0.0, 0
    for v, l in zip(p, loud):
        if l > -70.0:
            total += v
            count += 1
    if count == 0:
        return NO_LOUDNESS
    gate = -0.691 + 10.0 * log10(total / count) - 10.0
    total, count = 0.0, 0
    for v, l in zip(p, loud):
        if l > -70.0 and l > gate:
            total += v
            count += 1
    if count == 0:
        return NO_LOUDNESS
    return -0.691 + 10.0 * log10(total / count)


def loudness_gain(chs, target: float, sample_rate: int = SAMPLE_RATE) -> float:
    """Linear gain that moves the integrated loudness to target (1.0 if
    the input has no measurable loudness)."""
    lufs = integrated_lufs(chs, sample_rate)
    if lufs <= NO_LOUDNESS:
        return 1.0
    return math.pow(10.0, (target - lufs) / 20.0)


# -- volume automation --

def _db_gain(v) -> float:
    return 0.0 if v is None else math.pow(10.0, v / 20.0)


def automation_pieces(segs, sample_rate: int = SAMPLE_RATE) -> list:
    """The curve as sample pieces (s0, s1, kind, a, b), covering every
    sample from 0 on (s1 = -1: to the end). For sample i in a piece,
    with j = i - s0 (as a double):
        kind 0: gain = a + b*j                  (linear amplitude)
        kind 1: gain = 10^((a + b*j) / 20)      (linear in dB)
    A segment with two finite levels ramps linearly in dB; one with a
    -inf end ramps linearly in amplitude (from or to 0). Constant parts
    are kind 0 with b = 0. Every backend computes these same values."""
    out = []
    if not segs:
        return out
    pos, hold = 0, _db_gain(segs[0][2])
    for t0, t1, v0, v1 in segs:
        s0 = int(round(t0 * sample_rate))
        s1 = int(round(t1 * sample_rate))
        if s0 > pos:
            out.append((pos, s0, 0, hold, 0.0))
            pos = s0
        s0 = max(s0, pos)
        if s1 > s0:
            n = s1 - s0
            if v0 is not None and v1 is not None:
                out.append((s0, s1, 1, float(v0), (float(v1) - float(v0)) / n))
            else:
                g0, g1 = _db_gain(v0), _db_gain(v1)
                out.append((s0, s1, 0, g0, (g1 - g0) / n))
            pos = s1
        hold = _db_gain(v1)
    out.append((pos, -1, 0, hold, 0.0))
    return out


def automation_gain(pieces, n: int) -> np.ndarray:
    """Gain per sample for a buffer of n samples."""
    g = np.ones(n, dtype=np.float64)
    pw = math.pow
    for s0, s1, kind, a, b in pieces:
        e = n if s1 < 0 else min(s1, n)
        if s0 >= e:
            continue
        if kind == 0:
            g[s0:e] = a + b * np.arange(e - s0, dtype=np.float64)
        else:
            g[s0:e] = [pw(10.0, (a + b * j) / 20.0) for j in range(e - s0)]
    return g


def apply_automation(x: np.ndarray, pieces) -> np.ndarray:
    if not pieces or len(x) == 0:
        return x
    return x * automation_gain(pieces, len(x))


# -- the two stages --

def process_track(chs, info, key=None, sample_rate: int = SAMPLE_RATE):
    """One stem's studio chain: eq bands, compressor, then the duck keyed
    from `key` (a mono buffer). chs: list of float64 channels."""
    eq = getattr(info, "eq", None) or []
    comp = getattr(info, "compressor", None)
    duck = getattr(info, "duck", None)
    if eq:
        chs = [apply_eq(c, eq, sample_rate) for c in chs]
    if comp is not None:
        chs = compress(chs, chs, comp_constants(comp, sample_rate))
    if duck is not None and key is not None:
        chs = compress(chs, [key], comp_constants(duck, sample_rate))
    return chs


def has_track_mixing(info) -> bool:
    return bool(getattr(info, "eq", None) or getattr(info, "compressor", None)
                or getattr(info, "duck", None) or getattr(info, "volume", None)
                or getattr(info, "sends", None))


def has_bus_or_automation(result) -> bool:
    """Send buses or master automation: the render needs per-track stems."""
    return bool(getattr(result, "buses", None) or getattr(result, "master_volume", None))


def master_bus(chs, master: Master, sample_rate: int = SAMPLE_RATE, volume=None):
    """The master stage on the summed mix (1 or 2 float64 channels):
    trim to TRIM_LUFS, eq, multiband compressor, glue compressor, soft
    saturation, width, then the loudness gain
    and the limiter, run LOUDNESS_PASSES times with the gain re-aimed at
    the target after each limiter pass, then the master volume automation
    (pieces from automation_pieces, or None) and the true-peak trim.
    Returns the limited channels."""
    chs = [np.asarray(c, dtype=np.float64) for c in chs]
    if len(chs[0]) == 0:
        return chs
    return master_back(master_front(chs, master, sample_rate), master, sample_rate, volume)


def master_front(chs, master: Master, sample_rate: int = SAMPLE_RATE,
                 consume: bool = False) -> list:
    """master_bus up to the loudness gain: trim, eq, multiband, glue
    compressor, saturation, width. Does not read loudness_lufs or
    ceiling_db, so a loudness search can run it once. consume=True
    replaces the channels in the given list as it goes (the caller's
    arrays are not changed, but the list is), so they can be freed early."""
    # each step replaces one channel at a time, and works in place on
    # arrays made here (own), so a long program holds few full copies
    if not consume:
        chs = list(chs)
    own = False
    g0 = loudness_gain(chs, TRIM_LUFS, sample_rate)
    if g0 != 1.0:
        for i, c in enumerate(chs):
            chs[i] = c * g0
        own = True
    if master.eq:
        for i, c in enumerate(chs):
            chs[i] = apply_eq(c, master.eq, sample_rate)
        own = True
    if master.multiband is not None:
        bands = multiband(chs, master.multiband, sample_rate)
        assert bands is not None, "multiband preset without bands"
        chs = bands
        own = True
    if master.compressor is not None:
        g = compress_gain(chs, len(chs[0]), comp_constants(master.compressor, sample_rate))
        for i, c in enumerate(chs):
            if own:
                c *= g
            else:
                chs[i] = c * g
        own = True
        del g
    if master.drive_db > 0.0:
        sk = saturation_constants(master)
        lp = biquad_coeffs(EqBand("lowpass", SAT_LP_HZ), sample_rate)
        for i, c in enumerate(chs):
            chs[i] = biquad(saturate(c, sk), lp)
    if len(chs) == 2 and master.width != 1.0:
        chs = list(apply_width(chs[0], chs[1], master.width))
    return chs


def master_back(chs, master: Master, sample_rate: int = SAMPLE_RATE, volume=None,
                level=None):
    """master_bus from the loudness gain on (chs from master_front): the
    limiter passes, volume automation and true-peak trim. level is the
    limiter detector of chs (peak_level), computed when not given."""
    lk = limiter_constants(master, sample_rate)
    if level is None:
        level = peak_level(chs, lk["tp"])
    g = loudness_gain(chs, master.loudness_lufs, sample_rate)
    out = limit(chs, lk, level, g)
    for _ in range(LOUDNESS_PASSES - 1):
        lufs = integrated_lufs(out, sample_rate)
        if lufs <= NO_LOUDNESS:
            break
        g = g * math.pow(10.0, (master.loudness_lufs - lufs) / 20.0)
        out = None                                # free it before the next pass
        out = limit(chs, lk, level, g)
    if volume:
        out = [apply_automation(c, volume) for c in out]
    return tp_trim(out, lk, inplace=True)          # out is made here


def key_events(result, duck: Compressor):
    """The events of the duck's key: every event of the key instrument
    (only the listed kit pieces when key_pieces is set), in track order."""
    pieces = set(duck.key_pieces) if duck.key_pieces else None
    out = []
    for t in result.tracks:
        if t.instrument != duck.key:
            continue
        for ev in t.events:
            if pieces is not None and getattr(ev, "drum", None) not in pieces:
                continue
            out.append(ev)
    return out


# -- measurement helpers (reports and tests; not part of any render) --

def true_peak_db(chs, oversample: int = 4) -> float:
    """Inter-sample peak estimate in dBTP: 4x polyphase interpolation
    (scipy.signal.resample_poly when available, else the sample peak)."""
    peak = 0.0
    for c in chs:
        c = np.asarray(c, dtype=np.float64)
        try:
            from scipy.signal import resample_poly
            up = resample_poly(c, oversample, 1)
        except Exception:
            up = c
        peak = max(peak, float(np.max(np.abs(up))) if len(up) else 0.0,
                   float(np.max(np.abs(c))) if len(c) else 0.0)
    return 20.0 * math.log10(peak) if peak > 0 else -math.inf


def sample_peak_db(chs) -> float:
    peak = max(float(np.max(np.abs(c))) if len(c) else 0.0 for c in chs)
    return 20.0 * math.log10(peak) if peak > 0 else -math.inf


def crest_factor_db(chs) -> float:
    """Peak to RMS ratio in dB over all channels."""
    x = np.concatenate([np.asarray(c, dtype=np.float64) for c in chs])
    rms = math.sqrt(float(np.mean(x * x))) if len(x) else 0.0
    peak = float(np.max(np.abs(x))) if len(x) else 0.0
    return 20.0 * math.log10(peak / rms) if rms > 0 else 0.0
