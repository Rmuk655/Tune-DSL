"""
Tune DSL -- recorded tabla strokes for the SoundFont renderer.

General MIDI has no tabla, so `--renderer sf2` normally plays the Indian
kit strokes on GM hand drums (semantic.KIT_GM_NOTES). When the Deolekar
tabla strokes dataset is present in <repo>/samples/tabla_deolekar/
(setup.sh downloads it; the folder is gitignored), sf2_render.py plays
the seven tabla strokes from these recordings instead:

    Tabla strokes dataset, S. Deolekar, Zenodo 2020,
    DOI 10.5281/zenodo.4327350, CC-BY-4.0
    (samples/tabla_deolekar/ATTRIBUTION.txt).

The dataset has 13 stroke classes of 50 takes each, recorded on a tabla
tuned to C#. Tune uses takes 01-12 of every class (TAKES). STROKE_LAYERS
maps each kit stroke to a class (it could mix two); docs/architecture/
SOUNDFONT.md gives the spectral measurements behind the mapping. The mridangam strokes
(tha, thom, nam, dheem, chapu) are not in the dataset and keep their GM
notes.

A stroke voice is built once per (stroke, take, sample rate, tune) and
cached:
  1. read the WAV (stdlib wave + numpy, 16-bit PCM only; the files are
     data, nothing in them is executed), mix to mono, take out the
     rumble below HIGHPASS_HZ (read_take);
  2. trim: start 2 ms before the first sample above -40 dB of the peak,
     end where the level stays below -60 dB;
  3. normalize the peak to 1 and continue the ring past the file's end
     (extend_tail: every file stops mid-ring, 13-44 dB below its peak;
     the continuation is decaying partials plus noise shaped like the
     rest of the tail, matched in level to the file's last 30 ms). It
     runs _TAIL_MARGIN_DB below TAIL_FLOOR_DB, deeper still for a shift
     up, which shortens the voice;
  4. resample to the render rate and pitch-shift in one band-limited
     FFT resample: shifting by ratio r = tune / ring Hz (the take's
     measured ring, or DATASET_TUNE_HZ for the bayan classes; a rim
     stroke's mode goes to the octave of tune nearest it) plays the
     take r times faster, so the length scales by 1/r (a tape-speed
     shift); past DECAY_SHIFT_ST semitones fix_decay maps the envelope
     back to the recording's. The voice is then cut where it reaches
     TAIL_FLOOR_DB (end_at_floor). For the ringing classes the voice's
     own ring is then measured and the shift corrected once (_voice_ring);
  5. 5 ms fade-out, then the take's gain trim (a two-class layer is
     summed with its weights first).
Kit tunes from about A3 to A4 stay natural; further out still renders
but sounds slowed / chipmunked.
Takes (take_info, take_pool, band_takes): every take is measured once
(loudness, strike transient, brightness, ring pitch, clipping). The
dataset's takes come from two recording sessions per class (a level jump
of 7-13 dB between takes 01-05 and 06-12, with different dayan tunings);
takes with clipped samples and, for the open strokes, takes whose ring
is not the strongest 200-1000 Hz mode are left out. A stroke plays one
session at every tune (the usable one with the most takes), so its
timbre does not jump as the tune crosses between sessions. Its takes,
sorted soft to hard by strike strength (z-scored 10 ms transient plus
z-scored 50 ms loudness), form VELOCITY_BANDS overlapping bands of
ROUND_ROBIN takes; a hit's velocity picks the band and the hit count
picks the take inside it (round robin), so the output is deterministic.
Each take gets a gain trim of at most TRIM_DB to the pool's median
loudness.

TUNE_TABLA_SAMPLES=0 (or render_sf2(..., tabla_samples_on=False)) turns the
samples off. No numpy-free path is needed: only sf2_render imports this.
"""

import os
import wave

import numpy as np

from indian_kit import KIT_DEFAULT_TUNE_HZ
from mixing import biquad, kweight_coeffs

ENV_TABLA = "TUNE_TABLA_SAMPLES"
SAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "samples", "tabla_deolekar")
CLASSES = ("Da", "Dh", "Di", "Ge", "Ka", "N", "Na", "T", "Ta", "Ti", "Tin", "Tr", "Tu")
TAKES = tuple(range(1, 13))            # Class_Test01.wav .. Class_Test12.wav
ROUND_ROBIN = 3                        # takes per velocity band, played in turn
VELOCITY_BANDS = 3                     # soft (velocity < 1/3), medium, hard (>= 2/3)
# Pitch of the recordings. The record says the tabla is tuned to C#, but
# the dayan's ring (spectral peak, 50-350 ms after the onset) differs per
# session: 284.6 Hz (Di takes 01-05) to 310 Hz (Di 06-12), Tin 306-309 Hz.
# Each take of a ringing class is shifted by tune / its own measured ring
# (RING_BANDS); the bayan classes (Ge, Ka) have no dayan ring and use
# DATASET_TUNE_HZ, the median ring of N and Tin.
DATASET_TUNE_HZ = 307.0
# class -> (lo Hz, hi Hz, mode / ring ratio): where the ring is measured.
# The open strokes ring at the dayan fundamental; the rim strokes (Na,
# and Da = na + ge) are pitched by their strong rim mode, which sits at
# RIM_RATIO times the fundamental in both sessions (Da/Dh 754/287 and
# 779/297 Hz, Na/Di 818/310 Hz: 2.62-2.64).
RIM_RATIO = 2.63
# The rim mode is these strokes' strongest partial by 13-38 dB (the
# fundamental is barely heard), so it carries the written pitch: it is
# placed on the octave of the written note nearest its recorded pitch
# (mode_target), which keeps the shift within +-6 semitones. Before, it
# went to tune * RIM_RATIO, so a C4 na peaked at 688 Hz (F5).
RING_BANDS = {
    "N":   (270.0, 320.0, 1.0),
    "Di":  (270.0, 320.0, 1.0),
    "Dh":  (270.0, 320.0, 1.0),
    "Na":  (600.0, 900.0, RIM_RATIO),
    "Da":  (600.0, 900.0, RIM_RATIO),
}
_FUNDAMENTAL = 1.0
MODE_MARGIN_DB = 3.0     # an open stroke's ring must beat its other modes by this ...
OPEN_MODE_BAND = (200.0, 1000.0)  # ... anywhere in this band (Hz, in the recording)
CLIP_LIMIT = 4           # takes with more full-scale samples are left out
SESSION_GAP_DB = 6.0     # a level jump this large between takes starts a new session
TRIM_DB = 3.0            # largest gain trim toward the pool's median loudness
DECAY_SHIFT_ST = 1.0     # tape-speed shifts beyond this many semitones get fix_decay
RING_SEARCH = 1.03       # a voice's ring is searched within 3 % of the tune
HIGHPASS_HZ = 30.0       # rumble below this is taken out of every take
TAIL_PARTIALS = 8        # extend_tail: decaying sinusoids that continue a cut-off ring
TAIL_FLOOR_DB = -60.0    # ... until this far below the peak
TAIL_MAX_SEC = 3.0       # ... and at most this long in all
TAIL_MAX_T60 = 3.0       # no continued partial rings longer than this (60 dB)

# kit stroke -> ((dataset class, weight), ...). Chosen from spectra, not
# by ear (docs/architecture/SOUNDFONT.md, section 4.2): Da is the Na rim
# mode (754 Hz) over the bayan (110 Hz), i.e. dha; Dh is the open dayan
# fundamental (287 Hz) over the bayan, i.e. dhin; Di is a pure
# fundamental with the longest ring, i.e. tun (the dataset's Tu is a
# short 774 Hz stroke, closer to na). tin plays N, which rings like Tin
# at 306 Hz, but its ring is the strongest partial of 200-1000 Hz in 10
# of 12 takes, where the dataset's Tin class is led by its 532, 797 or
# 1052 Hz mode in 9 of 12 (a C4 tin peaked at 449 or 673 Hz). A stroke
# with no clean class could mix two (dayan + bayan) here; none needs it.
STROKE_LAYERS = {
    "na":   (("Na", 1.0),),
    "tin":  (("N", 1.0),),
    "tun":  (("Di", 1.0),),
    "ge":   (("Ge", 1.0),),
    "ka":   (("Ka", 1.0),),
    "dha":  (("Da", 1.0),),
    "dhin": (("Dh", 1.0),),
}
SAMPLED_STROKES = frozenset(STROKE_LAYERS)
# Head choke: a closed bayan stroke (the palm lands flat) stops the ring of
# an open bayan stroke still sounding: all of ge (a bayan-only stroke), the
# bayan part (below choke_cutoff) of dha and dhin, whose dayan part rings
# on. Strokes on the dayan alone are never choked: a new open dayan stroke
# re-excites the head, and the kit has no closed dayan stroke.
CHOKING_STROKES = frozenset({"ka"})
CHOKED_PART = {"ge": "all", "dha": "low", "dhin": "low"}
# Ka's own takes: their energy below 200 Hz falls 20 dB in 57 ms (median,
# 55-85 ms), while Ge's and Da's does not fall 20 dB before the file ends
CHOKE_DB_PER_SEC = 20.0 / 0.057

_TRIM_START_DB = -40.0
_TRIM_END_DB = -60.0
_PRE_ROLL_SEC = 0.002
_FADE_SEC = 0.005
_FEATURE_SEC = 0.25
_LOUD_SEC = 0.05         # loudness: RMS of the first 50 ms
_NORM_SEC = 0.4          # norm_db: K-weighted level over this window, as TABLA_LEVEL is matched
_ATTACK_SEC = 0.01       # strike transient: RMS of the first 10 ms
_BRIGHT_SEC = 0.1        # brightness: spectral centroid of the first 100 ms
_RING_WIN = (0.05, 0.35)
_ENV_SEC = 0.01
_TAIL_WIN_SEC = 0.1
_XFADE_SEC = 0.01
_MATCH_SEC = 0.03        # extend_tail matches its level to this end of the recording
_NOISE_SMOOTH_HZ = 60.0  # smoothing of the residual spectrum that shapes the noise
_NOISE_SEED = 20201216   # fixed, so voices stay deterministic
_TAIL_MARGIN_DB = 10.0   # stroke_voice continues the ring this much below the floor

_wav_cache = {}
_take_cache = {}
_order_cache = {}
_info_cache = {}
_pool_cache = {}
_voice_cache = {}


def enabled() -> bool:
    """False when TUNE_TABLA_SAMPLES is set to 0 / off / false / no."""
    return os.environ.get(ENV_TABLA, "1").strip().lower() not in ("0", "off", "false", "no")


def take_path(cls: str, take: int, sample_dir=None) -> str:
    return os.path.join(sample_dir or SAMPLE_DIR, f"{cls}_Test{take:02d}.wav")


def available(sample_dir=None) -> bool:
    """True if every take of every class STROKE_LAYERS uses is present."""
    classes = {c for layers in STROKE_LAYERS.values() for c, _ in layers}
    return all(os.path.isfile(take_path(c, t, sample_dir)) for c in classes for t in TAKES)


def _read(path: str):
    """(mono float64 in -1..1, rate, number of full-scale samples), cached."""
    key = os.path.abspath(path)
    if key in _wav_cache:
        return _wav_cache[key]
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getcomptype() != "NONE":
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        rate, chans = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    clipped = int(np.count_nonzero((data >= 32767) | (data <= -32768)))
    x = data.reshape(-1, chans).astype(np.float64).mean(axis=1) / 32768.0
    _wav_cache[key] = (x, rate, clipped)
    return _wav_cache[key]


def highpass(x: np.ndarray, rate: int) -> np.ndarray:
    """x without its content below HIGHPASS_HZ: a zero-phase 4th-order
    Butterworth magnitude applied in the frequency domain (numpy only).
    The takes carry 15-25 Hz rumble that is a third to a half of the
    energy at the end of some Na and Ka files; no tabla mode is that low,
    and at the 10 ms envelope scale it beats, so it would steer
    extend_tail and fix_decay."""
    if len(x) == 0:
        return x
    pad = len(x)
    n = len(x) + 2 * pad
    f = np.fft.rfftfreq(n, 1.0 / rate)
    resp = 1.0 / np.sqrt(1.0 + (HIGHPASS_HZ / np.maximum(f, 1e-9)) ** 8)
    resp[0] = 0.0
    y = np.fft.irfft(np.fft.rfft(np.concatenate([np.zeros(pad), x, np.zeros(pad)])) * resp, n)
    return y[pad:pad + len(x)]


def read_wav_mono(path: str):
    """(float64 mono samples in -1..1, sample rate) of a 16-bit PCM WAV."""
    x, rate, _ = _read(path)
    return x, rate


def read_take(path: str):
    """read_wav_mono of a dataset take with its rumble taken out
    (highpass): what every measurement and voice uses. Cached."""
    key = os.path.abspath(path)
    if key not in _take_cache:
        x, rate = read_wav_mono(path)
        _take_cache[key] = (highpass(x, rate), rate)
    return _take_cache[key]


def trim(x: np.ndarray, rate: int, fade: bool = True) -> np.ndarray:
    """Silence trimmed (thresholds relative to the peak), short fade-out
    (fade=False leaves it to the caller, see fade_out)."""
    a = np.abs(x)
    peak = a.max() if a.size else 0.0
    if peak <= 0.0:
        return np.zeros(0)
    start_th = peak * 10 ** (_TRIM_START_DB / 20)
    end_th = peak * 10 ** (_TRIM_END_DB / 20)
    start = max(0, int(np.argmax(a > start_th)) - int(_PRE_ROLL_SEC * rate))
    end = int(np.nonzero(a > end_th)[0][-1]) + 1
    y = x[start:end].copy()
    return fade_out(y, rate) if fade else y


def fade_out(y: np.ndarray, rate: int) -> np.ndarray:
    """y with a linear fade over its last 5 ms (in place)."""
    n = min(len(y), int(_FADE_SEC * rate))
    if n > 1:
        y[-n:] *= np.linspace(1.0, 0.0, n)
    return y


def extend_tail(y: np.ndarray, rate: int, floor_db: float = TAIL_FLOOR_DB,
                max_sec: float = TAIL_MAX_SEC) -> np.ndarray:
    """The dataset's files stop after 0.2-0.5 s, mid-ring: the open
    strokes end 13-27 dB below their peak (Di and Ge at -13 dB), which
    would cut the ring off. This continues the ring past the end: up to
    TAIL_PARTIALS spectral peaks of the last 100 ms (within 30 dB of the
    strongest) are fitted there as exponentially decaying sinusoids (each
    partial's decay rate from its level in the two halves of the window,
    kept within 0.5-3 times the envelope's and to a T60 of at most
    TAIL_MAX_T60), amplitudes and phases by least squares. What the
    partials leave (the residual: most of Ka's tail) goes on as noise
    with the residual's smoothed spectrum and its own decay rate. The sum
    is scaled to the level of the recording's last 30 ms and played on
    after a 10 ms crossfade (linear for the partials, constant power for
    the noise) until it is floor_db below the peak (at most max_sec in
    all). A take already below floor_db + 10 dB at its end is returned
    as it is."""
    w = min(int(_TAIL_WIN_SEC * rate), len(y) // 3)
    if w < int(0.02 * rate):
        return y
    peak = float(np.max(np.abs(y)))
    floor = peak * 10.0 ** (floor_db / 20.0)
    seg = y[-w:]
    if np.sqrt(np.mean(seg[-w // 4:] ** 2)) * np.sqrt(2.0) < floor * 10.0 ** 0.5:
        return y
    n_fft = 1 << 16
    spec = np.abs(np.fft.rfft(seg * np.hanning(w), n_fft))
    freqs = np.fft.rfftfreq(n_fft, 1.0 / rate)
    inner = spec[1:-1]
    cand = np.nonzero((freqs[1:-1] > 40.0) & (freqs[1:-1] < 8000.0)
                      & (inner > spec[:-2]) & (inner >= spec[2:]))[0] + 1
    if cand.size == 0:
        return y
    cand = cand[spec[cand] > spec[cand].max() * 10.0 ** (-30.0 / 20.0)]
    picked = []
    for i in cand[np.argsort(-spec[cand], kind="stable")]:
        if all(abs(freqs[i] - freqs[j]) > 2.0 * rate / w for j in picked):
            picked.append(int(i))
        if len(picked) == TAIL_PARTIALS:
            break
    hz = []
    for i in picked:
        a, b, c = np.log(spec[i - 1:i + 2] + 1e-12)
        den = a - 2 * b + c
        hz.append(freqs[i] + (0.5 * (a - c) / den if den != 0 else 0.0) * (freqs[1] - freqs[0]))
    # decay rates (1/s, amplitude): the envelope's over the window, and each
    # partial's within 0.5-3 times it, none slower than a TAIL_MAX_T60 ring
    a_min = np.log(1000.0) / TAIL_MAX_T60
    e = envelope_db(y, rate)[-w:]
    slope_db = float(np.polyfit(np.arange(w, dtype=np.float64) / rate, e, 1)[0])
    a_env = max(-slope_db * np.log(10.0) / 20.0, a_min)
    half = w // 2
    th = np.arange(half) / rate
    hann = np.hanning(half)

    def level(s, f):
        return abs(np.sum(s * hann * np.exp(-2j * np.pi * f * th))) + 1e-12
    alphas = [float(np.clip(np.log(level(seg[:half], f) / level(seg[half:2 * half], f))
                            / (half / rate), max(0.5 * a_env, a_min), 3.0 * a_env)) for f in hz]
    tau = np.arange(w) / rate

    def basis(t):
        cols = []
        for f, al in zip(hz, alphas):
            d = np.exp(-al * t)
            cols += [d * np.cos(2 * np.pi * f * t), d * np.sin(2 * np.pi * f * t)]
        return np.stack(cols, axis=1)
    coef = np.linalg.lstsq(basis(tau), seg, rcond=None)[0]
    # what the partials do not hold (Ka: 35-80 % of the window's energy, Na
    # 25-40 %, the open strokes 1-15 %) goes on as noise with the
    # residual's spectrum, decaying at its own rate (same limits)
    res = seg - basis(tau) @ coef
    a_res = float(np.clip(np.log(np.sqrt(np.mean(res[:half] ** 2) / (np.mean(res[half:2 * half] ** 2)
                                                                        + 1e-30)) + 1e-30)
                          / (half / rate), max(0.5 * a_env, a_min), 3.0 * a_env))
    res_rms = np.sqrt(np.mean(res ** 2))
    amps = np.hypot(coef[0::2], coef[1::2]) * np.exp(-np.array(alphas) * tau[-1])
    lv = list(zip(amps, alphas)) + [(res_rms * np.sqrt(2.0) * np.exp(-a_res * w / 2 / rate), a_res)]
    need = max(np.log(max(a, floor) / floor) / al for a, al in lv)
    ext = int(min(need, max(0.0, max_sec - len(y) / rate)) * rate)
    if ext <= 0:
        return y
    xf = min(int(_XFADE_SEC * rate), w)
    t_all = np.arange(w + ext) / rate
    n_all = w + ext
    sm = max(1, int(round(_NOISE_SMOOTH_HZ * w / rate)))
    shape = np.convolve(np.abs(np.fft.rfft(res * np.hanning(w))), np.ones(sm) / sm, mode="same")
    # a zero-phase FIR with that magnitude, applied by linear convolution
    # and scaled by its energy: the noise does not depend on how long the
    # tail is (a deeper floor only appends to it)
    kern = np.roll(np.fft.irfft(shape, w), w // 2) * np.hanning(w)
    kern /= np.sqrt(np.sum(kern ** 2)) + 1e-30
    n_fft = 1 << int(np.ceil(np.log2(n_all + w)))
    white = np.random.default_rng(_NOISE_SEED).standard_normal(n_all + w)
    noise = np.fft.irfft(np.fft.rfft(white, n_fft) * np.fft.rfft(kern, n_fft), n_fft)[w:w + n_all]
    env = np.exp(-a_res * t_all)
    env *= res_rms / (np.sqrt(np.mean(env[:w] ** 2)) + 1e-30)
    noise *= env
    sines = basis(t_all) @ coef
    # level match on the last _MATCH_SEC of the recording (the fit spreads
    # its error over the whole window), at most +-6 dB; the noise counts
    # with its expected power, not this realization's
    m = min(int(_MATCH_SEC * rate), w)   # w can be under _MATCH_SEC (from 20 ms)
    g = np.sqrt(np.mean(seg[-m:] ** 2)
                / (np.mean(sines[w - m:w] ** 2) + np.mean(env[w - m:w] ** 2) + 1e-30))
    g = float(np.clip(g, 0.5, 2.0))
    sines *= g
    noise *= g
    out = np.concatenate([y, sines[w:] + noise[w:]])
    ramp = np.linspace(0.0, 1.0, xf)
    # the partials are coherent with the recording (linear crossfade); the
    # noise is not, so it comes in at constant power against the
    # recording's own residual
    out[len(y) - xf:len(y)] = (y[-xf:] * (1.0 - ramp) + sines[w - xf:w] * ramp
                               + noise[w - xf:w] * np.sqrt(ramp * (2.0 - ramp)))
    return out


def choke_cutoff(tune: float) -> float:
    """Centre (Hz) of the edge between the bayan and dayan parts of a
    two-head stroke: 0.8 times the dayan tune. The dayan ring is the
    dayan's lowest mode, so everything below it is bayan; the edge's top
    (0.9 x tune) stays below the ring at any kit tune. A fixed 200 Hz cap
    (before) left the bayan's upper partials ringing: 0.5-1.5 dB less of
    the sub-ring energy choked at A3-A4."""
    return 0.8 * tune


def choke(voice: np.ndarray, start: int, rate: int, part: str, tune: float) -> np.ndarray:
    """A copy of voice whose ring is damped from sample `start` on, as a
    closed bayan stroke there would damp it: the choked part decays at
    CHOKE_DB_PER_SEC from its level at `start` (the gain starts at 1, so
    there is no step), down to TAIL_FLOOR_DB. part "all" damps the whole
    voice; "low" damps only the part below choke_cutoff(tune), split by a
    zero-phase FFT mask with a raised-cosine edge one third of an octave
    wide over the whole voice (so the split has no edge at `start`)."""
    out = np.array(voice, dtype=np.float64)
    if start >= len(out):
        return out
    start = max(0, start)
    t = np.arange(len(out) - start) / rate
    damp = 1.0 - 10.0 ** (np.maximum(-CHOKE_DB_PER_SEC * t, TAIL_FLOOR_DB) / 20.0)
    if part == "all":
        out[start:] *= 1.0 - damp
        return out
    n = len(out)
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfftfreq(n_fft, 1.0 / rate)
    fc = choke_cutoff(tune)
    lo, hi = fc * 2.0 ** (-1.0 / 6.0), fc * 2.0 ** (1.0 / 6.0)
    mask = np.clip((hi - f) / (hi - lo), 0.0, 1.0)
    mask = 0.5 - 0.5 * np.cos(np.pi * mask)
    low = np.fft.irfft(np.fft.rfft(out, n_fft) * mask, n_fft)[:n]
    out[start:] -= low[start:] * damp
    return out


def end_at_floor(y: np.ndarray, rate: int, floor_db: float = TAIL_FLOOR_DB) -> np.ndarray:
    """y cut where its 10 ms RMS envelope last stands within -floor_db dB
    of its maximum (a voice past that is inaudible under any mix)."""
    if len(y) == 0:
        return y
    e = envelope_db(y, rate)
    above = np.nonzero(e > e.max() + floor_db)[0]
    end = min(len(y), int(above[-1]) + max(1, int(_ENV_SEC * rate)) // 2 + 1)
    return y[:end]


def resample(x: np.ndarray, n_out: int) -> np.ndarray:
    """Band-limited FFT resample of x to n_out samples (numpy only). The
    signal is zero-padded first so the FFT's wrap-around cannot leak the
    decay into the attack."""
    if n_out <= 0 or len(x) == 0:
        return np.zeros(max(0, n_out))
    pad = len(x) // 4 + 16
    xp = np.concatenate([x, np.zeros(pad)])
    n_in = len(xp)
    n_out_p = int(round(n_out * n_in / len(x)))
    spec = np.fft.rfft(xp)
    out = np.zeros(n_out_p // 2 + 1, dtype=complex)
    k = min(len(spec), len(out))
    out[:k] = spec[:k]
    if n_out_p < n_in and n_out_p % 2 == 0:
        out[-1] = out[-1].real          # Nyquist bin of an even-length output
    y = np.fft.irfft(out, n_out_p) * (n_out_p / n_in)
    return y[:n_out]


def pitch_shift(x: np.ndarray, rate_in: int, rate_out: int, ratio: float) -> np.ndarray:
    """x (at rate_in) played `ratio` times faster at rate_out: every
    frequency is multiplied by ratio and the length divided by it."""
    n_out = int(round(len(x) * rate_out / (rate_in * ratio)))
    return resample(x, n_out)


def envelope_db(x: np.ndarray, rate: int) -> np.ndarray:
    """Level in dB of a 10 ms moving RMS (centred), floored at -200 dB."""
    w = max(1, int(_ENV_SEC * rate))
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    lo = np.clip(np.arange(len(x)) - w // 2, 0, len(x))
    hi = np.clip(lo + w, 0, len(x))
    ms = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)
    return 10.0 * np.log10(np.maximum(ms, 1e-20))


def _decay_fit(x: np.ndarray, rate: int):
    """(peak index, slope in dB per sample) of the envelope after its
    peak, fitted as one exponential (a line in dB) down to 40 dB below
    the peak or the end; None if that stretch is under 20 ms or rising.
    The envelope is made non-increasing after the peak (as in fix_decay):
    on a noisy tail (ka) the 10 ms RMS dips several dB below its trend,
    and the first dip under -40 dB would end the fit early."""
    if len(x) == 0:
        return None
    e = envelope_db(x, rate)
    pk = int(np.argmax(e))
    e = np.concatenate([e[:pk], np.maximum.accumulate(e[pk:][::-1])[::-1]])
    tail = np.nonzero(e[pk:] < e[pk] - 40.0)[0]
    end = pk + (int(tail[0]) if tail.size else len(e) - pk)
    if end - pk < int(0.02 * rate):
        return None
    slope = float(np.polyfit(np.arange(end - pk, dtype=np.float64), e[pk:end], 1)[0])
    return (pk, slope) if slope < 0.0 else None


def decay_time(x: np.ndarray, rate: int, drop_db: float = 20.0) -> float:
    """Seconds the fitted decay (_decay_fit) takes to fall drop_db: a
    measure that also works when the recording ends mid-ring (0.5 s
    files). inf if there is no decay to fit."""
    fit = _decay_fit(x, rate)
    return float("inf") if fit is None else drop_db / -fit[1] / rate


def fix_decay(y: np.ndarray, rate: int, ratio: float) -> np.ndarray:
    """A tape-speed shift by `ratio` scales the decay rate by ratio too.
    Past DECAY_SHIFT_ST semitones this pulls it back: after the envelope
    peak a gain in dB maps the voice's own envelope onto the same envelope
    played at a shift clamped to +-DECAY_SHIFT_ST semitones (continuous
    at the threshold). The whole shape is mapped, not one fitted slope,
    so a decay that is not one exponential (tin: a fast drop, then the
    ring) keeps its shape and its time. The envelope is the 10 ms RMS in
    dB, made non-increasing after the peak so beats between modes are not
    copied; past its end it continues at the slope of its last quarter.
    The attack is untouched and the gain is at most +40 dB (the voice
    comes from extend_tail, so its end is a clean ring, not noise).
    The mapping is full-band: a mode band split (tried) cannot isolate
    tin's 1.06x mode, 13-18 Hz from the ring, without 80-150 ms of filter
    memory, about that mode's whole life."""
    st = 12.0 * np.log2(ratio)
    if abs(st) <= DECAY_SHIFT_ST:
        return y
    e = envelope_db(y, rate)
    pk = int(np.argmax(e))
    env = np.maximum.accumulate(e[pk:][::-1])[::-1]
    n = len(env)
    if n < int(0.02 * rate):
        return y
    r_eff = 2.0 ** (float(np.clip(st, -DECAY_SHIFT_ST, DECAY_SHIFT_ST)) / 12.0)
    src = np.arange(n, dtype=np.float64) * (r_eff / ratio)
    q = max(2, n // 4)
    tail = float(np.polyfit(np.arange(n - q, n, dtype=np.float64), env[n - q:], 1)[0])
    target = np.interp(src, np.arange(n, dtype=np.float64), env)
    past = src > n - 1
    target[past] = env[-1] + min(tail, 0.0) * (src[past] - (n - 1))
    out = y.copy()
    out[pk:] *= 10.0 ** (np.minimum(target - env, 40.0) / 20.0)
    return out


def _features(x: np.ndarray, rate: int) -> np.ndarray:
    seg = x[:int(_FEATURE_SEC * rate)]
    spec = np.abs(np.fft.rfft(seg, 1 << 14)) ** 2
    freqs = np.fft.rfftfreq(1 << 14, 1.0 / rate)
    edges = np.geomspace(40.0, 12000.0, 25)
    bands = [spec[(freqs >= lo) & (freqs < hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])]
    v = np.log10(np.array(bands) + 1e-12)
    return v - v.mean()


def take_order(cls: str, sample_dir=None) -> tuple:
    """TAKES sorted by distance to the class medoid (the medoid first);
    ties go to the lower take number, so the order is deterministic."""
    key = (cls, sample_dir or SAMPLE_DIR)
    if key in _order_cache:
        return _order_cache[key]
    feats = []
    for t in TAKES:
        x, rate = read_take(take_path(cls, t, sample_dir))
        feats.append(_features(trim(x, rate), rate))
    f = np.array(feats)
    dist = np.sqrt(((f[:, None, :] - f[None, :, :]) ** 2).sum(-1))
    medoid = int(np.argmin(dist.sum(1)))
    order = tuple(sorted(TAKES, key=lambda t: (dist[medoid, TAKES.index(t)], t)))
    _order_cache[key] = order
    return order


def _spectrum(seg: np.ndarray, rate: int):
    n = 1 << 17
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n))
    return spec, np.fft.rfftfreq(n, 1.0 / rate)


def _peak(spec, freqs, lo, hi):
    """(Hz, dB) of the strongest bin in lo..hi, parabolic-interpolated on
    the log magnitude."""
    i = int(np.argmax(np.where((freqs > lo) & (freqs < hi), spec, 0.0)))
    a, b, c = np.log(spec[i - 1:i + 2] + 1e-12)
    den = a - 2 * b + c
    off = 0.5 * (a - c) / den if den != 0 else 0.0
    return freqs[i] + off * (freqs[1] - freqs[0]), 20.0 * np.log10(spec[i] + 1e-12)


def take_info(cls: str, take: int, sample_dir=None) -> dict:
    """Measurements of one take (trimmed, at the recorded level): loud_db
    (RMS of the first 50 ms, dBFS), attack_db (RMS of the first 10 ms:
    the strike transient, dBFS), norm_db (what the voice plays at: the
    K-weighted energy of the peak-normalized take over its first 0.4 s,
    the measure TABLA_LEVEL is matched with; the 50 ms RMS used before
    left tin's soft band 2.2 dB above its hard one, as soft tin takes
    ring longer for their strike), bright (spectral centroid of
    the first 100 ms, Hz), ring (the dayan ring in Hz, None for classes
    without RING_BANDS), clipped (full-scale samples) and ok (usable)."""
    key = (cls, take, sample_dir or SAMPLE_DIR)
    if key in _info_cache:
        return _info_cache[key]
    clipped = _read(take_path(cls, take, sample_dir))[2]
    x, rate = read_take(take_path(cls, take, sample_dir))
    y = trim(x, rate)
    peak = np.max(np.abs(y))
    head = y[:int(_LOUD_SEC * rate)]
    rms = np.sqrt(np.mean(head ** 2))
    seg = y[:int(_BRIGHT_SEC * rate)]
    p = np.abs(np.fft.rfft(seg, 1 << 14)) ** 2
    f = np.fft.rfftfreq(1 << 14, 1.0 / rate)
    attack = np.sqrt(np.mean(y[:int(_ATTACK_SEC * rate)] ** 2))
    # measured on what the voice plays: the unfaded take with its ring
    # continued (a file that stops early would otherwise read low)
    y0 = trim(x, rate, fade=False)
    kw = extend_tail(y0 / np.max(np.abs(y0)), rate)[:int(_NORM_SEC * rate)]
    for c in kweight_coeffs(rate):
        kw = biquad(kw, c)
    info = {"take": take, "loud_db": 20.0 * np.log10(rms + 1e-12),
            "attack_db": 20.0 * np.log10(attack + 1e-12),
            "norm_db": 10.0 * np.log10(np.sum(kw ** 2) / (_NORM_SEC * rate) + 1e-24),
            "bright": float((p * f).sum() / p.sum()), "ring": None,
            "clipped": clipped, "ok": clipped <= CLIP_LIMIT}
    if cls in RING_BANDS:
        lo, hi, mode = RING_BANDS[cls]
        spec, freqs = _spectrum(y[int(_RING_WIN[0] * rate):int(_RING_WIN[1] * rate)], rate)
        hz, db = _peak(spec, freqs, lo, hi)
        info["ring"] = hz / mode
        if mode == _FUNDAMENTAL:
            # the ring must be the strongest mode of OPEN_MODE_BAND (it
            # was 200-400 Hz): N's 545 Hz mode beats its 306 Hz ring in
            # two takes, Dh's 531 and 787 Hz modes in takes 10-12; such a
            # take's voice peaks off the written pitch
            other = ((freqs > OPEN_MODE_BAND[0]) & (freqs < OPEN_MODE_BAND[1])
                     & (np.abs(freqs - hz) > 0.03 * hz))
            if 20.0 * np.log10(np.max(spec[other]) + 1e-12) > db - MODE_MARGIN_DB:
                info["ok"] = False
    _info_cache[key] = info
    return info


def mode_target(cls: str, tune: float, mode_hz: float) -> float:
    """Where the pitched mode (RING_BANDS) of a take, recorded at mode_hz,
    is played for a written tune: the open strokes' ring on the tune
    itself; a rim mode on the octave of the tune nearest mode_hz."""
    if RING_BANDS[cls][2] == _FUNDAMENTAL:
        return tune
    return tune * 2.0 ** round(np.log2(mode_hz / tune))


def shift_ratio(cls: str, take: int, tune: float, sample_dir=None) -> float:
    """Tape-speed ratio that pitches a take for a written tune (before the
    one correction stroke_voice measures on the voice)."""
    ring = take_info(cls, take, sample_dir)["ring"]
    if ring is None:
        return tune / DATASET_TUNE_HZ
    mode_hz = ring * RING_BANDS[cls][2]
    return mode_target(cls, tune, mode_hz) / mode_hz


def _voice_ring(y: np.ndarray, rate: int, target: float):
    """The pitched mode of a voice meant to sound it at `target` Hz,
    measured as take_info measures a take (strongest bin in the 50-350 ms
    window) but only within RING_SEARCH of the target, so a competing mode
    (tin's, 6.5 % above the ring) is never taken for it. None if the peak
    sits on the search edge."""
    seg = y[int(_RING_WIN[0] * rate):int(_RING_WIN[1] * rate)]
    if len(seg) < int(0.05 * rate):
        return None
    spec, freqs = _spectrum(seg, rate)
    lo, hi = target / RING_SEARCH, target * RING_SEARCH
    hz, _ = _peak(spec, freqs, lo, hi)
    edge = 2 * (freqs[1] - freqs[0])
    return hz if lo + edge < hz < hi - edge else None


def sessions(cls: str, sample_dir=None) -> tuple:
    """TAKES grouped by recording session: sorted by recorded loudness and
    split where it jumps by more than SESSION_GAP_DB. Each session is a
    tuple of take numbers in ascending order."""
    takes = sorted(TAKES, key=lambda t: (take_info(cls, t, sample_dir)["loud_db"], t))
    groups, cur = [], [takes[0]]
    for a, b in zip(takes, takes[1:]):
        if (take_info(cls, b, sample_dir)["loud_db"]
                - take_info(cls, a, sample_dir)["loud_db"]) > SESSION_GAP_DB:
            groups.append(cur)
            cur = []
        cur.append(b)
    groups.append(cur)
    return tuple(sorted(tuple(sorted(g)) for g in groups))


def take_pool(cls: str, sample_dir=None) -> tuple:
    """The usable takes of one session, sorted soft to hard. Every tune
    plays the same session (the one with the most usable takes, ties to
    the medoid's), so the timbre does not jump when the tune crosses the
    midpoint of two sessions' rings (dhin's spectral centroid jumped by
    59 % at 292 Hz when the closest-tuned session was taken). Strength =
    z(attack_db) + z(loud_db) inside the session: the recording gain is
    fixed within a session, so the energy of the strike transient (first
    10 ms) and of the hit (first 50 ms) measure how hard it was played.
    Spectral measures (centroid, slope or high-band share of the first
    30-100 ms) are not used: their rank correlation with loudness ranges
    from -1.0 to +0.7 between sessions, as the stroke's position changes
    the spectrum more than its force. Ties go to the lower take number."""
    key = (cls, sample_dir or SAMPLE_DIR)
    if key in _pool_cache:
        return _pool_cache[key]
    info = {t: take_info(cls, t, sample_dir) for t in TAKES}
    groups = [tuple(t for t in g if info[t]["ok"]) for g in sessions(cls, sample_dir)]
    groups = [g for g in groups if g] or [tuple(TAKES)]
    rank = {t: i for i, t in enumerate(take_order(cls, sample_dir))}
    pool = min(groups, key=lambda g: (-len(g), min(rank[t] for t in g)))

    def z(v):
        v = np.asarray(v, dtype=np.float64)
        sd = v.std()
        return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)
    score = z([info[t]["attack_db"] for t in pool]) + z([info[t]["loud_db"] for t in pool])
    order = tuple(t for _, t in sorted(zip(score.tolist(), pool)))
    _pool_cache[key] = order
    return order


def band_takes(pool: tuple, velocity: float) -> tuple:
    """The ROUND_ROBIN takes (fewer if the pool is smaller) of the
    velocity band: velocity < 1/3 soft, < 2/3 medium, else hard. Bands
    are evenly spaced windows over the soft-to-hard pool (they overlap
    when it has fewer than VELOCITY_BANDS * ROUND_ROBIN takes)."""
    n = len(pool)
    w = min(ROUND_ROBIN, n)
    band = min(VELOCITY_BANDS - 1, max(0, int(velocity * VELOCITY_BANDS)))
    start = int(round(band * (n - w) / (VELOCITY_BANDS - 1)))
    return pool[start:start + w]


def take_gain(cls: str, take: int, pool: tuple, sample_dir=None) -> float:
    """Linear gain trim of a peak-normalized take toward the pool's median
    loudness (norm_db), clamped to +-TRIM_DB, so hits at one velocity are
    about equally loud whichever take plays."""
    ref = float(np.median([take_info(cls, t, sample_dir)["norm_db"] for t in pool]))
    db = np.clip(ref - take_info(cls, take, sample_dir)["norm_db"], -TRIM_DB, TRIM_DB)
    return float(10.0 ** (db / 20.0))


def stroke_voice(stroke: str, sample_rate: int, tune_hz=None, hit_index: int = 0,
                 sample_dir=None, velocity: float = 1.0) -> np.ndarray:
    """Mono float64 voice of a sampled kit stroke at sample_rate, pitched
    to tune_hz (None = the kit default, C#4). velocity picks the band
    (band_takes) and hit_index the take inside it (round robin). The
    peak is the take's gain trim (about 0.7-1.4; 1 = the pool's median
    loudness)."""
    tune = KIT_DEFAULT_TUNE_HZ if tune_hz is None else float(tune_hz)
    picks = []
    for cls, weight in STROKE_LAYERS[stroke]:
        pool = take_pool(cls, sample_dir)
        takes = band_takes(pool, velocity)
        picks.append((cls, weight, takes[hit_index % len(takes)], pool))
    key = (stroke, sample_rate, tune, tuple(p[2] for p in picks), sample_dir or SAMPLE_DIR)
    if key in _voice_cache:
        return _voice_cache[key]
    parts, gains = [], []
    for cls, weight, take, pool in picks:
        x, rate = read_take(take_path(cls, take, sample_dir))
        y0 = trim(x, rate, fade=False)
        ratio = shift_ratio(cls, take, tune, sample_dir)
        # a shift up past DECAY_SHIFT_ST shortens the voice by 1/ratio but
        # fix_decay slows its decay only to 1/r_eff: the ring must then be
        # continued deeper (in dB, about ratio/r_eff times) and longer, so
        # it still reaches TAIL_FLOOR_DB before the voice ends (it ended
        # 33-44 dB down at A4 before); the margin covers the peak's crest
        # over the 10 ms RMS that end_at_floor measures
        k = max(1.0, ratio / 2.0 ** (DECAY_SHIFT_ST / 12.0))
        y0 = extend_tail(y0 / np.max(np.abs(y0)), rate,
                         floor_db=TAIL_FLOOR_DB * k - _TAIL_MARGIN_DB, max_sec=TAIL_MAX_SEC * k)

        def shifted(ratio):
            return end_at_floor(fix_decay(pitch_shift(y0, rate, sample_rate, ratio),
                                          sample_rate, ratio), sample_rate)
        y = shifted(ratio)
        if cls in RING_BANDS:
            # the ring drifts over a hit, and the shift and fix_decay change
            # which part of it the window holds: measure the voice as it
            # plays and correct the shift (a few cents) once
            mode_hz = take_info(cls, take, sample_dir)["ring"] * RING_BANDS[cls][2]
            target = mode_target(cls, tune, mode_hz)
            heard = _voice_ring(y, sample_rate, target)
            if heard is not None:
                ratio *= target / heard
                y = shifted(ratio)
        y = fade_out(y, sample_rate)
        gain = take_gain(cls, take, pool, sample_dir)
        parts.append(weight * gain * y / np.max(np.abs(y)))
        gains.append((weight, gain))
    n = max(len(p) for p in parts)
    voice = np.zeros(n)
    for p in parts:
        voice[:len(p)] += p
    target = sum(w * g for w, g in gains) / sum(w for w, _ in gains)
    voice *= target / np.max(np.abs(voice))
    _voice_cache[key] = voice
    return voice
