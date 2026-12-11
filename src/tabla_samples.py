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
     data, nothing in them is executed), mix to mono;
  2. trim: start 2 ms before the first sample above -40 dB of the peak,
     end where the level stays below -60 dB, 5 ms fade-out;
  3. normalize the peak to 1 (a two-class layer is summed with its
     weights first, then normalized);
  4. resample to the render rate and pitch-shift in one band-limited
     FFT resample: shifting by ratio r = tune / ring Hz (DATASET_TUNE_HZ,
     or the class's CLASS_RING_HZ) plays the
     take r times faster, so the length scales by 1/r (a tape-speed
     shift; the decay shortens when tuned up). Kit tunes from about
     A3 to A4 (ratio 0.7..1.4) stay natural; further out still renders
     but sounds slowed / chipmunked.
Takes: the three takes closest to the class medoid (log band energies of
the first 250 ms, Euclidean) are used in turn, hit by hit (round robin),
so repeated strokes differ slightly, deterministically.

TUNE_TABLA_SAMPLES=0 (or render_sf2(..., tabla_samples=False)) turns the
samples off. No numpy-free path is needed: only sf2_render imports this.
"""

import os
import wave

import numpy as np

from indian_kit import KIT_DEFAULT_TUNE_HZ

ENV_TABLA = "TUNE_TABLA_SAMPLES"
SAMPLE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                          "samples", "tabla_deolekar")
CLASSES = ("Da", "Dh", "Di", "Ge", "Ka", "N", "Na", "T", "Ta", "Ti", "Tin", "Tr", "Tu")
TAKES = tuple(range(1, 13))            # Class_Test01.wav .. Class_Test12.wav
ROUND_ROBIN = 3                        # takes nearest the medoid, played in turn
# Pitch of the recordings. The record says the tabla is tuned to C#, but
# the dayan's ring (spectral peak 200-400 Hz, 50-350 ms after the onset)
# measures about 307 Hz (D#4 - 20 cents) in N (all 12 takes 306 Hz) and
# Tin (11 of 12 at 306-309 Hz). That is the reference a kit `tune` maps
# to: a stroke is shifted by tune / ring Hz, so the default C#4 plays the
# recordings 1.8 semitones lower. Classes whose round-robin takes ring
# elsewhere (other recording sessions) carry their own measured value.
DATASET_TUNE_HZ = 307.0
CLASS_RING_HZ = {"Di": 310.0, "Dh": 287.0, "Tin": 308.0}

# kit stroke -> ((dataset class, weight), ...). Chosen from spectra, not
# by ear (docs/architecture/SOUNDFONT.md, section 4.2): Da is the Na rim
# mode (754 Hz) over the bayan (110 Hz), i.e. dha; Dh is the open dayan
# fundamental (287 Hz) over the bayan, i.e. dhin; Di is a pure
# fundamental with the longest ring, i.e. tun (the dataset's Tu is a
# short 774 Hz stroke, closer to na). A stroke with no clean class could
# mix two (dayan + bayan) here; none needs it.
STROKE_LAYERS = {
    "na":   (("Na", 1.0),),
    "tin":  (("Tin", 1.0),),
    "tun":  (("Di", 1.0),),
    "ge":   (("Ge", 1.0),),
    "ka":   (("Ka", 1.0),),
    "dha":  (("Da", 1.0),),
    "dhin": (("Dh", 1.0),),
}
SAMPLED_STROKES = frozenset(STROKE_LAYERS)

_TRIM_START_DB = -40.0
_TRIM_END_DB = -60.0
_PRE_ROLL_SEC = 0.002
_FADE_SEC = 0.005
_FEATURE_SEC = 0.25

_wav_cache = {}
_order_cache = {}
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


def read_wav_mono(path: str):
    """(float64 mono samples in -1..1, sample rate) of a 16-bit PCM WAV."""
    key = os.path.abspath(path)
    if key in _wav_cache:
        return _wav_cache[key]
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getcomptype() != "NONE":
            raise ValueError(f"{path}: only 16-bit PCM WAV is supported")
        rate, chans = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    x = data.reshape(-1, chans).astype(np.float64).mean(axis=1) / 32768.0
    _wav_cache[key] = (x, rate)
    return x, rate


def trim(x: np.ndarray, rate: int) -> np.ndarray:
    """Silence trimmed (thresholds relative to the peak), short fade-out."""
    a = np.abs(x)
    peak = a.max() if a.size else 0.0
    if peak <= 0.0:
        return np.zeros(0)
    start_th = peak * 10 ** (_TRIM_START_DB / 20)
    end_th = peak * 10 ** (_TRIM_END_DB / 20)
    start = max(0, int(np.argmax(a > start_th)) - int(_PRE_ROLL_SEC * rate))
    end = int(np.nonzero(a > end_th)[0][-1]) + 1
    y = x[start:end].copy()
    fade = min(len(y), int(_FADE_SEC * rate))
    if fade > 1:
        y[-fade:] *= np.linspace(1.0, 0.0, fade)
    return y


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
        x, rate = read_wav_mono(take_path(cls, t, sample_dir))
        feats.append(_features(trim(x, rate), rate))
    f = np.array(feats)
    dist = np.sqrt(((f[:, None, :] - f[None, :, :]) ** 2).sum(-1))
    medoid = int(np.argmin(dist.sum(1)))
    order = tuple(sorted(TAKES, key=lambda t: (dist[medoid, TAKES.index(t)], t)))
    _order_cache[key] = order
    return order


def stroke_voice(stroke: str, sample_rate: int, tune_hz=None, hit_index: int = 0,
                 sample_dir=None) -> np.ndarray:
    """Mono float64 voice (peak 1) of a sampled kit stroke at sample_rate,
    pitched to tune_hz (None = the kit default, C#4). hit_index picks the
    round-robin take: the n-th hit of the stroke uses take n % ROUND_ROBIN
    of each class's medoid order."""
    tune = KIT_DEFAULT_TUNE_HZ if tune_hz is None else float(tune_hz)
    rr = hit_index % ROUND_ROBIN
    key = (stroke, sample_rate, tune, rr, sample_dir or SAMPLE_DIR)
    if key in _voice_cache:
        return _voice_cache[key]
    parts = []
    for cls, weight in STROKE_LAYERS[stroke]:
        ratio = tune / CLASS_RING_HZ.get(cls, DATASET_TUNE_HZ)
        take = take_order(cls, sample_dir)[rr]
        x, rate = read_wav_mono(take_path(cls, take, sample_dir))
        y = trim(x, rate)
        y = y / np.max(np.abs(y))
        parts.append(weight * pitch_shift(y, rate, sample_rate, ratio))
    n = max(len(p) for p in parts)
    voice = np.zeros(n)
    for p in parts:
        voice[:len(p)] += p
    voice /= np.max(np.abs(voice))
    _voice_cache[key] = voice
    return voice
