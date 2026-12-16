"""
Tune DSL -- comparing rendered audio ("actual") against a reference
recording ("expected").

Honest scope, stated up front the same way src/chordsheet.py states
its own scope: this module computes a small set of *numeric similarity
heuristics* (waveform correlation after alignment, RMS error, spectral
correlation, and the musical ones: beat-synced chroma, onset-envelope
and loudness-envelope correlation, which stay high for a re-recording
whose waveform no longer lines up). It is not a perceptual/musical-accuracy model and does
not claim to judge whether a rendering "sounds like" the reference to
a human listener -- pitch, timing, and timbre differences all move
these numbers, and there is no single "correct" pass/fail threshold.
Treat the report as a diagnostic aid (did this change make the render
numerically closer to the reference, or further away?), not a grade.
"""

import numpy as np

from audio_io import load_wav_mono, resample_linear, AudioReadError


class AudioCompareError(Exception):
    pass


def _align_by_cross_correlation(expected: np.ndarray, actual: np.ndarray, max_shift: int):
    """Find the sample offset that best aligns `actual` to `expected`,
    via FFT-based cross-correlation, searched within +/- max_shift.

    Returns `offset` such that `expected[offset:]` lines up with
    `actual[:]` (see compute_metrics's use of it just below this
    function): a POSITIVE offset means actual's content starts
    *earlier* than expected's (actual leads / expected lags); a
    NEGATIVE offset means actual's content starts *later* than
    expected's (actual lags / expected leads) -- e.g. if `actual` is
    `expected` with silence prepended, offset comes out negative, with
    magnitude equal to how much silence was prepended."""
    n = 1
    total_len = len(expected) + len(actual)
    while n < total_len:
        n *= 2
    fa = np.fft.rfft(expected, n)
    fb = np.fft.rfft(actual, n)
    corr = np.fft.irfft(fa * np.conj(fb), n)
    # corr[k] for k in [0, max_shift] and [n-max_shift, n) covers lags
    # in [-max_shift, max_shift]
    lags = list(range(0, max_shift + 1)) + list(range(n - max_shift, n))
    best_lag, best_val = 0, -np.inf
    for k in lags:
        if corr[k] > best_val:
            best_val = corr[k]
            best_lag = k if k <= max_shift else k - n
    return best_lag


# --- musical features (survive a re-recording, unlike the raw waveform) ---
FEATURE_HOP_SEC = 0.02           # one feature frame every 20 ms
FEATURE_WIN_SEC = 0.09           # STFT window (rounded up to a power of 2)
CHROMA_BAND_HZ = (55.0, 5000.0)  # bins folded into the 12 pitch classes
TEMPO_SEARCH_BPM = (60.0, 180.0)
CHROMA_MAX_LAG_BEATS = 8
CHROMA_ALIGN_TEMPO_TOL = 0.02    # tempos this close also share the expected's beat grid
CHROMA_REGRID_MIN_ONSET = 0.2   # onset match that shows two takes keep the same time
ONSET_MAX_LAG_SEC = 1.0
LOUDNESS_MAX_LAG_SEC = 2.0
LOUDNESS_SMOOTH_FRAMES = 10      # 200 ms
SCORE_WEIGHTS = {"waveform": 0.10, "spectral": 0.10, "chroma": 0.35,
                 "onset": 0.25, "loudness": 0.20}
ONSET_SMOOTH_FRAMES = 3          # 60 ms: attacks of two instruments differ
LOUDNESS_RANGE_DB = 40.0         # floor the loudness at peak - 40 dB
# Chance correction: each correlation is mapped linearly from (chance,
# match) to (0, 1) and clamped. "chance" is about what unrelated music
# scores (two different songs often share a key, so chroma chance is
# high; every mix has a similar spectral tilt, so spectral chance is
# higher still); "match" is about what the same tune rendered by another
# backend scores. Measured on synthetic band renders and on three
# reference songs against their sf2/synth renders and each other.
SCORE_CALIBRATION = {"waveform": (0.0, 1.0), "spectral": (0.60, 0.95),
                     "chroma": (0.35, 0.70), "onset": (0.10, 0.50),
                     "loudness": (0.30, 0.80)}
# Tonality = 1 - normalised entropy of the per-frame chroma, averaged
# over voiced frames: ~0.01 for white/pink noise and clicks, 0.06-0.5 for
# music (pitched drum kits included). The chroma, onset and loudness
# parts are scaled by a gate that rises from 0 to 1 across this range of
# the LOWER of the two tonalities, since those features of noise
# correlate by chance with anything.
TONALITY_GATE = (0.015, 0.04)
MUSICAL_PARTS = ("chroma", "onset", "loudness")
# Drum loops: every beat has the same colour, so chroma says nothing and
# the plain onset envelope (a pulse train at the shared tempo) matches
# any other pattern on the same grid. A clip whose loudness falls far
# below its local (0.5 s) peak between hits is percussive: music
# measures 0 to 5 dB, drum loops 15 to 25 dB. Across this range of the
# HIGHER of the two dips (a drum loop against anything is judged as
# drums), the chroma weight moves to the onset part, and
# the onset part moves from the full-band envelope to the per-band one.
PERCUSSIVE_DIP_DB = (8.0, 14.0)
ONSET_BAND_EDGES_HZ = (200.0, 2500.0)   # low (kick), mid (snare), high (hats)
ONSET_BAND_MIN_SHARE = 0.05             # a band counts if it carries 5% of the flux
# per-band onset: the WEAKEST band decides (two patterns on one kit share
# the hats or the backbeat, but rarely all three bands); chance and match
# measured on drum loops: different patterns 0.3 to 0.55, same 0.89+
BAND_ONSET_CALIBRATION = (0.55, 0.85)
# For harmonic music, the onset, loudness and spectral parts count only
# as far as the chroma part agrees: unrelated songs at a shared
# (stretched) tempo have beats in the same places, and two mixes share a
# spectral tilt (different songs 0.86, the same song 0.83 to 0.92), so
# without harmony these are mostly coincidence. Full credit from this
# chroma part up, scaled down linearly below it.
RHYTHM_NEEDS_CHROMA = 0.5
# For drum loops, this much weight moves from the loudness part to the
# spectral part: the band onsets match for one pattern on any kit, the
# spectrum tells the kits apart.
DRUM_TIMBRE_WEIGHT = 0.10


def _music_features(x: np.ndarray, sr: int) -> dict:
    """Per-frame chroma (12 pitch classes), spectral-flux onset strength
    and loudness (dB), then a beat grid from the onset envelope and the
    chroma averaged per beat."""
    hop = max(1, int(round(sr * FEATURE_HOP_SEC)))
    n_fft = 16
    while n_fft < sr * FEATURE_WIN_SEC:
        n_fft *= 2
    x = np.asarray(x, dtype=np.float64)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    window = np.hanning(n_fft)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    band = (freqs >= CHROMA_BAND_HZ[0]) & (freqs <= min(CHROMA_BAND_HZ[1], sr / 2.0))
    pcs = (np.round(12.0 * np.log2(freqs[band] / 440.0)).astype(int) + 9) % 12   # 0 = C
    fold = np.zeros((int(band.sum()), 12))
    fold[np.arange(len(pcs)), pcs] = 1.0

    chroma = np.zeros((n_frames, 12))
    onset = np.zeros(n_frames)
    lo_hz, hi_hz = ONSET_BAND_EDGES_HZ
    bands = [freqs < lo_hz, (freqs >= lo_hz) & (freqs < hi_hz), freqs >= hi_hz]
    onset_bands = np.zeros((len(bands), n_frames))
    loud = np.zeros(n_frames)
    offsets = np.arange(n_fft)
    prev = prev_mag = None
    for s in range(0, n_frames, 256):      # in blocks: bounded memory on long files
        starts = np.arange(s, min(n_frames, s + 256)) * hop
        frames = x[starts[:, None] + offsets]
        e = s + len(starts)
        loud[s:e] = 10.0 * np.log10(np.mean(frames ** 2, axis=1) + 1e-10)
        mag = np.abs(np.fft.rfft(frames * window, axis=1))
        chroma[s:e] = mag[:, band] @ fold
        logm = np.log1p(100.0 * mag)
        d = np.diff(np.vstack([logm[:1] if prev is None else prev, logm]), axis=0)
        onset[s:e] = np.maximum(d, 0.0).sum(axis=1)
        prev = logm[-1:]
        # per-band flux on the linear magnitude: the log above lifts the
        # faint tail of a hat into the kick band, and every band would
        # then show every hit
        dm = np.maximum(np.diff(np.vstack([mag[:1] if prev_mag is None else prev_mag, mag]), axis=0), 0.0)
        prev_mag = mag[-1:]
        for i, bm in enumerate(bands):
            onset_bands[i, s:e] = dm[:, bm].sum(axis=1)
    loud = np.maximum(loud, loud.max() - LOUDNESS_RANGE_DB)
    hop_sec = hop / sr
    dip_db = _loudness_dip(loud, hop_sec)

    # tonality: how peaked the chroma is (flat chroma = noise)
    energy = chroma.sum(axis=1)
    voiced = energy > max(1e-12, 1e-3 * float(energy.max()))
    if voiced.any():
        p = chroma[voiced] / energy[voiced][:, None]
        entropy = -(p * np.log(np.maximum(p, 1e-12))).sum(axis=1) / np.log(12.0)
        tonality = float(np.mean(1.0 - entropy))
    else:
        tonality = 0.0

    tempo, period, phase = _beat_grid(onset, hop_sec)
    csum = np.vstack([np.zeros((1, 12)), np.cumsum(chroma, axis=0)])
    return {"hop_sec": hop_sec, "onset": onset, "loudness_db": loud,
            "beat_chroma": _beat_means(csum, phase, period),
            "chroma_csum": csum, "beat_phase": phase, "beat_period": period,
            "mean_chroma": chroma.mean(axis=0, keepdims=True),
            "tempo_bpm": tempo, "tonality": tonality,
            "onset_bands": onset_bands, "dip_db": dip_db}


def _beat_means(csum: np.ndarray, start: float, period: float) -> np.ndarray:
    """Chroma averaged per beat of a grid starting at frame `start`
    (csum: cumulative per-frame chroma with a leading zero row)."""
    n_frames = len(csum) - 1
    edges = np.round(np.arange(start % period, n_frames + 1, period)).astype(int)
    if len(edges) < 2:
        edges = np.array([0, n_frames])
    edges = np.minimum(edges, n_frames)
    width = np.maximum(np.diff(edges), 1)[:, None]
    return (csum[edges[1:]] - csum[edges[:-1]]) / width


def _aligned_phase(fe: dict, fa: dict) -> float:
    """The expected's beat phase carried into the actual's frames: the
    sub-beat lag that best lines up the two onset envelopes (searched
    over +-1 beat; whole beats are left to the chroma lag search)."""
    e = fe["onset"] - fe["onset"].mean()
    a = fa["onset"] - fa["onset"].mean()
    reach = int(np.ceil(fa["beat_period"]))
    best, lag = -np.inf, 0
    for d in range(-reach, reach + 1):
        if d >= 0:
            k = min(len(e), len(a) - d)
            c = float(e[:k] @ a[d:d + k]) if k > 0 else -np.inf
        else:
            k = min(len(e) + d, len(a))
            c = float(e[-d:-d + k] @ a[:k]) if k > 0 else -np.inf
        if c > best:
            best, lag = c, d
    return fe["beat_phase"] + lag


def _loudness_dip(loud: np.ndarray, hop_sec: float) -> float:
    """Mean dB below the loudest frame within +-0.25 s, over frames whose
    local peak is within 30 dB of the clip's: 0 to 5 dB for music (notes
    sustain), 15 to 25 dB for a drum loop (hits decay to silence)."""
    w = max(1, int(round(0.25 / hop_sec)))
    if len(loud) < 2:
        return 0.0
    win = np.lib.stride_tricks.sliding_window_view(np.pad(loud, (w, w), mode="edge"), 2 * w + 1)
    peak = win.max(axis=1)
    keep = peak > loud.max() - 30.0
    return float(np.mean((peak - loud)[keep]))


def _beat_grid(onset: np.ndarray, hop_sec: float):
    """(tempo_bpm, period_frames, phase_frames) from the autocorrelation
    of the onset envelope; tempo 0.0 (and half-second segments) when no
    beat is found."""
    lo = max(1, int(round(60.0 / TEMPO_SEARCH_BPM[1] / hop_sec)))
    hi = int(round(60.0 / TEMPO_SEARCH_BPM[0] / hop_sec))
    env = onset - onset.mean()
    fallback = max(1, int(round(0.5 / hop_sec)))
    if len(env) < 2 * hi or not np.any(env):
        return 0.0, fallback, 0
    n = 1
    while n < 2 * len(env):
        n *= 2
    spec = np.fft.rfft(env, n)
    full = np.fft.irfft(spec * np.conj(spec), n)[: len(env)]
    ac = full[: hi + 1]
    if ac[0] <= 0:
        return 0.0, fallback, 0
    # weight the lags toward 120 bpm (log-normal, one octave wide), so a
    # beat 2/3 or 3/2 as long does not win on a near-equal peak
    lags = np.arange(lo, hi + 1)
    bpm = 60.0 / (lags * hop_sec)
    weight = np.exp(-0.5 * np.log2(bpm / 120.0) ** 2)
    period = lo + int(np.argmax(ac[lo:hi + 1] * weight))
    if ac[period] <= 0:
        return 0.0, fallback, 0
    phase = int(np.argmax([onset[p::period].sum() for p in range(period)]))
    fine = _refine_period(full / (len(env) - np.arange(len(env))), period)
    return 60.0 / (fine * hop_sec), fine, phase


def _refine_period(ac: np.ndarray, period: int) -> float:
    """Sub-frame beat period. The whole-frame period is off by up to half
    a frame (1 to 2 percent at 20 ms frames), so a take stretched by the
    ratio of two such tempos drifts by a beat within a minute. Follow the
    autocorrelation peak out to 2, 4, ... 32 beats, each time searching
    near the previous estimate, interpolate the peak and divide by the
    beat count. The search window stays under a quarter beat: 3 percent of
    32 beats is almost a whole beat, and a music track with 8th notes has
    a peak at 31.5 beats that can come out a little higher than the one at
    32 (one extra hi-hat bar did it), which put the tempo 1.6 percent off
    and the beat-chroma grid 9 beats out of line by the song's end."""
    p = float(period)
    k = 2
    while k <= 32 and k * p + 3 < len(ac) // 2:
        c = int(round(k * p))
        w = max(2, min(int(round(0.03 * c)), int(p / 4.0) - 1))
        lo, hi = max(1, c - w), min(len(ac) - 2, c + w)
        j = lo + int(np.argmax(ac[lo:hi + 1]))
        if ac[j] <= 0 or j in (lo, hi):
            break          # no clear peak there: keep the last estimate
        y0, y1, y2 = ac[j - 1], ac[j], ac[j + 1]
        den = y0 - 2.0 * y1 + y2
        p = (j + (0.5 * (y0 - y2) / den if den < 0 else 0.0)) / k
        k *= 2
    return p


def _unit_rows(c: np.ndarray):
    """Each row minus its mean, scaled to unit length; silent rows stay 0."""
    c = c - c.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(c, axis=1)
    peak = float(norm.max()) if len(norm) else 0.0
    voiced = norm > max(1e-9, 1e-3 * peak)
    out = np.zeros_like(c)
    out[voiced] = c[voiced] / norm[voiced][:, None]
    return out, voiced


def _chroma_seq_similarity(a: np.ndarray, b: np.ndarray, max_lag: int) -> float:
    ua, va = _unit_rows(a)
    ub, vb = _unit_rows(b)
    min_overlap = max(4, min(len(ua), len(ub)) // 2)
    best = 0.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            xa, xva, xb, xvb = ua[lag:], va[lag:], ub, vb
        else:
            xa, xva, xb, xvb = ua, va, ub[-lag:], vb[-lag:]
        k = min(len(xa), len(xb))
        if k < min_overlap:
            continue
        either = xva[:k] | xvb[:k]
        if not either.any():
            continue
        # a beat voiced in one take and silent in the other counts as 0
        sim = float((xa[:k] * xb[:k]).sum(axis=1)[either].mean())
        best = max(best, sim)
    return best


def _beat_chroma_similarity(fe: dict, fa: dict) -> float:
    """Beat-synced chroma match, best over a +-8 beat lag, also trying the
    actual's beats merged or split in two (tempo estimates often land an
    octave apart).

    Each take's grid phase follows its own strongest onsets, and a small
    change to the transients (a limiter, a softer attack) can move it by
    half a beat, so the beats straddle chord changes. The actual is also
    cut on the expected's grid, carried over by the onset lag."""
    a, b = fe["beat_chroma"], fa["beat_chroma"]
    if min(len(a), len(b)) < 4:
        # too few beats for a sequence: compare the whole clip's chroma
        ma, _ = _unit_rows(fe["mean_chroma"])
        mb, _ = _unit_rows(fa["mean_chroma"])
        return float((ma * mb).sum())
    grids = [b]
    # only at one tempo: at another tempo the two grids drift apart anyway
    if ("chroma_csum" in fa and fe["tempo_bpm"] > 0 and fa["tempo_bpm"] > 0
            and abs(fa["tempo_bpm"] / fe["tempo_bpm"] - 1.0) <= CHROMA_ALIGN_TEMPO_TOL):
        grids.append(_beat_means(fa["chroma_csum"], _aligned_phase(fe, fa), fa["beat_period"]))
    elif "chroma_csum" in fa and fe["tempo_bpm"] > 0 and _same_timeline(fe, fa):
        # the two trackers chose different beat levels (a shuffle read
        # as 3/2 of its tempo in one take and not the other): cut the
        # actual on the expected's own grid, which a take played at the
        # same speed follows to the end, whatever its tracker chose.
        # Only when the onsets match: a take at another speed, or another
        # song, would only gain the extra grid's chance matches
        grids.append(_beat_means(fa["chroma_csum"], _aligned_phase(fe, fa), fe["beat_period"]))
    variants = []
    for b in grids:
        if len(b) < 4:
            continue
        variants += [b, np.repeat(b, 2, axis=0)]
        m = len(b) // 2 * 2
        variants.append((b[0:m:2] + b[1:m:2]) / 2.0)
    return max(_chroma_seq_similarity(a, v, CHROMA_MAX_LAG_BEATS) for v in variants)


def _same_timeline(fe: dict, fa: dict) -> bool:
    """True when the two onset envelopes match (lagged Pearson of the
    smoothed envelopes at least CHROMA_REGRID_MIN_ONSET): the takes play
    the same events at the same times. Wrong songs and takes at another
    speed score near 0; a render of the right song scores 0.25 to 0.65."""
    if "onset" not in fe or "onset" not in fa:
        return False
    lag = int(round(ONSET_MAX_LAG_SEC / fe["hop_sec"]))
    r = _lagged_pearson(_smooth(fe["onset"], ONSET_SMOOTH_FRAMES),
                        _smooth(fa["onset"], ONSET_SMOOTH_FRAMES), lag)
    return r >= CHROMA_REGRID_MIN_ONSET


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    if len(x) < k:
        return x
    # edge padding: zero padding would read as 0 dB (loud) at both ends
    padded = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(padded, np.ones(k) / k, mode="valid")


def _tempo_ratio(fe: dict, fa: dict):
    """How much to stretch the actual's envelopes to the expected's
    tempo (folded by octaves into [0.75, 1.5)), or None without both
    tempos."""
    if fe["tempo_bpm"] <= 0 or fa["tempo_bpm"] <= 0:
        return None
    r = fa["tempo_bpm"] / fe["tempo_bpm"]
    while r >= 1.5:
        r /= 2.0
    while r < 0.75:
        r *= 2.0
    return r


def _stretch(y: np.ndarray, r: float) -> np.ndarray:
    n = max(2, int(round(len(y) * r)))
    return np.interp(np.arange(n) / r, np.arange(len(y)), y)


def _envelope_correlation(x: np.ndarray, y: np.ndarray, max_lag: int, ratio) -> float:
    """_lagged_pearson as is, and with y stretched to x's tempo (a
    re-recording rarely keeps the exact tempo); the better of the two."""
    best = _lagged_pearson(x, y, max_lag)
    if ratio is not None and abs(ratio - 1.0) > 0.005:
        best = max(best, _lagged_pearson(x, _stretch(y, ratio), max_lag))
    return best


def _lagged_pearson(x: np.ndarray, y: np.ndarray, max_lag: int) -> float:
    """Highest Pearson correlation of x and y over shifts within +-max_lag
    frames (overlap at least half the shorter one); 0 if either is flat."""
    min_overlap = max(2, min(len(x), len(y)) // 2)
    best = 0.0
    for lag in range(-max_lag, max_lag + 1):
        xs, ys = (x[lag:], y) if lag >= 0 else (x, y[-lag:])
        k = min(len(xs), len(ys))
        if k < min_overlap:
            continue
        xs, ys = xs[:k] - xs[:k].mean(), ys[:k] - ys[:k].mean()
        denom = np.sqrt((xs ** 2).sum() * (ys ** 2).sum())
        if denom > 1e-12:
            best = max(best, float((xs * ys).sum() / denom))
    return best


def _band_onset_similarity(fe: dict, fa: dict, max_lag: int, ratio) -> float:
    """Per-band (kick / snare / hat range) onset correlation, the weakest
    band that carries flux in either clip; 0 when no band does."""
    def share(f):
        tot = f["onset_bands"].sum(axis=1)
        return tot / max(float(tot.sum()), 1e-12)
    se, sa = share(fe), share(fa)
    vals = [_envelope_correlation(_smooth(fe["onset_bands"][i], ONSET_SMOOTH_FRAMES),
                                  _smooth(fa["onset_bands"][i], ONSET_SMOOTH_FRAMES), max_lag, ratio)
            for i in range(len(se)) if max(se[i], sa[i]) >= ONSET_BAND_MIN_SHARE]
    return min(vals) if vals else 0.0


def _ramp(v: float, lo: float, hi: float) -> float:
    return min(1.0, max(0.0, (v - lo) / (hi - lo)))


def _score(m: dict):
    """similarity_score (0 to 100) and the percussive weight, from the
    raw metrics; see SCORE_CALIBRATION, TONALITY_GATE, PERCUSSIVE_DIP_DB
    and RHYTHM_NEEDS_CHROMA."""
    part = {k: _ramp(m[k + ("_correlation" if k != "chroma" else "_similarity")], *SCORE_CALIBRATION[k])
            for k in SCORE_WEIGHTS}
    r = _ramp(max(m["loudness_dip_expected_db"], m["loudness_dip_actual_db"]), *PERCUSSIVE_DIP_DB)
    part["onset"] = (1.0 - r) * part["onset"] + r * _ramp(m["band_onset_correlation"], *BAND_ONSET_CALIBRATION)
    trust = (1.0 - r) * min(1.0, part["chroma"] / RHYTHM_NEEDS_CHROMA) + r
    for k in ("onset", "loudness", "spectral"):
        part[k] *= trust
    w = dict(SCORE_WEIGHTS)
    w["onset"] += r * w["chroma"]
    w["chroma"] *= 1.0 - r
    w["loudness"] -= r * DRUM_TIMBRE_WEIGHT
    w["spectral"] += r * DRUM_TIMBRE_WEIGHT
    # drum hits have little pitch, but they are not noise: noise does not
    # dip between hits, so the percussive weight lifts the tonality gate
    gate = max(m["tonality_gate"], r)
    score = sum(100.0 * w[k] * part[k] * (gate if k in MUSICAL_PARTS else 1.0) for k in w)
    return score, r


def compute_metrics(expected: np.ndarray, actual: np.ndarray, sample_rate: int) -> dict:
    """Compare two mono float32 buffers at the SAME sample rate.
    See module docstring for what these numbers do and don't mean."""
    if len(expected) == 0 or len(actual) == 0:
        raise AudioCompareError("cannot compare an empty audio buffer")
    # a float WAV can hold NaN/inf: every metric would come out NaN (and
    # NaN is not valid JSON for the GUI)
    if not (np.all(np.isfinite(expected)) and np.all(np.isfinite(actual))):
        raise AudioCompareError("cannot compare audio that contains NaN or infinite samples")

    duration_expected = len(expected) / sample_rate
    duration_actual = len(actual) / sample_rate

    max_shift = min(sample_rate // 2, max(len(expected), len(actual)) - 1)
    offset = _align_by_cross_correlation(expected, actual, max_shift) if max_shift > 0 else 0

    # overlap the two buffers at the found offset
    if offset >= 0:
        e = expected[offset:]
        a = actual[: len(e)]
    else:
        a = actual[-offset:]
        e = expected[: len(a)]
    n = min(len(e), len(a))
    e, a = e[:n], a[:n]

    if n < 2:
        waveform_correlation = 0.0
        rms_error = 1.0
    else:
        e_c = e - e.mean()
        a_c = a - a.mean()
        denom = np.sqrt((e_c ** 2).sum() * (a_c ** 2).sum())
        waveform_correlation = float((e_c * a_c).sum() / denom) if denom > 1e-12 else 0.0
        e_peak = np.abs(e).max()
        a_peak = np.abs(a).max()
        peak = max(e_peak, a_peak, 1e-9)
        rms_error = float(np.sqrt(((e / peak - a / peak) ** 2).mean()))

    # spectral correlation: compare average magnitude spectra over the
    # full (un-overlapped) signals, so it's meaningful even when timing
    # alignment is poor -- this is what mainly captures "similar pitch
    # content / timbre" independent of exact phase or onset timing.
    def avg_spectrum(x, n_fft=4096, hop=2048):
        if len(x) < n_fft:
            x = np.pad(x, (0, n_fft - len(x)))
        window = np.hanning(n_fft)
        mags = []
        for start in range(0, len(x) - n_fft + 1, hop):
            frame = x[start:start + n_fft] * window
            mags.append(np.abs(np.fft.rfft(frame)))
        if not mags:
            mags = [np.abs(np.fft.rfft(x[:n_fft] * window))]
        return np.mean(mags, axis=0)

    spec_e = avg_spectrum(expected)
    spec_a = avg_spectrum(actual)
    n_bins = min(len(spec_e), len(spec_a))
    se, sa = spec_e[:n_bins], spec_a[:n_bins]
    se_c, sa_c = se - se.mean(), sa - sa.mean()
    denom = np.sqrt((se_c ** 2).sum() * (sa_c ** 2).sum())
    spectral_correlation = float((se_c * sa_c).sum() / denom) if denom > 1e-12 else 0.0

    # The old combined score: equal-weighted waveform and spectral
    # correlation (negative correlation clamped to 0, since
    # "anti-correlated" is not meaningfully "50% similar"). Two takes of
    # the same tune have waveform correlation near 0, so this caps near 50
    # for any re-recording; it is kept as waveform_spectral_score.
    waveform_spectral_score = 100.0 * max(0.0, (max(0.0, waveform_correlation) + max(0.0, spectral_correlation)) / 2.0)

    # Musical features, which survive a re-recording: beat-synced chroma
    # (harmony), onset envelope (rhythm) and loudness envelope (dynamics).
    fe = _music_features(expected, sample_rate)
    fa = _music_features(actual, sample_rate)
    chroma_similarity = _beat_chroma_similarity(fe, fa)
    max_lag = int(round(ONSET_MAX_LAG_SEC / fe["hop_sec"]))
    ratio = _tempo_ratio(fe, fa)
    onset_correlation = _envelope_correlation(_smooth(fe["onset"], ONSET_SMOOTH_FRAMES),
                                              _smooth(fa["onset"], ONSET_SMOOTH_FRAMES),
                                              max_lag, ratio)
    band_onset_correlation = _band_onset_similarity(fe, fa, max_lag, ratio)
    loud_lag = int(round(LOUDNESS_MAX_LAG_SEC / fe["hop_sec"]))
    loudness_correlation = _envelope_correlation(
        _smooth(fe["loudness_db"], LOUDNESS_SMOOTH_FRAMES),
        _smooth(fa["loudness_db"], LOUDNESS_SMOOTH_FRAMES), loud_lag, ratio)

    gate = _ramp(min(fe["tonality"], fa["tonality"]), *TONALITY_GATE)
    m = {
        "duration_expected_sec": duration_expected,
        "duration_actual_sec": duration_actual,
        "duration_diff_sec": duration_actual - duration_expected,
        "alignment_offset_sec": offset / sample_rate,
        "waveform_correlation": waveform_correlation,
        "rms_error": rms_error,
        "spectral_correlation": spectral_correlation,
        "chroma_similarity": chroma_similarity,
        "onset_correlation": onset_correlation,
        "loudness_correlation": loudness_correlation,
        "tempo_expected_bpm": fe["tempo_bpm"],
        "tempo_actual_bpm": fa["tempo_bpm"],
        "tonality_expected": fe["tonality"],
        "tonality_actual": fa["tonality"],
        "tonality_gate": gate,
        "band_onset_correlation": band_onset_correlation,
        "loudness_dip_expected_db": fe["dip_db"],
        "loudness_dip_actual_db": fa["dip_db"],
        "waveform_spectral_score": waveform_spectral_score,
    }
    # Combined heuristic score in [0, 100], for a quick glance: a weighted
    # sum of the five correlations, each chance-corrected (see
    # SCORE_CALIBRATION), the musical ones scaled by the tonality gate.
    m["similarity_score"], m["percussive_weight"] = _score(m)
    return m


def compare_files(expected_path: str, actual_path: str) -> dict:
    """Load two WAV files (any common sample rate/bit depth -- see
    audio_io.py) and compare them. Resamples the lower-rate file up to
    match, via simple linear interpolation, if the two differ."""
    try:
        expected, sr_e = load_wav_mono(expected_path)
        actual, sr_a = load_wav_mono(actual_path)
    except AudioReadError as e:
        raise AudioCompareError(str(e)) from None
    if sr_e != sr_a:
        target = max(sr_e, sr_a)
        expected = resample_linear(expected, sr_e, target)
        actual = resample_linear(actual, sr_a, target)
        sample_rate = target
    else:
        sample_rate = sr_e
    return compute_metrics(expected, actual, sample_rate)


def render_report(metrics: dict, expected_path: str = "expected", actual_path: str = "actual") -> str:
    """Human-readable text report, for the CLI."""
    lines = [
        f"Comparing {actual_path!r} (actual) against {expected_path!r} (expected)",
        "-" * 60,
        f"  duration:            expected {metrics['duration_expected_sec']:.2f}s"
        f"   actual {metrics['duration_actual_sec']:.2f}s"
        f"   (diff {metrics['duration_diff_sec']:+.2f}s)",
        f"  alignment offset:    {metrics['alignment_offset_sec']:+.3f}s"
        f"  (+ = actual leads/starts earlier, - = actual lags/starts later)",
        f"  waveform correlation:  {metrics['waveform_correlation']:+.3f}  (1.0 = identical shape, after alignment)",
        f"  spectral correlation:  {metrics['spectral_correlation']:+.3f}  (1.0 = same pitch/timbre content on average)",
        f"  normalized RMS error:  {metrics['rms_error']:.3f}   (0.0 = identical loudness-normalized signal)",
        f"  chroma similarity:     {metrics['chroma_similarity']:+.3f}  (1.0 = same harmony beat by beat, after alignment)",
        f"  onset correlation:     {metrics['onset_correlation']:+.3f}  (1.0 = same rhythm, after alignment)",
        f"  loudness correlation:  {metrics['loudness_correlation']:+.3f}  (1.0 = same dynamics, after alignment)",
        f"  tempo estimate:      expected {metrics['tempo_expected_bpm']:.0f} bpm"
        f"   actual {metrics['tempo_actual_bpm']:.0f} bpm  (0 = no beat found)",
        f"  tonality:            expected {metrics['tonality_expected']:.3f}"
        f"   actual {metrics['tonality_actual']:.3f}  (near 0 = noise; musical parts"
        f" weighted x{metrics['tonality_gate']:.2f})",
        "-" * 60,
        f"  similarity score:    {metrics['similarity_score']:.1f} / 100"
        f"   (heuristic -- see src/audio_compare.py's module docstring)",
    ]
    return "\n".join(lines)


def plot_comparison(expected: np.ndarray, actual: np.ndarray, sample_rate: int, out_path: str):
    """Optional: waveform-overlay + spectrogram-difference PNG. Only
    runs if matplotlib is installed -- this project has no other use
    for a plotting dependency, so it's imported lazily and this
    function is simply skipped (returning False) if it's absent,
    rather than making matplotlib a hard dependency of the project."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False

    n = min(len(expected), len(actual))
    t = np.arange(n) / sample_rate

    fig, axes = plt.subplots(2, 1, figsize=(10, 6))
    axes[0].plot(t, expected[:n], label="expected", alpha=0.7, linewidth=0.6)
    axes[0].plot(t, actual[:n], label="actual", alpha=0.7, linewidth=0.6)
    axes[0].set_title("Waveform overlay")
    axes[0].set_xlabel("seconds")
    axes[0].legend()

    n_fft = 1024
    hop = 256

    def spectrogram(x):
        window = np.hanning(n_fft)
        frames = []
        for start in range(0, max(1, len(x) - n_fft), hop):
            frame = x[start:start + n_fft]
            if len(frame) < n_fft:
                frame = np.pad(frame, (0, n_fft - len(frame)))
            frames.append(np.abs(np.fft.rfft(frame * window)))
        return np.array(frames).T if frames else np.zeros((n_fft // 2 + 1, 1))

    spec_e = spectrogram(expected[:n])
    spec_a = spectrogram(actual[:n])
    m = min(spec_e.shape[1], spec_a.shape[1])
    diff = np.abs(np.log1p(spec_e[:, :m]) - np.log1p(spec_a[:, :m]))
    im = axes[1].imshow(diff, aspect="auto", origin="lower", cmap="magma")
    axes[1].set_title("Spectral difference (|log-magnitude expected - actual|, brighter = more different)")
    axes[1].set_xlabel("frame")
    axes[1].set_ylabel("frequency bin")
    fig.colorbar(im, ax=axes[1])

    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True