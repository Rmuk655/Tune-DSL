"""
Tune DSL -- polyphonic audio -> Tune DSL transcription.

Pipeline (docs/tooling/TRANSCRIPTION.md has the measured accuracy):

  1. Note detection -> raw notes (onset_s, offset_s, midi, amp):
     - "basic-pitch": Spotify's basic-pitch ICASSP-2022 model, run as its
       bundled nmp.onnx file through onnxruntime. The windowing and the
       note decoding are ported here (numpy) from basic_pitch.inference
       and basic_pitch.note_creation, so librosa/numba/tensorflow are
       not needed -- only `onnxruntime` plus the `basic-pitch` wheel
       (installed --no-deps) as the carrier of the model file.
     - "cqt": numpy-only fallback -- hand-rolled constant-Q transform,
       harmonic-sum salience, per-pitch hysteresis tracking.
     - "mono": the legacy monophonic segmenter/pitch detector of
       audio_transcribe.py (with its pitch-search fixes).
     - "auto": basic-pitch when onnxruntime and the model are
       installed, else cqt.
  2. Beat tracking: spectral-flux onset envelope, autocorrelation
     tempogram, tempo-octave correction with a log-Gaussian prior, then
     an Ellis-2007 dynamic-programming beat tracker with a local period
     (so step tempo changes are followed), downbeat phase from low-band
     onset energy.
  3. Quantization on the tracked beat grid (seconds -> fractional beats
     by interpolating between beats), sixteenth or triplet-eighth grid
     chosen per beat.
  4. Voice split into melody / bass / chords.
  5. Emission as Tune source (new syntax: time, tempo at bar, program,
     tuplet, ~, play at bar), or legacy syntax when the compiler in this
     checkout does not parse the new forms yet.

Honest scope: like audio_transcribe.py this is a starting point to tune
by hand. Accuracy figures are measured on synthetic renders of known
scores only; real mixes (vocals, reverb, ornaments) are much harder.
Drums are not transcribed.
"""

import importlib.util
import os
from dataclasses import dataclass, field
from fractions import Fraction
from typing import List, Optional, Tuple

import numpy as np

from audio_io import load_audio, resample
from pitch import midi_to_pitch_name

ANALYSIS_SR = 22050
METHODS = ("auto", "basic-pitch", "cqt", "mono")

TEMPO_PRIOR_BPM = 110.0
TEMPO_PRIOR_SIGMA_OCT = 0.6
TEMPO_MIN_BPM, TEMPO_MAX_BPM = 60.0, 180.0

MELODY_PROGRAM, BASS_PROGRAM, CHORDS_PROGRAM = 74, 34, 1
BASS_MAX_MIDI = 52      # bass = strongest note below this (E3)
BASS_MIN_SEC = 0.1      # basic-pitch notes below E3 this short are dropped
MELODY_MIN_MIDI = 55    # melody = skyline among notes from G3 up
BARS_PER_BLOCK = 4


class TranscribeError(Exception):
    pass


@dataclass
class RawNote:
    onset: float     # seconds
    offset: float    # seconds
    midi: int
    amp: float       # 0..1
    lead_only: bool = False   # an upper-band candidate: kept only if it joins the melody


@dataclass
class QNote:
    start: Fraction  # beats from grid origin (beat 0 = bar 1)
    dur: Fraction
    midi: int
    vel: float
    voice: str = "chords"
    lead_only: bool = False


@dataclass
class QDrum:
    start: Fraction  # beats from grid origin
    pieces: tuple    # kit piece names hit together
    vel: float


@dataclass
class Transcription:
    method: str
    tempo_bpm: float
    time_sig: Tuple[int, int]
    tempo_changes: List[Tuple[int, float]]   # (1-based bar, bpm), after the first tempo
    beat_times: np.ndarray                   # seconds of grid beats 0, 1, 2, ...
    raw_notes: List[RawNote]
    notes: List[QNote]
    triplet_beats: set = field(default_factory=set)
    source_name: str = "audio"
    split: bool = True
    drums: list = field(default_factory=list)       # QDrum, on the same grid
    drum_hits: list = field(default_factory=list)   # DrumHit, seconds
    gains: dict = field(default_factory=dict)       # instrument -> gain (from stem levels)
    stems: tuple = ()                               # stems the parts came from
    melody_source: str = "path"                     # lead melody: "path" or "salience"

    @property
    def bar_beats(self) -> Fraction:
        return Fraction(self.time_sig[0] * 4, self.time_sig[1])

    def beat_to_sec(self, beat: float) -> float:
        return float(_interp_extrap(np.array([beat], dtype=float),
                                    np.arange(len(self.beat_times), dtype=float),
                                    self.beat_times)[0])

    def notes_sec(self, voice: Optional[str] = None):
        """Quantized notes as [(onset_s, midi)], through the tracked beat grid."""
        sel = [n for n in self.notes if voice is None or n.voice == voice]
        if not sel:
            return []
        secs = _interp_extrap(np.array([float(n.start) for n in sel]),
                              np.arange(len(self.beat_times), dtype=float), self.beat_times)
        return sorted(zip(secs.tolist(), [n.midi for n in sel]))

    def raw_sec(self):
        return sorted((n.onset, n.midi) for n in self.raw_notes)

    def drums_sec(self):
        """Quantized drum hits as [(onset_s, piece)], through the beat grid."""
        out = []
        for d in self.drums:
            t = self.beat_to_sec(float(d.start))
            out += [(t, p) for p in d.pieces]
        return sorted(out)

    def to_tune(self, syntax: str = "auto", waveform: Optional[str] = None) -> str:
        """Tune source. syntax 'auto' uses the new syntax (time, tempo at
        bar, program, tuplet, play at bar) when this checkout's compiler
        accepts it, else the legacy subset. waveform overrides the melody
        instrument's waveform."""
        if syntax == "auto":
            syntax = "v2" if compiler_supports_v2() else "legacy"
        if syntax not in ("v2", "legacy"):
            raise ValueError(f"unknown syntax {syntax!r}")
        return _emit(self, syntax, waveform)


# ---------------------------------------------------------------------------
# small numeric helpers

def _interp_extrap(x, xp, fp):
    """np.interp with linear extrapolation past both ends."""
    x = np.asarray(x, dtype=float)
    if len(xp) == 1:
        return np.full_like(x, fp[0])
    y = np.interp(x, xp, fp)
    lo, hi = x < xp[0], x > xp[-1]
    y[lo] = fp[0] + (x[lo] - xp[0]) * (fp[1] - fp[0]) / (xp[1] - xp[0])
    y[hi] = fp[-1] + (x[hi] - xp[-1]) * (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
    return y


def _frames(y, n_fft, hop):
    """Centered frames (frame i is centered on sample i*hop), shape (n, n_fft)."""
    pad = np.pad(y, (n_fft // 2, n_fft // 2))
    n = 1 + max(0, (len(pad) - n_fft) // hop)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n)[:, None]
    return pad[idx]


def _stft_mag(y, n_fft, hop):
    win = np.hanning(n_fft).astype(np.float32)
    out = []
    fr = _frames(y.astype(np.float32), n_fft, hop)
    for i in range(0, len(fr), 2048):
        out.append(np.abs(np.fft.rfft(fr[i:i + 2048] * win, axis=1)).astype(np.float32))
    return np.concatenate(out) if out else np.zeros((0, n_fft // 2 + 1), np.float32)


def _parabolic(arr, i):
    """Sub-sample peak offset for arr around index i."""
    if i <= 0 or i >= len(arr) - 1:
        return 0.0
    a, b, c = arr[i - 1], arr[i], arr[i + 1]
    den = a - 2 * b + c
    return 0.0 if den == 0 else 0.5 * (a - c) / den


# ---------------------------------------------------------------------------
# 2. onset envelope, tempo and beats

ONSET_HOP = 256
ONSET_FPS = ANALYSIS_SR / ONSET_HOP


def onset_envelope(y: np.ndarray, sr: int = ANALYSIS_SR):
    """Log-magnitude spectral flux (high-pass filtered, half-wave
    rectified) and the same flux restricted to < 200 Hz (for downbeats).
    One value per ONSET_HOP samples at ANALYSIS_SR."""
    if sr != ANALYSIS_SR:
        y = resample(y, sr, ANALYSIS_SR)
    mag = _stft_mag(y, 2048, ONSET_HOP)
    if len(mag) < 2:
        return np.zeros(len(mag)), np.zeros(len(mag))
    logmag = np.log1p(100.0 * mag / (mag.max() + 1e-12))
    diff = np.maximum(0.0, np.diff(logmag, axis=0, prepend=logmag[:1]))
    low_bins = int(200.0 * 2048 / ANALYSIS_SR) + 1
    env, low = diff.sum(axis=1), diff[:, :low_bins].sum(axis=1)

    def hp(x):
        win = int(ONSET_FPS * 0.4) | 1
        smooth = np.convolve(x, np.ones(win) / win, mode="same")
        x = np.maximum(0.0, x - smooth)
        s = x.std()
        return x / s if s > 0 else x
    return hp(env), hp(low)


def _autocorr(env):
    n = len(env)
    f = np.fft.rfft(env - env.mean(), 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    return ac / np.maximum(1, n - np.arange(n))   # unbiased


def _tempo_prior(bpm):
    return np.exp(-0.5 * (np.log2(bpm / TEMPO_PRIOR_BPM) / TEMPO_PRIOR_SIGMA_OCT) ** 2)


def estimate_tempo(env: np.ndarray, fps: float = ONSET_FPS) -> float:
    """Global tempo with octave correction. The autocorrelation
    tempogram's strongest lag in 30-300 bpm is T; the candidates T, T/2,
    2T, 2T/3, 3T/2 (and their octaves) inside 60-180 bpm are scored by
    autocorrelation strength times a log-Gaussian prior (110 bpm, 0.6
    octave); the ternary relatives (2T/3, 3T/2) get a 0.7 penalty, since a
    ternary re-reading of a binary pulse is the rarer case. Last, a
    half-time check doubles the winner when its off-beats are as strong
    as its beats."""
    if len(env) < 8 or not np.any(env > 0):
        raise TranscribeError("no onsets found -- cannot estimate a tempo")
    ac = _autocorr(env)
    lag_lo = max(1, int(fps * 60.0 / 300.0))
    lag_hi = min(len(ac) - 2, int(np.ceil(fps * 60.0 / 30.0)))
    if lag_hi <= lag_lo + 2:
        lag_hi = len(ac) - 2
    seg = ac[lag_lo:lag_hi + 1]
    peaks = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]]
    if not peaks:
        raise TranscribeError("no periodicity found -- cannot estimate a tempo")
    best = max(peaks, key=lambda i: seg[i])
    lag = lag_lo + best + _parabolic(seg, best)
    base = 60.0 * fps / lag

    def strength(bpm):
        l = 60.0 * fps / bpm
        i = int(round(l))
        lo, hi = max(1, i - 1), min(len(ac) - 1, i + 2)
        if lo >= hi:
            return 0.0, l
        j = lo + int(np.argmax(ac[lo:hi]))
        return max(0.0, ac[j]), j + _parabolic(ac, j)

    # T, T/2, 2T, 2T/3, 3T/2 -- and every octave of them that falls in the
    # allowed range (a 2-bar strongest lag would otherwise leave only one)
    cands = {}
    for mult, pen in ((1.0, 1.0), (2.0 / 3.0, 0.7), (1.5, 0.7)):
        bpm = base * mult
        while bpm > TEMPO_MIN_BPM:
            bpm /= 2.0
        while bpm <= TEMPO_MAX_BPM:
            if bpm >= TEMPO_MIN_BPM:
                s, l = strength(bpm)
                b = 60.0 * fps / l if l > 0 else bpm
                score = s * _tempo_prior(b) * pen
                key = round(b)
                if key not in cands or score > cands[key][0]:
                    cands[key] = (score, b)
            bpm *= 2.0
    if not cands:
        return float(np.clip(base, TEMPO_MIN_BPM, TEMPO_MAX_BPM))
    ranked = sorted(cands.values(), reverse=True)
    best = ranked[0][1]
    # half-time check: if the points halfway between the tracked beats
    # carry as much onset energy as the beats themselves, the pulse is
    # really twice as fast (a riff of even eighths read as quarters)
    double = [b for _, b in ranked if abs(b / (2.0 * best) - 1.0) < 0.04]
    if double and _midpoint_ratio(env, best, fps) >= 0.8:
        best = double[0]
    elif TEMPO_HALF_CHECK:
        best = _half_time(env, best, fps)
    if TEMPO_TRACK_CHECK:
        best = _trackable_tempo(env, best, ranked, fps)
    return float(_refine_tempo(ac, best, fps)) if TEMPO_REFINE else float(best)


TEMPO_REFINE = True
TEMPO_TRACK_CHECK = True
TRACK_BAD = 0.25          # share of off-period beats that marks a tempo the tracker cannot hold
TRACK_GOOD = 0.05         # share an alternative must stay under to replace it
TRACK_MIN_SCORE = 0.3     # an alternative needs this share of the winner's score
TEMPO_HALF_CHECK = True
HALF_FLAT = 0.2           # midpoint ratio under which a pulse has no subdivision at all
HALF_SUBDIV = 0.3         # midpoint ratio the half-speed pulse needs (its off-beats are played)
HALF_MIN_BPM = TEMPO_MIN_BPM * 0.97   # frame rounding puts a 60 bpm half at 59.9
HALF_GAP_CHECK = True     # halve only when some weak beats are left empty (_beat_gaps)
HALF_GAP = 0.25           # share of empty weak beats over empty strong beats that halving needs
HALF_GAP_LEVEL = 0.2      # a beat is empty under this share of the strong beats' median peak


def _half_time(env, best, fps=ONSET_FPS):
    """Halve a tempo whose pulse is never subdivided while the half-speed
    pulse is. The 110 bpm prior reads a slow piece of eighths and quarters
    (60 bpm) as quarters and halves at 120: both readings fit the onsets,
    and the prior prefers 120. The two differ in the metre: at 120 nothing
    falls between the beats (midpoint ratio about 0) and every other beat
    is weaker; at 60 the beats are always played and the off-beats often
    (midpoint ratio 0.3-0.8, under the 0.8 of the half-time check). A
    pulse with no subdivision whose alternate beats are weaker is the
    subdivision of a slower beat, so the slower tempo wins when it is in
    range and the tracker holds it. A piece at 128 bpm with the same
    rhythm has played off-beats at 128 itself, so it is not halved.
    Weak alternate beats alone do not make a slow beat: a 120 bpm line of
    quarters accented on 1 and 3 has them too. What marks them as the
    off-beats of a slower pulse is that some are left out (a quarter note
    at 60 covers the next 120 beat) while the strong beats are always
    played; with every weak beat played the tempo stays (HALF_GAP_CHECK)."""
    half = best / 2.0
    if half < HALF_MIN_BPM:
        return best
    if _midpoint_ratio(env, best, fps) >= HALF_FLAT:
        return best
    if HALF_GAP_CHECK:
        strong_gap, weak_gap = _beat_gaps(env, best, fps)
        if weak_gap - strong_gap < HALF_GAP:
            return best
    r = _midpoint_ratio(env, half, fps)
    if not HALF_SUBDIV <= r < 0.8:
        return best
    if _off_period_share(env, half, fps) >= TRACK_GOOD:
        return best
    return half


def _beat_gaps(env, bpm, fps=ONSET_FPS):
    """(strong, weak): share of empty beats among the tracked beats of
    each alternate class, the strong class being the louder one. A beat
    is empty when its onset peak is under HALF_GAP_LEVEL of the strong
    beats' median; empty beats before the first and after the last
    played one (lead-in, release tail) are not counted."""
    beats = track_beats(env, bpm, fps)
    if len(beats) < 8:
        return 0.0, 0.0
    pk = np.array([env[max(0, f - 2):f + 3].max() for f in beats])
    a, b = pk[0::2], pk[1::2]
    ref = float(np.median(a if a.mean() >= b.mean() else b))
    played = np.flatnonzero(pk >= HALF_GAP_LEVEL * ref)
    if ref <= 0 or len(played) < 8:
        return 0.0, 0.0
    first, last = played[0], played[-1]
    idx = np.arange(first, last + 1)
    empty = pk[idx] < HALF_GAP_LEVEL * ref
    even = empty[(idx % 2) == 0]
    odd = empty[(idx % 2) == 1]
    if a.mean() < b.mean():
        even, odd = odd, even
    return float(np.mean(even)) if len(even) else 0.0, float(np.mean(odd)) if len(odd) else 0.0


def _off_period_share(env, bpm, fps=ONSET_FPS):
    """Share of tracked inter-beat intervals more than 15% away from the
    period of bpm."""
    beats = track_beats(env, bpm, fps)
    if len(beats) < 4:
        return 0.0
    ivi = np.diff(beats) * bpm / (60.0 * fps)
    return float(np.mean(np.abs(ivi - 1.0) > 0.15))


def _trackable_tempo(env, best, ranked, fps=ONSET_FPS):
    """Replace a tempo the beat tracker cannot hold by a candidate it
    can. A triplet line at 72 bpm (216 notes a minute) also reads as even
    eighths at 108, and the autocorrelation may favour 108; but with
    accents every third note the tracker keeps slipping at 108 (a third
    of its intervals off the period) and stays locked at 72. The swap
    needs a clear contrast: a real tempo change, or loose timing, makes
    every candidate drift, and then the winner stays."""
    if _off_period_share(env, best, fps) < TRACK_BAD:
        return best
    top = ranked[0][0]
    for score, b in ranked:
        if abs(b / best - 1.0) < 0.04 or score < TRACK_MIN_SCORE * top:
            continue
        if _off_period_share(env, b, fps) < TRACK_GOOD:
            return b
    return best


def _refine_tempo(ac, bpm, fps, span=0.03, step=0.05, k=8):
    """Sub-frame tempo: the bpm within +-span whose lags 1..k periods
    carry the most autocorrelation (linear interpolation between lags).
    One lag alone is frame-quantized (at 86 fps, 107.7 and 110 bpm are
    adjacent lags); k periods spread the error over k times the lag."""
    grid = np.arange(bpm * (1 - span), bpm * (1 + span) + step, step)
    x = np.arange(len(ac), dtype=float)
    best, best_s = bpm, -np.inf
    for b in grid:
        lags = 60.0 * fps / b * np.arange(1, k + 1)
        lags = lags[lags < len(ac) - 1]
        if len(lags) < 2:
            return bpm
        sc = float(np.interp(lags, x, ac).sum())
        if sc > best_s:
            best, best_s = b, sc
    return best


def _midpoint_ratio(env, bpm, fps=ONSET_FPS):
    """Mean onset strength halfway between tracked beats over the mean
    strength on the beats."""
    beats = track_beats(env, bpm, fps)
    if len(beats) < 4:
        return 0.0
    mids = (beats[:-1] + beats[1:]) // 2

    def peak(frames):
        return np.mean([env[max(0, f - 2):f + 3].max() for f in frames])
    on = peak(beats)
    return float(peak(mids) / on) if on > 0 else 0.0


LOCAL_PERIOD_KEEP = 0.8   # keep the global period where its autocorrelation is this close to the peak


def _local_period(env, fps, period, win_sec=8.0):
    """Per-frame beat period (frames): windowed autocorrelation peak within
    [0.7, 1.45] x the global period, median-smoothed. Lets the DP tracker
    follow step tempo changes."""
    n = len(env)
    win = int(win_sec * fps)
    if n < 2 * win:
        return np.full(n, period)
    hop = int(fps)
    centers, periods = [], []
    lo_l, hi_l = int(period * 0.7), int(np.ceil(period * 1.45))
    for c in range(win // 2, n - win // 2 + 1, hop):
        ac = _autocorr(env[c - win // 2:c + win // 2])
        if hi_l + 2 >= len(ac):
            continue
        j = lo_l + int(np.argmax(ac[lo_l:hi_l + 1]))
        centers.append(c)
        at_global = float(np.interp(period, np.arange(len(ac)), ac))
        if ac[j] > 0 and at_global >= LOCAL_PERIOD_KEEP * ac[j]:
            # the global period explains this window nearly as well: a
            # stronger peak elsewhere is a fill or a break, not a new tempo
            periods.append(period)
        else:
            periods.append(j + _parabolic(ac, j))
    if len(periods) < 3:
        return np.full(n, period)
    p = np.array(periods)
    k = 5
    padded = np.pad(p, (k // 2, k // 2), mode="edge")
    p = np.array([np.median(padded[i:i + k]) for i in range(len(p))])
    # keep the global period wherever the local estimate agrees within 4%
    p = np.where(np.abs(p / period - 1.0) < 0.04, period, p)
    return np.interp(np.arange(n), centers, p)


BEAT_TIGHTNESS = 100.0    # DP tracker penalty on beat-interval changes


def track_beats(env: np.ndarray, bpm: float, fps: float = ONSET_FPS,
                tightness: Optional[float] = None) -> np.ndarray:
    """Ellis (2007) dynamic-programming beat tracker; returns beat frames."""
    if tightness is None:
        tightness = BEAT_TIGHTNESS
    n = len(env)
    period = np.asarray(_local_period(env, fps, 60.0 * fps / bpm), dtype=float)
    score = np.zeros(n)
    back = -np.ones(n, dtype=int)
    for t in range(n):
        p = period[t]
        lo, hi = max(0, int(round(t - 2 * p))), int(round(t - p / 2))
        if hi < lo or hi < 0:
            score[t] = env[t]
            continue
        taus = np.arange(lo, hi + 1)
        cand = score[taus] - tightness * np.log((t - taus) / p) ** 2
        j = int(np.argmax(cand))
        if cand[j] > 0:
            score[t] = env[t] + cand[j]
            back[t] = taus[j]
        else:
            score[t] = env[t]
    tail = int(round(period[-1])) if n else 0
    t = n - 1 - int(np.argmax(score[::-1][:max(1, tail)]))
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    return np.array(beats[::-1], dtype=int)


def _fit_tempo(times):
    """Least-squares bpm of evenly spaced beat times (more precise than the
    frame-quantized median inter-beat interval)."""
    if len(times) < 2:
        return None
    k = np.arange(len(times))
    slope = np.polyfit(k, times, 1)[0]
    return 60.0 / slope if slope > 0 else None


def _downbeat_phase(beat_frames, low_env, env, num, first_beat=0):
    """Which beat (mod num) is the downbeat: the phase whose beats carry
    clearly the most low-frequency onset energy (bass/kick on the one);
    when no phase stands out by 30%, the beat of the first note (music
    usually starts on a downbeat)."""
    if num <= 1 or len(beat_frames) < num:
        return 0
    src = low_env if np.any(low_env > 0) else env
    energy = np.array([src[max(0, f - 2):f + 3].max() for f in beat_frames])
    per_phase = np.array([energy[p::num].mean() for p in range(num)])
    order = np.argsort(per_phase)[::-1]
    if per_phase[order[0]] >= 1.3 * per_phase[order[1]]:
        return int(order[0])
    return int(first_beat) % num


def _tempo_changes(beat_times, origin, num, bar_beats, base_bpm):
    """Emit (bar, bpm) when the median local tempo of 8 consecutive bars
    moves by more than 4% (spec D, Track T). Bars are 1-based from origin."""
    nb = int((len(beat_times) - 1 - origin) // num)
    if nb < 2 or num < 1:
        return []
    bar_bpm = []
    for j in range(nb):
        a = origin + j * num
        if a < 0 or a + num >= len(beat_times):
            bar_bpm.append(None)
            continue
        bar_bpm.append(60.0 * num / (beat_times[a + num] - beat_times[a]) * (bar_beats / num))
    changes, current, j = [], base_bpm, 1
    while j < nb:
        window = [b for b in bar_bpm[j:j + 8] if b is not None]
        if len(window) >= 4 and bar_bpm[j] is not None:
            m = float(np.median(window))
            if abs(m / current - 1.0) > 0.04 and abs(bar_bpm[j] / m - 1.0) < 0.04:
                # refit the new segment's tempo over its beats
                a = origin + j * num
                seg_end = min(len(beat_times), a + 8 * num + 1)
                fit = _fit_tempo(beat_times[a:seg_end]) or m
                changes.append((j + 1, fit))
                current = fit
                j += 8
                continue
        j += 1
    return changes


# ---------------------------------------------------------------------------
# 1. note detection

def _basic_pitch_model_path():
    spec = importlib.util.find_spec("basic_pitch")
    if spec is None or not spec.submodule_search_locations:
        return None
    path = os.path.join(list(spec.submodule_search_locations)[0],
                        "saved_models", "icassp_2022", "nmp.onnx")
    return path if os.path.isfile(path) else None


def basic_pitch_available() -> bool:
    return importlib.util.find_spec("onnxruntime") is not None and _basic_pitch_model_path() is not None


# basic-pitch constants (basic_pitch/constants.py)
_BP_HOP = 256
_BP_FPS = ANALYSIS_SR // _BP_HOP                     # 86
_BP_WIN = ANALYSIS_SR * 2 - _BP_HOP                  # 43844 samples per model window
_BP_WIN_FRAMES = _BP_FPS * 2                         # 172
_BP_OLAP_FRAMES = 30
_BP_MIDI_OFFSET = 21
_BP_MAX_FREQ_IDX = 87


def _basic_pitch_posteriors(y22):
    """Run nmp.onnx over overlapping 2 s windows (basic_pitch.inference.
    run_inference); returns (frames, onsets), each (n_frames, 88)."""
    import onnxruntime as ort
    model = _basic_pitch_model_path()
    if model is None:
        raise TranscribeError("the basic-pitch model (nmp.onnx) is not installed")
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    overlap = _BP_OLAP_FRAMES * _BP_HOP
    hop = _BP_WIN - overlap
    audio = np.concatenate([np.zeros(overlap // 2, np.float32), y22.astype(np.float32)])
    wins = []
    for i in range(0, len(audio), hop):
        w = audio[i:i + _BP_WIN]
        wins.append(np.pad(w, (0, _BP_WIN - len(w))))
    notes, onsets = [], []
    for i in range(0, len(wins), 8):
        batch = np.stack(wins[i:i + 8])[:, :, None].astype(np.float32)
        note, onset = sess.run(["StatefulPartitionedCall:1", "StatefulPartitionedCall:2"],
                               {"serving_default_input_2:0": batch})
        notes.append(note)
        onsets.append(onset)
    n_keep = int(np.floor(len(y22) * (_BP_FPS / ANALYSIS_SR)))
    h = _BP_OLAP_FRAMES // 2

    def unwrap(chunks):
        out = np.concatenate(chunks)[:, h:-h, :]
        return out.reshape(-1, out.shape[2])[:n_keep]
    return unwrap(notes), unwrap(onsets)


def _bp_frame_times(n):
    t = np.arange(n) * _BP_HOP / ANALYSIS_SR
    win_no = np.floor(np.arange(n) / _BP_WIN_FRAMES)
    offset = (_BP_HOP / ANALYSIS_SR) * (_BP_WIN_FRAMES - _BP_WIN / _BP_HOP) + 0.0018
    return t - offset * win_no


def _bp_decode(frames, onsets, onset_thresh=0.5, frame_thresh=0.3, min_note_len=5,
               energy_tol=11, melodia=True):
    """basic_pitch.note_creation.output_to_notes_polyphonic (infer_onsets
    and melodia_trick on), ported to numpy. Returns [(start_f, end_f, midi, amp)].
    melodia False leaves out the notes the melodia trick adds (notes with
    no onset peak, grown from leftover frame activation)."""
    n = frames.shape[0]
    if n < 3:
        return []
    # inferred onsets: large frame-activation rises count as onsets too
    diffs = []
    for k in (1, 2):
        app = np.concatenate([np.zeros((k, frames.shape[1])), frames])
        diffs.append(app[k:, :] - app[:-k, :])
    fd = np.maximum(0.0, np.min(diffs, axis=0))
    fd[:2, :] = 0
    if fd.max() > 0:
        fd = onsets.max() * fd / fd.max()
    onsets = np.maximum(onsets, fd)

    peak = np.zeros_like(onsets)
    inner = (onsets[1:-1] > onsets[:-2]) & (onsets[1:-1] > onsets[2:])
    peak[1:-1][inner] = onsets[1:-1][inner]
    t_idx, f_idx = np.where(peak >= onset_thresh)
    order = np.lexsort((f_idx, t_idx))[::-1]          # backwards in time
    remaining = frames.astype(np.float64).copy()
    events = []

    def clear(a, b, f):
        remaining[a:b, f] = 0
        if f < _BP_MAX_FREQ_IDX:
            remaining[a:b, f + 1] = 0
        if f > 0:
            remaining[a:b, f - 1] = 0

    for start, f in zip(t_idx[order], f_idx[order]):
        if start >= n - 1:
            continue
        i, k = start + 1, 0
        while i < n - 1 and k < energy_tol:
            k = k + 1 if remaining[i, f] < frame_thresh else 0
            i += 1
        i -= k
        if i - start <= min_note_len:
            continue
        clear(start, i, f)
        events.append((start, i, f + _BP_MIDI_OFFSET, float(np.mean(frames[start:i, f]))))

    while melodia and remaining.max() > frame_thresh:  # melodia trick
        i_mid, f = np.unravel_index(np.argmax(remaining), remaining.shape)
        remaining[i_mid, f] = 0
        i, k = i_mid + 1, 0
        while i < n - 1 and k < energy_tol:
            k = k + 1 if remaining[i, f] < frame_thresh else 0
            clear(i, i + 1, f)
            i += 1
        i_end = i - 1 - k
        i, k = i_mid - 1, 0
        while i > 0 and k < energy_tol:
            k = k + 1 if remaining[i, f] < frame_thresh else 0
            clear(i, i + 1, f)
            i -= 1
        i_start = i + 1 + k
        if i_end - i_start <= min_note_len:
            continue
        events.append((i_start, i_end, f + _BP_MIDI_OFFSET, float(np.mean(frames[i_start:i_end, f]))))
    return events


def detect_basic_pitch(y, sr, onset_notes_only: bool = False,
                       frame_thresh: float = 0.3) -> List[RawNote]:
    """onset_notes_only: only notes that start at an onset-posterior peak,
    at their decoded start (no melodia-trick notes, no onset backtracking).
    frame_thresh: frame posterior that keeps a note going."""
    y22 = resample(y, sr, ANALYSIS_SR)
    frames, onsets = _basic_pitch_posteriors(y22)
    times = _bp_frame_times(frames.shape[0] + 1)
    min_len = int(np.round(58 / 1000 * (ANALYSIS_SR / _BP_HOP)))
    events = _bp_decode(frames, onsets, frame_thresh=frame_thresh, min_note_len=min_len,
                        melodia=not onset_notes_only)
    if BACKTRACK_ONSETS and not onset_notes_only:
        events = _backtrack_onsets(events, frames, onsets)
    if RESTRIKE_SPLIT and not onset_notes_only:
        events = _split_restrikes(events, frames, onsets, y22, times, min_len)
    notes = [RawNote(float(times[a]), float(times[b]), int(m), amp)
             for a, b, m, amp in events]
    # the model emits ~0.1 s blips in the bass register where one bass
    # note hands over to the next and on kick-drum hits; a played bass
    # note is rarely that short
    notes = [n for n in notes if n.midi >= BASS_MAX_MIDI or n.offset - n.onset > BASS_MIN_SEC]
    notes = _drop_harmonic_ghosts(notes)
    if REONSET_JOIN and not onset_notes_only:
        notes = _join_reonsets(notes, y22)
    return sorted(notes, key=lambda r: (r.onset, r.midi))


REONSET_JOIN = True        # join a note to the same-pitch note just before it when its pitch's energy does not rise
REONSET_RISE = 1.02       # ... rise (energy after over before, best within +-3 values of the onset) under this
REONSET_GAP = 0.08        # seconds: ... and it starts at most this long after the earlier note ends
REONSET_TOP = True        # ... and no note sounds above it (as RESTRIKE_UNDER_SEMI): top line only
REONSET_MIN_MIDI = 66     # ... and it is at this MIDI note or higher: the melody register, above the
                          # g4 guitar (F4); from MIDI 52 or 55 g4 synth chords fell 0.007


def _join_reonsets(notes: List[RawNote], y22) -> List[RawNote]:
    """The decoder restarts a held note when its frame activation wobbles
    (a SoundFont pad or guitar sustain, a steady synth chord): the second
    part is a false note. A struck note makes the energy at its own
    frequency jump (see _split_restrikes); a restart with no jump at all
    (REONSET_RISE) is joined to the note before it."""
    y22 = np.asarray(y22, np.float64)
    energy = {}
    by_pitch = {}
    for n in notes:
        by_pitch.setdefault(n.midi, []).append(n)
    out = []
    for m, ns in by_pitch.items():
        ns.sort(key=lambda n: n.onset)
        if m < REONSET_MIN_MIDI:
            out.extend(ns)
            continue
        cur = ns[0]
        for q in ns[1:]:
            join = False
            under = REONSET_TOP and any(
                o.midi > m + RESTRIKE_UNDER_SEMI and (o.midi - m) not in _HARMONICS
                and o.onset <= q.onset < o.offset for o in notes)
            if not under and (0 <= q.onset - cur.offset <= REONSET_GAP or q.onset < cur.offset):
                if m not in energy:
                    energy[m] = _pitch_energy(y22, m)
                e = energy[m]
                j = int(round(q.onset * ANALYSIS_SR / _BP_HOP))
                ks = range(max(j - 3, 4), min(j + 4, len(e) - 4))
                rise = max((e[k + 1:k + 4].mean() / max(e[k - 4:k - 1].mean(), 1e-12) for k in ks),
                           default=np.inf)
                join = rise < REONSET_RISE
            if join:
                cur = RawNote(cur.onset, max(cur.offset, q.offset), m, max(cur.amp, q.amp))
            else:
                out.append(cur)
                cur = q
        out.append(cur)
    return out


BACKTRACK_ONSETS = True
_BT_FRAMES = 12          # look back up to ~140 ms
_BT_ONSET = 0.25         # onset-posterior peak needed at the earlier frame
_BT_FRAME = 0.1          # and the pitch already active there


def _backtrack_onsets(events, frames, onsets):
    """Move a note's start back to an earlier, weaker onset peak of the
    same pitch when the pitch's frame activation already rises from
    there. In a dense mix a note whose pitch is also a partial of another
    instrument rises slowly in the frame posterior: the decoder then
    starts it ~0.1 s late, at the point the activation crosses its
    threshold, while the onset head shows a sub-threshold peak at the
    true attack."""
    by_pitch = {}
    for k, (a, b, m, _amp) in enumerate(events):
        by_pitch.setdefault(m, []).append((a, b, k))
    out = list(events)
    for m, lst in by_pitch.items():
        if m < MELODY_MIN_MIDI:
            continue          # bass attacks rise slowly in the posterior anyway
        lst.sort()
        f = m - _BP_MIDI_OFFSET
        prev_end = -1
        for a, b, k in lst:
            lo = max(prev_end + 1, a - _BT_FRAMES, 1)
            new = a
            for i in range(lo, a):
                if (onsets[i, f] >= _BT_ONSET and onsets[i, f] >= onsets[i - 1, f]
                        and onsets[i, f] >= onsets[min(i + 1, len(onsets) - 1), f]
                        and frames[i, f] >= _BT_FRAME
                        and np.all(np.diff(frames[i:a + 1, f]) > -0.05)):
                    new = i
                    break
            out[k] = (new, b, m, events[k][3])
            prev_end = b
    return out


RESTRIKE_SPLIT = True     # split a held note where its own pitch is struck again
RESTRIKE_RISE = 2.0       # energy at the note's pitch after the split over the energy before it
RESTRIKE_ONSET = 0.45     # ... and the onset posterior of that pitch peaks at least this high there
RESTRIKE_WIN = 1024       # samples: window of the band-energy reading (hop _BP_HOP)
RESTRIKE_MIN_MIDI = BASS_MAX_MIDI  # no cut in bass notes (a SoundFont bass decays and re-swells)
RESTRIKE_UNDER_SEMI = 2   # cut only under a note sounding more than this many semitones higher
                          # (not at a harmonic): the top line is the melody, whose breath
                          # swells read as rises (without this g1/g7 sf2 lost 0.010-0.014)


def _pitch_energy(y22, midi, win=RESTRIKE_WIN, hop=_BP_HOP):
    """Energy at one pitch over time: the Hann-windowed DFT at the pitch's
    exact frequency, one value every `hop` samples (value i centred on
    sample i * hop)."""
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    n = len(y22)
    if n < win:
        return np.zeros(1)
    z = y22 * np.exp(-2j * np.pi * f0 * np.arange(n) / ANALYSIS_SR)
    nf = (n - win) // hop + 1
    idx = np.arange(nf)[:, None] * hop + np.arange(win)[None, :]
    e = np.abs((z[idx] * np.hanning(win)).sum(1)) ** 2
    return np.concatenate([np.full(win // 2 // hop, e[0]), e])


def _split_restrikes(events, frames, onsets, y22, times, min_len):
    """Split a decoded note where the same pitch is struck again. The
    decoder skips an onset peak whose note would be too short (the frame
    activation dips at a re-strike, then the earlier note bridges the dip
    with its energy tolerance), so a strummed chord re-struck every half
    beat reads as one long note per string (g4: 22 of 25 missed guitar
    notes). A re-strike shows in the audio as a jump of the energy at the
    note's own frequency (RESTRIKE_RISE over the 3 values before) where
    the onset head also peaks at that pitch (RESTRIKE_ONSET); a drum hit
    or another instrument's attack moves the narrow band far less. Only
    notes inside the texture are cut: not bass notes, not the top line."""
    energy = {}
    y22 = np.asarray(y22, np.float64)
    found = []
    for a, b, m, amp in events:
        if b - a <= 3 * min_len or m < RESTRIKE_MIN_MIDI:
            found.append([])
            continue
        if m not in energy:
            energy[m] = _pitch_energy(y22, m)
        e = energy[m]
        f = m - _BP_MIDI_OFFSET
        cuts = []
        last = a
        for i in range(a + min_len + 1, b - min_len):
            if i - last <= min_len:
                continue
            j = int(round(times[i] * ANALYSIS_SR / _BP_HOP))
            if j < 4 or j + 4 >= len(e):
                continue
            rise = e[j + 1:j + 4].mean() / max(e[j - 4:j - 1].mean(), 1e-12)
            if rise < RESTRIKE_RISE:
                continue
            lo, hi = max(i - 2, 0), min(i + 3, len(onsets))
            k = lo + int(np.argmax(onsets[lo:hi, f]))
            if onsets[k, f] < RESTRIKE_ONSET or k - last <= min_len or b - k <= min_len:
                continue
            cuts.append(k)
            last = k
        found.append(cuts)
    out = []
    for n, (a, b, m, amp) in enumerate(events):
        cuts = [k for k in found[n] if any(o[2] > m + RESTRIKE_UNDER_SEMI and o[0] <= k < o[1]
                                           and (o[2] - m) not in _HARMONICS for o in events)]
        f = m - _BP_MIDI_OFFSET
        bounds = [a] + cuts + [b]
        for s, t in zip(bounds[:-1], bounds[1:]):
            seg_amp = float(np.mean(frames[s:t, f])) if cuts else amp
            out.append((s, t, m, seg_amp))
    return out


def _drop_harmonic_ghosts(notes: List[RawNote], ratio: float = 2.0) -> List[RawNote]:
    """Drop a note that starts while a note 12, 19, 24 or 28 semitones lower
    (harmonics 2-5) is sounding at more than `ratio` times its amplitude:
    bright GM timbres (clarinet, saw bass) make basic-pitch report their
    upper partials as notes. Like the cqt ghost filter, on amplitudes.
    With HG_CHORD_KEEP, a ghost stays when a note that is no ghost starts
    with it (within HG_CHORD_ONSET) a third or a second away
    (HG_CHORD_SEMI): a struck triad over the bass puts its root and fifth
    on the bass's 2nd and 3rd harmonics, and the third next to them
    shows the chord is played (g3: 18 piano root/fifth notes lost).
    Both the ghost and its neighbour must lie under the highest note
    struck with them: a melody note next to a partial is not a chord
    tone (without this rule g6 sf2 lost up to 0.024 F1)."""
    ghost = [any((n.midi - m.midi) in _HARMONICS[1:] and m.onset - 0.03 <= n.onset < m.offset
                 and m.amp > ratio * n.amp for m in notes) for n in notes]
    if HG_CHORD_KEEP:
        real = [n for n, g in zip(notes, ghost) if not g]

        def struck(n):
            co = [c for c in real if abs(c.onset - n.onset) <= HG_CHORD_ONSET]
            top = max((c.midi for c in co), default=-1)
            return n.midi < top and any(1 <= abs(c.midi - n.midi) <= HG_CHORD_SEMI
                                        and c.midi < top for c in co)
        ghost = [g and not struck(n) for n, g in zip(notes, ghost)]
    return [n for n, g in zip(notes, ghost) if not g]


HG_CHORD_KEEP = True      # keep a harmonic ghost struck with a chord tone next to it
HG_CHORD_ONSET = 0.03     # seconds: the chord tone starts this close to it
HG_CHORD_SEMI = 4         # ... and lies at most this many semitones away


# -- cqt fallback --

_CQT_BPO = 36
_CQT_FMIN = 27.5                       # A0
_CQT_HOP = 512
_CQT_FFT = 8192                        # longest kernel (low bins are capped here)
_HARMONICS = (0, 12, 19, 24, 28)       # semitone offsets of harmonics 1..5
_HARM_W = (1.0, 0.8, 0.64, 0.51, 0.41)


def _cqt_kernels(sr=ANALYSIS_SR):
    n_bins = int(round(_CQT_BPO * np.log2(4186.01 / _CQT_FMIN))) + 1   # A0..C8
    freqs = _CQT_FMIN * 2.0 ** (np.arange(n_bins) / _CQT_BPO)
    q = 1.0 / (2.0 ** (1.0 / _CQT_BPO) - 1.0)
    kern = np.zeros((n_bins, _CQT_FFT // 2 + 1), dtype=np.complex64)
    for k, f in enumerate(freqs):
        nk = int(min(_CQT_FFT, np.ceil(q * sr / f)))
        n = np.arange(nk) - (nk - 1) / 2.0
        atom = np.zeros(_CQT_FFT, dtype=np.complex128)
        start = (_CQT_FFT - nk) // 2
        atom[start:start + nk] = np.hanning(nk) * np.exp(2j * np.pi * f * n / sr) / nk
        kern[k] = np.conj(np.fft.fft(atom)[: _CQT_FFT // 2 + 1])
    return kern, freqs


def cqt_salience(y, sr):
    """Harmonic-sum salience per semitone (midi 21..108) and frame
    (hop 512 at 22050 Hz). Returns (salience, semitone magnitude, fps)."""
    y = resample(y, sr, ANALYSIS_SR).astype(np.float32)
    kern, _freqs = _cqt_kernels()
    fr = _frames(y, _CQT_FFT, _CQT_HOP)
    mags = []
    for i in range(0, len(fr), 256):
        spec = np.fft.rfft(fr[i:i + 256], axis=1)
        mags.append(np.abs(spec @ kern.T).astype(np.float32))
    cqt = np.concatenate(mags) if mags else np.zeros((0, kern.shape[0]), np.float32)
    n_semi = 88
    centers = 3 * np.arange(n_semi)
    semi = np.zeros((len(cqt), n_semi), np.float32)
    for d in (-1, 0, 1):
        idx = np.clip(centers + d, 0, cqt.shape[1] - 1)
        semi = np.maximum(semi, cqt[:, idx])
    sal = np.zeros_like(semi)
    for off, w in zip(_HARMONICS, _HARM_W):
        if off < n_semi:
            sal[:, : n_semi - off] += w * semi[:, off:]
    return sal, semi, ANALYSIS_SR / _CQT_HOP


CQT_MAX_MIDI = 96         # no cqt note above C7 (0: no cap)
CQT_GHOSTS = (12, 19, 24, 28, 31)   # harmonic intervals the ghost filter checks
CQT_HIGH_GHOSTS = (34, 36)  # 7th and 8th harmonics: a ghost only under CQT_HIGH_RATIO
CQT_HIGH_RATIO = 3.0
CQT_OWN_MIN = 0.3         # a note's own-pitch energy over its harmonic sum (rejects sub-harmonics)
CQT_OWN_LOW = 0.2         # ... or this much with a 3rd harmonic (0: off)
CQT_ODD_RATIO = 0.3       # for that, each of the two partials at least this share of the other


def detect_cqt(y, sr) -> List[RawNote]:
    sal, semi, fps = cqt_salience(y, sr)
    if sal.size == 0 or sal.max() <= 0:
        return []
    s = sal / sal.max()
    frame_max = s.max(axis=1, keepdims=True)
    k = 13
    padded = np.pad(s, ((0, 0), (k // 2, k // 2)), mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(padded, k, axis=1), axis=2)
    locmax = np.ones_like(s, dtype=bool)
    locmax[:, 1:] &= s[:, 1:] >= s[:, :-1]
    locmax[:, :-1] &= s[:, :-1] >= s[:, 1:]

    # a real note has energy at its own fundamental: this rejects the
    # sub-harmonic ghosts that harmonic summation creates below a note
    own = semi / np.maximum(sal, 1e-12)
    # a weak fundamental (guitar, under its 2nd harmonic) still passes from
    # CQT_OWN_LOW when its 2nd and 3rd harmonics (12 and 19 semitones up)
    # are both there at comparable levels: the sub-harmonic ghost of a
    # note 12 up has nothing 19 up, and the ghost of a note 19 up (its
    # 3rd harmonic) nothing 12 up, as those are no partials of the real note
    third = np.zeros_like(semi)
    third[:, :-19] = semi[:, 19:]
    octave = np.zeros_like(semi)
    octave[:, :-12] = semi[:, 12:]
    odd = ((third >= CQT_ODD_RATIO * np.maximum(octave, 1e-12))
           & (octave >= CQT_ODD_RATIO * np.maximum(third, 1e-12)))
    # ... and it is a peak across pitch: a low note's spread into the
    # semitone beside it has a weak own share too
    odd[:, 1:] &= semi[:, 1:] >= semi[:, :-1]
    odd[:, :-1] &= semi[:, :-1] >= semi[:, 1:]

    def gate(scale):
        own_ok = own >= scale * CQT_OWN_MIN
        if CQT_OWN_LOW:
            own_ok |= (own >= scale * CQT_OWN_LOW) & odd
        return ((s >= scale * 0.012) & (s >= scale * 0.2 * frame_max) & (s >= scale * 2.0 * med)
                & own_ok)
    hi = gate(1.0) & locmax
    lo = gate(0.5)
    # per-pitch re-attack strength: log rise of the pitch's own magnitude
    lmag = np.log(semi / (semi.max() + 1e-12) + 1e-4)
    rise = np.zeros_like(lmag)
    rise[2:] = lmag[2:] - np.maximum(lmag[1:-1], lmag[:-2])
    min_len = max(1, int(np.ceil(0.06 * fps)))
    notes = []
    n = s.shape[0]
    top = s.shape[1] if not CQT_MAX_MIDI else min(s.shape[1], CQT_MAX_MIDI - 21 + 1)
    for m in range(top):
        t = 0
        while t < n:
            if not hi[t, m]:
                t += 1
                continue
            start, gap = t, 0
            t += 1
            while t < n and gap <= 1:
                if lo[t, m]:
                    if rise[t, m] > 0.7 and t - start >= min_len:   # re-attack: new note
                        break
                    gap = 0
                else:
                    gap += 1
                t += 1
            end = t - gap
            if end - start >= min_len:
                notes.append([start, end, m + 21, float(s[start:end, m].mean())])
    # ghost removal: a note with a note 12 or 19 semitones lower (or a
    # higher harmonic: 24, 28, 31) active at its onset with more than 2x
    # its salience is that note's harmonic, drop it
    keep = []
    for a in notes:
        ghost = False
        for b in notes:
            d = a[2] - b[2]
            ratio = 2 if d in CQT_GHOSTS else CQT_HIGH_RATIO if d in CQT_HIGH_GHOSTS else 0
            if ratio and b[0] <= a[0] + 1 and b[1] > a[0] and b[3] > ratio * a[3]:
                ghost = True
                break
        if not ghost:
            keep.append(a)
    peak = max((a[3] for a in keep), default=1.0)
    return sorted((RawNote(a[0] / fps, a[1] / fps, a[2], a[3] / peak) for a in keep),
                  key=lambda r: (r.onset, r.midi))


def detect_mono(y, sr, min_hz: Optional[float] = None, bands: bool = False,
                octave_ratio: float = 0.9, y_alt=None,
                alt_range: Tuple[float, float] = (0.0, 0.0),
                pitch_skip: float = 0.0, own_min: float = 0.0,
                octave_hold: bool = False, hold_own: float = 0.0,
                hold_cuts: bool = False, probes: int = 3) -> List[RawNote]:
    """The legacy one-f0 segmenter. min_hz: lowest f0 searched.
    octave_ratio: autocorrelation share at which a shorter lag (a higher
    octave) wins over the best one. bands
    (a full mix, MONO_BANDS): read a bass line and a lead from two
    bands when both play at once (_mono_bands). y_alt: the same band
    through a narrower filter; a segment takes its f0 from y_alt instead
    when that one is inside alt_range (Hz, low and high) and not an
    octave of the f0 read from y (a chord tone next to the bass pulled
    the y reading off; _mono_bands). pitch_skip: seconds after a
    segment's start that the f0 reading skips, when the segment is long
    enough (a kick on the bass note's attack reads as a low note).
    own_min: move a reading up an octave when the audio has under this
    share of its octave's energy at the f0 itself (_fill_fundamental).
    octave_hold: a held note whose reading jumps an octave is one note
    (a bass whose fundamental fades under its 2nd harmonic reads an
    octave up for the rest of the note): the pitch split skips a change
    of exactly an octave, and a segment whose readings differ by an
    octave takes the lower one (_segment_pitch_low). hold_own: with
    octave_hold, the lower reading needs this share of its octave's
    energy at itself (0: no gate). hold_cuts: with octave_hold, still
    split a segment at an octave change. probes: f0 frames read per
    segment; over 3, the first (the attack) is dropped."""
    if bands and MONO_BANDS:
        two = _mono_bands(y, sr)
        if two is not None:
            return two
    from audio_transcribe import _segment_notes, _segment_pitch
    from pitch import freq_to_midi
    peak = float(np.abs(y).max()) or 1.0
    peak_alt = (float(np.abs(y_alt).max()) or 1.0) if y_alt is not None else 1.0
    notes, ghosts = [], {}
    # a segment starts at the first flux frame (2048 samples) that sees the
    # attack, i.e. about half a frame before the attack itself
    lead = 1024
    segs = _segment_notes(y, sr)
    if MONO_PITCH_SPLIT:
        segs = [part for start, end in segs
                for part in _pitch_splits(y, sr, start, end, min_hz, octave_ratio,
                                          octave_cuts=hold_cuts or not octave_hold)]
    skip = int(round(pitch_skip * sr))
    for start, end in segs:
        chunk = y[start:end]
        ps = start + skip if skip > 0 and end - start - skip >= 2048 else start
        f, rms = _segment_pitch(chunk[ps - start:], sr, peak, min_hz, octave_ratio,
                                probes=probes, skip_first=probes > 3)
        if f is None:
            continue
        if octave_hold:
            f = _segment_pitch_low(chunk[ps - start:], sr, f, min_hz, octave_ratio, hold_own)
        if ps > start:
            rms = float(np.sqrt(np.mean(np.asarray(chunk, dtype=np.float64) ** 2)))
        if y_alt is not None:
            f2, _ = _segment_pitch(y_alt[ps:end], sr, peak_alt,
                                   max(min_hz or 0.0, alt_range[0]) or None, octave_ratio)
            if f2 is not None and alt_range[0] <= f2 < alt_range[1]:
                semis = 12.0 * np.log2(f2 / f)
                if abs(semis - 12.0 * round(semis / 12.0)) > 0.5:
                    f = f2
        if own_min > 0:
            f = _fill_fundamental(chunk[ps - start:], sr, f, own_min)
        on = min(start + lead, end - 1) if start > 0 else 0
        notes.append(RawNote(on / sr, end / sr, freq_to_midi(f), min(1.0, rms / (peak * 0.5))))
        if (start > 0 and end - start <= lead and len(notes) > 1
                and notes[-2].midi == notes[-1].midi):
            # shorter than the attack lead and at the previous note's pitch:
            # it ends before its own attack, a zero-length note at the
            # previous note's tail just before a note change (one at a new
            # pitch can be a real note's start: g7 synth). It stays for the merge and glide steps (they
            # read the segment layout) and is dropped at the end unless one
            # of them has extended it (the dict keeps the object alive, so
            # its id is not reused)
            ghosts[id(notes[-1])] = (notes[-1], notes[-1].offset)
    if MONO_MERGE and len(notes) > 1:
        notes = _merge_mono_splits(y, sr, notes)
    env = None
    if (MONO_GLIDE_MAX and len(notes) > 1) or (MONO_ONSET_REFINE and notes):
        env, _low = onset_envelope(resample(y, sr, ANALYSIS_SR))
    if MONO_GLIDE_MAX and len(notes) > 1:
        notes = _merge_glides(notes, env)
    if MONO_ONSET_REFINE and notes:
        for n in notes:
            n.onset = _envelope_attack(env, n.onset)
    if ghosts:
        notes = [n for n in notes
                 if not (id(n) in ghosts and ghosts[id(n)][0] is n and n.offset <= ghosts[id(n)][1])]
    return notes


def _band_energy(chunk, sr, freqs) -> List[float]:
    """Spectral energy of chunk within half a semitone of each frequency
    (Hann window, zero-padded to at least 8192 points)."""
    seg = np.asarray(chunk, dtype=np.float64)
    n = 1 << int(np.ceil(np.log2(max(len(seg), 8192))))
    power = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n)) ** 2
    hz = np.fft.rfftfreq(n, 1.0 / sr)
    half = 2.0 ** (0.5 / 12.0)
    return [float(power[(hz >= f / half) & (hz <= f * half)].sum()) for f in freqs]


def _fill_fundamental(chunk, sr, f: float, own_min: float, steps: int = 2) -> float:
    """f, or f moved up by octaves while the audio has under own_min of
    the next octave's energy at f itself. Two tones a fifth or a major
    third apart (a bass A2 under a pad E3 leaking into the bass band) add
    up to a waveform that repeats at their common sub-harmonic (A1, which
    nothing plays), and the autocorrelation reads that period: a
    'missing fundamental'. A played note has energy at its own f0 (bass
    notes on g2-g7, both renderers: at least 0.089 of the octave's; the
    g4 ghosts at most 0.021)."""
    if len(chunk) < 2048:
        return f
    for _ in range(steps):
        own, octave = _band_energy(chunk, sr, (f, 2.0 * f))
        if octave <= 0 or own >= own_min * octave or 2.0 * f >= sr / 4:
            break
        f *= 2.0
    return f


def _segment_pitch_low(chunk, sr, f: float, min_hz: Optional[float] = None,
                       octave_ratio: float = 0.9, own_min: float = 0.0) -> float:
    """f, or the lowest of the readings at _segment_pitch's three probe
    points when it lies an octave (or two) under f: the median followed
    the part of the note that read an octave up. own_min: a lower reading
    is taken only when the chunk has at least this share of its octave's
    energy at it (an octave-down ghost has next to none)."""
    from audio_transcribe import _detect_pitch_autocorrelation
    frame = min(2048, len(chunk))
    if frame < 256:
        return f
    low = f
    for p in np.linspace(0, max(0, len(chunk) - frame), num=3, dtype=int):
        g = _detect_pitch_autocorrelation(chunk[p:p + frame], sr, min_hz, octave_ratio)
        if g is None or g >= low:
            continue
        semis = 12.0 * np.log2(f / g)
        if round(semis / 12.0) >= 1 and abs(semis - 12.0 * round(semis / 12.0)) <= 0.5:
            if own_min > 0:
                own, octave = _band_energy(chunk, sr, (g, 2.0 * g))
                if octave > 0 and own < own_min * octave:
                    continue
            low = g
    return low


MONO_PITCH_SPLIT = True   # split a segment where its pitch changes and stays changed
MONO_SPLIT_MIN = 0.3      # seconds: only segments at least this long are tracked
MONO_SPLIT_HOP = 1024     # samples between pitch frames (2048-sample frames)
MONO_SPLIT_HOLD = 3       # frames each side of the change must hold their pitch
MONO_SPLIT_GAP = 3        # frames of junk allowed between the two
MONO_SPLIT_PART = 0.15    # seconds: each part of a split at least this long


def _pitch_splits(y, sr, start: int, end: int, min_hz: Optional[float] = None,
                  octave_ratio: float = 0.9, octave_cuts: bool = True):
    """[(start, end)] of one flux segment split where the f0 moves to a new
    semitone and holds it. The flux segmenter misses a soft attack (a
    SoundFont flute on a Demucs stem: a 69 at 2.4 s inside a 72 held from
    1.8 s), so the new note is lost or starts at the next tremolo pulse.
    Each side of a split holds its pitch for MONO_SPLIT_HOLD frames; the
    new segment starts at the first frame of the new pitch (detect_mono
    puts the onset 1024 samples in, the frame's centre)."""
    from audio_transcribe import _detect_pitch_autocorrelation
    from pitch import freq_to_midi
    frame = 2048
    if end - start < max(MONO_SPLIT_MIN * sr, 2 * frame):
        return [(start, end)]
    # frames run on past the end so a change near it still shows a held run
    pos = list(range(start, min(end + MONO_SPLIT_HOLD * MONO_SPLIT_HOP, len(y) - frame + 1),
                     MONO_SPLIT_HOP))
    mid = []
    for p in pos:
        f = _detect_pitch_autocorrelation(y[p:p + frame], sr, min_hz, octave_ratio)
        mid.append(freq_to_midi(f) if f else None)
    # runs of one pitch held MONO_SPLIT_HOLD frames; a change is two such
    # runs of different pitches with at most MONO_SPLIT_GAP frames between
    # them (the transition frames read junk: bleed, the bass)
    runs = []
    i = 0
    while i < len(mid):
        j = i
        while j < len(mid) and mid[j] == mid[i]:
            j += 1
        if mid[i] is not None and j - i >= MONO_SPLIT_HOLD:
            runs.append((i, j, mid[i]))
        i = j
    # octave_cuts False: a move by whole octaves is the same note read
    # through a different partial, not a new note
    cuts = [(max(start, pos[a[1]] - 1024), a[2], b[2]) for a, b in zip(runs, runs[1:])
            if a[2] != b[2] and b[0] - a[1] <= MONO_SPLIT_GAP
            and (octave_cuts or (a[2] - b[2]) % 12 != 0)]
    # a segment that starts at a note change (the flux segment starts half
    # a frame early) or ends at one reads the neighbouring note for a few
    # frames: a part shorter than MONO_SPLIT_PART at the segment's start
    # or end with the pitch the neighbouring audio has is that note's
    # tail, not a note (a duplicate of the neighbour: g6 at 60 bpm, F1
    # 1.00 to 0.78). A short first part with a pitch of its own still
    # splits (g3 synth lead: an octave-down read over the chord attack
    # before the real pitch, melody 0.97 to 0.67 without that split).
    part = MONO_SPLIT_PART * sr

    def near(lo, hi):
        if lo < 0 or hi > len(y) or hi - lo < frame:
            return None
        f = _detect_pitch_autocorrelation(y[lo:hi], sr, min_hz, octave_ratio)
        return freq_to_midi(f) if f else None

    edges = [start]
    for c, m0, m1 in cuts:
        if c - edges[-1] < part and edges[-1] == start and m0 == near(start - frame, start):
            continue
        if end - c < part and m1 == near(end, end + frame):
            continue
        edges.append(c)
    edges.append(end)
    return [(a, b) for a, b in zip(edges, edges[1:]) if b > a]


MONO_BANDS = True         # mono on a mix: bass from the lows and a lead from the highs when both play
MONO_BAND_LOW_HZ = 180.0  # low-pass corner of the bass band (F#3)
MONO_BAND_MIN_RMS = 0.15  # the bass band needs this share of the mix RMS
MONO_BASS_ALT_HZ = 140.0  # second, lower bass band (0: off): reads the bass under a low chord tone
MONO_BASS_ALT_MAX_HZ = 133.0  # ... and its f0 wins only under this (C3)
MONO_BASS_PITCH_SKIP = 0.12  # seconds of a bass-band segment's attack the f0 reading skips (a kick)
MONO_BASS_OWN_MIN = 0.04  # bass band: an f0 with under this share of its octave's energy reads an octave up (0: off)
MONO_BASS_OCTAVE_HOLD = True  # bass band: an octave jump inside a held note keeps the lower reading
MONO_BAND_HARM = 3.5      # high-pass corner of the lead band: this many times the median bass f0
MONO_BAND_MIN_HZ = 200.0  # ... and at least this
MONO_BAND_FLOOR = 0.7     # lowest f0 read in the lead band, as a share of its corner
MONO_BAND_OVERLAP = 0.5   # share of lead-band notes that must sound over a bass-band note
MONO_LEAD_OCTAVE = 0.9    # lead band: autocorrelation share at which the higher octave wins
MONO_LEAD_CORNERS = (1.3, 1.7, 2.2)  # lead band: also read from these multiples of the corner (empty: off)
MONO_LEAD_LEAP = 5        # a step wider than this many semitones counts as a line error
MONO_STEM_BASS_PITCH_SKIP = 0.12  # mono, bass stem: seconds of each segment's attack the f0 reading skips (0: off)
MONO_STEM_BASS_HOLD = False     # mono, bass stem: octave hold (detect_mono octave_hold)
MONO_STEM_BASS_HOLD_OWN = 0.0   # ... the lower reading's own share of its octave's energy (0: no gate)
MONO_STEM_BASS_HOLD_CUTS = False  # ... still split segments at an octave change
MONO_LEAD_TOL = 0.2     # lead band: the lowest corner scoring within this share of the best wins
MONO_LEAD_PROBES = 6    # lead band: f0 frames read per segment, the first (attack) dropped (3: the plain reader)
MONO_STEM_LEAD_PROBES = 3  # ... on the "other" stem (6 there: g4 sf2 stems melody F1 0.455 to 0.194)


def _mono_bands(y, sr) -> Optional[List[RawNote]]:
    """Bass and lead read by the one-f0 segmenter from two bands, or None
    when the audio does not hold both. On a melody + bass mix the
    autocorrelation of the whole signal locks onto the bass period, so the
    lead is lost (g6: melody F1 0.0). The bass band is the audio under
    MONO_BAND_LOW_HZ; the lead band is the audio above MONO_BAND_HARM
    times the median bass f0, searched for f0s down to MONO_BAND_FLOOR of
    that corner only (about 2.45 times the bass f0): the bass's 2nd-4th
    harmonics, strong on a SoundFont bass, otherwise read as lead notes.
    A lead with weak upper harmonics (a triangle) loses some notes. Both bands
    are kept only when the bass band carries MONO_BAND_MIN_RMS of the
    level and most lead-band notes sound over a bass-band note (a
    monophonic line that crosses the corner alternates between the bands
    instead). Lead notes under the corner are lost."""
    def level(a):
        return float(np.sqrt(np.mean(np.asarray(a, dtype=np.float64) ** 2)))
    full = level(y)
    yl = lowpass(y, sr, MONO_BAND_LOW_HZ)
    if full <= 0 or level(yl) < MONO_BAND_MIN_RMS * full:
        return None
    alt = lowpass(y, sr, MONO_BASS_ALT_HZ) if MONO_BASS_ALT_HZ > 0 else None
    low = [n for n in detect_mono(yl, sr, y_alt=alt, alt_range=(0.0, MONO_BASS_ALT_MAX_HZ),
                                  pitch_skip=MONO_BASS_PITCH_SKIP, own_min=MONO_BASS_OWN_MIN,
                                  octave_hold=MONO_BASS_OCTAVE_HOLD)
           if n.midi <= BASS_MAX_MIDI + 2]
    if len(low) < 4:
        return None
    # the lead band's corner comes from the bass read without the octave
    # hold: the hold drops the octave-up tails of fading notes, which moves
    # the median on an even count (g3 sf2: 45 to 44, lead F1 0.448 to 0.377)
    corner = low
    if MONO_BASS_OCTAVE_HOLD:
        corner = [n for n in detect_mono(yl, sr, y_alt=alt, alt_range=(0.0, MONO_BASS_ALT_MAX_HZ),
                                         pitch_skip=MONO_BASS_PITCH_SKIP, own_min=MONO_BASS_OWN_MIN)
                  if n.midi <= BASS_MAX_MIDI + 2]
    high = _lead_band(y, sr, corner)
    if not high:
        return None
    over = sum(any(l.onset < h.offset and h.onset < l.offset for l in low) for h in high)
    if over < MONO_BAND_OVERLAP * len(high):
        return None
    return sorted(low + high, key=lambda r: (r.onset, r.midi))


def _lead_band(y, sr, bass: List[RawNote], probes: Optional[int] = None) -> List[RawNote]:
    """The one-f0 segmenter on the audio above MONO_BAND_HARM times the
    median f0 of the bass line, searched down to MONO_BAND_FLOOR of that
    corner (see _mono_bands). probes: f0 frames per segment
    (detect_mono; None: MONO_LEAD_PROBES)."""
    if probes is None:
        probes = MONO_LEAD_PROBES
    med = float(np.median([n.midi for n in bass]))
    fc = max(MONO_BAND_MIN_HZ, MONO_BAND_HARM * 440.0 * 2.0 ** ((med - 69) / 12.0))
    lead = detect_mono(highpass(y, sr, fc), sr, min_hz=MONO_BAND_FLOOR * fc,
                       octave_ratio=MONO_LEAD_OCTAVE, probes=probes)
    if not MONO_LEAD_CORNERS or len(lead) < 3:
        return lead
    # a chord part over the corner (g4's strums, C4-F4, under a lead at
    # E5-E6) owns the band: the one-f0 reader follows the chord tones and
    # jumps between them. The band is read again from higher corners and
    # each reading is scored: (loudness / loudest reading) ** 2 times
    # (1 - share of leaps over MONO_LEAD_LEAP semitones). Loudness is the
    # median CQT level of a reading's notes in the input: a band above
    # the lead reads its upper partials (3rd harmonic and up), which are
    # much quieter than the lead itself; a chord part makes the line
    # leap between its tones. The lowest corner whose score is within
    # MONO_LEAD_TOL of the best wins: higher corners also drop the lead's
    # lowest notes, so a near tie goes to the lower band.
    _sal, semi, fps = cqt_salience(y, sr)

    def loud(notes):
        vals = []
        for n in notes:
            i = n.midi - 21
            if 0 <= i < semi.shape[1]:
                a = int(n.onset * fps)
                b = max(a + 1, int(n.offset * fps))
                seg = semi[a:b, i]
                if len(seg):
                    vals.append(float(np.median(seg)))
        return float(np.median(vals)) if vals else 0.0

    def smooth(notes):
        return 1.0 - float(np.mean(np.abs(np.diff([n.midi for n in notes])) > MONO_LEAD_LEAP))

    reads = [lead]
    for k in MONO_LEAD_CORNERS:
        fh = k * fc
        alt = detect_mono(highpass(y, sr, fh), sr, min_hz=MONO_BAND_FLOOR * fh,
                          octave_ratio=MONO_LEAD_OCTAVE, probes=probes)
        if len(alt) >= 3:
            reads.append(alt)
    levels = [loud(r) for r in reads]
    top_level = max(levels)
    if top_level <= 0:
        return lead
    scores = [(lv / top_level) ** 2 * smooth(r) for r, lv in zip(reads, levels)]
    best = max(scores)
    # reads are in corner order: the first within the tolerance is the lowest
    return next(r for r, s in zip(reads, scores) if s >= (1.0 - MONO_LEAD_TOL) * best)


MONO_MERGE = True         # join same-pitch segments with no level dip between them
MONO_MERGE_DIP = 0.5      # a dip under this share of the quieter side's peak keeps the split
MONO_MERGE_MAX = 0.28     # seconds: only a split this soon after the last one can be a pulse


def _merge_mono_splits(y, sr, notes):
    """Join consecutive same-pitch segments that the segmenter split on a
    vibrato or tremolo pulse (a SoundFont flute: a split every 230 ms of a
    held note, 75 segments for 31 notes). A re-played note has its level
    dip before the new attack; a pulse inside a held note does not dip
    under MONO_MERGE_DIP of the quieter side's peak. The level alone does
    not tell a pulse from a re-played bass note (a SoundFont bass decays
    and re-attacks without a deep dip), so only a split within
    MONO_MERGE_MAX of the previous segment start is a merge candidate:
    pulses come every 70-280 ms, re-played notes in the test songs every
    300 ms or more. A later split (MONO_MERGE_RISE_MIN or more after the
    note start, melody register only) joins too when the level after the
    segment boundary stays under MONO_MERGE_RISE times the level before
    it: a SoundFont flute or clarinet held note splits about 0.45 s in
    with no new attack (g7 sf2 stems: 42 of 50 false melody notes), and a
    re-played note rises. Repeated eighths 0.3 s apart (g1 synth) are
    under the 0.32 s minimum."""
    hop = max(1, sr // 200)
    win = max(1, sr // 100)
    rms = np.sqrt(np.convolve(np.asarray(y, dtype=np.float64) ** 2, np.ones(win) / win,
                              mode="same")[::hop])
    out = [notes[0]]
    last = notes[0].onset
    for n in notes[1:]:
        p = out[-1]
        short, last = n.onset - last <= MONO_MERGE_MAX, n.onset
        if n.midi == p.midi and short:
            i = int(n.onset * sr / hop)
            a, b = int(p.onset * sr / hop), int(n.offset * sr / hop) + 1
            lo = rms[max(a, i - 12):i + 4].min(initial=np.inf)
            hi = min(rms[a:i].max(initial=0.0), rms[i:b].max(initial=0.0))
            if hi > 0 and lo >= MONO_MERGE_DIP * hi:
                p.offset = n.offset
                p.amp = max(p.amp, n.amp)
                continue
        elif (MONO_MERGE_RISE > 0 and n.midi == p.midi and n.midi >= MONO_RISE_MIN_MIDI
              and n.onset - p.offset <= MONO_RISE_GAP
              and n.onset - p.onset >= MONO_MERGE_RISE_MIN):
            # a segment's note starts an attack lead after the segment
            # boundary, where the previous segment ends: compare the level
            # just before that boundary with the level just after it
            i = int(p.offset * sr / hop)
            pre = rms[max(0, i - MONO_RISE_PRE[0]):max(0, i - MONO_RISE_PRE[1])].max(initial=0.0)
            post = rms[i:i + MONO_RISE_POST].max(initial=0.0)
            if pre > 0 and post < MONO_MERGE_RISE * pre:
                p.offset = n.offset
                p.amp = max(p.amp, n.amp)
                continue
        out.append(n)
    return out


MONO_MERGE_RISE = 1.2     # a later same-pitch split joins when the level after it stays under this times the level before (0: off)
MONO_MERGE_RISE_MIN = 0.32  # ... and it comes at least this many seconds after the note start
MONO_RISE_MIN_MIDI = MELODY_MIN_MIDI  # ... and it is at this MIDI note or higher (a re-played bass note decays and re-attacks with no level rise)
MONO_RISE_GAP = 0.06      # seconds between the previous note end and this onset (the attack lead is 1024 samples)
MONO_RISE_PRE = (16, 2)   # level-before window: this many 5 ms hops before the split, to this many
MONO_RISE_POST = 20       # level-after window: this many 5 ms hops after the split


MONO_GLIDE_MAX = 0.2      # seconds: a shorter segment can be a note's attack read at a passing pitch (0 = off)
MONO_GLIDE_SEMI = 2       # ... when the next segment is this close in pitch
MONO_GLIDE_GAP = 0.08     # ... and starts this soon after it ends
MONO_GLIDE_RISE = 0.6     # ... and has no attack: its onset strength under this share of the segment's


def _merge_glides(notes: List[RawNote], env) -> List[RawNote]:
    """Join a note's attack, read at a passing pitch, to the note. A segment
    that starts on a note change sees the previous note's tail in its
    first frames, so the one-f0 segmenter reads a pitch between the two
    for a short segment and the real pitch in the next one, which starts
    too late (g7 synth lead: 66 then 64 for a 64 at 0.6 s). A segment
    shorter than MONO_GLIDE_MAX, whose pitch lies strictly between the
    previous note's and the next's (or is within MONO_GLIDE_SEMI of the
    next when there is no previous), that runs into the next segment and
    whose next segment starts with no attack (onset envelope under
    MONO_GLIDE_RISE of the segment's own) is merged into the next one with
    its own onset. A fast stepwise run (g6 at 128-174 bpm) has an attack
    on every note (ratio 0.7-2.5; the glides 0.33-0.54)."""
    def strength(t):
        i = int(round(t * ONSET_FPS))
        return float(env[max(0, i - 3):i + 4].max(initial=0.0))
    out: List[RawNote] = []
    i = 0
    while i < len(notes):
        a = notes[i]
        b = notes[i + 1] if i + 1 < len(notes) else None
        if (b is not None and a.offset - a.onset < MONO_GLIDE_MAX
                and b.onset - a.offset <= MONO_GLIDE_GAP and 0 < abs(a.midi - b.midi) <= MONO_GLIDE_SEMI):
            prev = out[-1].midi if out else None
            between = prev is None or min(prev, b.midi) < a.midi < max(prev, b.midi)
            if between and strength(b.onset) < MONO_GLIDE_RISE * strength(a.onset):
                out.append(RawNote(a.onset, b.offset, b.midi, max(a.amp, b.amp)))
                i += 2
                continue
        out.append(a)
        i += 1
    return out


MONO_ONSET_REFINE = True
MONO_REFINE_BACK = 0.04   # seconds the onset may move back


def _envelope_attack(env, onset, fps=ONSET_FPS):
    """The attack of a mono segment from the finer onset envelope: the
    envelope's peak up to MONO_REFINE_BACK before the segment start (or
    shortly after it) when that peak comes first. The segmenter's flux
    (2048-sample frames, hop 512, linear magnitude) peaks where a soft
    attack (a SoundFont flute, a bowed string) has most of its rise,
    30-50 ms after the note starts; the log-magnitude envelope peaks
    near the start. A sharp attack peaks in both at once and keeps its
    onset. The onset only ever moves back."""
    if onset <= 0 or not len(env):
        return onset
    a = max(1, int(np.floor((onset - MONO_REFINE_BACK) * fps)))
    b = min(len(env) - 2, int(np.ceil((onset + 0.02) * fps)))
    if b < a:
        return onset
    j = a + int(np.argmax(env[a:b + 1]))
    if env[j] <= 0 or env[j] < env[j - 1]:
        return onset                 # the window starts on a falling slope: no peak in it
    return min(onset, j / fps)


def detect_notes(y, sr, method="auto", mix: bool = False) -> Tuple[str, List[RawNote]]:
    """mix: y is a full mix (not a stem): lets the mono method split bands."""
    if method == "auto":
        method = "basic-pitch" if basic_pitch_available() else "cqt"
    if method == "basic-pitch":
        if not basic_pitch_available():
            raise TranscribeError(
                "method 'basic-pitch' needs onnxruntime and the basic-pitch model: "
                "pip install -r requirements-transcribe.txt && pip install --no-deps basic-pitch==0.4.0 "
                "(or use --method cqt)")
        return method, detect_basic_pitch(y, sr)
    if method == "cqt":
        return method, detect_cqt(y, sr)
    if method == "mono":
        return method, detect_mono(y, sr, bands=mix)
    raise TranscribeError(f"unknown method {method!r}; choose one of {', '.join(METHODS)}")


# ---------------------------------------------------------------------------
# 1b. drums (on a separated drum stem, or a drums-only recording)

@dataclass
class DrumHit:
    onset: float     # seconds
    piece: str       # kit piece name (semantic.KIT_GM_NOTES)
    amp: float       # 0..1, relative to the loudest hit of that piece


DRUM_HOP = 128
DRUM_FFT = 1024
DRUM_FPS = ANALYSIS_SR / DRUM_HOP
_DRUM_BANDS = 40                      # log-spaced bands, 30 Hz .. 11 kHz
_DRUM_COMPONENTS = ("kick", "snare", "hihat")


def _drum_band_matrix():
    freqs = np.fft.rfftfreq(DRUM_FFT, 1.0 / ANALYSIS_SR)
    edges = np.geomspace(30.0, ANALYSIS_SR / 2, _DRUM_BANDS + 1)
    m = np.zeros((len(freqs), _DRUM_BANDS), np.float32)
    for b in range(_DRUM_BANDS):
        sel = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if not sel.any():                       # narrow low band: nearest bin
            sel = np.abs(freqs - np.sqrt(edges[b] * edges[b + 1])) == \
                np.min(np.abs(freqs - np.sqrt(edges[b] * edges[b + 1])))
        m[sel, b] = 1.0 / sel.sum()
    return m, np.sqrt(edges[:-1] * edges[1:])


_DRUM_TEMPLATES = (     # (class, attack spectrum over the 40 log bands, sum 1)
    # kick, reference.py kit
    ("kick", (0.013, 0.017, 0.017, 0.017, 0.035, 0.035, 0.101, 0.101, 0.222, 0.207,
               0.113, 0.052, 0.026, 0.014, 0.009, 0.007, 0.004, 0.003, 0.002, 0.002,
               0.001, 0.001, 0.001, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000,
               0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000)),
    # kick, FluidR3 GM kit
    ("kick", (0.029, 0.092, 0.092, 0.092, 0.096, 0.096, 0.084, 0.084, 0.112, 0.072,
               0.038, 0.033, 0.020, 0.011, 0.007, 0.004, 0.003, 0.004, 0.004, 0.002,
               0.002, 0.002, 0.001, 0.001, 0.001, 0.001, 0.001, 0.002, 0.002, 0.002,
               0.002, 0.002, 0.002, 0.002, 0.001, 0.001, 0.001, 0.001, 0.000, 0.000)),
    # snare, reference.py kit
    ("snare", (0.015, 0.015, 0.015, 0.015, 0.017, 0.017, 0.019, 0.019, 0.024, 0.035,
               0.074, 0.163, 0.173, 0.059, 0.023, 0.015, 0.011, 0.007, 0.009, 0.007,
               0.011, 0.011, 0.008, 0.011, 0.007, 0.014, 0.013, 0.015, 0.014, 0.017,
               0.015, 0.016, 0.014, 0.015, 0.014, 0.016, 0.015, 0.015, 0.015, 0.015)),
    # snare, FluidR3 GM kit
    ("snare", (0.010, 0.014, 0.014, 0.014, 0.010, 0.010, 0.008, 0.008, 0.014, 0.026,
               0.045, 0.068, 0.176, 0.183, 0.069, 0.024, 0.028, 0.028, 0.037, 0.031,
               0.028, 0.024, 0.016, 0.012, 0.011, 0.010, 0.007, 0.010, 0.008, 0.008,
               0.006, 0.006, 0.006, 0.006, 0.007, 0.006, 0.006, 0.004, 0.003, 0.001)),
    # hihat, reference.py kit
    ("hihat", (0.001, 0.001, 0.001, 0.001, 0.002, 0.002, 0.004, 0.004, 0.005, 0.004,
               0.002, 0.004, 0.007, 0.009, 0.009, 0.007, 0.011, 0.015, 0.017, 0.009,
               0.006, 0.007, 0.014, 0.026, 0.013, 0.023, 0.023, 0.033, 0.029, 0.026,
               0.048, 0.065, 0.071, 0.066, 0.046, 0.074, 0.065, 0.086, 0.075, 0.091)),
    # hihat, FluidR3 GM kit
    ("hihat", (0.005, 0.007, 0.007, 0.007, 0.005, 0.005, 0.004, 0.004, 0.005, 0.007,
               0.009, 0.029, 0.044, 0.038, 0.058, 0.040, 0.019, 0.028, 0.020, 0.017,
               0.011, 0.013, 0.021, 0.021, 0.011, 0.021, 0.026, 0.029, 0.025, 0.024,
               0.035, 0.034, 0.043, 0.057, 0.048, 0.051, 0.041, 0.037, 0.047, 0.047)),
    # crash, FluidR3 GM kit
    ("hihat", (0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.001, 0.001,
               0.003, 0.006, 0.006, 0.020, 0.028, 0.025, 0.015, 0.008, 0.028, 0.089,
               0.140, 0.033, 0.065, 0.077, 0.060, 0.075, 0.032, 0.019, 0.027, 0.028,
               0.026, 0.018, 0.042, 0.031, 0.022, 0.019, 0.015, 0.013, 0.013, 0.013)),
)


def _drum_templates():
    """NMF starting dictionary: the attack spectra of kick, snare and
    hihat-class hits (closed hihat and crash) measured on the reference
    synth kit and on the FluidR3 GM kit, so both renderers' kits and
    real kits in between are covered. Returns (W bands x templates,
    class index per template)."""
    w = np.array([t for _c, t in _DRUM_TEMPLATES], dtype=np.float64).T + 1e-3
    cls = [_DRUM_COMPONENTS.index(c) for c, _t in _DRUM_TEMPLATES]
    return w / w.sum(axis=0, keepdims=True), np.array(cls)


def _nmf(v, w0, iters=40, adapt_from=15):
    """KL-divergence NMF V ~ W H with W started at the templates and
    updated (then renormalized) after `adapt_from` iterations."""
    w = w0.copy()
    h = np.full((w.shape[1], v.shape[1]), float(v.mean()) + 1e-6)
    eps = 1e-9
    for it in range(iters):
        wh = w @ h + eps
        h *= (w.T @ (v / wh)) / (w.sum(axis=0)[:, None] + eps)
        if it >= adapt_from:
            wh = w @ h + eps
            w *= ((v / wh) @ h.T) / (h.sum(axis=1)[None, :] + eps)
            # stay near the template: without this a component can drift
            # to another drum (or to bass bleed) on tracks without that drum
            w = 0.7 * w / (w.sum(axis=0, keepdims=True) + eps) + 0.3 * w0
    return w, h


def _peaks(x, thresh, min_gap):
    """Indices of local maxima of x above thresh, at least min_gap apart
    (the stronger one wins)."""
    cand = np.where((x[1:-1] > x[:-2]) & (x[1:-1] >= x[2:]) & (x[1:-1] >= thresh))[0] + 1
    keep = []
    for i in sorted(cand, key=lambda i: -x[i]):
        if all(abs(i - j) >= min_gap for j in keep):
            keep.append(i)
    return sorted(keep)


DRUM_THRESH = 0.3         # activation peak vs the component's strong-hit level
DRUM_HAT_THRESH = 0.2     # the same for the hihat component (the snare noise in it sets the strong level)
DRUM_RISE = 1.6           # and it must rise this much over the frames before it
DRUM_MIN_LEVEL = 0.04     # component energy vs the strongest component, else ignored
DRUM_ADAPT = True
DRUM_COMPRESS = 0.7       # NMF on magnitude ** this (below 1 weights quiet high bands up)
DRUM_SNARE_NOISE = 0.05  # attack energy above 1 kHz vs 150-400 Hz for a snare
DRUM_SNARE_BODY = 0.5     # at a kick: 150-400 Hz attack vs below 150 Hz for a snare
DRUM_LATENCY = 0.0        # seconds added to every onset
DRUM_KICK_LOW = 1.0       # at a snare: below-150 Hz attack vs 150-400 Hz for a kick (0: off)
DRUM_KICK_ONSET = True    # kick onset: the broadband flux peak before the activation peak
DRUM_KICK_BACK = 0.07     # seconds searched back from the kick's activation peak


def _kick_onset_flux(y):
    """Broadband onset flux (log band energy, half-wave rectified, summed
    over the bands) on the drum frame grid."""
    mag = _stft_mag(y, DRUM_FFT, DRUM_HOP)
    bm, _c = _drum_band_matrix()
    lb = np.log1p(100.0 * (mag @ bm) / ((mag @ bm).max() + 1e-12))
    return np.maximum(0.0, np.diff(lb, axis=0, prepend=lb[:1])).sum(axis=1)


DRUM_HPSS_TIME = 0.2      # percussive mask: median over this many seconds (harmonic part) ...
DRUM_HPSS_BINS = 17       # ... against the median over this many frequency bins (percussive part)
DRUM_HPSS_POWER = 1.0     # soft mask P^p / (P^p + H^p)
DRUM_HPSS_MIN_HZ = 0.0    # bins below this keep their full magnitude


def _percussive_mag(mag):
    """mag (frames x bins, DRUM_FFT/DRUM_HOP) times a soft percussive mask
    from median-filter harmonic/percussive separation: sustained pitched
    partials (strums, pads, a lead) are held across frames and go to the
    harmonic part, drum hits spread across bins and stay. mag unchanged
    without scipy."""
    try:
        from scipy.ndimage import median_filter
    except ImportError:
        return mag
    t = max(3, int(round(DRUM_HPSS_TIME * DRUM_FPS)) | 1)
    harm = median_filter(mag, size=(t, 1))
    perc = median_filter(mag, size=(1, DRUM_HPSS_BINS))
    p, h = perc.astype(np.float64) ** DRUM_HPSS_POWER, harm.astype(np.float64) ** DRUM_HPSS_POWER
    mask = p / (p + h + 1e-20)
    if DRUM_HPSS_MIN_HZ > 0:
        freqs = np.fft.rfftfreq(DRUM_FFT, 1.0 / ANALYSIS_SR)
        mask[:, freqs < DRUM_HPSS_MIN_HZ] = 1.0
    return (mag * mask).astype(np.float32)


def detect_drums(y: np.ndarray, sr: int, pieces: str = "full", onset_audio=None,
                 percussive: bool = False, thresh_scale: float = 1.0,
                 dup_gap: Optional[float] = None) -> List[DrumHit]:
    """Drum hits in a drum stem: log-band spectrogram, three-component NMF
    (kick, snare, hihat) from fixed starting templates, onsets by peak
    picking on each component's activation. With pieces="full", hihat
    hits that ring clearly longer than the track's typical hihat are
    relabeled openhat, and very long ones crash. onset_audio: audio
    (same rate as y) that kick onsets are timed on, e.g. the full mix
    when y is a separated drum stem; default y. percussive: y is a full
    mix (no drum stem), so the pitched parts are masked out first
    (_percussive_mag). thresh_scale multiplies the peak thresholds
    (DRUM_THRESH, DRUM_HAT_THRESH). dup_gap: seconds for
    _drop_near_duplicates (default DRUM_DUP_GAP)."""
    if onset_audio is not None:
        onset_audio = resample(np.asarray(onset_audio, dtype=np.float32), sr, ANALYSIS_SR)
    y = resample(np.asarray(y, dtype=np.float32), sr, ANALYSIS_SR)
    if len(y) < ANALYSIS_SR // 10 or not np.any(y):
        return []
    mag = _stft_mag(y, DRUM_FFT, DRUM_HOP)
    if percussive:
        mag = _percussive_mag(mag)
    bm, _centers = _drum_band_matrix()
    v = (mag @ bm).T.astype(np.float64)                       # bands x frames
    if v.max() <= 0:
        return []
    v = v / v.max()
    w0, cls = _drum_templates()
    if DRUM_COMPRESS != 1.0:
        w0 = w0 ** DRUM_COMPRESS
        w0 = w0 / w0.sum(axis=0, keepdims=True)
    _w, ht = _nmf(v ** DRUM_COMPRESS, w0, adapt_from=15 if DRUM_ADAPT else 10 ** 9)
    h = np.stack([ht[cls == k].sum(axis=0) for k in range(len(_DRUM_COMPONENTS))])
    level = h.sum(axis=1)
    hits = []
    min_gap = int(0.055 * DRUM_FPS)
    floor_n = 4
    _bm, centers = _drum_band_matrix()
    lo_b, body_b, hi_b = centers < 150, (centers >= 150) & (centers < 400), centers >= 1000
    for k, name in enumerate(_DRUM_COMPONENTS):
        if level[k] < DRUM_MIN_LEVEL * level.max():
            continue
        act = np.convolve(h[k], np.ones(2) / 2, mode="same")
        cand = _peaks(act, 0.0, min_gap)
        if not cand:
            continue
        top = np.sort(act[cand])[::-1]
        strong = float(np.median(top[:max(3, len(top) // 10)]))
        floor = 0.02 * strong
        for i in cand:
            before = act[max(0, i - floor_n - 2):max(1, i - 1)].min()
            thresh = thresh_scale * (DRUM_HAT_THRESH if name == "hihat" else DRUM_THRESH)
            if act[i] < thresh * strong or act[i] < DRUM_RISE * (before + floor):
                continue
            if name == "snare":
                # a snare has noise above 1 kHz; a kick's pitch sweep through
                # 150-250 Hz alone also excites the snare template
                d = np.maximum(0.0, v[:, i:i + 4].max(axis=1) - v[:, max(0, i - 5):max(1, i - 1)].mean(axis=1))
                if d[hi_b].sum() < DRUM_SNARE_NOISE * d[body_b].sum():
                    continue
                # at a kick hit, the 150-400 Hz body must stand out over the
                # kick's low band, or the snare component only took kick energy
                if any(abs(i - x[3]) <= 3 for x in hits if x[1] == "kick") and \
                        d[body_b].sum() < DRUM_SNARE_BODY * d[lo_b].sum():
                    continue
            # onset: the frame where the rise towards the peak starts
            j = i
            while j > 0 and i - j < 4 and act[j - 1] < act[j] and act[j - 1] > before + 0.2 * (act[i] - before):
                j -= 1
            hits.append([j / DRUM_FPS + DRUM_LATENCY, name, float(act[i]), i, k])
    if DRUM_KICK_LOW > 0:
        # the mirror of the snare-at-kick rule: a snare's 150-400 Hz body
        # also excites the kick component (the FluidR3 snare gave a kick
        # on 14 of 16 snare hits), so a kick at a snare hit must carry more
        # attack below 150 Hz than in the snare's body band
        snares = [x[3] for x in hits if x[1] == "snare"]
        keep = []
        for x in hits:
            if x[1] == "kick" and any(abs(x[3] - i) <= 3 for i in snares):
                i = x[3]
                d = np.maximum(0.0, v[:, i:i + 4].max(axis=1) - v[:, max(0, i - 5):max(1, i - 1)].mean(axis=1))
                if d[lo_b].sum() < DRUM_KICK_LOW * d[body_b].sum():
                    continue
            keep.append(x)
        hits = keep
    if DRUM_KICK_ONSET:
        # a kick's low body builds up over a few cycles: its activation
        # peaks 40-50 ms after the beater's click (FluidR3 kit), and in a
        # separated stem the click and the pitch sweep's head may be left
        # in another stem (60 ms late on the reference kit). The click is
        # the broadband flux peak just before the activation peak.
        flux = _kick_onset_flux(onset_audio if onset_audio is not None else y)
        back = int(round(DRUM_KICK_BACK * DRUM_FPS))
        for x in hits:
            if x[1] != "kick":
                continue
            i = min(x[3], len(flux) - 1)
            lo = max(0, i - back)
            if i > lo:
                f = lo + int(np.argmax(flux[lo:i + 1]))
                x[0] = min(x[0], f / DRUM_FPS + DRUM_LATENCY)
    gap = DRUM_DUP_GAP if dup_gap is None else dup_gap
    if gap > 0:
        hits = _drop_near_duplicates(hits, gap)
    if pieces == "full":
        _label_cymbals(hits, h)
    out = []
    for name in set(x[1] for x in hits):
        sel = [x for x in hits if x[1] == name]
        top = max(x[2] for x in sel) or 1.0
        out += [DrumHit(round(max(0.0, x[0]), 4), name, min(1.0, x[2] / top)) for x in sel]
    return sorted(out, key=lambda d: (d.onset, d.piece))


DRUM_DUP_GAP = 0.1        # seconds: a hit this close to a stronger hit of its component is dropped (0: off)
DRUM_DUP_16TH = 0.8       # ... but at most this share of a 16th at the song's tempo (transcribe_stems)


def _drop_near_duplicates(hits, gap):
    """Drop a hit that comes within gap seconds of a stronger hit of the
    same component: DRUM_DUP_GAP, or DRUM_DUP_16TH of a 16th once the
    tempo is known, whichever is shorter, so real 16ths are kept at any
    tempo (16ths at 150 bpm are 100 ms apart; transcribe_stems detects
    the hits again with the shorter gap above 120 bpm). On a drum stem
    the bass and the other stems bleed in and double a hit 85-100 ms
    later (g4 sf2: drum F1 0.723 without the drop, 0.741 with it). On
    the mix (the fallback) strum and lead attacks fire the hihat component every
    60-70 ms (g4 synth: 98 hihats for 64), and the extra hits quantize to
    the 16ths between the eighth-note hihats; the peak picker's own
    55 ms gap lets them through. Keeping only clearly weaker neighbours
    (under 0.8 of the stronger hit) dropped half as many."""
    keep = []
    for x in sorted(hits, key=lambda x: -x[2]):
        if any(x[4] == k[4] and abs(x[0] - k[0]) < gap for k in keep):
            continue
        keep.append(x)
    return sorted(keep, key=lambda x: x[3])


def _label_cymbals(hits, h):
    """openhat / crash from how long a hihat-component hit rings: the
    activation 90 ms after the hit (or just before the next hit, if that
    comes sooner) over its peak, compared with the track's median."""
    hats = sorted((x for x in hits if x[1] == "hihat"), key=lambda x: x[3])
    if len(hats) < 3:
        return
    act = h[2]
    dec, ring = [], []
    for n, x in enumerate(hats):
        i = x[3]
        pk = act[i:i + 4].max() + 1e-12
        nxt = hats[n + 1][3] if n + 1 < len(hats) else len(act)
        j = min(i + int(0.09 * DRUM_FPS), nxt - 1, len(act) - 1)
        dec.append(act[j] / pk if j > i + 2 else 0.0)
        # ring time to 20% of the peak, capped at the next hit
        seg = act[i:min(nxt, i + int(1.5 * DRUM_FPS))]
        below = np.where(seg < 0.2 * pk)[0]
        ring.append((below[0] if len(below) else len(seg)) / DRUM_FPS)
    med = float(np.median(dec))
    for x, d, r in zip(hats, dec, ring):
        if r >= 0.45:
            x[1] = "crash"
        elif d >= max(0.3, 2.5 * med):
            x[1] = "openhat"


# ---------------------------------------------------------------------------
# 3. quantization

def _snap(u, sub):
    return Fraction(int(round(u * sub)), sub)


def quantize(raw: List[RawNote], beat_times: np.ndarray, num: int, triplets: str = "auto"):
    """Map raw notes to (QNote list, triplet beat set, grid beat times).
    Grid beat 0 is a downbeat at or before the first onset; beat_times
    returned are re-indexed so beat_times[k] is grid beat k."""
    idx = np.arange(len(beat_times), dtype=float)
    on = _interp_extrap([r.onset for r in raw], beat_times, idx)
    off = _interp_extrap([r.offset for r in raw], beat_times, idx)
    on_pos, off_pos = on, off

    beat_of = np.floor(on_pos + 0.125).astype(int)
    # upper-band candidates (lead_only) do not vote on the beat's subdivision
    votes = np.array([not r.lead_only for r in raw], dtype=bool)
    sub = {}
    for j in sorted(set(beat_of[votes].tolist())):
        us = on_pos[(beat_of == j) & votes] - j
        e4 = float(np.abs(us - np.round(us * 4) / 4).sum())
        e3 = float(np.abs(us - np.round(us * 3) / 3).sum())
        if triplets == "on":
            sub[j] = 3 if e3 < e4 else 4
        elif triplets == "auto":
            off_beat = int(np.sum(np.abs(us) > 0.08))
            sub[j] = 3 if (len(us) >= 2 and off_beat >= 1 and e3 <= 0.6 * e4) else 4
        else:
            sub[j] = 4

    def snap_pos(p):
        j = int(np.floor(p + 0.125))
        s = sub.get(j, 4)
        return j + _snap(p - j, s), s

    out = []
    for r, a, b in zip(raw, on_pos, off_pos):
        start, s = snap_pos(a)
        end, _ = snap_pos(b)
        if end < start + Fraction(1, s):
            end = start + Fraction(1, s)
        out.append([start, end, r.midi, r.amp, r.lead_only])
    # merge same-pitch fragments: a snapped duplicate onset, or overlap
    out.sort(key=lambda n: (n[2], n[0]))
    merged = []
    for n in out:
        if merged and merged[-1][2] == n[2] and n[0] < merged[-1][1]:
            prev = merged[-1]
            if n[0] == prev[0] or n[0] < prev[1]:
                prev[1] = max(prev[1], n[1])
                prev[3] = max(prev[3], n[3])
                prev[4] = prev[4] and n[4]
                continue
        merged.append(n)
    peak = max((n[3] for n in merged), default=1.0) or 1.0
    notes = [QNote(n[0], n[1] - n[0], n[2], round(min(1.0, max(0.1, n[3] / peak)) * 20) / 20,
                   lead_only=n[4]) for n in merged]
    notes.sort(key=lambda q: (q.start, q.midi))
    trip = {j for j, s in sub.items() if s == 3 and any(q.start >= j and q.start < j + 1 and
                                                       (q.start - j).denominator == 3 for q in notes)}
    return notes, trip


# ---------------------------------------------------------------------------
# 4. voice split

MELODY_PATH = True        # lead = best continuous path (lead_path), not the per-onset skyline
LEAD_TOP_K = 3            # candidates per onset: the highest notes from MELODY_MIN_MIDI up
LEAD_RANK_COST = 0.8      # reward lost per note above a candidate at its onset
LEAD_JUMP_COST = 0.7      # per octave of melodic leap beyond LEAD_FREE_LEAP
LEAD_FREE_LEAP = 2        # semitones
LEAD_GHOST_COST = 0.2     # reward lost by a likely harmonic of a lower note at its onset
LEAD_LOOKBACK = 160       # predecessors searched per candidate
LEAD_RANK_SAL_SPAN = 0.6  # salience lead over a higher note that cancels its rank cost (0: off)
LEAD_PARTIAL_VEL = 0.75   # a note above at a harmonic interval, under this share of the velocity, is a partial


def _ghost_score(q: QNote, group: List[QNote]) -> float:
    """0..1: how much q looks like an upper partial (harmonics 2-5) of a
    lower note starting with it. A partial is weaker than its fundamental,
    so the score grows with the lower note's velocity over q's."""
    best = 0.0
    for m in group:
        if m is not q and (q.midi - m.midi) in _HARMONICS[1:]:
            best = max(best, min(1.0, max(0.0, (m.vel / max(q.vel, 1e-3) - 1.0) / 2.0)))
    return best


def _cover(h: QNote, q: QNote) -> float:
    """1 when the higher note h hides q from the lead, 0 when h can be q's
    own partial (a harmonic interval above it, clearly weaker)."""
    return 0.0 if (h.midi - q.midi) in _HARMONICS[1:] and h.vel < LEAD_PARTIAL_VEL * q.vel else 1.0


def _rank_weight(h: QNote, q: QNote, score) -> float:
    """How much the higher note h counts against q in lead_path: 1, less
    by the salience q has over h (LEAD_RANK_SAL_SPAN of it cancels h).
    A partial or chord tone above the lead that the salience model hears
    less than the lead does not push the lead off the path."""
    if not score or LEAD_RANK_SAL_SPAN <= 0:
        return 1.0
    lead = score.get(id(q), 0.0) - score.get(id(h), 0.0)
    return 1.0 - min(1.0, max(0.0, lead) / LEAD_RANK_SAL_SPAN)


def lead_path(notes: List[QNote], by_start=None, score=None) -> List[QNote]:
    """The lead melody as one monophonic path through the notes (dynamic
    programming, like a Viterbi decode over onsets). Each onset offers its
    LEAD_TOP_K highest non-bass notes from MELODY_MIN_MIDI up; a note on
    the path earns 1, minus LEAD_RANK_COST per higher note at its onset
    and LEAD_GHOST_COST times its harmonic-ghost score, plus a little for
    velocity; each step pays LEAD_JUMP_COST per octave of leap (half after
    a rest over 2 beats). A note that starts under a held path note (more
    than half a beat before that one ends) and below it is accompaniment,
    so that step is not allowed. Upper partials and chord tones above the
    lead break continuity and lose; the skyline would take them. score (id(note) -> 0..1,
    the melody salience at the note, see salience_scores) takes
    LEAD_SAL_WEIGHT * (LEAD_SAL_MID - score) off the reward of a note the
    salience model hears under LEAD_SAL_MID: such a note is accompaniment
    or a partial. Salience never adds reward, as the model also hears
    held chord tones as melody."""
    if by_start is None:
        by_start = {}
        for q in notes:
            by_start.setdefault(q.start, []).append(q)
    half = Fraction(1, 2)
    cands = []                       # (note, reward)
    sounding: List[Tuple[QNote, float]] = []     # (held note, its ghost score)
    for start in sorted(by_start):
        group = by_start[start]
        # notes held from earlier onsets (ending at least half a beat later)
        # cover the new ones under them, as in the skyline
        sounding = [(q, g) for q, g in sounding if q.start + q.dur >= start + half]
        high = sorted((q for q in group if q.midi >= MELODY_MIN_MIDI and q.voice == "chords"),
                      key=lambda q: -q.midi)
        ghost = {id(q): _ghost_score(q, group) for q in high}
        for q in high[:LEAD_TOP_K]:
            # a note above does not count when it can be this note's own
            # upper partial
            rank = sum(_cover(h, q) * _rank_weight(h, q, score) for h in high if h.midi > q.midi)
            rank += sum(_cover(h, q) * _rank_weight(h, q, score)
                        for h, _g in sounding if h.midi > q.midi)
            r = 1.0 - LEAD_RANK_COST * rank - LEAD_GHOST_COST * ghost[id(q)] + 0.2 * q.vel
            if score:
                r -= LEAD_SAL_WEIGHT * max(0.0, LEAD_SAL_MID - score.get(id(q), 0.0))
            if r > 0:
                cands.append((q, r))
        sounding.extend((q, ghost[id(q)]) for q in high)
    if not cands:
        return []
    val, back = [], []
    best_old, best_old_i = None, -1       # best path ending before the lookback window
    for i, (c, r) in enumerate(cands):
        lo = max(0, i - LEAD_LOOKBACK)
        if lo > 0:
            j = lo - 1
            if cands[j][0].start < c.start and (best_old is None or val[j] > best_old):
                best_old, best_old_i = val[j], j
        best, arg = 0.0, -1
        if best_old is not None:
            best, arg = best_old - 0.5, best_old_i
        for j in range(lo, i):
            a = cands[j][0]
            if a.start >= c.start:
                continue
            a_end = a.start + a.dur
            if c.midi < a.midi and a_end >= c.start + half:
                continue
            leap = max(0, abs(c.midi - a.midi) - LEAD_FREE_LEAP) / 12.0
            cost = LEAD_JUMP_COST * leap * (0.5 if c.start - a_end > 2 else 1.0)
            v = val[j] - cost
            if v > best:
                best, arg = v, j
        val.append(r + best)
        back.append(arg)
    i = int(np.argmax(val))
    path = []
    while i >= 0:
        path.append(cands[i][0])
        i = back[i]
    return path[::-1]


def split_voices(notes: List[QNote], bass: bool = True, melody: bool = True,
                 score=None) -> List[QNote]:
    """Label each note bass, melody or chords. bass/melody False leave
    that voice out (it comes from its own stem). score: melody salience
    per note for lead_path."""
    by_start = {}
    for q in notes:
        by_start.setdefault(q.start, []).append(q)
    for q in notes:
        q.voice = "chords"
    sounding: List[QNote] = []
    for start in sorted(by_start):
        group = by_start[start]
        # notes ending within half a beat are offset smear, not a voice above
        sounding = [q for q in sounding if q.start + q.dur >= start + Fraction(1, 2)]
        low = [q for q in group if q.midi < BASS_MAX_MIDI] if bass else []
        if low:
            # strongest low note (velocity x length), lowest on ties: a kick
            # drum reads as a short, quiet C2/E2 under the real bass note
            max(low, key=lambda q: (q.vel * float(q.dur), -q.midi)).voice = "bass"
        high = [q for q in group if q.midi >= MELODY_MIN_MIDI and q.voice == "chords"] if melody else []
        if high and not MELODY_PATH:
            top = max(high, key=lambda q: q.midi)
            if all(top.midi > q.midi for q in sounding if q.voice != "bass"):
                top.voice = "melody"
        sounding.extend(group)
    if melody and MELODY_PATH:
        for q in lead_path(notes, by_start, score):
            q.voice = "melody"
    # a melody voice must be continuous over at least 2 notes
    mel = sorted((q for q in notes if q.voice == "melody"), key=lambda q: q.start)
    for i, q in enumerate(mel):
        prev_ok = i > 0 and q.start - (mel[i - 1].start + mel[i - 1].dur) <= 1
        next_ok = i + 1 < len(mel) and mel[i + 1].start - (q.start + q.dur) <= 1
        if not (prev_ok or next_ok):
            q.voice = "chords"
    if DROP_SUB_OCTAVES:
        notes[:] = _drop_sub_octaves(notes)
    # upper-band candidates (upper_band_candidates) the lead did not take
    notes[:] = [q for q in notes if not q.lead_only or q.voice == "melody"]
    return notes


DROP_SUB_OCTAVES = True
SUB_OCTAVE_VEL = 0.9      # the octave above is at least this loud
SUB_OCTAVE_DUR = 1.5      # and held at least this many times as long


def _drop_sub_octaves(notes: List[QNote]) -> List[QNote]:
    """Drop chord notes that are the model's octave-below echo of a held
    note: a chord note with a note one octave up at the same onset that
    is about as loud and lasts at least twice as long. A played octave
    doubling holds both notes alike; the echo dies early."""
    by_key = {}
    for q in notes:
        by_key.setdefault((q.start, q.midi), []).append(q)

    def echo(q):
        return q.voice == "chords" and any(
            u.vel >= SUB_OCTAVE_VEL * q.vel and u.dur >= SUB_OCTAVE_DUR * q.dur
            for u in by_key.get((q.start, q.midi + 12), ()))
    return [q for q in notes if not echo(q)]


GHOST_CHORDS = True       # drop a chords part made of the bass's and lead's partials
GHOST_CHORDS_SHARE = 0.8  # ... when at least this share of its notes sit on a partial
GHOST_CHORDS_MIN = 4      # ... and at least this many do
GHOST_CHORD_HARM = (12, 19, 24, 28, 31, 34, 36)   # harmonics 2-8, in semitones
GHOST_CHORDS_VEL = 0.8    # ... and their median velocity is under this share of the note below


def _partial_of(q: QNote, others: List[QNote]) -> Optional[QNote]:
    """The loudest bass or melody note sounding a harmonic interval below
    q when q starts, or None."""
    under = [u for u in others
             if q.midi - u.midi in GHOST_CHORD_HARM and u.start <= q.start < u.start + u.dur]
    return max(under, key=lambda u: u.vel) if under else None


def drop_ghost_chords(notes: List[QNote]) -> List[QNote]:
    """A melody-and-bass recording with a bright timbre (a SoundFont
    clarinet, saw bass or guitar) leaves its upper partials in the chords
    voice: every such chord note starts while a bass or melody note sounds
    an octave, a twelfth or another harmonic below it. When at least
    GHOST_CHORDS_SHARE of the chord notes are like that, there is no chord
    part, only partials, and those notes are dropped (the rest stay). A
    real chord part has tones that are not harmonics of the bass or the
    lead (thirds, sixths, sevenths): the eval songs with chords measure
    0.30-0.65, the ones without 0.87-1.0. A power-chord part (roots, fifths
    and octaves over the bass) sits on partials too, but it is played
    about as loud as the bass: the partials' median velocity is 0.56-0.72
    of the note under them on every eval song, so the part goes only when
    that median is under GHOST_CHORDS_VEL."""
    if not GHOST_CHORDS:
        return notes
    others = [q for q in notes if q.voice in ("bass", "melody")]
    chords = [q for q in notes if q.voice == "chords"]
    if not chords or not others:
        return notes
    under = {id(q): u for q in chords for u in [_partial_of(q, others)] if u is not None}
    if len(under) < GHOST_CHORDS_MIN or len(under) < GHOST_CHORDS_SHARE * len(chords):
        return notes
    ratios = [q.vel / u.vel for q in chords if (u := under.get(id(q))) is not None and u.vel > 0]
    if ratios and float(np.median(ratios)) >= GHOST_CHORDS_VEL:
        return notes
    return [q for q in notes if id(q) not in under]


# ---------------------------------------------------------------------------
# 4b. lead melody from the Deep Salience model (src/melody_salience.py)

MELODY_MODELS = ("path", "salience", "auto")
MELODY_MODEL = "auto"      # default --melody-model: salience when its weights are there
SALIENCE_MODE = "guide"    # guide: salience steers lead_path over the detected notes; notes: lead notes from the f0 track
LEAD_SAL_WEIGHT = 3.0      # lead_path reward lost per unit of salience under LEAD_SAL_MID
LEAD_SAL_MID = 0.3         # the original melody2 voicing threshold
SAL_WIN_SEC = (0.03, 0.3)  # note salience: mean over this window after the onset
SAL_OCTAVE_CREDIT = 0.5    # share of the salience an octave away a note is credited with
SAL_LEVEL = True           # scale faint salience up to the song's own level (_level_scores)
SAL_LEVEL_PCT = 90         # level: this percentile of the melody-range candidates' scores
SAL_LEVEL_REF = 0.6        # ... scaled to this
SAL_MAX_GAIN = 6.0
SAL_BIN_TOL = 2            # bins (1/5 semitone) either side of the note's pitch
SALIENCE_DUP_SEC = 0.07    # a detector note at a lead note's pitch starting this close is that note
SALIENCE_DUP_OVERLAP = 0.5  # ... or lying this much inside it
_salience_warned = []


def _salience_module(choice):
    """The melody_salience module when the lead should come from it, else
    None (the lead_path melody). "salience" without the weights falls
    back to the path with a warning; "auto" falls back silently."""
    choice = choice or MELODY_MODEL
    if choice not in MELODY_MODELS:
        raise TranscribeError(f"unknown melody model {choice!r}; choose one of {', '.join(MELODY_MODELS)}")
    if choice == "path":
        return None
    import melody_salience as ms
    if ms.available():
        return ms
    if choice == "salience" and not _salience_warned:
        _salience_warned.append(True)
        import sys
        print("warning: salience weights not found (python -m src.melody_salience --download); "
              "using the note-path melody", file=sys.stderr)
    return None


def salience_lead(ms, y, sr, raw: List[RawNote]) -> List[RawNote]:
    """Lead notes from the salience model; detector onsets (raw) split
    repeated notes and sharpen onsets."""
    onsets = [(r.onset, r.midi) for r in raw if r.midi >= MELODY_MIN_MIDI]
    notes, _sal, _path = ms.melody_notes(y, sr, onsets, min_midi=MELODY_MIN_MIDI)
    return [RawNote(a, b, m, amp) for a, b, m, amp in notes]


def salience_scores(ms, sal, notes: List[QNote], beat_times) -> dict:
    """id(note) -> mean melody salience at the note's pitch over
    SAL_WIN_SEC after its onset (beats mapped back to seconds)."""
    if sal is None or not notes:
        return {}
    sal = np.asarray(sal, dtype=np.float32)
    idx = np.arange(len(beat_times), dtype=float)
    bt = np.asarray(beat_times, dtype=float)
    fps = ms.SR / ms.HOP
    out = {}
    for q in notes:
        t0, t1 = _interp_extrap([float(q.start), float(q.start + q.dur)], idx, bt)
        a = max(0, int(round((t0 + SAL_WIN_SEC[0]) * fps)))
        b = min(sal.shape[1], max(int(round(min(t1, t0 + SAL_WIN_SEC[1]) * fps)), a + 1))
        k = int(round(ms.midi_to_bin(q.midi)))
        if a >= b or not 0 <= k < sal.shape[0]:
            continue
        def at(c):
            if not 0 <= c < sal.shape[0]:
                return 0.0
            return float(sal[max(0, c - SAL_BIN_TOL):c + SAL_BIN_TOL + 1, a:b].max(axis=0).mean())
        # the model can put the melody an octave off; that still counts a little
        octave = max(at(k - ms.BINS_PER_OCTAVE), at(k + ms.BINS_PER_OCTAVE))
        out[id(q)] = max(at(k), SAL_OCTAVE_CREDIT * octave)
    return _level_scores(out, [q for q in notes if q.midi >= MELODY_MIN_MIDI])


def _level_scores(out: dict, cands: List[QNote]) -> dict:
    """Scale the scores up when the model hears the whole song faintly:
    gain SAL_LEVEL_REF / (SAL_LEVEL_PCT percentile of the candidates'
    scores), at most SAL_MAX_GAIN, never below 1. On a full band the
    model can put the lead at 0.05-0.15 and its accompaniment at 0.01-0.03:
    every note then falls under LEAD_SAL_MID and loses about the same, and
    the ranking the model does hear is lost."""
    vals = [out[id(q)] for q in cands if id(q) in out]
    if not SAL_LEVEL or not vals:
        return out
    level = float(np.percentile(vals, SAL_LEVEL_PCT))
    if level <= 0.0:
        return out
    gain = min(SAL_MAX_GAIN, max(1.0, SAL_LEVEL_REF / level))
    return {k: min(1.0, v * gain) for k, v in out.items()}


def guided_split(ms, sal, raw: List[RawNote], beat_times, bpb, triplets, bass=True,
                 upper=None):
    """Quantized detector notes with the lead path steered by salience.
    upper: (audio, sr, method) for the upper-band pass (upper_split)."""
    def score(notes):
        return salience_scores(ms, sal, notes, beat_times)
    return upper_split(raw, beat_times, bpb, triplets, bass=bass, score=score, upper=upper)


# ---------------------------------------------------------------------------
# 4c. upper-band pass: lead notes the full-band detector misses

UPPER_BAND = True          # second detector pass on the audio above the lead's register
UPPER_BAND_BELOW = 2       # high-pass corner: this many semitones under the first-pass lead's low end
UPPER_BAND_PCT = 10        # ... taken as this percentile of its pitches
UPPER_BAND_MIN_MIDI = 64   # no pass when that corner would fall under E4: the lows are the lead's own
UPPER_BAND_ORDER = 8       # Butterworth-shaped magnitude slope (zero phase, FFT)
UPPER_BAND_FRAME = 0.3     # basic-pitch frame threshold in the upper-band decode
UPPER_BAND_DUP_SEC = 0.07  # a candidate at a first-pass note's pitch starting this close is that note


def highpass(y: np.ndarray, sr: int, fc: float, order: int = UPPER_BAND_ORDER) -> np.ndarray:
    """Zero-phase high-pass with a Butterworth magnitude response, applied
    in one FFT (no scipy)."""
    y = np.asarray(y, dtype=np.float64)
    spec = np.fft.rfft(y)
    f = np.fft.rfftfreq(len(y), 1.0 / sr)
    with np.errstate(divide="ignore"):
        g = 1.0 / np.sqrt(1.0 + (fc / np.maximum(f, 1e-9)) ** (2 * order))
    return np.fft.irfft(spec * g, n=len(y)).astype(np.float32)


def lowpass(y: np.ndarray, sr: int, fc: float, order: int = UPPER_BAND_ORDER) -> np.ndarray:
    """Zero-phase low-pass with a Butterworth magnitude response (one FFT)."""
    y = np.asarray(y, dtype=np.float64)
    spec = np.fft.rfft(y)
    f = np.fft.rfftfreq(len(y), 1.0 / sr)
    g = 1.0 / np.sqrt(1.0 + (f / fc) ** (2 * order))
    return np.fft.irfft(spec * g, n=len(y)).astype(np.float32)


def upper_band_candidates(y, sr, method, raw: List[RawNote], low_midi: int) -> List[RawNote]:
    """Notes from MELODY_MIN_MIDI.. found only once the audio under the
    lead's register is filtered out. Loud bass, pads and chords pull the
    pitch model's high-register posteriors down (a GM saw lead over a full
    band reads at onset ~0.45 / frame ~0.2, under the 0.5 / 0.3 decode
    thresholds, though alone it reads at 0.8 / 0.7). The returned notes are
    lead_only: split_voices keeps one only if the lead path takes it."""
    fc = 440.0 * 2.0 ** ((low_midi - UPPER_BAND_BELOW - 69) / 12.0)
    yh = highpass(y, sr, fc)
    if method == "basic-pitch":
        # onset-peak notes only: the melodia trick and onset backtracking
        # grow notes out of a held note's partials in the filtered audio
        up = detect_basic_pitch(yh, sr, onset_notes_only=True, frame_thresh=UPPER_BAND_FRAME)
    else:
        _m, up = detect_notes(yh, sr, method)
    out = []
    for r in up:
        if r.midi < low_midi - 2:
            continue
        # the first pass has this note, or holds this pitch through it
        if any(n.midi == r.midi and n.onset - UPPER_BAND_DUP_SEC <= r.onset < n.offset for n in raw):
            continue
        out.append(RawNote(r.onset, r.offset, r.midi, r.amp, lead_only=True))
    return out


def upper_split(raw: List[RawNote], beat_times, bpb, triplets, bass=True, score=None,
                upper=None):
    """Quantize and split raw; with upper = (audio, sr, method) and
    UPPER_BAND on, run the upper-band pass under the first-pass lead and
    split again with its notes as extra lead candidates."""
    notes, trip = quantize(raw, beat_times, bpb, triplets)
    split_voices(notes, bass=bass, score=score(notes) if score else None)
    if not (UPPER_BAND and upper is not None):
        return notes, trip
    mel = sorted(q.midi for q in notes if q.voice == "melody")
    if len(mel) < 4:
        return notes, trip
    low = int(np.percentile(mel, UPPER_BAND_PCT))
    if low - UPPER_BAND_BELOW < UPPER_BAND_MIN_MIDI:
        return notes, trip
    y, sr, method = upper
    extra = upper_band_candidates(y, sr, method, raw, low)
    if not extra:
        return notes, trip
    notes, trip = quantize(sorted(raw + extra, key=lambda r: (r.onset, r.midi)),
                           beat_times, bpb, triplets)
    split_voices(notes, bass=bass, score=score(notes) if score else None)
    return notes, trip


def _covered(r: RawNote, lead: List[RawNote]) -> bool:
    for n in lead:
        if n.midi != r.midi or n.onset > r.offset or n.offset < r.onset:
            continue
        if abs(n.onset - r.onset) <= SALIENCE_DUP_SEC:
            return True
        inside = min(n.offset, r.offset) - max(n.onset, r.onset)
        if inside >= SALIENCE_DUP_OVERLAP * max(1e-3, r.offset - r.onset):
            return True
    return False


def split_with_lead(raw: List[RawNote], lead: List[RawNote], beat_times, bpb, triplets,
                    bass: bool = True):
    """Quantized notes with the given lead as the melody voice: detector
    notes the lead already has are dropped, the rest are split into bass
    and chords."""
    keep = [r for r in raw if not _covered(r, lead)]
    notes, trip = quantize(keep, beat_times, bpb, triplets) if keep else ([], set())
    split_voices(notes, bass=bass, melody=False)
    if lead:
        qn, t2 = quantize(lead, beat_times, bpb, triplets)
        for q in qn:
            q.voice = "melody"
        notes = notes + qn
        trip |= t2
    notes.sort(key=lambda q: (q.start, q.midi))
    return notes, trip


# ---------------------------------------------------------------------------
# top level

def _check_args(triplets, time_sig):
    if triplets not in ("auto", "on", "off"):
        raise TranscribeError(f"triplets must be auto, on or off, not {triplets!r}")
    num, den = time_sig
    if den <= 0 or den & (den - 1) or num <= 0:
        raise TranscribeError(f"bad time signature {num}/{den}")


STEADY_GRID = True        # one tempo, steady grid, when every window agrees on the tempo
STEADY_WIN_SEC = 16.0
STEADY_TOL = 0.03
CONST_GRID_TIES = True    # tied constant grids: middle tempo, middle phase
CONST_GRID_TOL = 0.01     # grid strengths this close to the best count as tied
STEADY_SHORT = True       # clips under two windows: windows of half the clip, if that is
STEADY_MIN_SEC = 8.0      # ... at least this long
STEADY_POLY_MIN = 0.4     # a polyrhythm window keeps this share of its peak at the beat period


def _steady_tempo(env, bpm, fps=ONSET_FPS):
    """True when the onset periodicity of every STEADY_WIN_SEC window (half
    overlapping) sits within STEADY_TOL of bpm: the piece has one tempo,
    and beat-interval wobble in the tracked beats is the tracker slipping
    onto syncopated or triplet accents, not a tempo change."""
    win = int(STEADY_WIN_SEC * fps)
    if STEADY_SHORT and len(env) < 2 * win:
        # a short clip still gets three half-overlapping windows; with one
        # window there would be nothing to compare
        win = max(int(STEADY_MIN_SEC * fps), len(env) // 2)
    if len(env) < 2 * win:
        return False
    for a in range(0, len(env) - win + 1, win // 2):
        seg = env[a:a + win]
        if seg.std() <= 0 or seg.max() <= 0:
            continue                       # silent window: no evidence either way
        ac = _autocorr(seg)
        period = 60.0 * fps / bpm
        lo, hi = int(period * 0.6), min(len(ac) - 2, int(np.ceil(period * 1.6)))
        if hi <= lo:
            return False
        j = lo + int(np.argmax(ac[lo:hi + 1]))
        ratio = (j + _parabolic(ac, j)) / period
        at_beat = np.interp(period, np.arange(len(ac)), ac)
        polyrhythm = any(abs(ratio / k - 1.0) < 0.03 for k in (2 / 3, 3 / 2, 3 / 4, 4 / 3))
        # dotted or triplet accents leave the beat period in the window; a
        # tempo change by 3/4 or 4/3 (100 to 75 bpm) leaves nothing there
        polyrhythm = polyrhythm and at_beat >= STEADY_POLY_MIN * ac[j]
        if at_beat < 0.9 * ac[j] and not polyrhythm:
            return False                   # another period rules this window
        if polyrhythm:
            continue                       # dotted / triplet accents over the same beat
        local = _refine_tempo(ac, bpm, fps, span=0.12, step=0.1)
        if abs(local / bpm - 1.0) > STEADY_TOL:
            return False
    return True


def _beat_strength(env, frames):
    idx = np.round(np.asarray(frames)).astype(int)
    idx = idx[(idx >= 0) & (idx < len(env))]
    if not len(idx):
        return 0.0
    return float(np.mean([env[max(0, i - 1):i + 2].max() for i in idx]))


def _constant_grid(env, bpm, tracked):
    """The steady beat grid (one tempo near bpm, fitted phase) over the
    tracked span with the most onset strength on its beats. Sequenced
    music has one tempo; the DP tracker can still slip by a fraction of a
    beat on syncopated accents, which reads as tempo changes."""
    if len(tracked) < 8:
        return None
    lo, hi = float(tracked[0]), float(tracked[-1])
    found = []
    for b in np.arange(bpm * 0.995, bpm * 1.005 + 1e-9, bpm * 0.0005):
        per = 60.0 * ONSET_FPS / b
        n = int((hi - lo) / per) + 2
        for ph in np.arange(0.0, per, 0.5):
            frames = lo + ph - (per if ph > per / 2 else 0.0) + per * np.arange(n + 1)
            frames = frames[(frames >= lo - per / 2) & (frames <= hi + per / 2)]
            found.append((_beat_strength(env, frames), b, ph, frames))
    if not found:
        return None
    if not CONST_GRID_TIES:
        return max(found, key=lambda f: f[0])[3]
    # the strength takes the envelope peak within a frame either side, so
    # neighbouring tempos and phases score about the same (g1: 99.82 to
    # 100.12 bpm within 0.5%), and the strict best among them is noise
    # that biased the grid by 0.2% (40 ms over 20 s). Of the grids within
    # CONST_GRID_TOL of the best, take the middle tempo and the middle of
    # its phases.
    top = max(f[0] for f in found)
    tied = [f for f in found if f[0] >= top * (1.0 - CONST_GRID_TOL) - 1e-9]
    bs = sorted(set(f[1] for f in tied))
    b0 = bs[len(bs) // 2]
    per0 = 60.0 * ONSET_FPS / b0
    run = sorted((f for f in tied if f[1] == b0),
                 key=lambda f: f[2] - (per0 if f[2] > per0 / 2 else 0.0))
    return run[len(run) // 2][3]


def _beat_grid(env, low_env, raw: List[RawNote], dur_sec: float, tempo_bpm, time_sig, triplets,
               calib: Optional[List[RawNote]] = None):
    """Tempo and beat grid from an onset envelope (env, low_env) and the
    raw notes (grid anchor and latency calibration). calib: the onsets
    the grid's latency is calibrated to instead of raw (drum hits).
    Returns (bpm, beat_times, beats_per_bar, tempo_changes);
    beat_times[0] is the downbeat of bar 1."""
    num, den = time_sig
    bpm = float(tempo_bpm) if tempo_bpm else estimate_tempo(env)
    beat_frames = track_beats(env, bpm) if tempo_bpm is None else None
    bar_beats = Fraction(num * 4, den)
    beats_per_bar = max(1, int(bar_beats)) if bar_beats.denominator == 1 else 1

    if beat_frames is None or len(beat_frames) < 2 * beats_per_bar:
        # fixed tempo (given, or a clip under 2 bars where the tracked
        # phase means little): a constant grid anchored on the first onset
        if beat_frames is not None and len(beat_frames) >= 2:
            fit = _fit_tempo(beat_frames / ONSET_FPS)
            if fit and abs(fit / bpm - 1.0) < 0.1:
                bpm = fit
            beat_frames = None
        first = min((r.onset for r in raw), default=0.0)
        period = 60.0 / bpm
        beat_times = first + period * np.arange(-1, int((dur_sec - first) / period) + 3)
        phase = 1 % beats_per_bar
    else:
        beat_times = beat_frames / ONSET_FPS
        if STEADY_GRID and _steady_tempo(env, bpm):
            const = _constant_grid(env, bpm, beat_frames)
            if const is not None:
                const = const[(const >= 0) & (const <= len(env) - 1)]
                beat_times = const / ONSET_FPS
                beat_frames = np.round(const).astype(int)
        first = min((r.onset for r in raw), default=beat_times[0])
        first_beat = int(np.round(_interp_extrap([first], beat_times,
                                                 np.arange(len(beat_times), dtype=float))[0]))
        phase = _downbeat_phase(beat_frames, low_env, env, beats_per_bar, first_beat)

    # extend the grid so it covers every note, then pick the origin downbeat
    period0 = beat_times[1] - beat_times[0] if len(beat_times) > 1 else 60.0 / bpm
    period1 = beat_times[-1] - beat_times[-2] if len(beat_times) > 1 else 60.0 / bpm
    first = min((r.onset for r in raw), default=beat_times[0])
    last = max((r.offset for r in raw), default=beat_times[-1])
    n_pre = max(0, int(np.ceil((beat_times[0] - first) / period0)) + 1)
    pre = beat_times[0] - period0 * np.arange(n_pre, 0, -1)
    post_n = max(0, int(np.ceil((last - beat_times[-1]) / period1)) + 2)
    post = beat_times[-1] + period1 * np.arange(1, post_n + 1)
    beat_times = np.concatenate([pre, beat_times, post])
    phase = (phase + n_pre) % beats_per_bar
    idx_first = float(_interp_extrap([first], beat_times, np.arange(len(beat_times), dtype=float))[0])
    origin = phase + beats_per_bar * int(np.floor((idx_first + 0.125 - phase) / beats_per_bar))
    if origin < 0:
        extra = -origin
        beat_times = np.concatenate([beat_times[0] - period0 * np.arange(extra, 0, -1), beat_times])
        origin = 0
    beat_times = beat_times[origin:]

    # calibrate: shift the grid by the median onset residual, so the
    # tracker's and the note detector's onset latencies agree
    cal = calib if calib else raw
    for _ in range(2):
        notes, _trip = quantize(cal, beat_times, beats_per_bar, triplets)
        if not notes:
            break
        est = _interp_extrap(np.array([float(q.start) for q in notes]),
                             np.arange(len(beat_times), dtype=float), beat_times)
        ons = np.array(sorted(r.onset for r in cal))
        resid = [ons[np.argmin(np.abs(ons - e))] - e for e in est]
        shift = float(np.median(resid))
        if abs(shift) < 1e-4:
            break
        beat_times = beat_times + shift

    changes = []
    if tempo_bpm is None:
        n_bars_first = 8 * beats_per_bar
        fit = _fit_tempo(beat_times[: n_bars_first + 1])
        if fit:
            bpm = fit
        changes = _tempo_changes(beat_times, 0, beats_per_bar, float(bar_beats), bpm)
    return bpm, beat_times, beats_per_bar, changes


def transcribe_samples(y: np.ndarray, sr: int, method: str = "auto", tempo_bpm: Optional[float] = None,
                       time_sig=(4, 4), triplets: str = "auto", split: bool = True,
                       source_name: str = "audio", melody_model: Optional[str] = None) -> Transcription:
    if len(y) < sr // 10:
        raise TranscribeError("audio is too short to transcribe (need at least ~0.1s)")
    _check_args(triplets, time_sig)
    method, raw = detect_notes(y, sr, method, mix=True)
    env, low_env = onset_envelope(resample(y, sr, ANALYSIS_SR))
    bpm, beat_times, beats_per_bar, changes = _beat_grid(env, low_env, raw, len(y) / sr,
                                                         tempo_bpm, time_sig, triplets)
    ms = _salience_module(melody_model) if split else None
    lead = salience_lead(ms, y, sr, raw) if ms and SALIENCE_MODE == "notes" else None
    upper = (y, sr, method)
    if ms and SALIENCE_MODE == "guide":
        notes, trip = guided_split(ms, ms.salience(y, sr), raw, beat_times, beats_per_bar, triplets,
                                   upper=upper)
    elif lead is not None:
        notes, trip = split_with_lead(raw, lead, beat_times, beats_per_bar, triplets)
    elif split:
        notes, trip = upper_split(raw, beat_times, beats_per_bar, triplets, upper=upper)
    else:
        notes, trip = quantize(raw, beat_times, beats_per_bar, triplets)
        for q in notes:
            q.voice = "chords"
    if split:
        notes = drop_ghost_chords(notes)
    return Transcription(method, round(bpm, 1), tuple(time_sig), [(b, round(t, 1)) for b, t in changes],
                         beat_times, raw, notes, trip, source_name, split,
                         melody_source="salience" if ms else "path")


def quantize_drums(hits: List[DrumHit], beat_times: np.ndarray, sub: int = 4) -> List[QDrum]:
    """Snap drum hits to the 1/sub-beat grid; hits landing on the same
    position become one QDrum (velocity: the loudest)."""
    if not hits:
        return []
    pos = _interp_extrap([h.onset for h in hits], beat_times, np.arange(len(beat_times), dtype=float))
    by_pos = {}
    for h, p in zip(hits, pos):
        st = _snap(float(p), sub)
        if st < 0:
            continue
        cur = by_pos.setdefault(st, {})
        cur[h.piece] = max(cur.get(h.piece, 0.0), h.amp)
    out = []
    for st in sorted(by_pos):
        pieces = by_pos[st]
        names = tuple(sorted(pieces, key=lambda n: _KIT_ORDER.index(n) if n in _KIT_ORDER else 99))
        vel = round(min(1.0, max(0.1, max(pieces.values()))) * 20) / 20
        out.append(QDrum(st, names, vel))
    return out


_KIT_ORDER = ("kick", "snare", "hihat", "openhat", "crash", "ride", "lowtom", "midtom", "hitom")


def _monophonic(raw: List[RawNote], low: bool = True, min_sec: float = 0.06) -> List[RawNote]:
    """One note at a time: notes starting within 50 ms compete (strength
    = amplitude x length, then the lower pitch for low=True, else the
    higher); a later note cuts the sounding one, unless it is under half
    as loud (then it is dropped as bleed or a harmonic)."""
    out = []
    for r in sorted(raw, key=lambda r: r.onset):
        if out and r.onset - out[-1].onset < 0.05:
            prev = out[-1]
            rk = (r.amp * (r.offset - r.onset), -r.midi if low else r.midi)
            pk = (prev.amp * (prev.offset - prev.onset), -prev.midi if low else prev.midi)
            if rk > pk:
                out[-1] = r
            continue
        if out and out[-1].offset > r.onset:
            if r.amp < 0.5 * out[-1].amp:
                continue
            p = out[-1]
            out[-1] = RawNote(p.onset, r.onset, p.midi, p.amp)
        out.append(r)
    return [r for r in out if r.offset - r.onset >= min_sec]


STEM_MIN_REL = 0.1       # a stem counts when its RMS is this much of the loudest stem's
STEM_MIN_RMS = 0.003     # and at least this (full scale 1.0)
DRUM_FALLBACK = True      # kit hits from the mix when the separator leaves the drum stem silent
DRUM_FALLBACK_SHARE = 0.04  # percussive energy share of "other" that marks a kit left there
DRUM_FALLBACK_HPSS = True   # mask the pitched parts out of the mix before the fallback reads hits
DRUM_FALLBACK_THRESH = 2.0  # and scale the peak thresholds by this: the masked mix keeps strum attacks


def percussive_share(y: np.ndarray) -> float:
    """Share of the spectral energy of y that is percussive, by
    median-filter harmonic/percussive separation (a bin is percussive
    when the median across 17 frequency bins beats the median across 17
    frames). A pitched part scores about 0.02 or less; a drum kit mixed
    in raises it. 0.0 without scipy."""
    try:
        from scipy.ndimage import median_filter
    except ImportError:
        return 0.0
    mag = _stft_mag(np.asarray(y, dtype=np.float32), 1024, 512)
    if mag.size == 0:
        return 0.0
    harm = median_filter(mag, size=(17, 1))
    perc = median_filter(mag, size=(1, 17))
    e = mag.astype(np.float64) ** 2
    total = e.sum()
    return float((e * (perc > harm)).sum() / total) if total > 0 else 0.0
STEM_PITCH = "hybrid"     # notes per stem ("stems"), from the pitched stems summed ("sum"),
                          # or from the sum, each given to the stem that has it ("hybrid")
MONO_STEM_LEAD_BAND = True  # mono on stems: read the lead from "other" above the bass harmonics (_lead_band)
STEM_PITCH_MONO = "stems"  # STEM_PITCH for the mono method: one f0 per frame cannot read
                           # bass and lead from their sum, so each stem is read alone
STEM_PITCH_DRUMS = False  # keep the drum stem in the summed audio the notes are read from
STEM_BEAT_ENV = "sum"    # onset envelope for the beat grid: mix, drums or sum
BASS_STEM_MAX_MIDI = 64  # notes above E4 in the bass stem are bleed or harmonics
DRUM_GRID_CALIB = False  # calibrate the grid latency to the drum-stem hits (not the notes)
DRUM_GRID_MIN_HITS = 16  # ... when the drum stem gives at least this many


def _owned(notes: List[RawNote], stem_notes: List[RawNote], tol: float = 0.06):
    """For each note, True when stem_notes has the same pitch starting
    within tol seconds (or sounding at its onset)."""
    by = {}
    for r in stem_notes:
        by.setdefault(r.midi, []).append(r)
    return [any(abs(s.onset - r.onset) <= tol or s.onset - tol <= r.onset < s.offset
                for s in by.get(r.midi, ())) for r in notes]


def transcribe_stems(stems: dict, method: str = "auto", tempo_bpm: Optional[float] = None,
                     time_sig=(4, 4), triplets: str = "auto", vocals_as_melody: bool = False,
                     source_name: str = "audio", drums: bool = True,
                     melody_model: Optional[str] = None) -> Transcription:
    """Transcribe from separated stems (keys drums, bass, other, vocals:
    WAV paths or (samples, sr) pairs). bass gives a one-note-at-a-time
    bass line, other gives chords and the lead melody, vocals is left out
    unless vocals_as_melody (then it is the melody), drums gives kit hits
    and the onset envelope for beat tracking. A stem that is nearly
    silent (STEM_MIN_REL, STEM_MIN_RMS) is not used: when the separator
    left the bass in "other", the bass is split from "other" as in
    transcribe_samples. Instrument gains follow the stem levels."""
    _check_args(triplets, time_sig)
    ys = {}
    for k, v in stems.items():
        if k not in ("drums", "bass", "other", "vocals") or v is None:
            continue
        if isinstance(v, (tuple, list)):
            y, sr = v
            ys[k] = resample(np.asarray(y, dtype=np.float32), sr, ANALYSIS_SR)
        else:
            ys[k] = load_audio(v, ANALYSIS_SR)[0]
    if not ys:
        raise TranscribeError("no stems given (expected drums, bass, other, vocals)")
    n = max(len(y) for y in ys.values())
    if n < ANALYSIS_SR // 10:
        raise TranscribeError("audio is too short to transcribe (need at least ~0.1s)")
    ys = {k: np.pad(y, (0, n - len(y))) for k, y in ys.items()}
    rms = {k: float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) for k, y in ys.items()}
    top = max(rms.values()) or 1.0
    sig = {k: rms[k] >= STEM_MIN_REL * top and rms[k] >= STEM_MIN_RMS for k in ys}
    lead_from_vocals = bool(vocals_as_melody and sig.get("vocals"))
    bass_from_stem = bool(sig.get("bass"))
    drums_from_stem = bool(sig.get("drums"))
    sr = ANALYSIS_SR

    method_used, raw_other, raw_bass, raw_voc = method, [], [], []
    stem_pitch = STEM_PITCH_MONO if method == "mono" and STEM_PITCH_MONO else STEM_PITCH
    if stem_pitch == "stems":
        # each stem transcribed on its own
        if sig.get("other"):
            # with no bass stem, "other" holds the bass too (Demucs leaves a
            # synth render all in "other"): read it as a mix, so the mono
            # method can split the bass and lead bands (MONO_BANDS)
            method_used, raw_other = detect_notes(ys["other"], sr, method, mix=not bass_from_stem)
        if bass_from_stem:
            if method == "mono" and MONO_STEM_BASS_PITCH_SKIP > 0:
                # the bass stem keeps the kick's attack: the f0 reading
                # skips it, as on the mix's bass band (g6 synth stems: an
                # octave-up first frame split re-played notes)
                method_b, rb = method, detect_mono(
                    ys["bass"], sr, pitch_skip=MONO_STEM_BASS_PITCH_SKIP,
                    octave_hold=MONO_STEM_BASS_HOLD, hold_own=MONO_STEM_BASS_HOLD_OWN,
                    hold_cuts=MONO_STEM_BASS_HOLD_CUTS)
            else:
                method_b, rb = detect_notes(ys["bass"], sr, method)
            raw_bass = _monophonic([r for r in rb if r.midi <= BASS_STEM_MAX_MIDI], low=True)
            method_used = method_used if raw_other else method_b
            if method == "mono" and MONO_STEM_LEAD_BAND and raw_other and len(raw_bass) >= 4:
                # one f0 per frame on "other" (chords + lead) reads the
                # chord's common period, an octave or two under the lead:
                # read the lead from the band above the bass's harmonics
                lead = _lead_band(ys["other"], sr, raw_bass, probes=MONO_STEM_LEAD_PROBES)
                if lead:
                    raw_other = lead
        if lead_from_vocals:
            _m, rv = detect_notes(ys["vocals"], sr, method)
            raw_voc = _monophonic([r for r in rv if r.midi >= MELODY_MIN_MIDI - 12], low=False)
    else:
        # notes from the pitched stems summed back (the mix without the
        # drums and, unless vocals_as_melody, without the vocals): a
        # single stem holds separation artefacts (bleed, high whistles)
        # that the sum cancels. "hybrid" then gives each note to the stem
        # that has it: bass-stem notes form the bass line, vocal notes
        # the melody, the rest is split into melody and chords.
        keys = [k for k in ("bass", "other") if k in ys] + (["vocals"] if lead_from_vocals else [])
        if STEM_PITCH_DRUMS and "drums" in ys:
            keys.append("drums")
        pitched = sum(ys[k] for k in keys) if keys else np.zeros(n, np.float32)
        if np.any(pitched):
            method_used, raw_other = detect_notes(pitched, sr, method)
        if stem_pitch == "sum":
            bass_from_stem = lead_from_vocals = False
        if bass_from_stem and raw_other:
            _m, rb = detect_notes(ys["bass"], sr, method)
            mine = _owned(raw_other, [r for r in rb if r.midi <= BASS_STEM_MAX_MIDI])
            raw_bass = _monophonic([r for r, o in zip(raw_other, mine) if o], low=True)
            raw_other = [r for r, o in zip(raw_other, mine) if not o]
            if not raw_bass:
                bass_from_stem = False
        if lead_from_vocals and raw_other:
            _m, rv = detect_notes(ys["vocals"], sr, method)
            mine = _owned(raw_other, rv)
            raw_voc = _monophonic([r for r, o in zip(raw_other, mine) if o], low=False)
            raw_other = [r for r, o in zip(raw_other, mine) if not o]
            if not raw_voc:
                lead_from_vocals = False
    def find_hits(dup_gap=None):
        if drums and drums_from_stem:
            return detect_drums(ys["drums"], sr, onset_audio=_mix(ys), dup_gap=dup_gap)
        if (drums and DRUM_FALLBACK and "other" in ys
                and percussive_share(ys["other"]) >= DRUM_FALLBACK_SHARE):
            # a kit the separator could not pull out (synth drums: noise
            # bursts and pitched sine kicks) is left in "other": take the
            # hits from the mix of the stems instead
            return detect_drums(_mix(ys), sr, percussive=DRUM_FALLBACK_HPSS,
                                thresh_scale=DRUM_FALLBACK_THRESH, dup_gap=dup_gap)
        return []
    hits = find_hits()
    drums_from_mix = bool(hits) and not drums_from_stem

    mix = _mix(ys)
    env, low_env = onset_envelope(mix)
    if drums_from_stem and STEM_BEAT_ENV != "mix":
        d_env, d_low = onset_envelope(ys["drums"])
        if STEM_BEAT_ENV == "drums":
            env, low_env = d_env, d_low
        else:       # the drums add weight to the beats; the mix keeps the pulse
            env, low_env = env + d_env, low_env + d_low
    raw = sorted(raw_other + raw_bass + raw_voc, key=lambda r: (r.onset, r.midi))
    # hits found in the mix (drums_from_mix) are too loose to anchor the grid
    anchor = raw + [RawNote(h.onset, h.onset + 0.05, -1, h.amp) for h in hits if not drums_from_mix]
    if not anchor:
        raise TranscribeError("no notes or drum hits found in the stems")
    # the drum stem's hits are the tightest onsets there are (sharp
    # attacks, one detector): the grid's latency is calibrated to them, not
    # to the pitched notes, whose detector may sit late on soft attacks
    calib = None
    if DRUM_GRID_CALIB and drums_from_stem and len(hits) >= DRUM_GRID_MIN_HITS:
        calib = [RawNote(h.onset, h.onset + 0.05, -1, h.amp) for h in hits]
    bpm, beat_times, bpb, changes = _beat_grid(env, low_env, anchor, n / sr, tempo_bpm,
                                               time_sig, triplets, calib=calib)
    # changes: (bar, bpm) for each tempo change; the fastest tempo sets the gap
    gap16 = DRUM_DUP_16TH * 15.0 / max([bpm] + [c[1] for c in changes])
    if hits and DRUM_DUP_GAP > gap16:
        # fast song: the duplicate gap would drop real 16ths
        hits = find_hits(gap16)
    notes, trip = [], set()
    ms = None if lead_from_vocals else _salience_module(melody_model)
    lead = None
    if ms and SALIENCE_MODE == "notes":
        lead = salience_lead(ms, _salience_audio(ys), sr, raw_other)
    # the upper-band pass reads "other" alone: the bass stem's lows are
    # what masks the lead in the summed stems
    upper = (ys["other"], sr, method_used) if sig.get("other") else None
    if raw_other or lead:
        if ms and SALIENCE_MODE == "guide":
            qn, t1 = guided_split(ms, ms.salience(_salience_audio(ys), sr), raw_other, beat_times,
                                  bpb, triplets, bass=not bass_from_stem, upper=upper)
        elif lead is not None:
            qn, t1 = split_with_lead(raw_other, lead, beat_times, bpb, triplets,
                                     bass=not bass_from_stem)
        elif not lead_from_vocals:
            qn, t1 = upper_split(raw_other, beat_times, bpb, triplets, bass=not bass_from_stem,
                                 upper=upper)
        else:
            qn, t1 = quantize(raw_other, beat_times, bpb, triplets)
            split_voices(qn, bass=not bass_from_stem, melody=False)
        notes += qn
        trip |= t1
    for part, voice in ((raw_bass, "bass"), (raw_voc, "melody")):
        if part:
            qn, t2 = quantize(part, beat_times, bpb, triplets)
            for q in qn:
                q.voice = voice
            notes += qn
            trip |= t2
    notes.sort(key=lambda q: (q.start, q.midi))
    notes = drop_ghost_chords(notes)
    qd = quantize_drums(hits, beat_times)

    src = {"melody": "vocals" if vocals_as_melody and sig.get("vocals") else "other",
           "chords": "other", "bass": "bass" if sig.get("bass") else "other",
           "drums": "other" if drums_from_mix else "drums"}
    used = {v: rms[k] for v, k in src.items() if k in rms and
            (any(q.voice == v for q in notes) or (v == "drums" and qd))}
    ref = max(used.values(), default=0.0) or 1.0
    gains = {v: round(min(1.0, max(0.25, r / ref)), 2) for v, r in used.items()}
    return Transcription(method_used, round(bpm, 1), tuple(time_sig),
                         [(b, round(t, 1)) for b, t in changes], beat_times, raw, notes, trip,
                         source_name, True, qd, hits, gains,
                         tuple(k for k in ("drums", "bass", "other", "vocals") if sig.get(k)),
                         "salience" if ms else ("vocals" if lead_from_vocals else "path"))


def _mix(ys: dict) -> np.ndarray:
    """The stems summed back (all padded to one length)."""
    return np.sum(np.stack(list(ys.values())), axis=0)


SALIENCE_STEMS = "mix"     # audio the salience lead is read from with stems: mix, other or pitched


def _salience_audio(ys: dict) -> np.ndarray:
    """The model was trained on full mixes, so by default it reads the
    stems summed back (the mix); "other" or "pitched" (bass + other +
    vocals) leave the drums or more out."""
    if SALIENCE_STEMS == "other" and "other" in ys:
        return ys["other"]
    pitched = [ys[k] for k in ("bass", "other", "vocals") if k in ys]
    if SALIENCE_STEMS == "pitched" and pitched:
        return np.sum(np.stack(pitched), axis=0)
    return _mix(ys)


def transcribe(path: str, method: str = "auto", tempo_bpm: Optional[float] = None, time_sig=(4, 4),
               triplets: str = "auto", split: bool = True, melody_model: Optional[str] = None) -> Transcription:
    y, sr = load_audio(path)
    if sr is None:
        raise TranscribeError(f"could not read a sample rate from {path!r}")
    return transcribe_samples(y, sr, method, tempo_bpm, time_sig, triplets, split,
                              os.path.basename(path), melody_model)


# ---------------------------------------------------------------------------
# 5. emission

_V2_PROBE = """time 4/4
tempo 100
tempo 90 at bar 2
instrument x = sine program 1
pattern p {
  tuplet 3:2 { note C4 : 1/2 ~
    note C4 : 1/2
    rest : 1/2 }
}
play x p at bar 1
"""
_v2_cache = {}


def compiler_supports_v2() -> bool:
    """True when this checkout's parser/analyzer accept the new syntax
    (Track L). Cached per process."""
    if "ok" not in _v2_cache:
        try:
            from parser import parse
            from semantic import analyze
            analyze(parse(_V2_PROBE))
            _v2_cache["ok"] = True
        except Exception:
            _v2_cache["ok"] = False
    return _v2_cache["ok"]


def _fmt(fr: Fraction) -> str:
    fr = Fraction(fr)
    return str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator}/{fr.denominator}"


def _pitch(midi: int) -> str:
    while midi < 12:          # octave -1 (e.g. C-1) is not lexable: clamp to octave 0..9
        midi += 12
    while midi > 131:
        midi -= 12
    return midi_to_pitch_name(midi)


def _voice_segments(notes: List[QNote], voice: str):
    """Sequential (start, end, [midis], vel) groups for one voice: notes
    sharing an onset form a chord with the group's shortest duration;
    each group is cut at the next group's onset (sequential statements)."""
    groups = {}
    for q in notes:
        if q.voice == voice:
            groups.setdefault(q.start, []).append(q)
    starts = sorted(groups)
    segs = []
    for i, s in enumerate(starts):
        g = groups[s]
        end = s + min(q.dur for q in g)
        if i + 1 < len(starts):
            end = min(end, starts[i + 1])
        segs.append((s, end, sorted({q.midi for q in g}), max(q.vel for q in g)))
    return segs


def _statements(segs, block_start, trip, bar_beats, use_ties):
    """Tune statements for segments of one block, positions relative to
    block_start. Rests fill gaps; triplet beats become tuplet 3:2 blocks;
    with use_ties, notes crossing a bar or triplet-beat edge are split
    and tied with ~."""
    pieces = []       # (start, end, midis|None, vel, tie)
    cursor = block_start
    for s, e, midis, vel in segs:
        if s > cursor:
            pieces.append((cursor, s, None, 0.0, False))
        pieces.append((s, e, midis, vel, False))
        cursor = e
    if use_ties:
        cut = []
        for s, e, m, v, _t in pieces:
            points = set()
            j = int(np.floor(s))
            while j < e:
                if j > s and (j in trip or (j - 1) in trip or (j - block_start) % bar_beats == 0):
                    points.add(Fraction(j))
                j += 1
            edges = [s] + sorted(points) + [e]
            for k in range(len(edges) - 1):
                cut.append((edges[k], edges[k + 1], m, v, m is not None and k < len(edges) - 2))
        pieces = cut

    lines = []
    i = 0
    while i < len(pieces):
        s = pieces[i][0]
        j = int(np.floor(s))
        if use_ties and j in trip and pieces[i][1] <= j + 1:
            inner = []
            while i < len(pieces) and pieces[i][0] >= j and pieces[i][1] <= j + 1:
                inner.append(pieces[i])
                i += 1
            lines.append("  tuplet 3:2 {")
            lines += ["  " + _stmt(p, Fraction(3, 2)) for p in inner]
            lines.append("  }")
            continue
        lines.append(_stmt(pieces[i], Fraction(1)))
        i += 1
    return lines


def _stmt(piece, scale):
    s, e, midis, vel, tie = piece
    d = _fmt((e - s) * scale)
    if midis is None:
        return f"  rest : {d}"
    t = " ~" if tie else ""
    v = f" @ {vel:g}" if vel < 1.0 else ""
    if len(midis) == 1:
        return f"  note {_pitch(midis[0])} : {d}{v}{t}"
    return f"  chord [{', '.join(_pitch(m) for m in midis)}] : {d}{v}{t}"


def _drum_statements(drums: List[QDrum], block_start, block_end):
    """hit / rest statements for one block: each hit lasts until the
    next one (the last until a beat later or the block end)."""
    lines = []
    cursor = block_start
    for i, d in enumerate(drums):
        if d.start > cursor:
            lines.append(f"  rest : {_fmt(d.start - cursor)}")
        end = drums[i + 1].start if i + 1 < len(drums) else min(block_end, d.start + 1)
        what = d.pieces[0] if len(d.pieces) == 1 else "[" + ", ".join(d.pieces) + "]"
        v = f" @ {d.vel:g}" if d.vel < 1.0 else ""
        lines.append(f"  hit {what} : {_fmt(end - d.start)}{v}")
        cursor = end
    return lines


# triangle everywhere: weak odd harmonics, so re-transcribing the rendered
# .tune finds the same notes (a square bass adds ghost notes in the melody
# range; a pure sine melody above C6 is often missed). Round trip >= 0.85.
_VOICES = (("melody", "triangle", MELODY_PROGRAM), ("bass", "triangle", BASS_PROGRAM),
           ("chords", "triangle", CHORDS_PROGRAM))


def _emit(tr: Transcription, syntax: str, waveform: Optional[str] = None) -> str:
    v2 = syntax == "v2"
    num, den = tr.time_sig
    lines = [
        f"# APPROXIMATE transcription of {tr.source_name} by src/transcribe_poly.py "
        f"(method={tr.method}).",
        "# Polyphonic note detection + beat tracking: pitches, timing, velocities and",
        "# the melody/bass/chords split are best-effort guesses meant as a starting",
        "# point to tune by ear. " + ("Drums come from the separated drum stem."
                                      if tr.drums else "Drums are not transcribed."),
    ]
    if tr.stems:
        lines.append(f"# Parts from the separated stems: {', '.join(tr.stems)}.")
    lines.append(f"tempo {tr.tempo_bpm:g}")
    if v2:
        lines.append(f"time {num}/{den}")
        lines += [f"tempo {bpm:g} at bar {bar}" for bar, bpm in tr.tempo_changes]
    elif tr.tempo_changes:
        lines.append("# tempo changes detected (not expressible in legacy syntax): " +
                     ", ".join(f"{bpm:g} bpm at bar {bar}" for bar, bpm in tr.tempo_changes))
    lines.append("")
    voices = [v for v in _VOICES if any(q.voice == v[0] for q in tr.notes)]
    for name, wf, prog in voices:
        if waveform and name == "melody":
            wf = waveform
        gain = f" gain {tr.gains[name]:g}" if v2 and name in tr.gains and tr.gains[name] < 1.0 else ""
        lines.append(f"instrument {name} = {wf}" + (f" program {prog}" if v2 else "") + gain)
    if tr.drums and v2:
        g = tr.gains.get("drums", 1.0)
        lines.append("instrument drums = kit" + (f" gain {g:g}" if g < 1.0 else ""))
    elif tr.drums:
        lines.append("# drum hits left out: the legacy syntax has no kit instrument")
    lines.append("")
    bar_beats = tr.bar_beats
    plays = []
    for name, _wf, _prog in voices:
        segs = _voice_segments(tr.notes, name)
        if not v2:
            lines.append(f"pattern {name}_part {{")
            lines += _statements(segs, Fraction(0), set(), bar_beats, use_ties=False)
            lines += ["}", ""]
            plays.append(f"play {name} {name}_part")
            continue
        block_len = bar_beats * BARS_PER_BLOCK
        blocks = {}
        for seg in segs:
            blocks.setdefault(int(seg[0] // block_len), []).append(seg)
        seen = {}
        for b in sorted(blocks):
            b0 = block_len * b
            body = _statements(blocks[b], b0, {j for j in tr.triplet_beats if b0 <= j < b0 + block_len},
                               bar_beats, use_ties=True)
            key = "\n".join(body)
            if key not in seen:
                seen[key] = f"{name}_{len(seen) + 1}"
                lines.append(f"pattern {seen[key]} {{")
                lines += body
                lines += ["}", ""]
            plays.append(f"play {name} {seen[key]} at bar {1 + b * BARS_PER_BLOCK}")
    if tr.drums and v2:
        block_len = bar_beats * BARS_PER_BLOCK
        blocks = {}
        for d in tr.drums:
            blocks.setdefault(int(d.start // block_len), []).append(d)
        seen = {}
        for b in sorted(blocks):
            body = _drum_statements(blocks[b], block_len * b, block_len * (b + 1))
            key = "\n".join(body)
            if key not in seen:
                seen[key] = f"drums_{len(seen) + 1}"
                lines.append(f"pattern {seen[key]} {{")
                lines += body
                lines += ["}", ""]
            plays.append(f"play drums {seen[key]} at bar {1 + b * BARS_PER_BLOCK}")
    lines += plays
    lines.append("")
    return "\n".join(lines)


def to_midi(tr: Transcription, path: str):
    """Write the quantized notes as a Standard MIDI File via midi_export."""
    from midi_export import export_midi
    from parser import parse
    from semantic import analyze
    export_midi(analyze(parse(tr.to_tune("auto"))), path)
