"""
Tune DSL -- replica content fixer: find what a render of a replica .tune
is missing against the reference recording, and add it where a real
render shows the change helps.

fit_parts(tune_text, ref_path, stems_dir, render_fn) runs four steps on
any song (nothing here knows a song, a tempo or an instrument name):

  1. Diagnosis. Per bar of the tune's own bar grid (tempo map and time
     signatures from the semantic pass) and per onset band (low / mid /
     high, the bands of audio_compare's band onset), the spectral flux of
     the render against the reference and against each Demucs stem. The
     reference is the BGM only (the sum of the non-vocal stems) when
     stems exist. Bars where the render lacks activity the reference has,
     or has activity the reference lacks (for example after the reference
     ends), are listed with the stem that carries the band there.
  2. Drum gap fill. Onsets of the drum stem per band, quantized to a
     1/16 grid of the tune's beats; in bars where the tune's kits play at
     most a third of the stem's hits in a band, the missing slots become
     hits of the piece the tune's kit already uses most in that band
     (kick / snare / hihat for a standard kit), as new one-bar patterns.
  3. Missing sustained parts. Bars where the bass or "other" stem carries
     energy but no tune instrument of that role sounds. When an
     instrument of the role played just before, the gap repeats that
     instrument's last bar while the stem's chroma in the gap matches the
     stem in the source bar and the phrase's pitch classes; the rest is
     only reported.
  4. Waveform choice. For a pitched instrument with notes that sound
     alone in its stem (the bass stem, or an "other" stem it dominates),
     the median level of harmonics 2 to 8 against the fundamental, per
     note, is compared with each oscillator waveform's own profile; the
     closest waveform is tried.
  5. GM program choice (SoundFont renders: "sf2" mode, or "auto" mode
     once a waveform change left the render unchanged). The same stem profile is
     compared with one note of each candidate General MIDI program,
     rendered through the SoundFont at the part's median pitch; the two
     closest programs are tried in turn.

Every change is a candidate: render_fn renders the changed .tune, and
the change stays only if S = score/100 + chroma + 0.5 x loudness (the
compare_audio metrics against the BGM reference) rises, J = S +
TRADE_WEIGHT x onset correlation rises too, and onset does not fall by
more than ONSET_MAX_DROP (see gate()). Candidates are
tried in a fixed order and every analysis step is plain numpy, so the
result is deterministic for a deterministic render_fn.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

import reference as ref
from audio_compare import (FEATURE_HOP_SEC, FEATURE_WIN_SEC, LOUDNESS_SMOOTH_FRAMES,
                           ONSET_BAND_EDGES_HZ, ONSET_SMOOTH_FRAMES, compare_files,
                           compute_metrics)
from audio_compare import _music_features, _smooth  # the scorer's own frame features
from audio_io import load_wav_mono, resample_linear, write_wav
from parser import parse
from semantic import NoteEvent, SemanticResult, analyze, bar_to_beat, beat_to_sec
from stems import stems_in

BAND_NAMES = ("low", "mid", "high")
NON_BGM_STEMS = ("vocals",)
GRID_PER_BEAT = 4                # drum fill quantization: 1/16 notes in 4/4
MIN_S_GAIN = 1e-4                # S (or J) must rise by more than this
# diagnosis: a bar's band flux, divided by the 75th percentile of that
# signal's band flux over bars with flux, is "active" from ACTIVE up; the
# other side "lacks" it below MISSING_RATIO times that
ACTIVE = 0.25
MISSING_RATIO = 0.25
SILENCE_DB = -60.0               # a bar below peak - 60 dB is silent
# drum fill: a band needs this many stem hits in a bar, and the tune at
# most FILL_RATIO of that count, before the bar is filled
FILL_MIN_HITS = 2
FILL_RATIO = 1.0 / 3.0
ONSET_LOCAL_SEC = 0.5            # local-median window (each side) of the onset picker
ONSET_LOCAL_FACTOR = 2.0
ONSET_FLOOR = 0.15               # x the band's 99th percentile
ONSET_MIN_GAP_SEC = 0.06
BAND_DOMINANCE = 0.5
# missing parts: a stem bar is active from (its 90th percentile - STEM_ACTIVE_DB)
STEM_ACTIVE_DB = 20.0
INSTRUMENT_ACTIVE = 0.1          # sounding share of a bar that counts as playing
LOOKBACK_BARS = 4
STEM_REPEAT_CORR = 0.85          # stem chroma: gap bar vs source bar
PHRASE_CHROMA_CORR = 0.5         # phrase pitch classes vs stem chroma in the gap
MAX_EXTEND_BARS = 8
FULL_BAR_ACTIVE = 0.5            # a search source bar: a role instrument sounds this share of it
BASS_MAX_MIDI = 48               # median pitch below C3: the bass role
MAX_TRANSPOSE = 6                # a search source may move by up to this many semitones
# chord fallback for gap bars no source bar matches: the stem chroma's
# strongest pitch classes (at least CHORD_PC_SHARE of the strongest; the
# row's peak at least CHORD_PEAK_RATIO x its mean, else it has no pitch)
CHORD_PC_SHARE = 0.6
CHORD_PEAK_RATIO = 1.5
CHORD_NOTES = {"bass": 1, "other": 3}
# gate (see gate()): onset is priced at TRADE_WEIGHT units of S, so
# J = S + TRADE_WEIGHT x onset must rise and onset may fall by at most
# ONSET_MAX_DROP under both objectives; "s" also needs S to rise, "s_onset"
# lets an onset gain pay for an S loss of up to S_TRADE_EPS (never below
# the input's S)
OBJECTIVES = ("s", "s_onset")
DEFAULT_OBJECTIVE = "s"
ONSET_TRADE_GAIN = 0.01
S_TRADE_EPS = 0.002
TRADE_WEIGHT = S_TRADE_EPS / ONSET_TRADE_GAIN   # onset weight of J (0.2)
ONSET_MAX_DROP = 0.02
MODES = ("auto", "synth", "sf2")
# per-bar selection: a candidate's bars are ranked by their local gain
# (render against reference, in the bars it changes); the best prefixes
# are scored by splicing the candidate's render into the base render
SELECT_FRACTIONS = (1.0, 0.5, 0.25)
SPLICE_TAIL_SEC = 0.3            # a selected bar keeps the candidate's audio this far into the next
SPLICE_FADE_SEC = 0.01
# waveform choice
WAVEFORM_CANDIDATES = ("sine", "triangle", "square", "pulse", "saw", "flute", "bowed")
HARMONICS = 8
HARMONIC_FLOOR_DB = -50.0
HARMONIC_MAX_HZ = 6000.0
MIN_CLEAN_NOTES = 8
CLEAN_HARMONICITY = 0.5          # harmonic share of the energy in [0.75 f0, 8.5 f0]
MIN_WAVEFORM_GAIN_DB = 1.5
MAX_PROFILE_NOTES = 200
# GM program choice (SoundFont renders): the same harmonic-profile match
# as the waveform choice, against one note of each candidate program
# rendered through the SoundFont at the part's median pitch. Candidates
# per role, 1-based GM numbers: bass guitars and synth basses for the
# bass role; pianos, mallets, organs, guitars, strings, brass, reeds,
# pipes, leads and pads for the rest.
PROGRAM_CANDIDATES = {
    "bass": (33, 34, 35, 36, 38, 39, 44),
    "other": (1, 5, 12, 17, 20, 25, 27, 30, 41, 49, 52, 57, 62, 66, 69, 72, 74, 81, 82, 89, 90),
}
PROGRAM_TRIES = 2                # closest programs tried per instrument
# kit pieces per onset band (a piece may sit in two); the fill uses the
# first listed piece of a band that the kit already plays, by use count
BAND_PIECES: Dict[str, Tuple[str, ...]] = {
    "low": ("kick", "lowtom", "ge", "tha", "thom", "dha", "dhin"),
    "mid": ("snare", "rim", "clap", "midtom", "hitom", "cowbell", "na", "tin", "tun", "ka",
            "chapu", "nam", "dheem", "dha", "dhin"),
    "high": ("hihat", "openhat", "pedalhat", "shaker", "tambourine", "ride", "crash"),
}

RenderFn = Callable[[str], str]


# ---------------------------------------------------------------- audio

def s_value(metrics: dict) -> float:
    """S = similarity_score / 100 + chroma + 0.5 x loudness."""
    return (metrics["similarity_score"] / 100.0 + metrics["chroma_similarity"]
            + 0.5 * metrics["loudness_correlation"])


def _load(path: str, sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
    x, rate = load_wav_mono(path)
    x = np.asarray(x, dtype=np.float32)              # float32: long songs, several stems
    if sr is not None and rate != sr:
        return np.asarray(resample_linear(x, rate, sr), dtype=np.float32), sr
    return x, rate


def bgm_reference(ref_path: str, stems_dir: Optional[str], out_path: str
                  ) -> Tuple[str, Dict[str, np.ndarray], int]:
    """(path of the BGM reference, {stem: mono samples}, sample rate). With
    stems, the BGM is the sum of every stem but the vocals, written to
    out_path (float WAV); without stems it is ref_path itself."""
    found = stems_in(stems_dir) if stems_dir else {}
    if not found:
        _, sr = load_wav_mono(ref_path)
        return ref_path, {}, sr
    stems: Dict[str, np.ndarray] = {}
    sr = 0
    for name in sorted(found):
        x, rate = _load(found[name], sr or None)
        sr = sr or rate
        stems[name] = x
    n = max(len(x) for x in stems.values())
    bgm = np.zeros(n)
    for name, x in stems.items():
        if name not in NON_BGM_STEMS:
            bgm[: len(x)] += x
    write_wav(out_path, bgm, sr, fmt="float32")
    return out_path, stems, sr


def _n_fft(sr: int) -> int:
    n = 16
    while n < sr * FEATURE_WIN_SEC:
        n *= 2
    return n


def band_flux(x: np.ndarray, sr: int) -> np.ndarray:
    """(3, frames) linear-magnitude spectral flux per onset band (low /
    mid / high, audio_compare.ONSET_BAND_EDGES_HZ), one frame every
    FEATURE_HOP_SEC with audio_compare's window: the scorer's band onset."""
    hop = max(1, int(round(sr * FEATURE_HOP_SEC)))
    n_fft = _n_fft(sr)
    x = np.asarray(x)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    lo, hi = ONSET_BAND_EDGES_HZ
    masks = [freqs < lo, (freqs >= lo) & (freqs < hi), freqs >= hi]
    window = np.hanning(n_fft)
    offsets = np.arange(n_fft)
    out = np.zeros((3, n_frames))
    prev = None
    for s in range(0, n_frames, 256):
        starts = np.arange(s, min(n_frames, s + 256)) * hop
        mag = np.abs(np.fft.rfft(x[starts[:, None] + offsets] * window, axis=1))
        d = np.maximum(np.diff(np.vstack([mag[:1] if prev is None else prev, mag]), axis=0), 0.0)
        prev = mag[-1:]
        for i, m in enumerate(masks):
            out[i, s: s + len(starts)] = d[:, m].sum(axis=1)
    return out


def _frame_center_sec(sr: int) -> float:
    """Seconds from a flux frame's index time to its window centre, where
    a step onset gives the largest flux."""
    return _n_fft(sr) / (2.0 * sr)


def estimate_lag(render_flux: np.ndarray, ref_flux: np.ndarray, max_lag: int = 15) -> int:
    """Frames the render is late against the reference (negative: early),
    from the peak correlation of the smoothed total flux envelopes. A
    replica is laid on the reference's grid, so only small lags (0.3 s)
    are searched, nearest first: a periodic beat correlates as well a
    whole beat away."""
    def env(f):
        e = np.log1p(f.sum(axis=0) / max(float(np.percentile(f.sum(axis=0), 99)), 1e-12) * 100.0)
        return np.convolve(e, np.ones(3) / 3.0, mode="same")
    a, b = env(render_flux), env(ref_flux)
    best, best_lag = -2.0, 0
    for lag in sorted(range(-max_lag, max_lag + 1), key=lambda v: (abs(v), v)):
        x = a[lag:] if lag >= 0 else a[: len(a) + lag]
        y = b[: len(b) - lag] if lag >= 0 else b[-lag:]
        n = min(len(x), len(y))
        if n < 10:
            continue
        x, y = x[:n] - x[:n].mean(), y[:n] - y[:n].mean()
        den = math.sqrt(float((x * x).sum() * (y * y).sum()))
        c = float((x * y).sum() / den) if den > 1e-12 else 0.0
        if c > best + 1e-3:
            best, best_lag = c, lag
    return best_lag


def _interval_sums(series: np.ndarray, edges_sec: np.ndarray, hop_sec: float,
                   center_sec: float = 0.0) -> np.ndarray:
    """Sum of a per-frame series (last axis) over each [edges[i], edges[i+1])
    interval in seconds, frame i standing at i * hop_sec + center_sec;
    frames outside the series count 0."""
    n = series.shape[-1]
    csum = np.concatenate([np.zeros(series.shape[:-1] + (1,)), np.cumsum(series, axis=-1)], axis=-1)
    idx = np.clip(np.round((edges_sec - center_sec) / hop_sec).astype(int), 0, n)
    return csum[..., idx[1:]] - csum[..., idx[:-1]]


# ---------------------------------------------------------------- tune grid

def analyze_text(tune_text: str) -> SemanticResult:
    return analyze(parse(tune_text))


def bar_grid(result: SemanticResult, duration_sec: float) -> Tuple[np.ndarray, np.ndarray]:
    """(start beat, start second) of every bar of the tune's grid that
    starts before duration_sec, plus the end of the last bar."""
    beats, secs = [], []
    bar = 1
    while True:
        b = bar_to_beat(result, bar)
        s = beat_to_sec(result, b)
        beats.append(b)
        secs.append(s)
        if s >= duration_sec or bar > 100000:
            break
        bar += 1
    if len(beats) < 2:
        beats.append(bar_to_beat(result, 2))
        secs.append(beat_to_sec(result, beats[-1]))
    return np.array(beats), np.array(secs)


def sec_to_beat(result: SemanticResult, sec: float) -> float:
    """Inverse of beat_to_sec (monotonic), by bisection."""
    lo, hi = 0.0, 1.0
    while beat_to_sec(result, hi) < sec:
        hi *= 2.0
        if hi > 1e7:
            break
    if sec <= 0:
        return sec * (result.tempo_bpm / 60.0)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if beat_to_sec(result, mid) < sec:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _events(result: SemanticResult) -> List[NoteEvent]:
    out: List[NoteEvent] = []
    for tr in result.tracks or []:
        out.extend(e for e in tr.events if e.freq_hz is not None or e.drum is not None)
    return out


def _ev_sec(result: SemanticResult, ev: NoteEvent) -> Tuple[float, float]:
    start = ev.start_sec if ev.start_sec is not None else beat_to_sec(result, ev.start_beat)
    dur = ev.dur_sec if ev.dur_sec is not None else (
        beat_to_sec(result, ev.start_beat + ev.duration_beats) - start)
    return start, dur


def _ev_midi(ev: NoteEvent) -> float:
    if ev.midi_note is not None:
        return float(ev.midi_note)
    return 69.0 + 12.0 * math.log2(max(float(ev.freq_hz or 440.0), 1e-6) / 440.0)


def _bar_of(bar_beats: np.ndarray, beat: float) -> int:
    return bisect.bisect_right(list(bar_beats), beat + 1e-9) - 1


# ---------------------------------------------------------------- 1. diagnosis

def _normalize_bars(a: np.ndarray) -> np.ndarray:
    out = np.zeros_like(a)
    for i in range(a.shape[0]):
        pos = a[i][a[i] > 0]
        p = float(np.percentile(pos, 75)) if len(pos) else 1.0
        out[i] = a[i] / max(p, 1e-12)
    return out


def _runs(items: List[Tuple[int, str, str, str]]) -> List[dict]:
    """Merge (bar, band, kind, source) entries into runs of consecutive bars."""
    out: List[dict] = []
    for bar, band, kind, src in sorted(items, key=lambda t: (t[1], t[2], t[3], t[0])):
        last = out[-1] if out else None
        # bars are 1-based and inclusive: the previous 0-based bar is `bar`
        if (last and (last["band"], last["kind"], last["source"]) == (band, kind, src)
                and last["bars"][1] == bar):
            last["bars"][1] = bar + 1
        else:
            out.append({"bars": [bar + 1, bar + 1], "band": band, "kind": kind, "source": src})
    return sorted(out, key=lambda r: (r["bars"][0], r["band"], r["kind"]))


def diagnose(render: np.ndarray, reference: np.ndarray, sr: int, bar_secs: np.ndarray,
             stems: Optional[Dict[str, np.ndarray]] = None, lag_frames: Optional[int] = None,
             ref_flux: Optional[np.ndarray] = None, stem_flux: Optional[Dict[str, np.ndarray]] = None
             ) -> dict:
    """Per-bar, per-band onset flux of the render against the reference.

    bar_secs: bar edges in render seconds. Returns {"lag_frames", "runs",
    "bar_onset_corr"}: runs are {"bars": [first, last] (1-based), "band",
    "kind": "missing" | "extra" | "after_end", "source": the stem with
    the most flux in that band and bar ("mix" without stems, "render" for
    extra activity)}."""
    hop = FEATURE_HOP_SEC
    rf = band_flux(render, sr)
    ef = band_flux(reference, sr) if ref_flux is None else ref_flux
    lag = estimate_lag(rf, ef) if lag_frames is None else lag_frames
    lag_sec = lag * hop
    center = _frame_center_sec(sr)
    ren_bars = _interval_sums(rf, bar_secs, hop, center)
    ref_bars = _interval_sums(ef, bar_secs - lag_sec, hop, center)
    rn, en = _normalize_bars(ren_bars), _normalize_bars(ref_bars)
    stem_bars: Dict[str, np.ndarray] = {}
    for name, x in (stems or {}).items():
        if name in NON_BGM_STEMS:
            continue
        f = stem_flux[name] if stem_flux and name in stem_flux else band_flux(x, sr)
        stem_bars[name] = _interval_sums(f, bar_secs - lag_sec, hop, center)
    # loudness per bar of the reference: bars after its end are silent
    hop_n = max(1, int(round(sr * hop)))
    nfr = len(reference) // hop_n
    power = (np.asarray(reference[: nfr * hop_n], dtype=np.float64).reshape(nfr, hop_n) ** 2).mean(axis=1)
    edges = bar_secs - lag_sec
    pw = _interval_sums(power, edges, hop) / np.maximum(np.diff(edges) / hop, 1.0)
    db = 10.0 * np.log10(pw + 1e-12)
    loud = np.nonzero(db >= db.max() - abs(SILENCE_DB))[0]
    # after the reference's last audible bar (silent bars inside the song
    # are "extra" activity, not the tail)
    silent = np.arange(len(db)) > (loud[-1] if len(loud) else -1)
    items: List[Tuple[int, str, str, str]] = []
    for bar in range(ren_bars.shape[1]):
        for b, band in enumerate(BAND_NAMES):
            if silent[bar] and rn[b, bar] >= ACTIVE:
                items.append((bar, band, "after_end", "render"))
            elif en[b, bar] >= ACTIVE and rn[b, bar] < MISSING_RATIO * en[b, bar]:
                src = "mix"
                if stem_bars:
                    src = max(sorted(stem_bars), key=lambda s: stem_bars[s][b, bar])
                items.append((bar, band, "missing", src))
            elif rn[b, bar] >= ACTIVE and en[b, bar] < MISSING_RATIO * rn[b, bar]:
                items.append((bar, band, "extra", "render"))
    # per-bar correlation of the 60 ms smoothed total flux (the onset term)
    k = np.ones(3) / 3.0
    re_ = np.convolve(np.log1p(rf.sum(axis=0)), k, mode="same")
    ee = np.convolve(np.log1p(ef.sum(axis=0)), k, mode="same")
    corr = []
    for bar in range(len(bar_secs) - 1):
        i0 = max(0, int(round((bar_secs[bar] - center) / hop)))
        i1 = int(round((bar_secs[bar + 1] - center) / hop))
        j0 = i0 - lag
        if j0 < 0 or i1 > len(re_) or j0 + (i1 - i0) > len(ee) or i1 - i0 < 4:
            corr.append(None)
            continue
        x, y = re_[i0:i1], ee[j0:j0 + (i1 - i0)]
        x, y = x - x.mean(), y - y.mean()
        den = math.sqrt(float((x * x).sum() * (y * y).sum()))
        corr.append(round(float((x * y).sum() / den), 3) if den > 1e-12 else None)
    return {"lag_frames": int(lag), "runs": _runs(items), "bar_onset_corr": corr}


# ---------------------------------------------------------------- 2. drum gap fill

def pick_onsets(flux: np.ndarray, hop_sec: float = FEATURE_HOP_SEC) -> Tuple[np.ndarray, np.ndarray]:
    """(frame indices, strength 0..1) of onsets in one band's flux: local
    maxima above both ONSET_LOCAL_FACTOR x the local median and
    ONSET_FLOOR x the band's 99th percentile, at least ONSET_MIN_GAP_SEC
    apart (the stronger wins)."""
    f = np.asarray(flux, dtype=np.float64)
    if len(f) < 3:
        return np.zeros(0, dtype=int), np.zeros(0)
    p99 = float(np.percentile(f, 99))
    if p99 <= 0:
        return np.zeros(0, dtype=int), np.zeros(0)
    w = max(1, int(round(ONSET_LOCAL_SEC / hop_sec)))
    padded = np.pad(f, (w, w), mode="edge")
    med = np.median(np.lib.stride_tricks.sliding_window_view(padded, 2 * w + 1), axis=1)
    thr = np.maximum(ONSET_LOCAL_FACTOR * med, ONSET_FLOOR * p99)
    c = f[1:-1]
    idx = np.nonzero((c > f[:-2]) & (c >= f[2:]) & (c > thr[1:-1]))[0] + 1
    gap = max(1, int(round(ONSET_MIN_GAP_SEC / hop_sec)))
    kept: List[int] = []
    for i in idx:
        if kept and i - kept[-1] < gap:
            if f[i] > f[kept[-1]]:
                kept[-1] = int(i)
            continue
        kept.append(int(i))
    k = np.array(kept, dtype=int)
    return k, np.clip(f[k] / p99, 0.0, 1.0) if len(k) else np.zeros(0)


def _fmt_frac(x: Fraction) -> str:
    return str(x)


def _fmt_beat(b: float) -> str:
    fr = Fraction(b).limit_denominator(96)
    if fr.denominator == 1:
        return str(fr.numerator)
    return repr(round(float(fr), 6))


def _unique_name(base: str, taken: Set[str]) -> str:
    name, i = base, 2
    while name in taken:
        name = f"{base}_{i}"
        i += 1
    taken.add(name)
    return name


def _pattern_names(tune_text: str) -> Set[str]:
    return set(re.findall(r"^\s*(?:pattern|section)\s+([A-Za-z_]\w*)", tune_text, flags=re.M))


def _band_of_piece(piece: str) -> List[str]:
    return [b for b in BAND_NAMES if piece in BAND_PIECES[b]]


def drum_fill(result: SemanticResult, drum_stem: np.ndarray, sr: int, lag_sec: float,
              bar_beats: np.ndarray, taken: Set[str], bands: Sequence[str] = BAND_NAMES,
              drum_flux: Optional[np.ndarray] = None, only_bars: Optional[Set[int]] = None
              ) -> Tuple[str, dict]:
    """.tune lines (patterns + plays) adding the drum-stem hits the tune's
    kits lack, and a report. Only bands in `bands` are filled, and only
    the bars (0-based) in `only_bars` when it is given; report["fill_bars"]
    lists every bar the fill would change."""
    infos = result.instrument_info or {}
    kits = sorted(n for n, i in infos.items() if i.waveform == "kit")
    report: dict = {"kit": None, "pieces": {}, "bars": {}, "hits": 0, "skipped": [],
                    "fill_bars": []}
    if not kits:
        report["skipped"].append("the tune has no kit instrument")
        return "", report
    evs = [e for e in _events(result) if e.drum is not None]
    # target kit: most standard-kit hits (kick/snare/hihat family), then most hits
    western = set(BAND_PIECES["high"]) | {"kick", "snare", "rim", "clap", "lowtom", "midtom", "hitom"}
    def kit_key(k):
        mine = [e for e in evs if e.instrument == k]
        return (sum(1 for e in mine if e.drum in western), len(mine), k)
    kit = max(kits, key=kit_key)
    report["kit"] = kit
    use: Dict[str, int] = {}
    vel: Dict[str, List[float]] = {}
    for e in evs:
        if e.instrument == kit and e.drum:
            use[e.drum] = use.get(e.drum, 0) + 1
            vel.setdefault(e.drum, []).append(float(e.velocity))
    pieces: Dict[str, str] = {}
    for band in bands:
        used = [p for p in BAND_PIECES[band] if use.get(p, 0) > 0]
        if not used:
            report["skipped"].append(f"{band}: kit {kit} plays no {band}-band piece")
            continue
        pieces[band] = max(used, key=lambda p: (use[p], -BAND_PIECES[band].index(p)))
    report["pieces"] = dict(pieces)
    if not pieces:
        return "", report
    # the tune's hits per bar and band, as grid slots
    g = GRID_PER_BEAT
    have: Dict[Tuple[int, str], Set[int]] = {}
    for e in evs:
        slot = int(round(e.start_beat * g))
        bar = _bar_of(bar_beats, e.start_beat)
        for band in _band_of_piece(e.drum or ""):
            have.setdefault((bar, band), set()).add(slot)
    flux = band_flux(drum_stem, sr) if drum_flux is None else drum_flux
    center = _frame_center_sec(sr)
    want: Dict[Tuple[int, str], Dict[int, float]] = {}
    # each band's flux against its own 99th percentile, the peak of +-1 frame:
    # a hit counts in a band only where that band is at least BAND_DOMINANCE
    # of the strongest band (a hat leaks into the mid band, a kick too)
    p99 = np.maximum(np.percentile(flux, 99, axis=1), 1e-12)
    rel = flux / p99[:, None]
    rel = np.maximum(rel, np.maximum(np.roll(rel, 1, axis=1), np.roll(rel, -1, axis=1)))
    for band in pieces:
        b = BAND_NAMES.index(band)
        idx, strength = pick_onsets(flux[b])
        for i, s in zip(idx, strength):
            if rel[b, i] < BAND_DOMINANCE * float(rel[:, i].max()):
                continue
            t = i * FEATURE_HOP_SEC + center + lag_sec
            if t < 0:
                continue
            beat = sec_to_beat(result, t)
            slot = int(round(beat * g))
            bar = _bar_of(bar_beats, slot / g)
            if bar < 0 or bar >= len(bar_beats) - 1:
                continue
            d = want.setdefault((bar, band), {})
            d[slot] = max(d.get(slot, 0.0), float(s))
    adds: Dict[int, Dict[int, List[Tuple[str, float]]]] = {}
    for (bar, band), slots in sorted(want.items()):
        got = have.get((bar, band), set())
        if len(slots) < FILL_MIN_HITS or len(got) > FILL_RATIO * len(slots):
            continue
        piece = pieces[band]
        vmed = float(np.median(vel[piece])) if vel.get(piece) else 0.7
        for slot, s in sorted(slots.items()):
            if slot in got:
                continue
            v = round(min(1.0, max(0.2, vmed * (0.5 + s))), 2)
            adds.setdefault(bar, {}).setdefault(slot, []).append((piece, v))
            report["hits"] += 1
        report["bars"].setdefault(band, []).append(bar + 1)
    report["fill_bars"] = sorted(adds)
    lines: List[str] = []
    for bar in sorted(adds):
        if only_bars is not None and bar not in only_bars:
            continue
        start = Fraction(float(bar_beats[bar])).limit_denominator(96)
        name = _unique_name(f"rp_drums_b{bar + 1}", taken)
        body: List[str] = []
        cursor = start * g
        for slot in sorted(adds[bar]):
            if slot < cursor:
                continue
            if slot > cursor:
                body.append(f"  rest : {_fmt_frac(Fraction(slot - cursor, 1) / g)}")
            hits = adds[bar][slot]
            names = sorted({p for p, _ in hits})
            v = max(vv for _, vv in hits)
            what = names[0] if len(names) == 1 else "[" + ", ".join(names) + "]"
            body.append(f"  hit {what} : {_fmt_frac(Fraction(1, g))} @ {v}")
            cursor = Fraction(slot + 1)
        if not body:
            continue
        lines.append(f"pattern {name} {{")
        lines.extend(body)
        lines.append("}")
        lines.append(f"play {kit} {name} at {_fmt_beat(float(start))}")
    return "\n".join(lines), report


# ---------------------------------------------------------------- 3. missing sustained parts

def _bar_spectra(x: np.ndarray, sr: int, edges_sec: np.ndarray, n_fft: int = 8192
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """(bars, bins) mean power spectrum per [edges[i], edges[i+1]) and the bin freqs."""
    hop = n_fft // 2
    x = np.asarray(x)
    if len(x) < n_fft:
        x = np.pad(x, (0, n_fft - len(x)))
    n_frames = 1 + (len(x) - n_fft) // hop
    window = np.hanning(n_fft)
    offsets = np.arange(n_fft)
    nb = len(edges_sec) - 1
    acc = np.zeros((nb, n_fft // 2 + 1))
    cnt = np.zeros(nb)
    centers = (np.arange(n_frames) * hop + n_fft / 2) / sr
    bar_idx = np.searchsorted(edges_sec, centers, side="right") - 1
    for s in range(0, n_frames, 128):
        sl = slice(s, min(n_frames, s + 128))
        bi = bar_idx[sl]
        ok = (bi >= 0) & (bi < nb)
        if not ok.any():
            continue
        starts = (np.arange(sl.start, sl.stop) * hop)[ok]
        p = np.abs(np.fft.rfft(x[starts[:, None] + offsets] * window, axis=1)) ** 2
        np.add.at(acc, bi[ok], p)
        np.add.at(cnt, bi[ok], 1)
    return acc / np.maximum(cnt, 1)[:, None], np.fft.rfftfreq(n_fft, 1.0 / sr)


def _chroma(spec: np.ndarray, freqs: np.ndarray, lo: float = 30.0, hi: float = 5000.0) -> np.ndarray:
    """(rows, 12) chroma of power spectra rows: the amplitude of each
    spectral peak (local maximum), folded to its nearest pitch class. Peaks
    only: a low note's window leakage spills into the neighbouring
    semitones by an amount that depends on the pitch, so whole-spectrum
    chroma of a line and of the same line transposed do not match."""
    peak = np.zeros(spec.shape, dtype=bool)
    peak[:, 1:-1] = (spec[:, 1:-1] >= spec[:, :-2]) & (spec[:, 1:-1] >= spec[:, 2:])
    spec = np.where(peak, spec, 0.0)
    band = (freqs >= lo) & (freqs <= hi)
    pcs = (np.round(12.0 * np.log2(freqs[band] / 440.0)).astype(int) + 9) % 12
    fold = np.zeros((int(band.sum()), 12))
    fold[np.arange(len(pcs)), pcs] = 1.0
    return np.sqrt(spec[:, band]) @ fold


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    den = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 1e-12 else 0.0


def instrument_roles(result: SemanticResult) -> Dict[str, str]:
    """{pitched instrument: "bass" | "other"} by median MIDI pitch."""
    roles: Dict[str, str] = {}
    per: Dict[str, List[float]] = {}
    for e in _events(result):
        if e.freq_hz is not None and e.instrument:
            per.setdefault(e.instrument, []).append(_ev_midi(e))
    for name in sorted(per):
        roles[name] = "bass" if float(np.median(per[name])) < BASS_MAX_MIDI else "other"
    return roles


def _activity(result: SemanticResult, bar_secs: np.ndarray) -> Dict[str, np.ndarray]:
    """{pitched instrument: sounding share of each bar}."""
    nb = len(bar_secs) - 1
    out: Dict[str, List[Tuple[float, float]]] = {}
    for e in _events(result):
        if e.freq_hz is None or not e.instrument:
            continue
        s, d = _ev_sec(result, e)
        out.setdefault(e.instrument, []).append((s, s + d))
    act: Dict[str, np.ndarray] = {}
    for name, iv in sorted(out.items()):
        iv.sort()
        merged: List[List[float]] = []
        for a, b in iv:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        share = np.zeros(nb)
        for a, b in merged:
            i0 = max(0, int(np.searchsorted(bar_secs, a, side="right")) - 1)
            i = i0
            while i < nb and bar_secs[i] < b:
                share[i] += max(0.0, min(b, bar_secs[i + 1]) - max(a, bar_secs[i]))
                i += 1
        act[name] = share / np.maximum(np.diff(bar_secs), 1e-9)
    return act


def _phrase_chroma(evs: List[NoteEvent]) -> np.ndarray:
    c = np.zeros(12)
    for e in evs:
        c[int(round(_ev_midi(e))) % 12] += max(float(e.duration_beats), 1e-3)
    return c


_NAMES = ("C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B")


def _pitch_name(midi: int) -> str:
    return f"{_NAMES[midi % 12]}{midi // 12 - 1}"


def _phrase_patterns(evs: List[NoteEvent], bar_start: float, bar_len: float, base: str,
                     taken: Set[str], transpose: int = 0) -> List[Tuple[str, str]]:
    """[(name, pattern text)]: one pattern per monophonic voice of the
    events (beats relative to the bar start, clipped to the bar), moved
    by `transpose` semitones."""
    q = 48
    notes = []
    for e in sorted(evs, key=lambda e: (e.start_beat, _ev_midi(e))):
        st = Fraction(e.start_beat - bar_start).limit_denominator(q)
        en = min(Fraction(e.start_beat + e.duration_beats - bar_start).limit_denominator(q),
                 Fraction(bar_len).limit_denominator(q))
        if st < 0 or en <= st:
            continue
        m = int(round(_ev_midi(e))) + transpose
        if not 0 <= m <= 127 or m < 12:
            continue
        notes.append((st, en, m, round(min(1.0, max(0.05, float(e.velocity))), 2)))
    voices: List[List[Tuple[Fraction, Fraction, int, float]]] = []
    for n in notes:
        for v in voices:
            if v[-1][1] <= n[0]:
                v.append(n)
                break
        else:
            voices.append([n])
    out = []
    for v in voices:
        name = _unique_name(base, taken)
        body, cursor = [], Fraction(0)
        for st, en, m, vel in v:
            if st > cursor:
                body.append(f"  rest : {_fmt_frac(st - cursor)}")
            body.append(f"  note {_pitch_name(m)} : {_fmt_frac(en - st)} @ {vel}")
            cursor = en
        if cursor < Fraction(bar_len).limit_denominator(q):
            body.append(f"  rest : {_fmt_frac(Fraction(bar_len).limit_denominator(q) - cursor)}")
        out.append((name, "\n".join([f"pattern {name} {{"] + body + ["}"])))
    return out


def _chroma_corr_matrix(chroma: np.ndarray) -> np.ndarray:
    """(bars, bars) Pearson correlation of the bars' chroma rows."""
    return _shifted_corr(chroma, 0)


def _shifted_corr(chroma: np.ndarray, t: int) -> np.ndarray:
    """(bars, bars): [g, s] = Pearson correlation of bar g's chroma with
    bar s's chroma moved up t semitones."""
    c = chroma - chroma.mean(axis=1, keepdims=True)
    n = np.sqrt((c * c).sum(axis=1))
    n = np.where(n > 1e-12, n, np.inf)
    return (c @ np.roll(c, t, axis=1).T) / np.outer(n, n)


def chord_pitches(chroma: np.ndarray, center_midi: float, n_max: int) -> List[int]:
    """MIDI pitches of the strongest pitch classes of a chroma row (at
    least CHORD_PC_SHARE of the strongest, at most n_max), each placed in
    the octave nearest center_midi. [] for a flat or empty row."""
    c = np.asarray(chroma, dtype=float)
    if c.max() <= 1e-12 or c.max() < CHORD_PEAK_RATIO * c.mean():
        return []
    order = [int(p) for p in np.argsort(-c, kind="stable") if c[p] >= CHORD_PC_SHARE * c.max()]
    out = []
    for pc in order[:n_max]:
        m = pc + 12 * int(round((center_midi - pc) / 12.0))
        out.append(min(108, max(24, m)))
    return sorted(out)


def _chord_patterns(pitches: Sequence[int], bar_len: float, velocity: float, base: str,
                    taken: Set[str]) -> List[Tuple[str, str]]:
    """[(name, pattern text)]: one sustained note per pitch, a whole bar long."""
    dur = _fmt_frac(Fraction(bar_len).limit_denominator(48))
    out = []
    for m in pitches:
        name = _unique_name(base, taken)
        out.append((name, f"pattern {name} {{\n  note {_pitch_name(m)} : {dur} @ {velocity}\n}}"))
    return out


def missing_parts(result: SemanticResult, stems: Dict[str, np.ndarray], sr: int, lag_sec: float,
                  bar_beats: np.ndarray, bar_secs: np.ndarray, taken: Set[str],
                  only_bars: Optional[Set[int]] = None, search: bool = True,
                  fill: str = "copy") -> Tuple[Dict[str, str], List[dict]]:
    """({instrument: .tune lines that fill the gaps}, [gap reports]). A gap
    is a run of bars where the role's stem (bass / other) is active and no
    tune instrument of that role sounds.

    A gap bar is filled from a source bar of the same length: first the
    last bar the role played in the LOOKBACK_BARS before the gap (repeated
    while the stem's chroma still matches it), then, with `search`, the
    bar anywhere in the song whose stem chroma matches the gap bar's best,
    among bars a role instrument fills for at least FULL_BAR_ACTIVE of the
    bar: as it is if one matches, else moved by up to MAX_TRANSPOSE
    semitones. All need the stem chroma correlation STEM_REPEAT_CORR and
    the source phrase's pitch classes PHRASE_CHROMA_CORR against the gap
    bar. fill="copy" writes these copies; fill="chord" writes only the gap
    bars no copy fills, each as a sustained chord of the gap bar's
    strongest stem pitch classes (CHORD_NOTES per role), played by the
    role instrument that played last before the gap (else the role's
    busiest), in its median register and velocity.

    Each gap report maps its filled bars to their source bars (1-based,
    "sources"), lists transposed sources ("transpose", semitones) and the
    chord bars of fill="chord" ("chords", pitch names). Only bars
    (0-based) in `only_bars` are written when given."""
    if fill not in ("copy", "chord"):
        raise ValueError(f"fill must be 'copy' or 'chord', not {fill!r}")
    roles = instrument_roles(result)
    act = _activity(result, bar_secs)
    nb = len(bar_secs) - 1
    lines: Dict[str, List[str]] = {}
    gaps: List[dict] = []
    evs = [e for e in _events(result) if e.freq_hz is not None]
    blen = np.diff(bar_beats[: nb + 1])
    phrase_cache: Dict[Tuple[str, int], Tuple[List[NoteEvent], np.ndarray]] = {}
    inst_midi: Dict[str, float] = {}
    inst_vel: Dict[str, float] = {}
    for name in roles:
        own = [e for e in evs if e.instrument == name]
        inst_midi[name] = float(np.median([_ev_midi(e) for e in own]))
        inst_vel[name] = round(min(1.0, max(0.05, float(np.median([float(e.velocity) for e in own])))), 2)

    def phrase_of(inst: str, src: int) -> Tuple[List[NoteEvent], np.ndarray]:
        if (inst, src) not in phrase_cache:
            ph = [e for e in evs if e.instrument == inst
                  and bar_beats[src] - 1e-9 <= e.start_beat < bar_beats[src + 1] - 1e-9]
            phrase_cache[(inst, src)] = (ph, _phrase_chroma(ph))
        return phrase_cache[(inst, src)]

    # a plan entry per gap bar: (instrument, source key); the key is
    # ("bar", source bar, semitones) for a copy, ("chord", pitches, bar length)
    pattern_names: Dict[Tuple[str, tuple], List[str]] = {}

    def emit(inst: str, key: tuple, start: int, k: int) -> None:
        out = lines.setdefault(inst, [])
        if (inst, key) not in pattern_names:
            if key[0] == "bar":
                _, src, t = key
                ph, _ = phrase_of(inst, src)
                tag = f"_t{'m' if t < 0 else 'p'}{abs(t)}" if t else ""
                pats = _phrase_patterns(ph, float(bar_beats[src]), float(blen[src]),
                                        f"rp_{inst}_b{src + 1}{tag}", taken, transpose=t)
            else:
                _, pitches, length = key
                pats = _chord_patterns(pitches, length, inst_vel[inst],
                                       f"rp_{inst}_ch_b{start + 1}", taken)
            pattern_names[(inst, key)] = [n for n, _ in pats]
            out.extend(t for _, t in pats)
        for name in pattern_names[(inst, key)]:
            rep = f" repeat {k}" if k > 1 else ""
            out.append(f"play {inst} {name} at {_fmt_beat(float(bar_beats[start]))}{rep}")

    for role in ("bass", "other"):
        if role not in stems:
            continue
        members = [n for n, r in roles.items() if r == role]
        spec, freqs = _bar_spectra(stems[role], sr, bar_secs - lag_sec)
        db = 10.0 * np.log10(spec.sum(axis=1) + 1e-20)
        ref_db = float(np.percentile(db, 90))
        stem_on = (db >= ref_db - STEM_ACTIVE_DB) & (db > -100.0)
        lo, hi = (30.0, 1000.0) if role == "bass" else (55.0, 5000.0)
        chroma = _chroma(spec, freqs, lo, hi)
        playing = np.zeros(nb, dtype=bool)
        lead = np.full(nb, "", dtype=object)       # the role instrument filling each bar most
        lead_share = np.zeros(nb)
        for n in sorted(members):
            a = act[n][:nb]
            playing |= a >= INSTRUMENT_ACTIVE
            better = a > lead_share
            lead[better] = n
            lead_share = np.maximum(lead_share, a)
        busiest = max(sorted(members), key=lambda n: float(act[n].sum())) if members else None
        shifts = [0] + [t for d in range(1, MAX_TRANSPOSE + 1) for t in (d, -d) if -6 < t <= 6]
        corrs: Dict[int, np.ndarray] = {}

        def corr_t(t: int) -> np.ndarray:
            if t not in corrs:
                corrs[t] = _shifted_corr(chroma, t)
            return corrs[t]

        corr = corr_t(0)
        # source bars for the search: a role instrument fills most of the bar
        full = [b for b in range(nb) if lead_share[b] >= FULL_BAR_ACTIVE and phrase_of(lead[b], b)[0]]
        bar = 0
        while bar < nb:
            if not (stem_on[bar] and not playing[bar]):
                bar += 1
                continue
            end = bar
            while end + 1 < nb and stem_on[end + 1] and not playing[end + 1]:
                end += 1
            gap: dict = {"role": role, "bars": [bar + 1, end + 1], "instrument": None,
                         "extended_bars": 0, "reason": "", "sources": {}}
            gaps.append(gap)
            plan: Dict[int, Tuple[str, tuple]] = {}
            # 1. repeat the role's instrument that played last before the gap
            last: Optional[Tuple[int, str]] = None
            for src in range(bar - 1, max(-1, bar - 1 - LOOKBACK_BARS), -1):
                cands = [n for n in members if act[n][src] >= INSTRUMENT_ACTIVE]
                if cands:
                    last = (src, max(sorted(cands), key=lambda n: act[n][src]))
                    break
            if last is not None:
                src, inst = last
                phrase, pc = phrase_of(inst, src)
                for gb in range(bar, min(end + 1, bar + MAX_EXTEND_BARS)):
                    if (not phrase or abs(float(blen[gb] - blen[src])) > 1e-6
                            or corr[gb, src] < STEM_REPEAT_CORR
                            or _pearson(pc, chroma[gb]) < PHRASE_CHROMA_CORR):
                        break
                    plan[gb] = (inst, ("bar", src, 0))
            # 2. the best matching full bar anywhere in the song, as it is
            # if one matches, else the nearest transposition that does
            if search:
                for gb in range(bar, end + 1):
                    if gb in plan:
                        continue
                    for t in shifts:
                        c = corr_t(t)
                        ok = [s for s in full if abs(float(blen[gb] - blen[s])) <= 1e-6
                              and c[gb, s] >= STEM_REPEAT_CORR
                              and _pearson(np.roll(phrase_of(lead[s], s)[1], t),
                                           chroma[gb]) >= PHRASE_CHROMA_CORR]
                        if ok:
                            s = max(ok, key=lambda s: (round(float(c[gb, s]), 6), -abs(s - gb), -s))
                            plan[gb] = (str(lead[s]), ("bar", s, t))
                            break
            copies = dict(plan)
            # 3. chord fallback (fill="chord"): the bars no copy fills
            chord_inst = last[1] if last else busiest
            if fill == "chord" and chord_inst is not None:
                for gb in range(bar, end + 1):
                    if gb in plan:
                        continue
                    pitches = chord_pitches(chroma[gb], inst_midi[chord_inst], CHORD_NOTES[role])
                    if pitches:
                        plan[gb] = (chord_inst, ("chord", tuple(pitches), float(blen[gb])))
            if not plan:
                gap["instrument"] = last[1] if last else None
                gap["reason"] = (f"no {role} instrument in the {LOOKBACK_BARS} bars before and no "
                                 "matching bar elsewhere" if last is None
                                 else "stem chroma matches no source bar")
                bar = end + 1
                continue
            insts = sorted({i for i, _ in plan.values()})
            gap["instrument"] = insts[0] if len(insts) == 1 else insts
            gap["extended_bars"] = len(copies)
            gap["sources"] = {str(gb + 1): key[1] + 1 for gb, (_, key) in sorted(copies.items())}
            moved = {str(gb + 1): key[2] for gb, (_, key) in sorted(copies.items()) if key[2]}
            if moved:
                gap["transpose"] = moved
            chords = {str(gb + 1): [_pitch_name(m) for m in key[1]]
                      for gb, (_, key) in sorted(plan.items()) if key[0] == "chord"}
            if chords:
                gap["chords"] = chords
            gap["reason"] = ("filled from matching bars" if copies
                             else "stem chroma matches no source bar")
            write = plan if fill == "copy" else {gb: v for gb, v in plan.items() if gb not in copies}
            # one play per run of gap bars with the same source
            run: Optional[List] = None                 # [inst, key, first bar, count]
            for gb in sorted(write):
                if only_bars is not None and gb not in only_bars:
                    continue
                inst, key = write[gb]
                if run and run[0] == inst and run[1] == key and run[2] + run[3] == gb:
                    run[3] += 1
                    continue
                if run:
                    emit(*run)
                run = [inst, key, gb, 1]
            if run:
                emit(*run)
            bar = end + 1
    return {k: "\n".join(v) for k, v in lines.items() if v}, gaps


# ---------------------------------------------------------------- 4. waveform choice

def waveform_profile(waveform: str) -> np.ndarray:
    """Harmonics 2..HARMONICS of one waveform cycle, dB against the
    fundamental, floored at HARMONIC_FLOOR_DB."""
    n = 4096
    phase = np.arange(n) / n
    x = ref.waveform_sample(waveform, phase, idx=np.arange(n), raw=phase, t=np.zeros(n))
    mag = np.abs(np.fft.rfft(x))
    h = mag[1: HARMONICS + 1]
    db = 20.0 * np.log10(np.maximum(h[1:], 1e-12) / max(float(h[0]), 1e-12))
    return np.maximum(db, HARMONIC_FLOOR_DB)


def note_harmonics(x: np.ndarray, sr: int, start_sec: float, dur_sec: float, f0: float
                   ) -> Optional[Tuple[np.ndarray, float]]:
    """(dB of harmonics 2..HARMONICS against the fundamental, NaN above
    HARMONIC_MAX_HZ; harmonic share of the energy) of one note in x, or
    None when the note is too short or out of range."""
    t0 = start_sec + 0.03
    length = min(dur_sec - 0.05, 0.4)
    if length < 0.08 or f0 <= 20.0 or 2 * f0 >= sr / 2 or t0 < 0:
        return None
    i0, i1 = int(t0 * sr), int((t0 + length) * sr)
    if i1 > len(x):
        return None
    seg = np.asarray(x[i0:i1], dtype=np.float64) * np.hanning(i1 - i0)
    n_fft = 16384
    while n_fft < len(seg):
        n_fft *= 2
    spec = np.abs(np.fft.rfft(seg, n_fft))
    df = sr / n_fft
    power = spec ** 2
    amps = np.full(HARMONICS, np.nan)
    harm_e = 0.0
    for k in range(1, HARMONICS + 1):
        fk = k * f0
        if fk >= min(HARMONIC_MAX_HZ, sr / 2 - 1):
            continue
        a, b = int(fk * 0.975 / df), int(math.ceil(fk * 1.025 / df)) + 1
        amps[k - 1] = float(spec[a:b].max())
        c, d = int(fk * 0.985 / df), int(math.ceil(fk * 1.015 / df)) + 1
        harm_e += float(power[c:d].sum())
    lo, hi = int(0.75 * f0 / df), min(len(power), int(8.5 * f0 / df) + 1)
    total = float(power[lo:hi].sum())
    if not np.isfinite(amps[0]) or amps[0] <= 1e-9 or total <= 0:
        return None
    db = 20.0 * np.log10(np.maximum(amps[1:], 1e-12) / amps[0])
    return np.maximum(db, HARMONIC_FLOOR_DB), harm_e / total


def stem_profile(x: np.ndarray, sr: int, notes: Sequence[Tuple[float, float, float]]
                 ) -> Tuple[Optional[np.ndarray], int, int]:
    """(median harmonic profile of the clean notes or None, clean notes,
    measured notes). notes: (start sec in x, duration sec, f0 Hz)."""
    rows = []
    measured = 0
    for s, d, f0 in notes:
        r = note_harmonics(x, sr, s, d, f0)
        if r is None:
            continue
        measured += 1
        if r[1] >= CLEAN_HARMONICITY:
            rows.append(r[0])
    if len(rows) < MIN_CLEAN_NOTES:
        return None, len(rows), measured
    arr = np.array(rows)
    prof = np.full(HARMONICS - 1, np.nan)
    for k in range(HARMONICS - 1):
        col = arr[:, k][np.isfinite(arr[:, k])]
        if len(col) >= MIN_CLEAN_NOTES // 2:
            prof[k] = float(np.median(col))
    return prof, len(rows), measured


def profile_distance(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return float("inf")
    return float(np.mean(np.abs(a[ok] - b[ok])))


def pick_waveform(stem_prof: np.ndarray, candidates: Sequence[str] = WAVEFORM_CANDIDATES
                  ) -> List[Tuple[str, float]]:
    """[(waveform, distance)] sorted, closest first."""
    out = [(w, profile_distance(stem_prof, waveform_profile(w))) for w in candidates]
    return sorted(out, key=lambda t: (t[1], t[0]))


def _solo_notes(result: SemanticResult, inst: str, peers: Sequence[str], lag_sec: float
                ) -> List[Tuple[float, float, float]]:
    """(start sec in reference time, dur, f0) of inst's notes that no peer overlaps."""
    mine, other = [], []
    for e in _events(result):
        if e.freq_hz is None:
            continue
        s, d = _ev_sec(result, e)
        if e.instrument == inst:
            if d >= 0.13:
                mine.append((s, d, float(e.freq_hz)))
        elif e.instrument in peers:
            other.append((s, s + d))
    other.sort()
    starts = [a for a, _ in other]
    ends_max = []
    m = -1e18
    for _, b in other:
        m = max(m, b)
        ends_max.append(m)
    solo = []
    for s, d, f0 in sorted(mine):
        j = bisect.bisect_left(starts, s + d)       # peers starting before our end
        if j > 0 and ends_max[j - 1] > s:
            # some earlier-starting peer may still overlap: check precisely
            if any(b > s for a, b in other[:j] if a < s + d):
                continue
        solo.append((s - lag_sec, d, f0))
    if len(solo) > MAX_PROFILE_NOTES:
        step = len(solo) / MAX_PROFILE_NOTES
        solo = [solo[int(i * step)] for i in range(MAX_PROFILE_NOTES)]
    return solo


def waveform_candidates(result: SemanticResult, stems: Dict[str, np.ndarray], sr: int,
                        lag_sec: float) -> List[dict]:
    """[{"instrument", "current", "best", "gain_db", "distances", "clean", "measured"}]
    for each pitched instrument with a clean stem profile."""
    roles = instrument_roles(result)
    infos = result.instrument_info or {}
    out = []
    for inst in sorted(roles):
        role = roles[inst]
        cur = infos[inst].waveform if inst in infos else None
        if role not in stems or cur not in WAVEFORM_CANDIDATES:
            continue
        peers = [n for n, r in roles.items() if r == role and n != inst]
        notes = _solo_notes(result, inst, peers, lag_sec)
        prof, clean, measured = stem_profile(stems[role], sr, notes)
        rec = {"instrument": inst, "current": cur, "best": None, "gain_db": 0.0,
               "clean": clean, "measured": measured, "distances": {}}
        out.append(rec)
        if prof is None:
            continue
        ranked = pick_waveform(prof)
        dist = dict(ranked)
        rec["distances"] = {w: round(d, 2) for w, d in ranked}
        rec["profile_db"] = [None if not np.isfinite(v) else round(float(v), 1) for v in prof]
        rec["best"] = ranked[0][0]
        rec["gain_db"] = round(dist[cur] - ranked[0][1], 2)
    return out


def set_waveform(tune_text: str, inst: str, waveform: str) -> str:
    """The tune with instrument `inst`'s waveform replaced."""
    pat = re.compile(r"^(\s*instrument\s+" + re.escape(inst) + r"\s*=\s*)([A-Za-z_]\w*)", re.M)
    return pat.sub(lambda m: m.group(1) + waveform, tune_text, count=1)


_PITCH_NAMES = ("C", "Cs", "D", "Ds", "E", "F", "Fs", "G", "Gs", "A", "As", "B")
_PROGRAM_PROFILES: Dict[Tuple[int, int], Optional[np.ndarray]] = {}


def program_profile(program: int, midi: int) -> Optional[np.ndarray]:
    """Harmonic profile (as note_harmonics) of one 2 s note of GM program
    `program` at `midi`, rendered through the default SoundFont; None
    when the note gives no clean reading. Cached per (program, midi)."""
    key = (int(program), int(midi))
    if key not in _PROGRAM_PROFILES:
        from sf2_render import render_sf2
        name = f"{_PITCH_NAMES[key[1] % 12]}{key[1] // 12 - 1}"
        text = (f"tempo 60\ntime 4/4\ninstrument p = sine program {key[0]}\n"
                f"pattern t {{\n  note {name} : 2 @ 0.7\n  rest : 2\n}}\nplay p t at bar 1\n")
        y = np.asarray(render_sf2(analyze_text(text)), dtype=np.float64)
        y = y.mean(axis=1) if y.ndim == 2 else y
        r = note_harmonics(y, ref.SAMPLE_RATE, 0.0, 2.0, 440.0 * 2.0 ** ((key[1] - 69) / 12.0))
        _PROGRAM_PROFILES[key] = r[0] if r is not None else None
    return _PROGRAM_PROFILES[key]


def program_candidates(result: SemanticResult, stems: Dict[str, np.ndarray], sr: int,
                       lag_sec: float) -> List[dict]:
    """[{"instrument", "current", "ranked", "gain_db", "distances", "clean",
    "measured"}] for each pitched instrument with a GM program and a clean
    stem profile; ranked: candidate programs closest first, the current
    one left out."""
    roles = instrument_roles(result)
    infos = result.instrument_info or {}
    out = []
    for inst in sorted(roles):
        role = roles[inst]
        cur = infos[inst].program if inst in infos else None
        if role not in stems or cur is None:
            continue
        peers = [n for n, r in roles.items() if r == role and n != inst]
        notes = _solo_notes(result, inst, peers, lag_sec)
        prof, clean, measured = stem_profile(stems[role], sr, notes)
        rec = {"instrument": inst, "current": cur, "ranked": [], "gain_db": 0.0,
               "clean": clean, "measured": measured, "distances": {}}
        out.append(rec)
        if prof is None:
            continue
        midi = int(round(float(np.median([69.0 + 12.0 * math.log2(f0 / 440.0)
                                          for _, _, f0 in notes]))))
        dist = {}
        for p in sorted(set(PROGRAM_CANDIDATES[role]) | {cur}):
            pp = program_profile(p, midi)
            if pp is not None:
                dist[p] = profile_distance(prof, pp)
        rec["distances"] = {p: round(d, 2) for p, d in sorted(dist.items())}
        if cur not in dist:
            continue
        ranked = sorted((d, p) for p, d in dist.items() if p != cur and d < dist[cur])
        rec["ranked"] = [p for _, p in ranked]
        if ranked:
            rec["gain_db"] = round(dist[cur] - ranked[0][0], 2)
    return out


def set_program(tune_text: str, inst: str, program: int) -> str:
    """The tune with instrument `inst`'s GM program replaced (or added)."""
    pat = re.compile(r"^(\s*instrument\s+" + re.escape(inst) + r"\s*=)([^\n#]*)(#?)", re.M)

    def sub(m):
        body, n = re.subn(r"\bprogram\s+\d+", f"program {int(program)}", m.group(2), count=1)
        if not n:
            body = body.rstrip() + f" program {int(program)}" + (" " if m.group(3) else "")
        return m.group(1) + body + m.group(3)
    return pat.sub(sub, tune_text, count=1)


# ---------------------------------------------------------------- per-bar selection

def frame_features(x: np.ndarray, sr: int) -> dict:
    """The scorer's frame features of x: smoothed onset envelope and
    loudness (dB) as audio_compare smooths them, and the chroma cumsum."""
    f = _music_features(np.asarray(x, dtype=np.float64), sr)
    return {"onset": _smooth(f["onset"], ONSET_SMOOTH_FRAMES),
            "loudness": _smooth(f["loudness_db"], LOUDNESS_SMOOTH_FRAMES),
            "chroma_csum": f["chroma_csum"]}


def _z(v: np.ndarray) -> np.ndarray:
    sd = float(v.std())
    return (v - v.mean()) / sd if sd > 1e-12 else np.zeros_like(v)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    den = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b / den) if den > 1e-12 else 0.0


def bar_gains(base: dict, cand: dict, refer: dict, bar_secs: np.ndarray, lag_frames: int,
              bars: Sequence[int], onset_weight: float = 0.5) -> Dict[int, float]:
    """{bar: local gain of cand over base} for the given 0-based bars.

    Features come from frame_features. Per bar, each term is the change
    of that bar's share of the whole-song correlation with the reference
    (mean of z(reference) x z(render) over the bar's frames) for onset and
    loudness, and the change of the cosine between the bar's summed chroma
    and the reference's. Each term is divided by its spread over the bars,
    then they are summed with the weights of S (chroma 1, loudness 0.5)
    and onset_weight for onset. The reference frame of render frame i is
    i - lag_frames."""
    hop = FEATURE_HOP_SEC
    out: Dict[int, float] = {}
    if not bars:
        return out
    terms = {"onset": 0.0, "loudness": 0.0}
    rows: List[Tuple[int, float, float, float]] = []
    z = {k: (_z(refer[k]), _z(base[k]), _z(cand[k])) for k in terms}
    n_ren = min(len(base["onset"]), len(cand["onset"]))
    n_ref = len(refer["onset"])
    for b in bars:
        i0 = max(0, int(round(bar_secs[b] / hop)))
        i1 = min(n_ren, int(round(bar_secs[b + 1] / hop)))
        j0, j1 = i0 - lag_frames, i1 - lag_frames
        if j0 < 0:
            i0, j0 = i0 - j0, 0
        if j1 > n_ref:
            i1, j1 = i1 - (j1 - n_ref), n_ref
        if i1 - i0 < 2:
            rows.append((b, 0.0, 0.0, 0.0))
            continue
        d = []
        for k in ("onset", "loudness"):
            zr, zb, zc = z[k]
            d.append(float((zr[j0:j1] * (zc[i0:i1] - zb[i0:i1])).mean()))
        cr = refer["chroma_csum"][j1] - refer["chroma_csum"][j0]
        cb = base["chroma_csum"][i1] - base["chroma_csum"][i0]
        cc = cand["chroma_csum"][i1] - cand["chroma_csum"][i0]
        rows.append((b, d[0], d[1], _cos(cc, cr) - _cos(cb, cr)))
    arr = np.array([r[1:] for r in rows])
    scale = np.array([max(float(np.abs(arr[:, k]).mean()), 1e-12) for k in range(3)])
    w = np.array([onset_weight, 0.5, 1.0])
    for (b, *_), v in zip(rows, arr):
        out[b] = float((v / scale * w).sum())
    return out


def splice(base: np.ndarray, cand: np.ndarray, sr: int, bar_secs: np.ndarray,
           bars: Sequence[int]) -> np.ndarray:
    """base with cand's audio in the given bars (each plus SPLICE_TAIL_SEC
    of the next bar for decays), cross-faded over SPLICE_FADE_SEC."""
    n = max(len(base), len(cand))
    a = np.pad(np.asarray(base, dtype=np.float64), (0, n - len(base)))
    c = np.pad(np.asarray(cand, dtype=np.float64), (0, n - len(cand)))
    mask = np.zeros(n)
    last = len(bar_secs) - 1
    for b in bars:
        s0 = int(round(bar_secs[b] * sr))
        end = min(bar_secs[b + 1] + SPLICE_TAIL_SEC, bar_secs[min(b + 2, last)])
        mask[max(0, s0): max(0, int(round(end * sr)))] = 1.0
    f = max(1, int(round(SPLICE_FADE_SEC * sr)))
    cs = np.concatenate([[0.0], np.cumsum(np.pad(mask, (f // 2, f - 1 - f // 2), mode="edge"))])
    mask = (cs[f:] - cs[:-f]) / f
    return a * (1.0 - mask) + c * mask


def gate(s: float, onset: float, best_s: float, best_onset: float, s_input: float,
         objective: str = DEFAULT_OBJECTIVE) -> str:
    """Why a candidate is kept, "" if it is not.

    One price and one tolerance for both objectives: onset is worth
    TRADE_WEIGHT units of S, so J = S + TRADE_WEIGHT x onset must rise by
    more than MIN_S_GAIN, onset may fall by at most ONSET_MAX_DROP, and S
    never ends below the input's S. On top of that, "s" (objective "s" or
    "s_onset") needs S itself to rise by more than MIN_S_GAIN: an S gain
    pays for the onset it costs at the J price. "trade" (objective
    "s_onset" only) lets an onset gain pay for an S loss of at most
    S_TRADE_EPS."""
    if onset < best_onset - ONSET_MAX_DROP or s < s_input:
        return ""
    if (s - best_s) + TRADE_WEIGHT * (onset - best_onset) <= MIN_S_GAIN:
        return ""
    if s > best_s + MIN_S_GAIN:
        return "s"
    if objective == "s_onset" and s >= best_s - S_TRADE_EPS:
        return "trade"
    return ""


def _rank_value(m: dict) -> float:
    """J = S + TRADE_WEIGHT x onset: the gate's price, under both objectives."""
    return s_value(m) + TRADE_WEIGHT * float(m["onset_correlation"])


def select_bars_subset(reference: np.ndarray, sr: int, ref_feats: dict, pre_audio: np.ndarray,
                       pre_m: dict, cand_audio: np.ndarray, cand_m: dict, bar_secs: np.ndarray,
                       lag_frames: int, units: List[int], objective: str
                       ) -> Tuple[Optional[List[int]], dict]:
    """(best subset of the candidate's bars or None, report). The bars are
    ranked by bar_gains; the positive ones, and their best half and
    quarter, are scored exactly on splices of the candidate's render into
    the base render. A subset is returned only if its splice beats both the
    base and the candidate (rank_value)."""
    w_on = 0.5 + (TRADE_WEIGHT if objective == "s_onset" else 0.0)
    gains = bar_gains(frame_features(pre_audio, sr), frame_features(cand_audio, sr),
                      ref_feats, bar_secs, lag_frames, units, onset_weight=w_on)
    pos = sorted((b for b in units if gains.get(b, 0.0) > 0.0), key=lambda b: (-gains[b], b))
    info: dict = {"units": len(units), "positive": len(pos), "splices": []}
    subsets: List[List[int]] = []
    for frac in SELECT_FRACTIONS:
        sub = sorted(pos[: max(1, int(math.ceil(frac * len(pos))))]) if pos else []
        if sub and len(sub) < len(units) and sub not in subsets:
            subsets.append(sub)
    floor = max(_rank_value(cand_m), _rank_value(pre_m))
    pick: Optional[Tuple[float, List[int]]] = None
    for sub in subsets:
        m = compute_metrics(reference, splice(pre_audio, cand_audio, sr, bar_secs, sub), sr)
        v = _rank_value(m)
        info["splices"].append({"bars": len(sub), "S": round(s_value(m), 4),
                                "onset": round(float(m["onset_correlation"]), 4)})
        if pick is None or v > pick[0] + 1e-9:
            pick = (v, sub)
    if pick is None or pick[0] <= floor + MIN_S_GAIN:
        return None, info
    return pick[1], info


# ---------------------------------------------------------------- driver

def _append(tune_text: str, title: str, block: str) -> str:
    if not block.strip():
        return tune_text
    sep = "" if tune_text.endswith("\n") else "\n"
    return f"{tune_text}{sep}\n# ---- replica_parts: {title} (generated)\n{block}\n"


def fit_parts(tune_text: str, ref_path: str, stems_dir: Optional[str],
              render_fn: RenderFn, mode: str = "auto", objective: str = DEFAULT_OBJECTIVE,
              select_bars: bool = True) -> Tuple[str, dict]:
    """Diagnose the render of tune_text against the reference and try the
    content fixes (drum gap fill, missing-part fill, waveform choice) one
    candidate at a time, keeping each only if the gate (see gate()) passes
    on the real render.

    render_fn(tune_text) -> path of the rendered WAV; the gate scores what
    it renders, so pass the renderer the result is for. mode: "synth"
    (oscillator renders: waveform choice runs), "sf2" (SoundFont renders:
    no waveform step, the sf2 render ignores the oscillator) or "auto"
    (waveform step runs and stops at the first waveform change that leaves
    the render's metrics unchanged). objective: "s" or "s_onset" (see
    gate()). select_bars: after a multi-bar candidate, rank its bars by
    local gain and try the best subset (one more render at most).
    Returns the new tune text and a JSON-friendly report."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {OBJECTIVES}, not {objective!r}")
    tmp = tempfile.mkdtemp(prefix="replica_parts_")
    try:
        return _fit(tune_text, ref_path, stems_dir, render_fn, tmp, mode, objective, select_bars)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _fit(tune_text: str, ref_path: str, stems_dir: Optional[str], render_fn: RenderFn,
         tmp: str, mode: str, objective: str, select_bars: bool) -> Tuple[str, dict]:
    bgm_path, stems, sr = bgm_reference(ref_path, stems_dir, os.path.join(tmp, "bgm.wav"))
    report: dict = {"reference": "bgm" if stems else "mix", "mode": mode, "objective": objective,
                    "candidates": [], "renders": 0, "splice_evals": 0}
    reference, _ = _load(bgm_path, sr)

    def score(text: str) -> Tuple[dict, np.ndarray]:
        path = render_fn(text)
        report["renders"] += 1
        audio, _ = _load(path, sr)            # render_fn may reuse or delete the file later
        return compare_files(bgm_path, path), audio

    m0, render = score(tune_text)
    s0 = s_value(m0)
    best: dict = {"text": tune_text, "S": s0, "onset": float(m0["onset_correlation"]),
                  "metrics": m0, "audio": render}
    last: dict = {}
    report["before"] = _summary(m0)

    result = analyze_text(tune_text)
    bar_beats, bar_secs = bar_grid(result, max(len(render), len(reference)) / sr)
    ref_flux = band_flux(reference, sr)
    stem_flux = {n: band_flux(x, sr) for n, x in stems.items() if n not in NON_BGM_STEMS}
    diag = diagnose(render, reference, sr, bar_secs, stems, ref_flux=ref_flux, stem_flux=stem_flux)
    del ref_flux
    lag_frames = int(diag["lag_frames"])
    lag_sec = lag_frames * FEATURE_HOP_SEC
    report["diagnosis"] = diag
    report["bars"] = len(bar_secs) - 1
    beat_sec = 60.0 / max(result.tempo_bpm, 1e-6)
    # a lag under an 1/8 beat is attack shape, not a grid offset
    grid_lag = lag_sec if abs(lag_sec) >= beat_sec / 8.0 else 0.0
    report["grid_lag_sec"] = grid_lag
    taken = _pattern_names(tune_text)
    ref_feats: dict = {}

    def attempt(name: str, text: str, detail: dict) -> bool:
        last.clear()
        if text == best["text"]:
            return False
        try:
            analyze_text(text)
        except Exception as e:  # a generated line the language rejects: skip it
            report["candidates"].append({"name": name, "kept": False, "error": str(e), **detail})
            return False
        m, audio = score(text)
        last.update(metrics=m, audio=audio)
        s, onset = s_value(m), float(m["onset_correlation"])
        why = gate(s, onset, best["S"], best["onset"], s0, objective)
        report["candidates"].append({"name": name, "kept": bool(why), "why": why,
                                     **_summary(m), **detail})
        if why:
            best.update(text=text, S=s, onset=onset, metrics=m, audio=audio)
        return bool(why)

    def try_with_selection(name: str, title: str, pre_text: str, units: Sequence[int],
                           build: Callable[[Optional[Set[int]]], str], detail: dict) -> bool:
        """Try every unit (bar) of a fix, then the best-ranked subset of its
        bars if a splice of the renders predicts that it beats both."""
        pre = {"metrics": best["metrics"], "audio": best["audio"]}
        kept = attempt(f"{name}_all", _append(pre_text, title, build(None)), dict(detail))
        if not select_bars or len(units) < 2 or "audio" not in last:
            return kept
        if not ref_feats:
            ref_feats.update(frame_features(reference, sr))
        sub, info = select_bars_subset(reference, sr, ref_feats, pre["audio"], pre["metrics"],
                                       last["audio"], last["metrics"], bar_secs, lag_frames,
                                       list(units), objective)
        report["splice_evals"] += len(info.get("splices", []))
        report.setdefault("selection", {})[name] = info
        if sub is None:
            return kept
        ok = attempt(f"{name}_bars", _append(pre_text, title, build(set(sub))),
                     {**detail, "bars": [b + 1 for b in sub]})
        if ok and kept:
            # the subset is built on pre_text, so it replaces the all-bars text
            for c in report["candidates"]:
                if c["name"] == f"{name}_all":
                    c["superseded"] = f"{name}_bars"
        return kept or ok

    # 2. drum gap fill: every band (then the best bars), else band by band
    if "drums" in stems:
        _, info = drum_fill(result, stems["drums"], sr, grid_lag, bar_beats, set(taken),
                            drum_flux=stem_flux.get("drums"))
        report["drum_fill"] = info
        filled = [b for b in BAND_NAMES if info["bars"].get(b)]
        pre_text = best["text"]

        def build_drums(bars: Optional[Set[int]], bands: Sequence[str] = BAND_NAMES) -> str:
            # pattern names a kept band already added are taken too
            names = set(taken) | _pattern_names(best["text"])
            blk, _ = drum_fill(result, stems["drums"], sr, grid_lag, bar_beats, names,
                               bands=bands, drum_flux=stem_flux.get("drums"), only_bars=bars)
            return blk

        ok = bool(info["fill_bars"]) and try_with_selection(
            "drums", "drum gap fill", pre_text, info["fill_bars"], build_drums, {"bands": filled})
        if not ok and len(filled) > 1:
            for band in filled:
                attempt(f"drums_{band}", _append(best["text"], f"drum gap fill, {band} band",
                                                 build_drums(None, (band,))), {"bands": [band]})
        taken |= _pattern_names(best["text"])
    else:
        report["drum_fill"] = {"skipped": ["no drum stem"]}

    # 3. missing sustained parts
    ext, gaps = missing_parts(result, stems, sr, grid_lag, bar_beats, bar_secs, set(taken))
    report["gaps"] = gaps
    gap_bars = sorted({int(k) - 1 for g in gaps for k in g.get("sources", {})})
    if ext:
        pre_text = best["text"]

        def build_ext(bars: Optional[Set[int]], insts: Optional[Sequence[str]] = None) -> str:
            e, _ = missing_parts(result, stems, sr, grid_lag, bar_beats, bar_secs,
                                 set(taken) | _pattern_names(best["text"]), only_bars=bars)
            return "\n".join(e[k] for k in sorted(e) if insts is None or k in insts)

        ok = try_with_selection("extend", "missing parts", pre_text, gap_bars, build_ext,
                                {"instruments": sorted(ext)})
        if not ok and len(ext) > 1:
            for inst in sorted(ext):
                attempt(f"extend_{inst}", _append(best["text"], f"missing parts, {inst}",
                                                  build_ext(None, (inst,))), {"instruments": [inst]})

    # 3b. the gap bars no source bar matches: sustained chords from the stem
    chords, chord_gaps = missing_parts(result, stems, sr, grid_lag, bar_beats, bar_secs,
                                       set(taken) | _pattern_names(best["text"]), fill="chord")
    report["gaps"] = chord_gaps                       # the copy gaps plus their chord bars
    chord_bars = sorted({int(k) - 1 for g in chord_gaps for k in g.get("chords", {})})
    if chords:
        pre_text = best["text"]

        def build_chords(bars: Optional[Set[int]]) -> str:
            e, _ = missing_parts(result, stems, sr, grid_lag, bar_beats, bar_secs,
                                 set(taken) | _pattern_names(best["text"]), only_bars=bars,
                                 fill="chord")
            return "\n".join(e[k] for k in sorted(e))

        try_with_selection("chords", "missing parts, chords", pre_text, chord_bars, build_chords,
                           {"instruments": sorted(chords)})

    # 4. waveform choice (oscillator renders only)
    wf = waveform_candidates(result, stems, sr, lag_sec) if mode != "sf2" else []
    report["waveforms"] = wf
    for rec in wf:
        if rec["best"] and rec["best"] != rec["current"] and rec["gain_db"] >= MIN_WAVEFORM_GAIN_DB:
            before = best["metrics"]
            attempt(f"waveform_{rec['instrument']}",
                    set_waveform(best["text"], rec["instrument"], rec["best"]),
                    {"instrument": rec["instrument"], "from": rec["current"], "to": rec["best"]})
            m = last.get("metrics")
            if mode == "auto" and m is not None and all(
                    m[k] == before[k] for k in ("similarity_score", "chroma_similarity",
                                                "onset_correlation", "loudness_correlation")):
                report["waveform_blind"] = True      # the renderer ignores the waveform
                break

    # 5. GM program choice (SoundFont renders only: "sf2" mode, or "auto"
    # mode once the waveform step found the renderer ignores the waveform)
    sf2_like = mode == "sf2" or report.get("waveform_blind", False)
    pg = program_candidates(result, stems, sr, lag_sec) if sf2_like else []
    report["programs"] = pg
    for rec in pg:
        if rec["gain_db"] < MIN_WAVEFORM_GAIN_DB:
            continue
        for p in rec["ranked"][:PROGRAM_TRIES]:
            if attempt(f"program_{rec['instrument']}_{p}",
                       set_program(best["text"], rec["instrument"], p),
                       {"instrument": rec["instrument"], "from": rec["current"], "to": p}):
                break

    report["after"] = _summary(best["metrics"])
    report["S_before"] = round(s0, 4)
    report["S_after"] = round(best["S"], 4)
    report["kept"] = [c["name"] for c in report["candidates"]
                      if c.get("kept") and not c.get("superseded")]
    return best["text"], report


def _summary(m: dict) -> dict:
    return {"score": round(float(m["similarity_score"]), 2),
            "chroma": round(float(m["chroma_similarity"]), 4),
            "onset": round(float(m["onset_correlation"]), 4),
            "loudness": round(float(m["loudness_correlation"]), 4),
            "S": round(s_value(m), 4)}


# ---------------------------------------------------------------- command line

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RENDER_ARGS = {
    "cpp": ["--backend", "cpp"],                          # built-in synth (fast)
    "sf2": ["--backend", "python", "--renderer", "sf2"],  # the cpp backend has no sf2 renderer
}


class CachedRenderer:
    """render_fn for fit_parts: renders tune text with tune.py and keeps
    each WAV in cache_dir under a hash of (renderer, text), so a text
    rendered before (the input on a second run, a candidate that two runs
    share) is not rendered again. .renders counts real renders, .hits
    cache hits. The cache does not know the renderer's code or SoundFont:
    clear it when they change."""

    def __init__(self, renderer: str, cache_dir: str):
        if renderer not in RENDER_ARGS:
            raise ValueError(f"renderer must be one of {sorted(RENDER_ARGS)}, not {renderer!r}")
        self.renderer, self.cache_dir = renderer, cache_dir
        self.renders = self.hits = 0
        os.makedirs(cache_dir, exist_ok=True)

    def key(self, text: str) -> str:
        return hashlib.sha256(f"{self.renderer}\n{text}".encode("utf-8")).hexdigest()[:24]

    def __call__(self, text: str) -> str:
        wav = os.path.join(self.cache_dir, f"{self.renderer}_{self.key(text)}.wav")
        if os.path.isfile(wav):
            self.hits += 1
            return wav
        fd, tune = tempfile.mkstemp(suffix=".tune", dir=self.cache_dir)
        part = wav + ".part.wav"
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            cmd = [sys.executable, os.path.join(ROOT, "tune.py"), tune, "-o", part]
            out = subprocess.run(cmd + RENDER_ARGS[self.renderer], capture_output=True, text=True)
            if out.returncode != 0 or not os.path.isfile(part):
                raise RuntimeError(f"render failed: {(out.stderr or out.stdout).strip()[-500:]}")
            os.replace(part, wav)                 # complete files only: a killed render leaves no entry
        finally:
            for p in (tune, part):
                if os.path.isfile(p):
                    os.remove(p)
        self.renders += 1
        return wav


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Add the parts a replica .tune is missing against "
                                             "the reference (drum fill, missing parts, waveform).")
    ap.add_argument("tune", help="replica .tune")
    ap.add_argument("reference", help="reference recording (WAV)")
    ap.add_argument("--stems-dir", help="Demucs stems of the reference (the BGM reference)")
    ap.add_argument("-o", "--output", required=True, help="output .tune")
    ap.add_argument("--renderer", choices=sorted(RENDER_ARGS), default="cpp",
                    help="cpp (synth, mode synth) or sf2 (SoundFont, mode sf2)")
    ap.add_argument("--objective", choices=OBJECTIVES, default=DEFAULT_OBJECTIVE)
    ap.add_argument("--no-select", action="store_true", help="skip per-bar selection")
    ap.add_argument("--cache-dir", help="keep renders here across runs (default: a temp dir)")
    ap.add_argument("--report", help="write the report as JSON here")
    args = ap.parse_args(argv)
    if os.path.abspath(args.output) == os.path.abspath(args.tune):
        print("error: -o must differ from the input tune", file=sys.stderr)
        return 1
    with open(args.tune, encoding="utf-8") as f:
        text = f.read()
    tmp = None if args.cache_dir else tempfile.mkdtemp(prefix="replica_parts_cache_")
    try:
        render_fn = CachedRenderer(args.renderer, args.cache_dir or str(tmp))
        t0 = time.time()
        new_text, report = fit_parts(text, args.reference, args.stems_dir, render_fn,
                                     mode="sf2" if args.renderer == "sf2" else "synth",
                                     objective=args.objective, select_bars=not args.no_select)
        report["seconds"] = round(time.time() - t0, 1)
        report["cache_hits"] = render_fn.hits
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(new_text)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, default=str)
    print(f"S {report['S_before']} -> {report['S_after']}  kept {report['kept']}  "
          f"renders {report['renders']} (cache hits {report['cache_hits']})  {report['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
