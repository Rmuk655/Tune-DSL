"""
Tune DSL -- replica mix fitter: fit the mix of a .tune to a reference
recording, for any song.

Input: the reference audio, the .tune text and a render of that tune.
Output: a new .tune text plus a report. Each step reads a measurement
from the reference and the render and writes only existing statements
(`eq`, `compress`, `automate volume`, instrument `gain`), so the fitted
file renders on every backend and renderer:

  eq      master eq from the long-term spectrum ratio ref / render in
          third-octave bands: a low shelf, three peaks and a high shelf
          with bounded gains (least squares on the dB ratio), plus a
          lowpass (highpass) where the reference has no content above
          (below) a frequency the render still fills.
  comp    master glue compressor from the loudness range (p95 - p10 of
          the 400 ms loudness) and the crest factor (peak / RMS per
          second) of the two files: only when the render is the more
          dynamic one.
  cut     lead / tail cut: where the reference is silent before its
          first or after its last sound and the render is not, master
          automation drops to -80 dB.
  auto    master volume automation, one point per `res_beats` beats on
          the tune's own tempo map, fitted by gradient ascent on the
          scorer's loudness-envelope correlation (simulated on the
          render: master automation runs after the limiter, so the
          simulation is exact up to the true-peak trim), with a
          smoothness penalty.
  gains   per-instrument gain from Demucs stems (optional): instruments
          map to stems by role (kit -> drums, GM bass programs or a
          "bass" name -> bass, the rest -> other; piano / guitar too
          when the stems have them). One extra render per stem group
          (the mix without that group) gives the group's energy share
          in the render; the gains move it toward the stem's share of
          the reference.

`fit_replica` runs the steps in rounds: render -> fit -> render, and
keeps a step only if the real render's S rises, where

    S = similarity_score / 100 + chroma_similarity + 0.5 * loudness_correlation

(src/audio_compare.py). The render is a callback (tune text -> WAV
path), so tests can stub it. `bgm_reference` builds the instrumental
reference (the sum of the non-vocal Demucs stems) for songs with
vocals; the fitter and the score then use it.
"""

import math
import os
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import audio_compare as ac
import mixing
from audio_io import load_wav_mono, resample_linear, write_wav
from parser import parse
from semantic import SemanticResult, analyze, beat_to_sec

RenderFn = Callable[[str], str]           # tune text -> path of the rendered WAV

BLOCK_BEGIN = "# --- replica-fit master mix (fit_replica.py; a refit replaces this block) ---"
BLOCK_END = "# --- end replica-fit ---"
REPLACED_PREFIX = "# replica-fit replaced: "

# eq fit: (kind, freq Hz, q, max |gain| dB); shelves at Butterworth slope
EQ_FIT_BANDS: Tuple[Tuple[str, float, float, float], ...] = (
    ("lowshelf", 120.0, mixing.DEFAULT_Q, 6.0),
    ("peak", 350.0, 1.0, 4.0),
    ("peak", 1200.0, 1.0, 4.0),
    ("peak", 3500.0, 1.0, 4.0),
    ("highshelf", 8000.0, mixing.DEFAULT_Q, 6.0),
)
EQ_FIT_RANGE_HZ = (40.0, 16000.0)       # third-octave bands fitted
EQ_DIFF_CLIP_DB = 12.0                  # content gaps, not eq: clip the ratio
EQ_RIDGE = 0.05                         # pulls unneeded bands to 0 dB
EQ_MIN_GAIN_DB = 0.5                    # smaller fitted gains are dropped
EQ_PROBE_BOUND_SCALE = 1.5              # the S-gated probe may go this far past the fit bound
                                        # (munbe_vaa sf2: S still rose at lowshelf +8 and +10 dB)
EQ_EDGE_DROP_DB = 15.0                  # ref this much below render: lowpass / highpass
EQ_EDGE_QUIET_DB = 45.0                 # ... and this far under its loudest band

SILENCE_BELOW_DB = 45.0                 # active frame: within this of the p95 loudness
SILENCE_MIN_SEC = 0.5                   # shorter lead / tail differences are left alone
CUT_LEVEL_DB = -80.0

COMP_RANGE_EXCESS_DB = 1.5              # render this much more dynamic: compress
COMP_CREST_EXCESS_DB = 1.5

AUTO_MIN_DB, AUTO_MAX_DB = -60.0, 12.0  # fit bounds (normalized to max 0 dB on output)

GAIN_MAX_DB = 6.0
STEM_ROLES = ("drums", "bass", "piano", "guitar", "other")
VOCAL_STEMS = ("vocals",)


# ------------------------------------------------------------------ scoring

def s_value(m: dict) -> float:
    """The fitting target S from compute_metrics output."""
    return m["similarity_score"] / 100.0 + m["chroma_similarity"] + 0.5 * m["loudness_correlation"]


def match_rates(ref: np.ndarray, sr_ref: int, x: np.ndarray, sr_x: int):
    """(ref, x, sr) at one rate, the way compare_files does it (the
    lower rate is resampled up)."""
    if sr_ref == sr_x:
        return ref, x, sr_ref
    sr = max(sr_ref, sr_x)
    return resample_linear(ref, sr_ref, sr), resample_linear(x, sr_x, sr), sr


def score(ref: np.ndarray, sr_ref: int, render: np.ndarray, sr_render: int) -> dict:
    """compute_metrics of render against ref plus "S"."""
    e, a, sr = match_rates(ref, sr_ref, render, sr_render)
    m = ac.compute_metrics(e, a, sr)
    m["S"] = s_value(m)
    return m


# ------------------------------------------------------------------ BGM reference

def find_stems(song_path: Optional[str], stems_dir: str) -> Dict[str, str]:
    """{stem name: wav} for one track in stems_dir: the Demucs cache
    folder <stems_dir>/<model>/<hash of song>/ when song_path is given
    and cached, else the stems in stems_dir itself or its single track
    folder (src/stems.py layout). Any *.wav in that folder counts, so
    6-stem models (piano, guitar) work too."""
    import stems as stems_mod
    track_dir = None
    if song_path and os.path.isfile(song_path) and os.path.isdir(stems_dir):
        key = stems_mod.file_hash(song_path)
        for model in sorted(os.listdir(stems_dir)):
            d = os.path.join(stems_dir, model, key)
            if os.path.isdir(d):
                track_dir = d
                break
    if track_dir is None:
        found = stems_mod.stems_in(stems_dir) if os.path.isdir(stems_dir) else {}
        if not found:
            return {}
        track_dir = os.path.dirname(next(iter(found.values())))
    return {f[:-4]: os.path.join(track_dir, f) for f in sorted(os.listdir(track_dir))
            if f.lower().endswith(".wav")}


def load_stems(paths: Dict[str, str]) -> Tuple[Dict[str, np.ndarray], int]:
    """Mono stems at one sample rate, cut to the shortest."""
    out: Dict[str, np.ndarray] = {}
    sr = 0
    for name, p in paths.items():
        x, r = load_wav_mono(p)
        if sr and r != sr:
            x = resample_linear(x, r, sr)
        sr = sr or r
        out[name] = np.asarray(x, dtype=np.float64)
    if out:
        n = min(len(x) for x in out.values())
        out = {k: v[:n] for k, v in out.items()}
    return out, sr


def vocal_share(stems: Dict[str, np.ndarray]) -> float:
    """Energy share of the vocal stem(s) in the stem sum (0 if none)."""
    total = sum(float(np.mean(x ** 2)) for x in stems.values())
    voc = sum(float(np.mean(x ** 2)) for k, x in stems.items() if k in VOCAL_STEMS)
    return voc / total if total > 0 else 0.0


def bgm_reference(song_path: str, stems_dir: Optional[str] = None,
                  out_path: Optional[str] = None, separate: bool = True,
                  log: Callable[[str], None] = print) -> Tuple[np.ndarray, int, Dict[str, np.ndarray]]:
    """The instrumental (BGM) reference: the sum of the non-vocal Demucs
    stems of song_path (drums + bass + other, + piano / guitar for 6-stem
    models). Stems come from stems_dir (default: <song dir>/stems, the
    transcriber's cache); when none are cached and `separate` is set,
    src/stems.py runs Demucs (CPU unless it finds a GPU) and caches them.
    Returns (bgm, sample_rate, {stem: mono array} without vocals); also
    writes the BGM as a WAV to out_path when given."""
    stems_dir = stems_dir or os.path.join(os.path.dirname(os.path.abspath(song_path)), "stems")
    paths = find_stems(song_path, stems_dir)
    if not paths and separate:
        import stems as stems_mod
        log(f"no cached stems in {stems_dir}: running Demucs")
        paths = dict(stems_mod.separate(song_path, stems_dir))
    if not paths:
        raise FileNotFoundError(f"no stems for {song_path!r} in {stems_dir!r}")
    stems, sr = load_stems(paths)
    bgm_stems = {k: v for k, v in stems.items() if k not in VOCAL_STEMS}
    if not bgm_stems:
        raise ValueError("the stems hold only vocals")
    bgm = np.sum(list(bgm_stems.values()), axis=0)
    log(f"BGM reference: {' + '.join(sorted(bgm_stems))} "
        f"(vocals were {100 * vocal_share(stems):.1f}% of the stem energy)")
    if out_path:
        write_wav(out_path, bgm.astype(np.float32), sr, "float32")
    return bgm.astype(np.float32), sr, bgm_stems


# ------------------------------------------------------------------ tune text

def analyze_tune(text: str) -> SemanticResult:
    return analyze(parse(text))


def read_tempo(text: str) -> float:
    """The tune's starting tempo in bpm (from its tempo map)."""
    return float(analyze_tune(text).tempo_map[0].bpm)       # type: ignore[index]


class BeatMap:
    """Seconds <-> beats on a tune's tempo map (tempo changes and ramps
    included), beats are the unit `automate volume` positions use."""

    def __init__(self, res: SemanticResult, until_sec: float):
        total = float(res.total_beats or 0.0)
        bpm_end = float(res.tempo_map[-1].bpm)                 # type: ignore[index]
        tail = max(0.0, until_sec - beat_to_sec(res, total)) * bpm_end / 60.0
        grid = np.arange(0.0, total + tail + 4.0, 0.125)        # 1/32 notes: tempo points land on it
        knees = [float(p.beat) for p in res.tempo_map or []]
        self.beats = np.unique(np.concatenate([grid, knees]))
        self.secs = np.array([beat_to_sec(res, float(b)) for b in self.beats])

    def to_sec(self, beats) -> np.ndarray:
        return np.interp(beats, self.beats, self.secs)

    def to_beat(self, secs) -> np.ndarray:
        return np.interp(secs, self.secs, self.beats)


def _strip_block(text: str) -> Tuple[str, List[str]]:
    """Text without the replica-fit block, and the block's lines."""
    i = text.find(BLOCK_BEGIN)
    if i < 0:
        return text, []
    j = text.find(BLOCK_END, i)
    j = len(text) if j < 0 else j + len(BLOCK_END)
    block = text[i + len(BLOCK_BEGIN):j - len(BLOCK_END)].strip("\n").split("\n")
    return text[:i].rstrip("\n") + "\n" + text[j:].lstrip("\n"), block


_MASTER_AUTO = re.compile(r"^[ \t]*automate[ \t]+volume[ \t]*\[[^\]]*\][ \t]*(#[^\n]*)?$", re.M)
_FADE = re.compile(r"^[ \t]*fade[ \t]+(in|out)\b[^\n]*$", re.M)
_COMPRESS = re.compile(r"^[ \t]*compress\b[^\n]*$", re.M)
_ON_TARGET = re.compile(r"\bon[ \t]+[A-Za-z_]\w*[ \t]*(#.*)?$")


def _comment_out(text: str, pattern: re.Pattern, master_only: bool = True) -> str:
    def repl(m: re.Match) -> str:
        s = m.group(0)
        if master_only and _ON_TARGET.search(s.split("\n")[-1]):
            return s
        return "\n".join(REPLACED_PREFIX + line for line in s.split("\n"))
    return pattern.sub(repl, text)


@dataclass
class MixState:
    """The fitted master mix: written as one block at the end of the
    tune (instrument gains go into the instrument lines)."""
    eq: List[mixing.EqBand] = field(default_factory=list)
    compressor: Optional[mixing.Compressor] = None
    automation: Optional[List[Tuple[float, Optional[float]]]] = None   # (sec, dB or None = -inf)
    gains: Dict[str, float] = field(default_factory=dict)              # instrument -> factor

    def copy(self) -> "MixState":
        return MixState(list(self.eq), self.compressor,
                        None if self.automation is None else list(self.automation),
                        dict(self.gains))


def _fmt(v: float) -> str:
    return f"{v:.4f}".rstrip("0").rstrip(".") if v != int(v) else str(int(v))


def _eq_line(b: mixing.EqBand) -> str:
    s = f"eq {b.kind} {_fmt(round(b.freq))}"
    if b.kind in mixing.EQ_HAS_GAIN:
        s += f" gain {_fmt(round(b.gain_db, 1))}"
    if abs(b.q - mixing.DEFAULT_Q) > 1e-9:
        s += f" q {_fmt(round(b.q, 3))}"
    return s


def _comp_line(c: mixing.Compressor) -> str:
    return (f"compress threshold {_fmt(round(c.threshold_db, 1))} ratio {_fmt(round(c.ratio, 2))} "
            f"attack {_fmt(round(c.attack_sec * 1000))} ms release {_fmt(round(c.release_sec * 1000))} ms")


def _auto_line(points: List[Tuple[float, Optional[float]]], bmap: BeatMap) -> str:
    beats = bmap.to_beat(np.array([t for t, _ in points]))
    parts = []
    last = -1.0
    for b, (_, v) in zip(beats, points):
        b = max(round(float(b), 3), last)            # time order survives rounding
        last = b
        lv = "-inf" if v is None else f"{_fmt(round(min(0.0, max(mixing.AUTOMATION_MIN_DB, v)), 1))} dB"
        parts.append(f"{_fmt(b)}: {lv}")
    lines, cur = [], "automate volume ["
    for i, p in enumerate(parts):
        piece = p + (", " if i + 1 < len(parts) else "]")
        if len(cur) + len(piece) > 100:
            lines.append(cur.rstrip())
            cur = "  "
        cur += piece
    lines.append(cur)
    return "\n".join(lines)


_INST = re.compile(r"^([ \t]*instrument[ \t]+)([A-Za-z_]\w*)([ \t]*=[^\n#]*)", re.M)
_GAIN = re.compile(r"\bgain[ \t]+([0-9]*\.?[0-9]+)")


def _apply_gains(text: str, gains: Dict[str, float]) -> str:
    def repl(m: re.Match) -> str:
        name = m.group(2)
        if name not in gains or abs(gains[name] - 1.0) < 1e-6:
            return m.group(0)
        body = m.group(3)
        g = _GAIN.search(body)
        old = float(g.group(1)) if g else 1.0
        new = f"gain {_fmt(round(old * gains[name], 3))}"
        body = body[:g.start()] + new + body[g.end():] if g else body.rstrip() + " " + new
        return m.group(1) + name + body
    return _INST.sub(repl, text)


def apply_mix(base_text: str, state: MixState, bmap: Optional[BeatMap] = None) -> str:
    """base_text (any old replica-fit block removed) with the state
    written in: one block at the end; a fitted compressor or automation
    comments out the master `compress` / `automate volume` / `fade`
    statements it replaces (the fitted automation already holds the old
    curve)."""
    text, _ = _strip_block(base_text)
    lines = [_eq_line(b) for b in state.eq]
    if state.compressor is not None:
        text = _comment_out(text, _COMPRESS)
        lines.append(_comp_line(state.compressor))
    if state.automation is not None:
        text = _comment_out(text, _MASTER_AUTO)
        text = _comment_out(text, _FADE)
        if bmap is None:
            bmap = BeatMap(analyze_tune(text), state.automation[-1][0])
        lines.append(_auto_line(state.automation, bmap))
    text = _apply_gains(text, state.gains)
    if not lines:
        return text
    return text.rstrip("\n") + "\n\n" + BLOCK_BEGIN + "\n" + "\n".join(lines) + "\n" + BLOCK_END + "\n"


def split_fitted(text: str) -> Tuple[str, MixState]:
    """(base text, state) of a tune that may hold an earlier replica-fit
    block: base = the text without the block (its instrument gains and
    commented-out statements stay), state = the block's eq, compressor
    and master automation, so apply_mix(base, state) renders the same."""
    base, block = _strip_block(text)
    st = MixState()
    if not block:
        return base, st
    res = analyze_tune(text)
    n_eq = sum(1 for line in block if line.startswith("eq "))
    if res.master is not None:
        if n_eq:
            st.eq = list(res.master.eq[-n_eq:])
        if any(line.startswith("compress") for line in block):
            st.compressor = res.master.compressor
    if any(line.startswith("automate") for line in block):
        st.automation = master_curve(res)
    return base, st


def master_curve(res: SemanticResult) -> Optional[List[Tuple[float, Optional[float]]]]:
    """The tune's master automation as (sec, dB or None) points."""
    segs = res.master_volume
    if not segs:
        return None
    pts: List[Tuple[float, Optional[float]]] = []
    for t0, t1, v0, v1 in segs:
        if not pts or abs(pts[-1][0] - t0) > 1e-9 or pts[-1][1] != v0:
            pts.append((t0, v0))
        pts.append((t1, v1))
    return pts


def curve_db(points: Optional[List[Tuple[float, Optional[float]]]], t: np.ndarray,
             floor: float = -120.0) -> np.ndarray:
    """dB of an automation curve at times t (holds before / after)."""
    if not points:
        return np.zeros_like(t, dtype=np.float64)
    ts = np.array([p[0] for p in points])
    vs = np.array([floor if p[1] is None else p[1] for p in points], dtype=np.float64)
    # strictly increasing x for interp: a jump at one instant becomes a tiny ramp
    ts = ts + np.arange(len(ts)) * 1e-7
    return np.interp(t, ts, vs)


# ------------------------------------------------------------------ measurements

def frame_loudness(x: np.ndarray, sr: int) -> Tuple[np.ndarray, np.ndarray]:
    """The scorer's frame loudness (dB, unfloored) and frame-center times."""
    hop = max(1, int(round(sr * ac.FEATURE_HOP_SEC)))
    nfft = 16
    while nfft < sr * ac.FEATURE_WIN_SEC:
        nfft *= 2
    x = np.asarray(x, dtype=np.float64)
    if len(x) < nfft:
        x = np.pad(x, (0, nfft - len(x)))
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    nf = 1 + (len(x) - nfft) // hop
    s = np.arange(nf) * hop
    return 10.0 * np.log10((c[s + nfft] - c[s]) / nfft + 1e-10), (s + nfft / 2.0) / sr


def active_span(x: np.ndarray, sr: int, below_db: float = SILENCE_BELOW_DB) -> Tuple[float, float]:
    """(start, end) seconds of the audible part: frames within below_db
    of the 95th-percentile frame loudness."""
    L, t = frame_loudness(x, sr)
    if len(L) == 0:
        return 0.0, 0.0
    act = np.nonzero(L > np.percentile(L, 95) - below_db)[0]
    if len(act) == 0:
        return 0.0, 0.0
    half = 0.5 * ac.FEATURE_HOP_SEC
    return max(0.0, float(t[act[0]]) - half), float(t[act[-1]]) + half


def envelope_lag(ref: np.ndarray, x: np.ndarray, sr: int, max_sec: float = ac.LOUDNESS_MAX_LAG_SEC) -> float:
    """Seconds the render runs behind the reference (render time = ref
    time + lag), from the smoothed loudness envelopes."""
    Le, _ = frame_loudness(ref, sr)
    La, _ = frame_loudness(x, sr)
    K = ac.LOUDNESS_SMOOTH_FRAMES
    xe = ac._smooth(np.maximum(Le, Le.max() - ac.LOUDNESS_RANGE_DB), K)
    ya = ac._smooth(np.maximum(La, La.max() - ac.LOUDNESS_RANGE_DB), K)
    _, lag = _best_lag(xe, ya, int(round(max_sec / ac.FEATURE_HOP_SEC)))
    return -lag * ac.FEATURE_HOP_SEC


def _best_lag(x: np.ndarray, y: np.ndarray, max_lag: int) -> Tuple[float, int]:
    """(Pearson, lag) of the best shift, scorer convention (x[lag:] ~ y)."""
    best, bl = -2.0, 0
    min_overlap = max(2, min(len(x), len(y)) // 2)
    for lag in range(-max_lag, max_lag + 1):
        xs, ys = (x[lag:], y) if lag >= 0 else (x, y[-lag:])
        k = min(len(xs), len(ys))
        if k < min_overlap:
            continue
        xc, yc = xs[:k] - xs[:k].mean(), ys[:k] - ys[:k].mean()
        d = math.sqrt(float((xc ** 2).sum() * (yc ** 2).sum()))
        c = float((xc * yc).sum() / d) if d > 1e-12 else 0.0
        if c > best:
            best, bl = c, lag
    return best, bl


def third_octave_levels(x: np.ndarray, sr: int, nfft: int = 8192) -> Tuple[np.ndarray, np.ndarray]:
    """(band centers Hz, band power dB) of the long-term spectrum."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < nfft:
        x = np.pad(x, (0, nfft - len(x)))
    win = np.hanning(nfft)
    hop = nfft // 2
    acc = np.zeros(nfft // 2 + 1)
    n = 0
    for s in range(0, len(x) - nfft + 1, hop):
        acc += np.abs(np.fft.rfft(x[s:s + nfft] * win)) ** 2
        n += 1
    acc /= max(1, n)
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    centers = 1000.0 * 2.0 ** (np.arange(-15, 14) / 3.0)        # 31.5 Hz .. 20 kHz
    centers = centers[centers * 2 ** (1 / 6) < sr / 2]
    lv = np.empty(len(centers))
    for i, fc in enumerate(centers):
        sel = (freqs >= fc / 2 ** (1 / 6)) & (freqs < fc * 2 ** (1 / 6))
        lv[i] = 10.0 * math.log10(float(acc[sel].mean()) + 1e-20) if sel.any() else -200.0
    return centers, lv


def eq_response_db(bands: Sequence[mixing.EqBand], freqs: np.ndarray, sr: int = mixing.SAMPLE_RATE) -> np.ndarray:
    out = np.zeros(len(freqs))
    for b in bands:
        co = mixing.biquad_coeffs(b, sr)
        out += np.array([mixing.biquad_response_db(co, float(f), sr) for f in freqs])
    return out


# ------------------------------------------------------------------ (a) eq

def fit_eq(ref: np.ndarray, render: np.ndarray, sr: int,
           prior: Sequence[mixing.EqBand] = (),
           others: Sequence[np.ndarray] = ()) -> Tuple[List[mixing.EqBand], dict]:
    """Master eq bands that move the render's long-term spectrum toward
    the reference. `prior` = the bands already in the render's fitted
    block: the result replaces them (fitted on prior + residual).
    `others` = renders of the same tune by other renderers (same sr):
    the fit then uses their mean band level (dB)."""
    fc, Le = third_octave_levels(ref, sr)
    La = np.mean([third_octave_levels(x, sr)[1] for x in [render, *others]], axis=0)
    # the prior bands are in the render: add them back to get the full target
    diff = (Le - La) + eq_response_db([b for b in prior if b.kind in mixing.EQ_HAS_GAIN], fc, sr)
    lo, hi = EQ_FIT_RANGE_HZ
    loud = max(Le.max(), La.max())
    usable = (fc >= lo) & (fc <= hi) & (La > loud - 60.0)
    fixed: List[mixing.EqBand] = []
    # lowpass / highpass: past some band the reference is far below the
    # render AND far below its own loudest band (it has nothing there),
    # while the render still has content
    med = float(np.median(diff[usable])) if usable.any() else 0.0
    dark = (diff - med < -EQ_EDGE_DROP_DB) & (Le < Le.max() - EQ_EDGE_QUIET_DB)
    present = La > loud - 80.0

    def edge(idx: Sequence[int]) -> bool:
        live = [j for j in idx if present[j]]
        return bool(live) and all(dark[j] for j in live)

    prior_lp = [b for b in prior if b.kind == "lowpass"]
    prior_hp = [b for b in prior if b.kind == "highpass"]
    lp_from = next((i for i in range(len(fc)) if fc[i] >= 5000.0 and edge(range(i, len(fc)))), None)
    if lp_from is not None:
        f = float(fc[lp_from]) / 2 ** (1 / 6)
        fixed.append(mixing.EqBand("lowpass", float(min(18000.0, 500.0 * round(f / 500.0)))))
        usable &= fc < fc[lp_from]
    elif prior_lp:
        fixed.append(prior_lp[0])
        usable &= fc < prior_lp[0].freq
    hp_to = next((i for i in range(len(fc) - 1, -1, -1) if fc[i] <= 80.0 and edge(range(0, i + 1))), None)
    if hp_to is None and prior_hp:
        fixed.append(prior_hp[0])
        usable &= fc > prior_hp[0].freq
    if hp_to is not None:
        f = float(fc[hp_to]) * 2 ** (1 / 6)
        fixed.append(mixing.EqBand("highpass", float(5.0 * round(f / 5.0))))
        usable &= fc > fc[hp_to]
    w = usable.astype(np.float64)
    if w.sum() < len(EQ_FIT_BANDS) + 2:
        return fixed, {"bands": [], "note": "too few usable bands"}
    base = eq_response_db(fixed, fc, sr)
    target = np.clip(diff - np.average(diff, weights=w), -EQ_DIFF_CLIP_DB, EQ_DIFF_CLIP_DB)

    def model(g: np.ndarray) -> np.ndarray:
        bands = [mixing.EqBand(k, f, float(gi), q) for (k, f, q, _), gi in zip(EQ_FIT_BANDS, g)]
        return base + eq_response_db(bands, fc, sr)

    bounds = np.array([b[3] for b in EQ_FIT_BANDS])
    g = np.zeros(len(EQ_FIT_BANDS))
    c = 0.0

    def loss(g: np.ndarray, c: float) -> float:
        r = target - model(g) - c
        return float((w * r * r).sum() + EQ_RIDGE * (g * g).sum())

    for _ in range(40):                        # projected Gauss-Newton
        m0 = model(g)
        J = np.empty((len(fc), len(g) + 1))
        for i in range(len(g)):
            dg = g.copy()
            dg[i] += 0.1
            J[:, i] = (model(dg) - m0) / 0.1
        J[:, -1] = 1.0
        r = target - m0 - c
        W = w[:, None]
        A = J.T @ (W * J) + EQ_RIDGE * np.diag(list(np.ones(len(g))) + [0.0])
        b = J.T @ (w * r) - EQ_RIDGE * np.concatenate([g, [0.0]])
        step = np.linalg.solve(A + 1e-9 * np.eye(len(b)), b)
        g_new = np.clip(g + step[:-1], -bounds, bounds)
        c_new = c + float(step[-1])
        if loss(g_new, c_new) > loss(g, c) - 1e-6:
            break
        g, c = g_new, c_new
    bands = list(fixed)
    for (k, f, q, _), gi in zip(EQ_FIT_BANDS, g):
        gi = round(float(gi) * 2) / 2
        if abs(gi) >= EQ_MIN_GAIN_DB:
            bands.append(mixing.EqBand(k, f, gi, q))
    before = float(np.sqrt(np.average(target ** 2, weights=w)))
    resid = target - model(g) - c
    after = float(np.sqrt(np.average(resid ** 2, weights=w)))

    def rms_of(bs: Sequence[mixing.EqBand]) -> float:
        """Weighted rms spectral error (dB) left with gain bands bs on
        top of the fixed filters, overall level offset removed."""
        r = target - base - eq_response_db([b for b in bs if b.kind in mixing.EQ_HAS_GAIN], fc, sr)
        r = r - np.average(r, weights=w)
        return float(np.sqrt(np.average(r ** 2, weights=w)))

    # predicted gain of this fit over the bands already in the render
    # (as written, i.e. rounded): <= 0 means the refit cannot help
    rms_prior = rms_of(prior)
    rms_new = rms_of(bands)
    return bands, {"bands": [_eq_line(b) for b in bands], "rms_db_before": round(before, 2),
                   "rms_db_after": round(after, 2), "rms_db_prior": round(rms_prior, 2),
                   "predicted_gain_db": round(rms_prior - rms_new, 3)}


def shift_eq_band(bands: Sequence[mixing.EqBand], i: int, delta: float) -> Optional[List[mixing.EqBand]]:
    """bands with gain band EQ_FIT_BANDS[i] moved by delta dB (added when
    absent, dropped when it falls under EQ_MIN_GAIN_DB), clipped to the
    band's bound (times EQ_PROBE_BOUND_SCALE) and rounded to 0.5 dB. None
    if the gain cannot move."""
    k, f, q, mx = EQ_FIT_BANDS[i]
    mx *= EQ_PROBE_BOUND_SCALE
    is_band = lambda b: b.kind == k and abs(b.freq - f) < 1e-6   # noqa: E731
    cur = next((b.gain_db for b in bands if is_band(b)), 0.0)
    g = float(np.clip(round((cur + delta) * 2) / 2, -mx, mx))
    if abs(g - cur) < 1e-9:
        return None
    out = [b for b in bands if not is_band(b)]
    if abs(g) >= EQ_MIN_GAIN_DB:
        out.append(mixing.EqBand(k, f, g, q))
    order = {(kk, ff): n for n, (kk, ff, _, _) in enumerate(EQ_FIT_BANDS)}
    return sorted(out, key=lambda b: order.get((b.kind, b.freq), -1))


# ------------------------------------------------------------------ (b) compressor

def dynamics(x: np.ndarray, sr: int) -> dict:
    """Loudness range (p95 - p10 of the 400 ms loudness of audible
    frames, dB) and median crest factor (peak / RMS per second, dB)."""
    x = np.asarray(x, dtype=np.float64)
    hop, win = int(0.1 * sr), int(0.4 * sr)
    c = np.concatenate([[0.0], np.cumsum(x * x)])
    s = np.arange(0, max(1, len(x) - win), hop)
    L = 10 * np.log10((c[s + win] - c[s]) / win + 1e-12) if len(x) > win else np.array([-120.0])
    act = L[L > L.max() - 40.0]
    rng = float(np.percentile(act, 95) - np.percentile(act, 10)) if len(act) > 2 else 0.0
    crest = []
    for st in range(0, len(x) - sr, sr):
        seg = x[st:st + sr]
        rms = math.sqrt(float(np.mean(seg * seg)))
        if rms > 10 ** ((L.max() - 40.0) / 20.0):
            crest.append(20 * math.log10(float(np.abs(seg).max()) / rms))
    return {"range_db": rng, "crest_db": float(np.median(crest)) if crest else 0.0}


def fit_compressor(ref: np.ndarray, render: np.ndarray, sr: int,
                   others: Sequence[np.ndarray] = ()) -> Tuple[Optional[mixing.Compressor], dict]:
    """A master glue compressor when the render is the more dynamic file
    (wider loudness range or higher crest factor); None otherwise.
    `others`: renders by other renderers, averaged in."""
    de = dynamics(ref, sr)
    ds = [dynamics(x, sr) for x in [render, *others]]
    da = {k: float(np.mean([d[k] for d in ds])) for k in ds[0]}
    rng_x = da["range_db"] - de["range_db"]
    crest_x = da["crest_db"] - de["crest_db"]
    info: dict = {"ref": {k: round(v, 2) for k, v in de.items()},
            "render": {k: round(v, 2) for k, v in da.items()}}
    if rng_x < COMP_RANGE_EXCESS_DB and crest_x < COMP_CREST_EXCESS_DB:
        info["note"] = "render not more dynamic than the reference"
        return None, info
    ratio = float(np.clip(1.5 + 0.35 * max(rng_x, crest_x, 0.0), 1.5, 4.0))
    threshold = -18.0 - float(np.clip(rng_x - 3.0, 0.0, 6.0))
    attack = 0.010 if crest_x > 3.0 else 0.020
    comp = mixing.Compressor(threshold_db=threshold, ratio=ratio, attack_sec=attack, release_sec=0.150)
    info["compressor"] = _comp_line(comp)
    return comp, info


# ------------------------------------------------------------------ (c) lead / tail cut

def fit_cut(ref: np.ndarray, render: np.ndarray, sr: int,
            curve: Optional[List[Tuple[float, Optional[float]]]]) -> Tuple[Optional[List[Tuple[float, Optional[float]]]], dict]:
    """Automation points that mute the render where the reference is
    silent at the start / end. curve = the render's current master
    automation (kept elsewhere). None if nothing to cut."""
    rs, re_ = active_span(ref, sr)
    as_, ae = active_span(render, sr)
    lag = envelope_lag(ref, render, sr)
    info = {"ref_span": (round(rs, 2), round(re_, 2)), "render_span": (round(as_, 2), round(ae, 2)),
            "lag_sec": round(lag, 2)}
    end_t, start_t = re_ + lag, rs + lag
    tail = ae > end_t + SILENCE_MIN_SEC
    lead = as_ < start_t - SILENCE_MIN_SEC and start_t > SILENCE_MIN_SEC
    if not tail and not lead:
        info["note"] = "no lead / tail to cut"
        return None, info
    pts: List[Tuple[float, Optional[float]]] = list(curve) if curve else [(0.0, 0.0)]
    if tail:
        t0 = end_t + 0.1
        v0 = float(curve_db(curve, np.array([t0]))[0])
        pts = [p for p in pts if p[0] < t0] + [(t0, v0), (t0 + 0.25, CUT_LEVEL_DB),
                                               (max(ae, t0 + 0.5) + 1.0, CUT_LEVEL_DB)]
        info["tail_cut_sec"] = round(t0, 2)
    if lead:
        t1 = max(0.0, start_t - 0.1)
        v1 = float(curve_db(curve, np.array([t1 + 0.1]))[0])
        pts = [(0.0, CUT_LEVEL_DB), (t1, CUT_LEVEL_DB), (t1 + 0.1, v1)] + [p for p in pts if p[0] > t1 + 0.1]
        info["lead_cut_sec"] = round(t1, 2)
    return pts, info


# ------------------------------------------------------------------ (d) automation

def bar_beats_at(res: SemanticResult, beats: np.ndarray) -> np.ndarray:
    """Bar length in beats (num * 4 / den of the time signature in force)
    at each beat position."""
    sigs = sorted(res.time_sigs or [], key=lambda s: s.beat)
    out = np.full(len(beats), 4.0)
    for s in sigs:
        out[beats >= s.beat - 1e-9] = s.num * 4.0 / s.den
    return out


def limit_slope(p: np.ndarray, lim: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """p with |p[i+1] - p[i]| <= lim[i] between free neighbours (a step
    next to a fixed point, e.g. a cut, is left alone). The mean of a
    forward and a backward clamping pass: both are feasible, so is their
    mean, and neither direction is favoured."""
    fw, bw = p.copy(), p.copy()
    n = len(p)
    for i in range(1, n):
        if not (fixed[i] or fixed[i - 1]):
            fw[i] = min(max(fw[i], fw[i - 1] - lim[i - 1]), fw[i - 1] + lim[i - 1])
    for i in range(n - 2, -1, -1):
        if not (fixed[i] or fixed[i + 1]):
            bw[i] = min(max(bw[i], bw[i + 1] - lim[i]), bw[i + 1] + lim[i])
    return 0.5 * (fw + bw)


def fit_automation(ref: np.ndarray, render: np.ndarray, sr: int, bmap: BeatMap,
                   curve: Optional[List[Tuple[float, Optional[float]]]],
                   res_beats: float = 1.0, smooth: float = 0.02, iters: int = 400,
                   lr: float = 0.25, pinned: Sequence[Tuple[float, float]] = (),
                   others: Sequence[np.ndarray] = (), max_db_per_bar: Optional[float] = None,
                   bar_beats: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> Tuple[List[Tuple[float, Optional[float]]], dict]:
    """Master automation with one point every res_beats beats that
    maximizes the scorer's loudness correlation, simulated on the render
    (which already carries `curve`). smooth = weight of the squared
    point-to-point step penalty (dB^2). Points inside a `pinned`
    (start, end) seconds span keep the old curve (cut regions).

    others: renders of the same tune by other renderers (same sr, same
    curve); the fit then maximizes the mean correlation over all renders.
    max_db_per_bar: hard limit on the level change between neighbouring
    points, in dB per bar (bar_beats: beat positions -> bar length in
    beats, default 4); cut steps are exempt."""
    Le, _ = frame_loudness(ref, sr)
    K = ac.LOUDNESS_SMOOTH_FRAMES
    ml = int(round(ac.LOUDNESS_MAX_LAG_SEC / ac.FEATURE_HOP_SEC))
    xe = ac._smooth(np.maximum(Le, Le.max() - ac.LOUDNESS_RANGE_DB), K)
    La0, tf0 = frame_loudness(render, sr)
    end_beat = float(bmap.to_beat(np.array([tf0[-1]]))[0]) if len(La0) else 0.0
    nb = int(math.ceil(end_beat / res_beats)) + 1
    gb = np.arange(nb) * res_beats
    gt = bmap.to_sec(gb)
    p = curve_db(curve, gt)
    fixed = np.zeros(nb, dtype=bool)
    for a, b in pinned:
        fixed |= (gt >= a - 1e-6) & (gt <= b + 1e-6)
    fixed |= p <= CUT_LEVEL_DB + 1e-6
    bb = np.asarray(bar_beats(gb), dtype=np.float64) if bar_beats is not None else np.full(nb, 4.0)
    lim = None if max_db_per_bar is None else max_db_per_bar * res_beats / bb

    # per render: frame loudness without the old curve, frame -> grid
    # interpolation weights (piecewise linear in dB, like automate)
    rs = []
    for x in [render, *others]:
        La, tf = (La0, tf0) if x is render else frame_loudness(x, sr)
        u = np.interp(tf, gt, np.arange(nb, dtype=np.float64))
        i0 = np.minimum(u.astype(int), max(0, nb - 2))
        rs.append({"base": La - curve_db(curve, tf), "i0": i0, "i1": np.minimum(i0 + 1, nb - 1),
                   "w": u - i0, "lag": 0})

    def total(r: dict, p: np.ndarray) -> np.ndarray:
        return r["base"] + p[r["i0"]] * (1 - r["w"]) + p[r["i1"]] * r["w"]

    def corr_at(p: np.ndarray) -> float:
        cs = []
        for r in rs:
            Lr = total(r, p)
            c, r["lag"] = _best_lag(xe, ac._smooth(np.maximum(Lr, Lr.max() - ac.LOUDNESS_RANGE_DB), K), ml)
            cs.append(c)
        return float(np.mean(cs))

    def grad(r: dict, p: np.ndarray) -> Tuple[float, Optional[np.ndarray]]:
        Lr = total(r, p)
        mx = Lr.max()
        mask = Lr > mx - ac.LOUDNESS_RANGE_DB
        y = ac._smooth(np.maximum(Lr, mx - ac.LOUDNESS_RANGE_DB), K)
        lag = r["lag"]
        xs, ys = (xe[lag:], y) if lag >= 0 else (xe, y[-lag:])
        k = min(len(xs), len(ys))
        xc, yc = xs[:k] - xs[:k].mean(), ys[:k] - ys[:k].mean()
        nx, ny = float(np.linalg.norm(xc)), float(np.linalg.norm(yc))
        if nx < 1e-9 or ny < 1e-9:
            return 0.0, None
        c = float((xc * yc).sum() / (nx * ny))
        gy = np.zeros(len(y))
        seg = xc / (nx * ny) - c * yc / ny ** 2
        if lag >= 0:
            gy[:k] = seg
        else:
            gy[-lag:-lag + k] = seg
        gL = np.convolve(gy, ker, mode="same") * mask
        return c, (np.bincount(r["i0"], gL * (1 - r["w"]), nb) + np.bincount(r["i1"], gL * r["w"], nb))

    if lim is not None:
        p = limit_slope(p, lim, fixed)
    c0 = corr_at(curve_db(curve, gt))
    ker = np.ones(K) / K
    best_c, best_p = -2.0, p.copy()
    m1, m2 = np.zeros(nb), np.zeros(nb)
    for it in range(iters):
        out = [grad(r, p) for r in rs]
        gs = [g for _, g in out if g is not None]
        if len(gs) < len(out):
            break
        c = float(np.mean([ci for ci, _ in out]))
        if c > best_c:
            best_c, best_p = c, p.copy()
        gp = np.mean(gs, axis=0)
        d = np.diff(p)
        gp -= smooth * (np.concatenate([[0.0], d]) - np.concatenate([d, [0.0]])) * 2.0 / max(1, nb)
        gp[fixed] = 0.0
        # Adam on the ascent direction
        m1 = 0.9 * m1 + 0.1 * gp
        m2 = 0.999 * m2 + 0.001 * gp * gp
        step = lr * (m1 / (1 - 0.9 ** (it + 1))) / (np.sqrt(m2 / (1 - 0.999 ** (it + 1))) + 1e-12)
        step[fixed] = 0.0
        p = np.clip(p + step, AUTO_MIN_DB, AUTO_MAX_DB)
        if lim is not None:
            p = limit_slope(p, lim, fixed)
        if it % 50 == 49:
            corr_at(p)                       # refresh the lags
    p = best_p
    free = ~fixed
    top = float(p[free].max()) if free.any() else 0.0
    p = np.where(fixed, p, p - top)
    p = np.round(p, 1)
    c1 = corr_at(p)
    pts: List[Tuple[float, Optional[float]]] = []
    for i in range(nb):                      # drop points inside flat runs
        if 0 < i < nb - 1 and p[i] == p[i - 1] == p[i + 1]:
            continue
        pts.append((float(gt[i]), float(p[i])))
    both = free[1:] & free[:-1]
    rate = np.abs(np.diff(p))[both] * bb[:-1][both] / res_beats if both.any() else np.zeros(1)
    return pts, {"points": len(pts), "res_beats": res_beats, "smooth": smooth,
                 "max_db_per_bar": max_db_per_bar, "renders_fitted": len(rs),
                 "db_per_bar_max": round(float(rate.max()), 1),
                 "db_per_bar_p95": round(float(np.percentile(rate, 95)), 1),
                 "loud_corr_sim_before": round(c0, 4), "loud_corr_sim_after": round(c1, 4)}


# ------------------------------------------------------------------ (e) instrument gains

def instrument_roles(res: SemanticResult, stem_names: Sequence[str]) -> Dict[str, str]:
    """{instrument: stem} by role: kit -> drums; GM bass program (33-40)
    or "bass" in the name -> bass; GM piano (1-8) / guitar (25-32) ->
    piano / guitar when those stems exist; the rest -> other."""
    out: Dict[str, str] = {}
    for name, info in (res.instrument_info or {}).items():
        prog = info.program
        if info.is_drums:
            role = "drums"
        elif "bass" in name.lower() or (prog is not None and 33 <= prog <= 40):
            role = "bass"
        elif prog is not None and 1 <= prog <= 8 and "piano" in stem_names:
            role = "piano"
        elif prog is not None and 25 <= prog <= 32 and "guitar" in stem_names:
            role = "guitar"
        else:
            role = "other"
        if role in stem_names:
            out[name] = role
    return out


def predict_shares(shares: Dict[str, float], factors: Dict[str, float]) -> Dict[str, float]:
    """Group energy shares after scaling group g by factors[g] (amplitude),
    the groups taken as uncorrelated."""
    e = {g: s * factors.get(g, 1.0) ** 2 for g, s in shares.items()}
    tot = sum(e.values())
    return {g: v / tot for g, v in e.items()} if tot > 0 else dict(shares)


def fit_gains(base: str, state: MixState, render: np.ndarray, sr: int,
              stems: Dict[str, np.ndarray], render_fn: RenderFn,
              bmap: Optional[BeatMap] = None,
              others: Sequence[Tuple[np.ndarray, RenderFn]] = (),
              shares: Optional[Dict[str, float]] = None) -> Tuple[Dict[str, float], dict]:
    """Per-instrument gain factors (relative to base) from the stems.
    Each stem group's share of the render's energy comes from one render
    of the mix without that group: group ~= mix - a * rest, with a the
    least-squares level match (the master stage normalizes every
    render). The group gain moves that share toward the stem's share of
    the reference, within +-GAIN_MAX_DB.

    others: (render, render_fn) of other renderers; the shares are then
    the mean over all renderers. shares: known group shares (e.g.
    predicted from an earlier measurement); no renders are made."""
    res = analyze_tune(apply_mix(base, state, bmap))
    roles = instrument_roles(res, list(stems))
    groups = sorted(set(roles.values()))
    if len(groups) < 2:
        return {}, {"note": f"stem mapping unclear (groups: {groups})"}
    ref_total = sum(float(np.mean(x ** 2)) for x in stems.values())
    ref_share = {g: float(np.mean(stems[g] ** 2)) / max(1e-20, ref_total) for g in groups}
    measured = shares is None or any(g not in shares for g in groups)
    if measured:
        acc: Dict[str, List[float]] = {g: [] for g in groups}
        for mix, fn in [(render, render_fn), *others]:
            mix = np.asarray(mix, dtype=np.float64)
            mix_e = float(np.mean(mix ** 2))
            for g in groups:
                st = state.copy()
                for inst, role in roles.items():
                    if role == g:
                        st.gains[inst] = 0.0
                rest, sr_r = _load(fn(apply_mix(base, st, bmap)))
                if sr_r != sr:
                    rest = resample_linear(rest.astype(np.float32), sr_r, sr).astype(np.float64)
                n = min(len(mix), len(rest))
                a = float(np.dot(mix[:n], rest[:n]) / max(1e-20, float(np.dot(rest[:n], rest[:n]))))
                acc[g].append(float(np.mean((mix[:n] - a * rest[:n]) ** 2)) / max(1e-20, mix_e))
        shares = {g: float(np.mean(v)) for g, v in acc.items()}
    assert shares is not None
    factors: Dict[str, float] = {}
    for g in groups:
        if shares[g] <= 1e-6 or ref_share[g] <= 1e-6:
            continue
        db = float(np.clip(10 * math.log10(ref_share[g] / shares[g]), -GAIN_MAX_DB, GAIN_MAX_DB))
        if abs(db) >= 0.5:
            factors[g] = 10 ** (db / 20)
    gains = {inst: factors[r] * state.gains.get(inst, 1.0) for inst, r in roles.items() if r in factors}
    return gains, {"roles": roles, "shares_measured": measured,
                   "shares_raw": dict(shares), "factors": factors,
                   "render_share": {k: round(v, 3) for k, v in shares.items()},
                   "ref_share": {k: round(v, 3) for k, v in ref_share.items()},
                   "gain_db": {g: round(20 * math.log10(f), 1) for g, f in factors.items()}}


# ------------------------------------------------------------------ driver

STEPS = ("parts", "eq", "comp", "cut", "auto", "gains")
METRIC_KEYS = ("similarity_score", "chroma_similarity", "onset_correlation",
               "loudness_correlation", "spectral_correlation")


@dataclass
class FitConfig:
    rounds: int = 1
    steps: Tuple[str, ...] = STEPS
    res_beats: float = 1.0             # automation resolution, beats per point
    smooth: float = 0.02               # automation smoothness penalty
    iters: int = 400                   # automation gradient steps
    min_gain: float = 1e-4             # S must rise by more than this to keep a step
    stop_below: float = 0.002          # stop when a round adds less S than this
    objective: str = "mean"            # with extra renderers: "mean" or "min" of their S
    max_db_per_bar: Optional[float] = None   # automation slope limit (None: no limit)
    remeasure_gains: bool = False      # False: later rounds predict group shares (no renders)
    auto_skip_below: float = 0.004     # round >= 2: skip auto if the simulated loudness
                                       # correlation rises less than this (saves a render)
    eq_skip_below_db: float = 0.5      # round >= 2: skip eq if the refit lowers the rms
                                       # spectral error (dB) by less than this (saves a render;
                                       # refits predicted under 0.4 dB lowered S, 1.4 dB raised it)
    eq_probe_renders: int = 12         # S-gated search around the spectral eq fit: at most
                                       # this many renders per eq step (0: off)
    eq_probe_db: float = 2.0           # step of that search (dB per band move)
    gain_half_step: bool = True        # gains step: also render the half step, keep the better
    jobs: int = 1                      # renders run at once (renderers / gain groups)


def load_mono(path: str) -> Tuple[np.ndarray, int]:
    """A rendered WAV as float64 mono and its sample rate."""
    x, sr = load_wav_mono(path)
    return np.asarray(x, dtype=np.float64), sr


_load = load_mono


def _cut_spans(curve: Optional[List[Tuple[float, Optional[float]]]]) -> List[Tuple[float, float]]:
    """(start, end) seconds of the runs of cut (<= -80 dB) points."""
    spans: List[Tuple[float, float]] = []
    run: List[float] = []
    for t, v in (curve or []) + [(math.inf, 0.0)]:
        if v is None or v <= CUT_LEVEL_DB + 1e-6:
            run.append(t)
        elif run:
            spans.append((run[0], run[-1]))
            run = []
    return spans


def _merge_cuts(fitted: List[Tuple[float, Optional[float]]],
                curve: Optional[List[Tuple[float, Optional[float]]]]) -> List[Tuple[float, Optional[float]]]:
    """Fitted points outside the cut spans plus the curve's own points
    inside them (a 1-beat grid would smear a cut)."""
    spans = _cut_spans(curve)
    if not spans or not curve:
        return fitted
    inside = lambda t: any(a - 1e-6 <= t <= b + 1e-6 for a, b in spans)   # noqa: E731
    pts = [p for p in fitted if not inside(p[0])] + [p for p in curve if inside(p[0])]
    return sorted(pts, key=lambda p: p[0])


def fit_replica(ref: np.ndarray, sr_ref: int, tune_text: str, render_fn: RenderFn,
                render_path: Optional[str] = None, stems: Optional[Dict[str, np.ndarray]] = None,
                config: Optional[FitConfig] = None,
                parts_fn: Optional[Callable[[str], Tuple[str, dict]]] = None,
                log: Callable[[str], None] = print,
                others: Optional[Dict[str, RenderFn]] = None,
                gate_name: str = "gate") -> Tuple[str, dict]:
    """Fit the mix of tune_text to ref (mono, sr_ref).

    render_fn: tune text -> rendered WAV path. render_path: an existing
    render of tune_text (else it is rendered once). stems: {stem: mono}
    of the reference without vocals, for the gains step. parts_fn: tune
    text -> (text, info), content fixes (src/replica_parts.py), run as
    the "parts" step on the tune without the fitted mix. Every step is
    rendered and kept only if S rises. Returns the fitted text and a
    report {"S0", "S", "tempo_bpm", "steps": [...], "final_metrics"}.

    others: {name: render_fn} of more renderers. Every candidate is then
    rendered by all of them, the gate is config.objective ("mean" or
    "min") of their S, and the eq, comp, auto and gains steps measure on
    all renders, so the fitted mix carries over between renderers.
    report["S0"] / ["S"] are then the objective; report["by_renderer"]
    holds each renderer's S."""
    cfg = config or FitConfig()
    ref = np.asarray(ref, dtype=np.float64)
    fns: List[Tuple[str, RenderFn]] = [(gate_name, render_fn)] + list((others or {}).items())
    combine = min if cfg.objective == "min" else (lambda v: float(np.mean(v)))
    if cfg.objective not in ("mean", "min"):
        raise ValueError(f"objective must be mean or min, not {cfg.objective!r}")

    def evaluate(t: str, first_path: Optional[str] = None):
        """[(wav mono, sr)], [metrics] of t on every renderer, objective."""
        jobs: List[Callable[[], str]] = [
            (lambda p=first_path: p) if (i == 0 and first_path) else (lambda f=f: f(t))
            for i, (_, f) in enumerate(fns)]
        if cfg.jobs > 1 and len(jobs) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(min(cfg.jobs, len(jobs))) as ex:
                paths = list(ex.map(lambda j: j(), jobs))
        else:
            paths = [j() for j in jobs]
        xs = [_load(p) for p in paths]
        ms = [score(ref, sr_ref, x, r) for x, r in xs]
        return xs, ms, combine([m["S"] for m in ms])

    base, state = split_fitted(tune_text)
    text = tune_text
    curs, bests, J = evaluate(text, render_path)
    best = bests[0]
    each = lambda ms: {n: round(float(m["S"]), 4) for (n, _), m in zip(fns, ms)}  # noqa: E731
    log(f"start: S={J:.4f} {str(each(bests)) + ' ' if len(fns) > 1 else ''}(score {best['similarity_score']:.1f}, "
        f"chroma {best['chroma_similarity']:.3f}, onset {best['onset_correlation']:.3f}, "
        f"loudness {best['loudness_correlation']:.3f})")
    report: dict = {"S0": J, "steps": [], "tempo_bpm": read_tempo(text)}
    if len(fns) > 1:
        report["objective"] = cfg.objective
        report["by_renderer"] = {n: {"S0": s} for n, s in each(bests).items()}
    gain_shares: Optional[Dict[str, float]] = None    # last measured / predicted group shares
    rejected: Dict[str, float] = {}                   # candidates rendered and dropped -> their S
    for rnd in range(1, cfg.rounds + 1):
        j_round = J
        for step in cfg.steps:
            if (step == "gains" and not stems) or (step == "parts" and parts_fn is None):
                continue
            cur, sr = curs[0]
            e, a, sr_e = match_rates(ref, sr_ref, cur, sr)
            alts = [x if r == sr_e else resample_linear(x.astype(np.float32), r, sr_e).astype(np.float64)
                    for x, r in curs[1:]]
            res = analyze_tune(text)
            bmap = BeatMap(res, len(a) / sr_e)
            cand_base, cand_state = base, state.copy()
            half_state: Optional[MixState] = None
            info: dict = {}
            cand: Optional[str] = None
            try:
                if step == "parts":
                    assert parts_fn is not None
                    cand_base, info = parts_fn(base)
                elif step == "eq":
                    bands, info = fit_eq(e, a, sr_e, state.eq, others=alts)
                    pred = info.get("predicted_gain_db")
                    if rnd > 1 and pred is not None and pred < cfg.eq_skip_below_db:
                        info["note"] = f"predicted spectral gain {pred:+.3f} dB below {cfg.eq_skip_below_db}"
                        raise _Skip()
                    cand_state.eq = bands
                elif step == "comp":
                    comp, info = fit_compressor(e, a, sr_e, others=alts)
                    if comp is not None:
                        cand_state.compressor = comp
                elif step == "cut":
                    pts, info = fit_cut(e, a, sr_e, master_curve(res))
                    if pts is not None:
                        cand_state.automation = pts
                elif step == "auto":
                    curve = master_curve(res)
                    pts, info = fit_automation(e, a, sr_e, bmap, curve, cfg.res_beats, cfg.smooth,
                                               cfg.iters, pinned=_cut_spans(curve), others=alts,
                                               max_db_per_bar=cfg.max_db_per_bar,
                                               bar_beats=lambda b, r=res: bar_beats_at(r, b))
                    gain = info["loud_corr_sim_after"] - info["loud_corr_sim_before"]
                    if rnd > 1 and gain < cfg.auto_skip_below:
                        info["note"] = f"simulated loudness gain {gain:+.4f} below {cfg.auto_skip_below}"
                        raise _Skip()
                    cand_state.automation = _merge_cuts(pts, curve)
                elif step == "gains":
                    assert stems is not None
                    known = None if cfg.remeasure_gains else gain_shares
                    gains, info = fit_gains(base, state, a, sr_e, stems, render_fn, bmap,
                                            others=list(zip(alts, [f for _, f in fns[1:]])),
                                            shares=known)
                    cand_state.gains.update(gains)
                    if cfg.gain_half_step and gains:
                        half_state = state.copy()
                        half_state.gains.update({i: g0 * math.sqrt(g / g0) if g0 > 0 else g for i, g in gains.items()
                                                 for g0 in [state.gains.get(i, 1.0)]})
                cand = apply_mix(cand_base, cand_state, bmap)
                analyze_tune(cand)            # must still compile
            except _Skip:
                cand = None
            except Exception as ex:          # a step that cannot run is skipped, not fatal
                info = {"error": f"{type(ex).__name__}: {ex}"}
                cand = None
            raw = info.pop("shares_raw", None) if step == "gains" else None
            factors = info.pop("factors", {}) if step == "gains" else {}
            entry = {"round": rnd, "step": step, "S_before": J, "info": info}
            if raw is not None:
                gain_shares = raw
            if cand in rejected:
                info["note"] = "same candidate as an earlier dropped one"
            if cand is None or cand == text or cand in rejected:
                entry.update(S_after=None, kept=False)
                why = info.get("note") or info.get("error") or "nothing to change"
                log(f"round {rnd} {step:5s}: no change ({why})")
                report["steps"].append(entry)
                continue
            xs, ms, J2 = evaluate(cand)
            if step == "gains" and half_state is not None:
                half = apply_mix(cand_base, half_state, bmap)
                if half != cand:
                    xs_h, ms_h, J_h = evaluate(half)
                    info["half_step_S"] = round(J_h, 4)
                    info["full_step_S"] = round(J2, 4)
                    if J_h > J2:
                        cand, cand_state, xs, ms, J2 = half, half_state, xs_h, ms_h, J_h
                        factors = {g: math.sqrt(f) for g, f in factors.items()}
                        info["chosen"] = "half"
            if step == "eq" and cfg.eq_probe_renders > 0:
                info["refit_S"] = round(J2, 4)
                if J2 <= J:                  # the refit is worse: search from the current bands
                    rejected[cand] = J2
                    cand, cand_base, cand_state, xs, ms, J2 = text, base, state.copy(), curs, bests, J
                info["probe_start"] = "current" if cand == text else "refit"
                cand, cand_state, xs, ms, J2 = _probe_eq(cand, cand_base, cand_state, xs, ms, J2,
                                                         evaluate, bmap, cfg, info, rejected)
            kept = J2 > J + cfg.min_gain
            entry.update(S_after=J2, kept=kept, metrics={k: round(float(ms[0][k]), 4) for k in METRIC_KEYS})
            if len(fns) > 1:
                entry["S_each"] = each(ms)
            log(f"round {rnd} {step:5s}: S {J:.4f} -> {J2:.4f} {str(each(ms)) + ' ' if len(fns) > 1 else ''}"
                f"{'kept' if kept else 'dropped'}")
            if not kept and cand != text:
                rejected[cand] = J2
            if kept:
                text, curs, bests, J = cand, xs, ms, J2
                base, state = cand_base, cand_state
                if step == "parts":
                    gain_shares = None       # new notes: shares must be measured again
                elif step == "gains" and gain_shares is not None:
                    gain_shares = predict_shares(gain_shares, factors)
            report["steps"].append(entry)
        if J - j_round < cfg.stop_below:
            break
    report["S"] = J
    if len(fns) > 1:
        for n, s in each(bests).items():
            report["by_renderer"][n]["S"] = s
    report["final_metrics"] = {k: round(float(bests[0][k]), 4) for k in METRIC_KEYS}
    return text, report


def _probe_eq(cand, cand_base, cand_state, xs, ms, J2, evaluate, bmap, cfg, info, seen=None):
    """S-gated coordinate search around the spectral eq fit: band by band
    (low to high), move the gain by +eq_probe_db while S rises, else by
    -eq_probe_db while S rises (so a climb is never cut short by a per-band
    budget); stop after eq_probe_renders renders in all. seen: {text: S}
    of candidates already rendered and dropped; they are not rendered
    again. The
    spectral fit's target is the spectrum, not S; on some renderers the two
    disagree (munbe_vaa sf2: S wanted the lowshelf 2.5 dB higher)."""
    budget = cfg.eq_probe_renders
    tried = []
    start = J2
    for i in range(len(EQ_FIT_BANDS)):
        for sign in (1.0, -1.0):
            moved = False
            while budget > 0:
                bands = shift_eq_band(cand_state.eq, i, sign * cfg.eq_probe_db)
                if bands is None:
                    break
                st = cand_state.copy()
                st.eq = bands
                c2 = apply_mix(cand_base, st, bmap)
                if seen is not None and c2 in seen and seen[c2] <= J2 + cfg.min_gain:
                    tried.append({"band": f"{EQ_FIT_BANDS[i][0]} {EQ_FIT_BANDS[i][1]:g}",
                                  "delta_db": sign * cfg.eq_probe_db, "S": round(seen[c2], 4),
                                  "better": False, "cached": True})
                    break
                xs2, ms2, J3 = evaluate(c2)
                budget -= 1
                better = J3 > J2 + cfg.min_gain
                if not better and seen is not None:
                    seen[c2] = J3
                tried.append({"band": f"{EQ_FIT_BANDS[i][0]} {EQ_FIT_BANDS[i][1]:g}",
                              "delta_db": sign * cfg.eq_probe_db, "S": round(J3, 4), "better": better})
                if not better:
                    break
                cand, cand_state, xs, ms, J2 = c2, st, xs2, ms2, J3
                moved = True
            if moved or budget <= 0:
                break
        if budget <= 0:
            break
    info["probe"] = tried
    info["probe_gain"] = round(J2 - start, 4)
    if J2 > start:
        info["bands"] = [_eq_line(b) for b in cand_state.eq]
    return cand, cand_state, xs, ms, J2


class _Skip(Exception):
    """A step decided not to render a candidate (note in its info)."""
