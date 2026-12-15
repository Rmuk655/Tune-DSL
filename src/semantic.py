"""
Tune DSL — Semantic analysis.

Takes a Program AST and produces a SemanticResult:
  - tempo_bpm: float
  - instruments: {name: waveform}
  - note_events: {pattern_name: [NoteEvent, ...]}   (repeat unrolled, flat;
    first player's view; note_events[(instrument, pattern)] gives each
    player's own view, ARCH-005)
  - plays: [(instrument_name, pattern_name), ...]

A NoteEvent is (freq_hz | None, start_beat, duration_beats, waveform).
freq_hz is None for a rest. Chords expand into multiple simultaneous
NoteEvents sharing the same start_beat.

This stage evaluates all expressions down to plain floats (constant
folding over `let` variables) — there is no runtime variable state in
Tune v1, so everything resolvable now, is resolved now.

Contract v2 (docs/architecture/INTERFACES.md, "NoteEvent v2"): the
result also carries `tracks` (one Track per play, with absolute times,
the playing instrument's own waveform/envelope, exact MIDI numbers and
start_sec/dur_sec from the tempo map), `instrument_info`, `tempo_map`,
`time_sigs`, `total_beats`/`total_sec`, `features` and `stereo`. The
legacy fields above keep their exact meaning and contents.

Lowering pipeline for the v2 syntax (tempo map, time signatures, ties,
tuplets, `use`, play scheduling, sections/song, drum kits, mix options,
per-instrument effects):
  1. _collect_decls: declarations, options, tempo/time points, effects.
  2. templates: each played pattern is flattened once into instrument-free
     template events (`use` inlined, ties merged, tuplets scaled). Track
     templates use exact fractions.Fraction positions, so triplets add up
     with no float drift; the legacy note_events view uses the old float
     arithmetic so its contents stay exactly as before.
  3. layout: the song cursor places sections (whole bars), building the
     time-signature map and song tempo points; `at bar` resolves through it.
  4. tempo map: sec(b) = seg.sec + (b - seg.beat) * (60.0 / seg.bpm) on a
     constant segment; on a tempo ramp (bpm linear in beats) the exact
     integral seg.sec + 60 L / d * log1p(d x / (L p0)), see _ramp_sec.
  5. tracks: one Track per scheduled play, with its own instrument,
     transpose, offset, repeat and velocity multiplier.
"""

import difflib
import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Optional, List, Dict, Tuple, Union

from ast_nodes import (
    Program, TempoStmt, TempoRampStmt, InstrumentDecl, LetStmt, PatternDecl, PlayStmt,
    NoteStmt, ChordStmt, RestStmt, RepeatStmt, EffectStmt, SlideStmt, StrumStmt,
    TimeSigStmt, TupletStmt, UseStmt, HitStmt, SectionDecl, SongDecl, SongSection,
    HumanizeStmt, EqStmt, CompressStmt, DuckStmt, MasterStmt,
    AutomateStmt, FadeStmt, BusStmt, SendStmt,
    Num, Ident, Pitch, BinOp, UnaryOp,
)
import mixing
from expand import expand, ExpandError
from indian_kit import INDIAN_KIT
from pitch import (pitch_to_freq, pitch_to_midi, midi_to_freq, freq_to_midi,
                   midi_to_pitch_name, PitchError)

from reference import TIMBRES

VALID_WAVEFORMS = {"sine", "square", "saw", "triangle", "pulse", "noise", "kit", *TIMBRES}
# warmpad without an `envelope` swells in and fades out slowly (seconds)
WARMPAD_ENVELOPE = (0.3, 0.5)
EFFECT_ARITY = {"lowpass": 1, "delay": 2, "highpass": 1, "distortion": 1, "tremolo": 2,
                "reverb": 2}
MAX_EFFECT_TAIL_SEC = 30.0  # longest reverb decay or delay time
EFFECT_SAMPLE_RATE = mixing.SAMPLE_RATE  # delay and reverb lengths round to samples
EFFECT_CUTOFF_HZ = (10.0, 20000.0)       # lowpass/highpass cutoff, as for eq
MAX_DISTORTION_DRIVE = 100.0             # tanh(drive) is 1.0 long before this
MAX_TREMOLO_RATE_HZ = 100.0
TEMPO_RANGE_BPM = (1.0, 2400.0)          # 2400 bpm = 40 beats a second
MAX_VELOCITY = 10.0                       # per @ value: +20 dB over full volume
DEFAULT_STRUM_DELAY_SEC = 0.02
MAX_UNROLLED_EVENTS = 1_000_000          # per pattern / play after repeat and use unrolling
MAX_SONG_SEC = 3600.0                     # longest song: one hour
_MAX_EXACT = Fraction(10) ** 300   # beyond this a duration no longer fits a float

# Every word SemanticResult.features may hold (backends gate on these).
FEATURE_NAMES = frozenset({
    "slide", "envelope", "kit", "pan", "track_effects", "reverb", "tempo_map",
    "time", "tie", "tuplet", "use", "arrangement", "transpose", "gain", "program",
    "vibrato", "bend", "humanize", "eq", "compress", "duck", "master",
    "automation", "bus", "tempo_ramp",
})

# Drum-kit piece name -> General MIDI percussion key (channel 10).
KIT_GM_NOTES: Dict[str, int] = {
    "kick": 36, "rim": 37, "snare": 38, "clap": 39, "hihat": 42,
    "pedalhat": 44, "lowtom": 45, "openhat": 46, "midtom": 47,
    "crash": 49, "hitom": 50, "ride": 51, "tambourine": 54,
    "cowbell": 56, "shaker": 82,
    # Indian pieces (indian_kit.INDIAN_KIT): GM has no tabla or mridangam, so
    # each stroke maps to the closest hand-drum note (bongo, conga, timbale,
    # agogo, floor tom). The kit's `tune` and the bayan glide are not sent.
    "na": 65, "tin": 63, "tun": 60, "ge": 64, "ka": 62, "dha": 66, "dhin": 61,
    "tha": 41, "thom": 43, "nam": 65, "dheem": 63, "chapu": 67,
}
# Kit pieces whose pitch follows the kit's `tune` option.
TUNED_KIT_PIECES = frozenset(INDIAN_KIT)


class SemanticError(Exception):
    def __init__(self, msg, line: Optional[int] = 0):
        super().__init__(f"SemanticError at line {line}: {msg}" if line else f"SemanticError: {msg}")
        self.msg = msg
        self.line = line
        self.called = False      # the pattern call it came from is named in msg

    def note_call(self, instance: str, call_line: int):
        """Name the (innermost) template call whose body raised this error,
        like expansion errors do: the arguments usually need fixing."""
        if self.called:
            return
        self.called = True
        self.msg = f"{self.msg} (in {instance}, called at line {call_line})"
        line = self.line
        self.args = (f"SemanticError at line {line}: {self.msg}" if line
                     else f"SemanticError: {self.msg}",)


@dataclass
class NoteEvent:
    freq_hz: Optional[float]   # None == rest
    start_beat: float
    duration_beats: float
    waveform: str
    velocity: float = 1.0        # 0..1 volume multiplier, default full volume
    slide_from_freq: Optional[float] = None  # if set, glide from this freq to freq_hz
    attack_sec: Optional[float] = None       # None -> backend's default envelope
    release_sec: Optional[float] = None      # None -> backend's default envelope
    # v2 fields (set on SemanticResult.tracks events; None on legacy note_events)
    start_sec: Optional[float] = None        # absolute seconds via tempo map; None -> beats*60/tempo
    dur_sec: Optional[float] = None
    midi_note: Optional[int] = None          # exact MIDI key after transpose; GM drum note for hits
    drum: Optional[str] = None               # kit piece name; freq_hz is None for hits
    drum_tune: Optional[float] = None        # kit `tune` Hz for TUNED_KIT_PIECES, else None
    instrument: Optional[str] = None
    track: Optional[int] = None              # index into SemanticResult.tracks
    # expressive pitch (None = steady pitch, the old behavior)
    vibrato: Optional[Tuple[float, float, float]] = None   # (rate Hz, depth semitones, delay sec)
    bend: Optional[Tuple[Tuple[float, float], ...]] = None  # ((note fraction 0..1, semitones), ...)


def is_rest(ev: NoteEvent) -> bool:
    return ev.freq_hz is None and ev.drum is None


@dataclass
class InstrumentInfo:
    name: str
    waveform: str                            # 'kit' for drums
    attack_sec: Optional[float] = None
    release_sec: Optional[float] = None
    gain: float = 1.0
    pan: float = 0.0                         # -1 left .. 1 right
    program: Optional[int] = None            # 1-based GM program (kit: GM drum kit)
    effects: list = field(default_factory=list)  # [(name, [float])] track chain, in order
    vibrato: Optional[Tuple[float, float, float]] = None   # default note vibrato, or None
    tune_hz: Optional[float] = None          # kit only: treble-head pitch of the Indian pieces
    eq: list = field(default_factory=list)   # [mixing.EqBand] after the effects, in order
    compressor: Optional["mixing.Compressor"] = None   # `compress ... on`
    duck: Optional["mixing.Compressor"] = None         # `duck from ... on` (key set)
    volume: Optional[list] = None            # volume automation segments (mixing), or None
    sends: list = field(default_factory=list)   # [(bus index, linear gain, pre)] in order

    @property
    def is_drums(self) -> bool:
        return self.waveform == "kit"


@dataclass
class Track:
    index: int
    instrument: str
    pattern: str
    start_beat: float
    transpose: int = 0
    events: list = field(default_factory=list)   # absolute times, sorted by start_beat
    # scoped effects (`pattern ... with`, then `play ... with`), run on this
    # track's stem after the instrument's own effects; [] = none
    effects: list = field(default_factory=list)  # [(name, [float])] in order


@dataclass
class TempoPoint:
    beat: float
    bpm: float
    sec: float
    # tempo ramp (ARCH-016): bpm rises or falls linearly in beats from `bpm`
    # at `beat` to `ramp_to` at `ramp_end` (the next point's beat). None on
    # a constant segment, so step maps and legacy results are unchanged.
    ramp_to: Optional[float] = None
    ramp_end: Optional[float] = None


@dataclass
class TimeSig:
    beat: float
    bar: int                                 # 1-based bar number where it takes effect
    num: int
    den: int


class NoteEventsView(dict):
    """Legacy note_events: {pattern_name: events} (first player's view), and
    view[(instrument, pattern)] for the events as that instrument plays them
    (its own waveform/envelope, ARCH-005). Iteration, len and the bare-name
    keys are unchanged; the per-player lists live in `by_play`."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.by_play: Dict[Tuple[str, str], List["NoteEvent"]] = {}

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return self.by_play[key]
        return super().__getitem__(key)

    def __contains__(self, key):
        if isinstance(key, tuple):
            return key in self.by_play
        return super().__contains__(key)

    def get(self, key, default=None):
        return self[key] if key in self else default


@dataclass
class SemanticResult:
    tempo_bpm: float
    instruments: Dict[str, str]
    note_events: Dict[str, List[NoteEvent]]
    plays: List[Tuple[str, str]]
    effects: Optional[List[Tuple[str, List[float]]]] = None
    dce_eliminated: int = 0
    # v2 fields. None means "derive from the legacy fields" in __post_init__,
    # so a hand-built legacy SemanticResult still has a full v2 view.
    tempo_map: Optional[List[TempoPoint]] = None
    time_sigs: Optional[List[TimeSig]] = None
    instrument_info: Optional[Dict[str, InstrumentInfo]] = None
    tracks: Optional[List[Track]] = None
    total_beats: Optional[float] = None      # max track end, trailing rests included
    total_sec: Optional[float] = None
    features: Optional[frozenset] = None
    stereo: bool = False                     # True iff any instrument pan != 0
    feature_lines: Optional[Dict[str, int]] = None  # feature -> first source line (0 = unknown)
    master: Optional["mixing.Master"] = None # master stage, or None: peak normalize to 0.95
    buses: Optional[list] = None             # [mixing.Bus] send buses, in declaration order
    master_volume: Optional[list] = None     # master volume automation segments, or None
    bandlimit: bool = False                  # polyBLEP oscillators (tune.py --bandlimit)

    def __post_init__(self):
        if self.feature_lines is None:
            self.feature_lines = {}
        if self.effects is None:
            self.effects = []
        if self.buses is None:
            self.buses = []
        if self.tempo_map is None:
            self.tempo_map = [TempoPoint(0.0, self.tempo_bpm, 0.0)]
        if self.time_sigs is None:
            self.time_sigs = [TimeSig(0.0, 1, 4, 4)]
        if self.instrument_info is None:
            self.instrument_info = {name: InstrumentInfo(name, wf)
                                    for name, wf in self.instruments.items()}
        if self.tracks is None:
            self.tracks = _tracks_from_legacy(self)
        if self.total_beats is None:
            self.total_beats = max((ev.start_beat + ev.duration_beats
                                    for t in self.tracks for ev in t.events), default=0.0)
        if self.total_sec is None:
            self.total_sec = _beat_to_sec(self.tempo_map, self.total_beats)
        if self.features is None:
            self.features = _event_features(self.tracks)


# -- v2 helpers (shared with midi_export, sf2_render, transcribe_eval) --

def _segment_index(tempo_map, beat) -> int:
    i = 0
    while i + 1 < len(tempo_map) and tempo_map[i + 1].beat <= beat:
        i += 1
    return i


# Tempo ramp math (ARCH-016). On a ramp segment of L = ramp_end - beat
# beats from p0 = bpm to p1 = ramp_to, the tempo is linear in beats:
#     bpm(b) = p0 + d * x / L,   d = p1 - p0,   x = b - beat.
# A beat lasts 60 / bpm(b) seconds, so the time is the exact integral
#     t(b) = sec + 60 * L / d * ln(bpm(b) / p0)
#          = sec + 60 * L / d * log1p(d * x / (L * p0)),
# and its inverse is x = L * p0 / d * expm1(d * (t - sec) / (60 * L)).
# log1p/expm1 keep full precision for gentle ramps (d * x small). The
# whole ramp takes 60 * L * ln(p1 / p0) / d seconds: L beats at the
# logarithmic mean of p0 and p1. A segment with p1 == p0 is stored as a
# constant one (ramp_to None), so d is never 0 here.

def _ramp_sec(seg, beat) -> float:
    L = seg.ramp_end - seg.beat
    d = seg.ramp_to - seg.bpm
    return (60.0 * L / d) * math.log1p(d * (beat - seg.beat) / (L * seg.bpm))


def _beat_to_sec(tempo_map, beat) -> float:
    # keep this exact operation order: with one tempo point it is
    # 0.0 + beat * (60.0 / bpm), bit-identical to the backends'
    # beats_to_seconds, so old renders and C++/MLIR parity are unchanged
    seg = tempo_map[_segment_index(tempo_map, beat)]
    if seg.ramp_to is not None:
        return seg.sec + _ramp_sec(seg, beat)
    return seg.sec + (beat - seg.beat) * (60.0 / seg.bpm)


def _span_sec(tempo_map, start, dur) -> float:
    i = _segment_index(tempo_map, start)
    end = start + dur
    if tempo_map[i].ramp_to is None and (i + 1 >= len(tempo_map)
                                         or tempo_map[i + 1].beat >= end):
        return dur * (60.0 / tempo_map[i].bpm)   # inside one segment: legacy formula
    return _beat_to_sec(tempo_map, end) - _beat_to_sec(tempo_map, start)


def _sec_to_beat(tempo_map, sec) -> float:
    i = 0
    while i + 1 < len(tempo_map) and tempo_map[i + 1].sec <= sec:
        i += 1
    seg = tempo_map[i]
    if seg.ramp_to is not None:
        L = seg.ramp_end - seg.beat
        d = seg.ramp_to - seg.bpm
        return seg.beat + (L * seg.bpm / d) * math.expm1(d * (sec - seg.sec) / (60.0 * L))
    return seg.beat + (sec - seg.sec) * (seg.bpm / 60.0)


def _tempo_at(tempo_map, beat) -> float:
    """Instantaneous tempo (bpm) at a beat: a segment's bpm, or the
    linear ramp value inside a ramp."""
    seg = tempo_map[_segment_index(tempo_map, beat)]
    if seg.ramp_to is None:
        return seg.bpm
    return seg.bpm + (seg.ramp_to - seg.bpm) * (beat - seg.beat) / (seg.ramp_end - seg.beat)


def _shift_beat(tempo_map, beat, offset_sec, legacy):
    """Beat `offset_sec` seconds after `beat`. Outside a ramp this is
    `legacy(bpm)`, the caller's own step-map formula (kept bit for bit);
    inside a ramp the shift goes through seconds exactly."""
    seg = tempo_map[_segment_index(tempo_map, beat)]
    if seg.ramp_to is None:
        return legacy(seg.bpm)
    return _sec_to_beat(tempo_map, _beat_to_sec(tempo_map, beat) + offset_sec)


def tempo_at(result: "SemanticResult", beat: float) -> float:
    """Instantaneous tempo (bpm) at a beat position, through result.tempo_map."""
    return _tempo_at(result.tempo_map, beat)


def beat_to_sec(result: SemanticResult, beat: float) -> float:
    """Absolute seconds of a beat position, through result.tempo_map."""
    return _beat_to_sec(result.tempo_map, beat)


def bar_to_beat(result: SemanticResult, bar: float) -> float:
    """Beat position of a 1-based (possibly fractional) bar number,
    through result.time_sigs. Bar length in beats is num*4/den."""
    if bar < 1:
        raise ValueError(f"bar numbers are 1-based, got {bar!r}")
    assert result.time_sigs is not None  # filled by __post_init__
    ts = result.time_sigs[0]
    for cand in result.time_sigs[1:]:
        if cand.bar <= bar:
            ts = cand
    return ts.beat + (bar - ts.bar) * (ts.num * 4 / ts.den)


def _finish_track_events(events, instrument, index, tempo_map):
    """Sort a track's events and fill instrument/track/start_sec/dur_sec."""
    events.sort(key=lambda ev: ev.start_beat)
    for ev in events:
        ev.instrument = instrument
        ev.track = index
        ev.start_sec = _beat_to_sec(tempo_map, ev.start_beat)
        ev.dur_sec = _span_sec(tempo_map, ev.start_beat, ev.duration_beats)
    return events


def _tracks_from_legacy(result: SemanticResult) -> List[Track]:
    """One beat-0 Track per play, built from note_events (for hand-built
    results). Uses the player's own waveform; midi_note is the nearest
    key of freq_hz. The analyzer builds its tracks directly instead."""
    tracks = []
    for index, (instrument, pattern) in enumerate(result.plays):
        events = []
        for ev in result.note_events.get(pattern, []):
            midi = ev.midi_note
            if midi is None and ev.freq_hz is not None:
                midi = freq_to_midi(ev.freq_hz)
            events.append(replace(ev, waveform=result.instruments.get(instrument, ev.waveform),
                                  midi_note=midi))
        _finish_track_events(events, instrument, index, result.tempo_map)
        tracks.append(Track(index, instrument, pattern, 0.0, 0, events))
    return tracks


def _event_features(tracks) -> frozenset:
    features = set()
    for t in tracks:
        for ev in t.events:
            if ev.slide_from_freq is not None:
                features.add("slide")
            if ev.attack_sec is not None or ev.release_sec is not None:
                features.add("envelope")
            if ev.vibrato is not None:
                features.add("vibrato")
            if ev.bend is not None:
                features.add("bend")
    return frozenset(features)


def has_pitch_mod(ev) -> bool:
    """True when a note's pitch moves under vibrato or a bend curve."""
    return ev.vibrato is not None or ev.bend is not None


def bend_segments(bend):
    """((x, y, slope), ...) for a bend curve: y + slope*(u - x) holds from x
    up to the next point; the last point holds its value (slope 0)."""
    out = []
    for j, (x, y) in enumerate(bend):
        if j + 1 < len(bend):
            x2, y2 = bend[j + 1]
            out.append((x, y, (y2 - y) / (x2 - x)))
        else:
            out.append((x, y, 0.0))
    return tuple(out)


def pitch_offset_semis(ev, t):
    """Semitone offset of a modulated note at t seconds after its onset (a
    scalar version of the backends' curve, used by MIDI and sf2 export)."""
    semis = 0.0
    if ev.bend is not None:
        u = t / ev.dur_sec if ev.dur_sec else 0.0
        segs = bend_segments(ev.bend)
        semis = segs[0][1]
        for x, y, slope in segs:
            if u >= x:
                semis = y + slope * (u - x)
    if ev.vibrato is not None:
        rate, depth, delay = ev.vibrato
        if t >= delay:
            semis += depth * math.sin(2.0 * math.pi * rate * (t - delay))
    return semis


def max_pitch_offset(ev) -> float:
    """Upper bound of |pitch_offset_semis| over the note."""
    m = 0.0
    if ev.bend is not None:
        m = max(abs(y) for _, y in ev.bend)
    if ev.vibrato is not None:
        m += abs(ev.vibrato[1])
    return m


@dataclass
class _TEv:
    """One template event: an instrument-free note/hit/rest at a position
    relative to the pattern start (Fraction in exact mode, float in legacy
    mode). Strum notes keep their offset in seconds (strum_i * strum_sec)
    so each track converts it with its own local tempo."""
    pos: object
    dur: object
    midi: Optional[int]                      # None for rests and hits
    drum: Optional[str]                      # kit piece name for hits
    vel: float
    slide_from: Optional[int] = None         # MIDI number the slide glides from
    strum_i: Optional[int] = None
    strum_sec: float = 0.0
    line: int = 0
    # per-note vibrato (overrides the instrument's); () = `vib 0 0`: none on this note
    vib: Optional[Union[Tuple[float, float, float], Tuple[()]]] = None
    bend: Optional[Tuple[Tuple[float, float], ...]] = None


@dataclass
class _Template:
    events: list
    length: Union[Fraction, float]           # cursor end (trailing rests count)
    pitched_line: int = 0                    # first note/chord/slide/strum line, 0 = none
    hit_line: int = 0                        # first hit line, 0 = none
    # `use` of a pattern with `with` effects (exact templates only): its
    # notes go to a part of their own, [(pattern, effect chain, events)],
    # one part per (pattern, chain) in first-use order; each part becomes
    # a track of its own after all the play tracks (ARCH-015a)
    parts: list = field(default_factory=list)


class _FlatState:
    """Cursor state threaded through one template flatten, including across
    repeat bodies and `use` boundaries (ties and slides see the previous
    statement in performance order)."""

    def __init__(self, exact: bool, name: str):
        self.exact = exact
        self.t = Fraction(0) if exact else 0.0
        self.events: List[_TEv] = []
        self.last_midi: Optional[int] = None
        self.pending: Dict[int, _TEv] = {}   # tied pitches waiting for their continuation
        self.pending_line = 0
        self.stack = [name]                  # `use` chain, for cycle detection
        self.pitched_line = 0
        self.hit_line = 0
        self.steps = 0                       # repeat iterations, for the unroll limit
        # scoped `use` parts: (pattern, chain) -> events; chain is the used
        # pattern's `with` effects, then those of every enclosing used one
        self.parts: Dict[Tuple[str, tuple], List[_TEv]] = {}
        self.chain: tuple = ()
        self.moved = 0                       # events in parts, for the unroll limit


def _is_pow2(n: int) -> bool:
    return n >= 1 and (n & (n - 1)) == 0


def _did_you_mean(name, candidates) -> str:
    """"; did you mean 'x'?" naming the closest candidate, or "" when none is close."""
    close = difflib.get_close_matches(str(name), sorted(candidates), n=1)
    return f"; did you mean {close[0]!r}?" if close else ""


class Analyzer:
    def __init__(self, program: Program, template_names=()):
        self.program = program
        # parameterized pattern names (expand drops unused templates)
        self.template_names = frozenset(template_names)
        self.let_vars: Dict[str, float] = {}
        self.let_q: Dict[str, Fraction] = {}           # exact twins of let_vars
        self.instruments: Dict[str, str] = {}
        self.info: Dict[str, InstrumentInfo] = {}
        self.inst_lines: Dict[str, int] = {}
        self.patterns: Dict[str, PatternDecl] = {}
        self.sections: Dict[str, SectionDecl] = {}
        self.song: Optional[SongDecl] = None
        self.tempo_stmts: List[Tuple[TempoStmt, float]] = []
        # tempo ramps: (stmt, start bpm or None, end bpm, song cursor or None)
        self.tempo_ramps: List[tuple] = []
        self.time_stmts: List[TimeSigStmt] = []
        self.top_plays: List[PlayStmt] = []
        self.track_effects: List[Tuple[EffectStmt, List[float]]] = []
        self.pattern_fx: Dict[str, List[Tuple[str, List[float]]]] = {}   # `pattern ... with`
        self.tempo_bpm: Optional[float] = None
        self.effects: List[Tuple[str, List[float]]] = []
        self.dce_eliminated = 0
        self.feature_lines: Dict[str, int] = {}
        self._tpl_exact: Dict[str, _Template] = {}
        self._tpl_float: Dict[str, _Template] = {}
        self._sigs: List[list] = [[Fraction(0), 1, 4, 4]]   # [beat, bar, num, den]
        self.humanize_stmts: List[HumanizeStmt] = []
        self.humanize: Dict[Optional[str], Tuple[float, float, int]] = {}  # None = global
        self.mix_stmts: list = []                     # EqStmt / CompressStmt / DuckStmt / MasterStmt
        self.master: Optional[mixing.Master] = None
        self.auto_stmts: list = []                    # AutomateStmt / FadeStmt
        self.send_stmts: List[SendStmt] = []
        self.buses: Dict[str, mixing.Bus] = {}        # declaration order
        self.master_volume: Optional[list] = None

    def _feature(self, name, line):
        self.feature_lines.setdefault(name, line)

    # -- expressive pitch and humanize options --

    def _vibrato(self, spec, line):
        """VibratoSpec -> (rate Hz, depth semitones, delay sec), or None for `vib 0 0`."""
        rate = float(self._eval(spec.rate))
        depth = float(self._eval(spec.depth))
        delay = float(self._eval(spec.delay)) if spec.delay is not None else 0.0
        if not 0.0 <= rate <= 100.0:
            raise SemanticError("vibrato rate must be between 0 and 100 Hz", line)
        if not 0.0 <= depth <= 12.0:
            raise SemanticError("vibrato depth must be between 0 and 12 semitones", line)
        if delay < 0:
            raise SemanticError("vibrato delay must be non-negative (seconds)", line)
        if rate == 0.0 or depth == 0.0:
            return None
        return (rate, depth, delay)

    def _bend(self, spec, line):
        """BendSpec -> ((note fraction, semitones), ...), validated."""
        points = []
        for t_expr, s_expr in spec.points:
            t, semis = float(self._eval(t_expr)), float(self._eval(s_expr))
            if not 0.0 <= t <= 1.0:
                raise SemanticError("bend point times must be note fractions between 0 and 1",
                                    line)
            if abs(semis) > 24.0:
                raise SemanticError("bend amount must be within -24..24 semitones", line)
            if points and t <= points[-1][0]:
                raise SemanticError("bend point times must be strictly increasing", line)
            points.append((t, semis))
        if not points:
            raise SemanticError("bend needs at least one point", line)
        if all(semis == 0.0 for _, semis in points):
            return None
        return tuple(points)

    def _collect_humanize(self):
        for stmt in self.humanize_stmts:
            key = stmt.target
            if key is not None and key not in self.info:
                raise SemanticError(f"humanize targets undeclared instrument {key!r}"
                                   f"{_did_you_mean(key, self.info)}", stmt.line)
            if key in self.humanize:
                where = f"instrument {key!r}" if key else "the whole song"
                raise SemanticError(f"humanize given more than once for {where}", stmt.line)
            timing = float(self._eval(stmt.timing)) if stmt.timing is not None else 0.0
            if stmt.timing_ms:
                timing /= 1000.0
            if not 0.0 <= timing <= 1.0:
                raise SemanticError("humanize timing must be between 0 and 1 second", stmt.line)
            vel = float(self._eval(stmt.velocity)) if stmt.velocity is not None else 0.0
            if not 0.0 <= vel < 1.0:
                raise SemanticError("humanize velocity must be at least 0 and below 1",
                                    stmt.line)
            seed = self._eval_int(stmt.seed, "humanize seed", stmt.line, 0) \
                if stmt.seed is not None else 1
            self.humanize[key] = (timing, vel, seed)
            if timing > 0 or vel > 0:
                self._feature("humanize", stmt.line)

    # -- mixing and mastering --

    def _mix_value(self, stmt, opts, word, lo, hi, default, what):
        if word not in opts:
            return default
        v = float(self._eval(opts[word]))
        if not lo <= v <= hi:
            raise SemanticError(f"{what} {word} must be between {lo:g} and {hi:g}", stmt.line)
        return v

    def _mix_time(self, stmt, word, lo, hi, default, what):
        """A time option in seconds (`ms` divides by 1000); range in seconds."""
        if word not in stmt.opts:
            return default
        v = float(self._eval(stmt.opts[word]))
        if stmt.units_ms.get(word):
            v /= 1000.0
        if not lo <= v <= hi:
            hint = ""
            if not stmt.units_ms.get(word) and lo <= v / 1000.0 <= hi:
                hint = f" (did you mean {v:g} ms?)"
            raise SemanticError(f"{what} {word} must be between {lo * 1000:g} ms and "
                                f"{hi:g} s{hint}", stmt.line)
        return v

    def _mix_target(self, stmt, what):
        if stmt.target is not None and stmt.target not in self.info:
            raise SemanticError(f"{what} targets undeclared instrument {stmt.target!r}"
                                f"{_did_you_mean(stmt.target, self.info)}", stmt.line)
        return stmt.target

    def _eq_band(self, stmt):
        if stmt.band not in mixing.EQ_BANDS:
            raise SemanticError(f"unknown eq band {stmt.band!r} "
                                f"(expected one of {sorted(mixing.EQ_BANDS)})"
                                f"{_did_you_mean(stmt.band, mixing.EQ_BANDS)}", stmt.line)
        freq = float(self._eval(stmt.freq))
        if not 10.0 <= freq <= 20000.0:
            raise SemanticError("eq frequency must be between 10 and 20000 Hz", stmt.line)
        has_gain = stmt.band in mixing.EQ_HAS_GAIN
        if has_gain and stmt.gain is None:
            raise SemanticError(f"eq {stmt.band} needs a gain (gain <dB>)", stmt.line)
        if not has_gain and stmt.gain is not None:
            raise SemanticError(f"eq {stmt.band} takes no gain", stmt.line)
        gain = float(self._eval(stmt.gain)) if has_gain else 0.0
        if not -24.0 <= gain <= 24.0:
            raise SemanticError("eq gain must be between -24 and 24 dB", stmt.line)
        q = float(self._eval(stmt.q)) if stmt.q is not None else mixing.DEFAULT_Q
        if not 0.1 <= q <= 10.0:
            raise SemanticError("eq q must be between 0.1 and 10", stmt.line)
        return mixing.EqBand(stmt.band, freq, gain, q)

    def _compressor(self, stmt, what, defaults):
        o = stmt.opts
        thr = self._mix_value(stmt, o, "threshold", -60.0, 0.0, defaults.threshold_db, what)
        ratio = self._mix_value(stmt, o, "ratio", 1.0, 50.0, defaults.ratio, what)
        knee = self._mix_value(stmt, o, "knee", 0.0, 24.0, defaults.knee_db, what)
        attack = self._mix_time(stmt, "attack", 0.0, 1.0, defaults.attack_sec, what)
        release = self._mix_time(stmt, "release", 0.001, 5.0, defaults.release_sec, what)
        makeup = self._mix_value(stmt, o, "makeup", -24.0, 24.0, defaults.makeup_db, what) \
            if "makeup" in o else defaults.makeup_db
        depth = self._mix_value(stmt, o, "depth", 0.1, 48.0, defaults.max_reduction_db, what)
        return mixing.Compressor(threshold_db=thr, ratio=ratio, attack_sec=attack,
                                 release_sec=release, makeup_db=makeup, knee_db=knee,
                                 max_reduction_db=depth)

    def _collect_mixing(self):
        """eq / compress / duck / master -> InstrumentInfo.eq, .compressor,
        .duck and self.master. Master-bus eq and compress without a
        `master` line master on the `clean` preset."""
        master_stmt = None
        master_eq, master_comp = [], None
        for stmt in self.mix_stmts:
            if isinstance(stmt, MasterStmt):
                if master_stmt is not None:
                    raise SemanticError("only one master statement is allowed", stmt.line)
                master_stmt = stmt
                self._feature("master", stmt.line)
            elif isinstance(stmt, EqStmt):
                band = self._eq_band(stmt)
                target = self._mix_target(stmt, "eq")
                if target is None:
                    master_eq.append(band)
                    self._feature("master", stmt.line)
                else:
                    self.info[target].eq.append(band)
                self._feature("eq", stmt.line)
            elif isinstance(stmt, CompressStmt):
                target = self._mix_target(stmt, "compress")
                if "depth" in stmt.opts:
                    raise SemanticError("depth is a duck option", stmt.line)
                comp = self._compressor(stmt, "compress", mixing.Compressor())
                if target is None:
                    if master_comp is not None:
                        raise SemanticError("compress given more than once for the master bus",
                                            stmt.line)
                    master_comp = comp
                    self._feature("master", stmt.line)
                else:
                    if self.info[target].compressor is not None:
                        raise SemanticError(f"compress given more than once for {target!r}",
                                            stmt.line)
                    self.info[target].compressor = comp
                self._feature("compress", stmt.line)
            elif isinstance(stmt, DuckStmt):
                target = self._mix_target(stmt, "duck")
                assert target is not None  # the parser requires 'on <instrument>' for duck
                if stmt.key not in self.info:
                    raise SemanticError(f"duck keys from undeclared instrument {stmt.key!r}"
                                        f"{_did_you_mean(stmt.key, self.info)}", stmt.line)
                if stmt.key == target:
                    raise SemanticError("an instrument cannot duck from itself", stmt.line)
                if stmt.pieces:
                    if not self.info[stmt.key].is_drums:
                        raise SemanticError(f"duck pieces need a kit key; {stmt.key!r} is not a kit",
                                            stmt.line)
                    for piece in stmt.pieces:
                        if piece not in KIT_GM_NOTES:
                            raise SemanticError(f"unknown kit piece {piece!r} in duck"
                                                f"{_did_you_mean(piece, KIT_GM_NOTES)}", stmt.line)
                if self.info[target].duck is not None:
                    raise SemanticError(f"duck given more than once for {target!r}", stmt.line)
                defaults = mixing.Compressor(threshold_db=-24.0, ratio=10.0, attack_sec=0.001,
                                             release_sec=0.120, knee_db=6.0,
                                             max_reduction_db=6.0)
                duck = self._compressor(stmt, "duck", defaults)
                if "makeup" in stmt.opts:
                    raise SemanticError("makeup is a compress option", stmt.line)
                duck.key = stmt.key
                duck.key_pieces = tuple(stmt.pieces) if stmt.pieces else None
                self.info[target].duck = duck
                self._feature("duck", stmt.line)
        if master_stmt is None and not master_eq and master_comp is None:
            return
        preset = "clean"
        if master_stmt is not None:
            preset = master_stmt.preset or "default"
            if preset not in mixing.MASTER_PRESETS:
                raise SemanticError(f"unknown master preset {preset!r} "
                                    f"(expected one of {sorted(mixing.MASTER_PRESETS)})"
                                    f"{_did_you_mean(preset, mixing.MASTER_PRESETS)}",
                                    master_stmt.line)
        m = mixing.master_preset(preset)
        m.eq = m.eq + master_eq
        if master_comp is not None:
            m.compressor = master_comp
        if master_stmt is not None:
            st, o = master_stmt, master_stmt.opts
            m.loudness_lufs = self._mix_value(st, o, "loudness", -40.0, -6.0, m.loudness_lufs,
                                              "master")
            m.ceiling_db = self._mix_value(st, o, "ceiling", -12.0, 0.0, m.ceiling_db, "master")
            m.width = self._mix_value(st, o, "width", 0.0, 3.0, m.width, "master")
            m.drive_db = self._mix_value(st, o, "drive", 0.0, 24.0, m.drive_db, "master")
            mb = self._mix_value(st, o, "multiband", 0.0, 1.0,
                                 1.0 if m.multiband is not None else 0.0, "master")
            if mb not in (0.0, 1.0):
                raise SemanticError("master multiband must be 0 (off) or 1 (on)", st.line)
            m.multiband = mixing.default_multiband() if mb == 1.0 else None
            m.lookahead_sec = self._mix_time(st, "lookahead", 0.0005, 0.05, m.lookahead_sec,
                                             "master")
            m.release_sec = self._mix_time(st, "release", 0.005, 2.0, m.release_sec, "master")
        self.master = m

    # -- send buses and volume automation --

    def _collect_bus(self, stmt: BusStmt):
        if stmt.name in self.buses:
            raise SemanticError(f"bus {stmt.name!r} redeclared", stmt.line)
        if stmt.name in self.info:
            raise SemanticError(f"bus {stmt.name!r} has the name of an instrument", stmt.line)
        values = self._effect_values(stmt.effect, stmt.args, stmt.line)
        self.buses[stmt.name] = mixing.Bus(stmt.name, [(stmt.effect, values)], stmt.line)
        self._feature("bus", stmt.line)

    def _collect_sends(self):
        index = {name: i for i, name in enumerate(self.buses)}
        for name, bus in self.buses.items():
            if name in self.info:   # an instrument declared after the bus
                raise SemanticError(f"bus {name!r} has the name of an instrument", bus.line)
        for stmt in self.send_stmts:
            if stmt.source not in self.info:
                raise SemanticError(f"send from undeclared instrument {stmt.source!r}"
                                    f"{_did_you_mean(stmt.source, self.info)}", stmt.line)
            if stmt.bus not in index:
                raise SemanticError(f"send to undeclared bus {stmt.bus!r}"
                                    f"{_did_you_mean(stmt.bus, index)}", stmt.line)
            level = 0.0 if stmt.level is None else float(self._eval(stmt.level))
            if not -60.0 <= level <= 12.0:
                raise SemanticError("send level must be between -60 and 12 dB", stmt.line)
            info = self.info[stmt.source]
            if any(b == index[stmt.bus] for b, _, _ in info.sends):
                raise SemanticError(f"{stmt.source!r} sends to {stmt.bus!r} more than once",
                                    stmt.line)
            info.sends.append((index[stmt.bus], math.pow(10.0, level / 20.0), stmt.pre))
            self._feature("bus", stmt.line)
        for name, bus in self.buses.items():
            if not any(b == index[name] for i in self.info.values() for b, _, _ in i.sends):
                raise SemanticError(f"bus {name!r} has no sends", bus.line)

    def _auto_time(self, pos, line, tempo_map) -> float:
        kind, expr = pos
        if kind == "bar":
            beat = self._bar_to_beat_q(self._evalq(expr), line)
            return _beat_to_sec(tempo_map, float(beat))
        v = float(self._eval(expr))
        if v < 0:
            raise SemanticError("automation position must be non-negative", line)
        if kind == "beat":
            return _beat_to_sec(tempo_map, v)
        return v / 1000.0 if kind == "ms" else v

    def _auto_level(self, level, line, master) -> Optional[float]:
        if level is None:
            return None
        v = float(self._eval(level))
        hi = 0.0 if master else mixing.AUTOMATION_MAX_DB
        if not mixing.AUTOMATION_MIN_DB <= v <= hi:
            raise SemanticError(f"automation level must be -inf or between "
                                f"{mixing.AUTOMATION_MIN_DB:g} and {hi:g} dB"
                                f"{' on the master bus' if master else ''}", line)
        return v

    def _fade_points(self, stmt: FadeStmt, tempo_map, total_beats):
        length = float(self._eval(stmt.length))
        if length <= 0:
            raise SemanticError("fade length must be positive", stmt.line)
        if stmt.unit in ("s", "ms"):
            sec = length / 1000.0 if stmt.unit == "ms" else length
            if stmt.at is not None:
                t0 = self._auto_time(stmt.at, stmt.line, tempo_map)
            elif stmt.direction == "in":
                t0 = 0.0
            else:
                t0 = max(0.0, _beat_to_sec(tempo_map, total_beats) - sec)
            t1 = t0 + sec
        else:
            if stmt.at is not None:
                b0 = _sec_to_beat(tempo_map, self._auto_time(stmt.at, stmt.line, tempo_map))
            elif stmt.direction == "in":
                b0 = 0.0
            else:
                b0 = None
            if stmt.unit == "beats":
                if b0 is None:
                    b0 = max(0.0, total_beats - length)
                b1 = b0 + length
            else:
                if b0 is None:
                    end_bar = float(self._beat_to_bar_q(Fraction(total_beats)))
                    b0 = float(self._bar_to_beat_q(Fraction(max(1.0, end_bar - length)),
                                                   stmt.line))
                    b1 = total_beats
                else:
                    bar0 = float(self._beat_to_bar_q(Fraction(b0)))
                    b1 = float(self._bar_to_beat_q(Fraction(bar0 + length), stmt.line))
            t0, t1 = _beat_to_sec(tempo_map, b0), _beat_to_sec(tempo_map, b1)
        if stmt.direction == "in":
            return [(t0, None), (t1, 0.0)]
        return [(t0, 0.0), (t1, None)]

    def _resolve_automation(self, tempo_map, total_beats):
        """Automate / fade statements -> InstrumentInfo.volume and
        self.master_volume (segment lists, see mixing.automation_pieces)."""
        by_target: Dict[Optional[str], list] = {}
        for stmt in self.auto_stmts:
            target = stmt.target
            if target is not None and target not in self.info:
                what = "fade" if isinstance(stmt, FadeStmt) else "automate"
                raise SemanticError(f"{what} targets undeclared instrument {target!r}"
                                    f"{_did_you_mean(target, self.info)}", stmt.line)
            if isinstance(stmt, FadeStmt):
                points = self._fade_points(stmt, tempo_map, total_beats)
            else:
                points = []
                for pos, level, line in stmt.points:
                    t = self._auto_time(pos, line, tempo_map)
                    v = self._auto_level(level, line, target is None)
                    if points and t < points[-1][0]:
                        raise SemanticError("automation points must be in time order", line)
                    points.append((t, v))
            if len(points) == 1:
                points = points * 2
            segs = [(points[i][0], points[i + 1][0], points[i][1], points[i + 1][1])
                    for i in range(len(points) - 1)]
            by_target.setdefault(target, []).append((points[0][0], points[-1][0], segs,
                                                     stmt.line))
        for target, groups in by_target.items():
            groups.sort(key=lambda g: (g[0], g[1]))
            segs = []
            for (s0, e0, _, _), (s1, _, _, line) in zip(groups, groups[1:]):
                if s1 < e0:
                    raise SemanticError("volume automation overlaps an earlier automate "
                                        "or fade on the same target", line)
            for g in groups:
                segs.extend(g[2])
            if target is None:
                self.master_volume = segs
            else:
                self.info[target].volume = segs

    # -- expression evaluation (constant folding) --

    def _eval(self, node) -> float:
        v = self._eval_node(node)
        # a huge literal or a product that overflows would turn into inf
        # (and inf * 0 into NaN) in every backend: reject it here
        if not math.isfinite(v):
            raise SemanticError("number is too large", getattr(node, "line", None))
        return v

    def _eval_node(self, node) -> float:
        if isinstance(node, Num):
            try:
                return float(node.value)
            except OverflowError:
                raise SemanticError("number is too large", node.line)
        if isinstance(node, Ident):
            if node.name not in self.let_vars:
                raise SemanticError(f"undefined variable {node.name!r}"
                                    f"{_did_you_mean(node.name, self.let_vars)}", node.line)
            return self.let_vars[node.name]
        if isinstance(node, UnaryOp):
            val = self._eval(node.operand)
            if node.op == "-":
                return -val
            raise SemanticError(f"unknown unary operator {node.op!r}", node.line)
        if isinstance(node, BinOp):
            l = self._eval(node.left)
            r = self._eval(node.right)
            if node.op == "+":
                return l + r
            if node.op == "-":
                return l - r
            if node.op == "*":
                return l * r
            if node.op == "/":
                if r == 0:
                    raise SemanticError("division by zero", node.line)
                return l / r
            raise SemanticError(f"unknown operator {node.op!r}", node.line)
        raise SemanticError(f"cannot evaluate expression node {type(node).__name__}")

    def _evalq(self, node) -> Fraction:
        """Exact twin of _eval for durations and positions: a float literal
        becomes the decimal it was written as (0.1 -> 1/10)."""
        v = self._evalq_node(node)
        if abs(v) > _MAX_EXACT:
            raise SemanticError("number is too large", getattr(node, "line", None))
        return v

    def _evalq_node(self, node) -> Fraction:
        if isinstance(node, Num):
            v = node.value
            return Fraction(v) if isinstance(v, int) else Fraction(repr(v))
        if isinstance(node, Ident):
            if node.name not in self.let_q:
                raise SemanticError(f"undefined variable {node.name!r}"
                                    f"{_did_you_mean(node.name, self.let_q)}", node.line)
            return self.let_q[node.name]
        if isinstance(node, UnaryOp):
            val = self._evalq(node.operand)
            if node.op == "-":
                return -val
            raise SemanticError(f"unknown unary operator {node.op!r}", node.line)
        if isinstance(node, BinOp):
            l = self._evalq(node.left)
            r = self._evalq(node.right)
            if node.op == "+":
                return l + r
            if node.op == "-":
                return l - r
            if node.op == "*":
                return l * r
            if node.op == "/":
                if r == 0:
                    raise SemanticError("division by zero", node.line)
                return l / r
            raise SemanticError(f"unknown operator {node.op!r}", node.line)
        raise SemanticError(f"cannot evaluate expression node {type(node).__name__}")

    def _eval_int(self, node, what, line, minimum=None) -> int:
        v = self._eval(node)
        if v != int(v) or (minimum is not None and v < minimum):
            bound = f" >= {minimum}" if minimum is not None else ""
            raise SemanticError(f"{what} must be an integer{bound}", line)
        return int(v)

    def _midi(self, pitch: Pitch, transpose: int) -> int:
        try:
            midi = pitch_to_midi(pitch.name)
        except PitchError as e:
            raise SemanticError(str(e), pitch.line)
        if transpose:
            midi += transpose
            if not 0 <= midi <= 127:
                raise SemanticError(f"{pitch.name} transposed by {transpose} is outside "
                                    "MIDI range 0..127", pitch.line)
        return midi

    # -- pass 1: collect top-level declarations --

    def _collect_instrument(self, stmt: InstrumentDecl):
        if stmt.waveform not in VALID_WAVEFORMS:
            close = difflib.get_close_matches(stmt.waveform, sorted(VALID_WAVEFORMS), n=1)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            raise SemanticError(
                f"unknown waveform {stmt.waveform!r} "
                f"(expected one of {sorted(VALID_WAVEFORMS)}){hint}",
                stmt.line,
            )
        if stmt.name in self.instruments:
            raise SemanticError(f"instrument {stmt.name!r} redeclared", stmt.line)
        self.instruments[stmt.name] = stmt.waveform
        self.inst_lines[stmt.name] = stmt.line
        attack_sec = self._eval(stmt.attack) if stmt.attack is not None else None
        release_sec = self._eval(stmt.release) if stmt.release is not None else None
        if attack_sec is not None and attack_sec < 0:
            raise SemanticError("envelope attack must be non-negative", stmt.line)
        if release_sec is not None and release_sec < 0:
            raise SemanticError("envelope release must be non-negative", stmt.line)
        if stmt.waveform == "kit" and stmt.attack is not None:
            raise SemanticError("a kit instrument has fixed drum voices; envelope is not allowed",
                                stmt.line)
        if stmt.waveform == "warmpad" and stmt.attack is None:
            attack_sec, release_sec = WARMPAD_ENVELOPE
        info = InstrumentInfo(stmt.name, stmt.waveform, attack_sec, release_sec)
        if stmt.gain is not None:
            info.gain = self._eval(stmt.gain)
            if info.gain < 0:
                raise SemanticError("gain must be non-negative", stmt.line)
            self._feature("gain", stmt.line)
        if stmt.pan is not None:
            info.pan = self._eval(stmt.pan)
            if not -1.0 <= info.pan <= 1.0:
                raise SemanticError("pan must be between -1 (left) and 1 (right)", stmt.line)
            if info.pan != 0:
                self._feature("pan", stmt.line)
        if stmt.program is not None:
            info.program = self._eval_int(stmt.program, "program", stmt.line, 1)
            if info.program > 128:
                raise SemanticError("program must be a GM program number 1..128", stmt.line)
            self._feature("program", stmt.line)
        if stmt.vibrato is not None:
            if stmt.waveform == "kit":
                raise SemanticError("a kit instrument has no pitch; vibrato is not allowed",
                                    stmt.line)
            info.vibrato = self._vibrato(stmt.vibrato, stmt.line)
        if stmt.tune is not None:
            if stmt.waveform != "kit":
                raise SemanticError("tune applies only to a kit instrument (it pitches the "
                                    "tabla and mridangam pieces)", stmt.line)
            info.tune_hz = pitch_to_freq(stmt.tune)
        self.info[stmt.name] = info

    def _effect_values(self, name, args, line):
        if name not in EFFECT_ARITY:
            close = difflib.get_close_matches(name, sorted(EFFECT_ARITY), n=1)
            hint = f"; did you mean {close[0]!r}?" if close else ""
            raise SemanticError(
                f"unknown effect {name!r} "
                f"(expected one of {sorted(EFFECT_ARITY)}){hint}", line,
            )
        expected = EFFECT_ARITY[name]
        if len(args) != expected:
            hint = ""
            if len(args) < expected and any(isinstance(a, BinOp) and a.op == "-"
                                            for a in args):
                # `delay 0.3 -0.5` reads as the one argument 0.3 - 0.5
                hint = " (put a negative argument in parentheses, e.g. (-0.5))"
            raise SemanticError(
                f"effect {name!r} expects {expected} argument(s), "
                f"got {len(args)}{hint}", line,
            )
        values = [self._eval(a) for a in args]
        # Every check is written so that a NaN fails it too.
        if name in ("lowpass", "highpass"):
            lo, hi = EFFECT_CUTOFF_HZ
            if not lo <= values[0] <= hi:
                raise SemanticError(
                    f"{name} cutoff must be between {lo:g} and {hi:g} Hz", line)
        if name == "distortion":
            if not 0.0 < values[0] <= MAX_DISTORTION_DRIVE:
                raise SemanticError(
                    f"distortion drive must be above 0 and at most {MAX_DISTORTION_DRIVE:g}",
                    line)
        if name == "tremolo":
            if not 0.0 < values[0] <= MAX_TREMOLO_RATE_HZ:
                raise SemanticError(
                    f"tremolo rate must be above 0 and at most {MAX_TREMOLO_RATE_HZ:g} Hz",
                    line)
            if not 0.0 < values[1] <= 1.0:
                raise SemanticError("tremolo depth must be above 0 and at most 1", line)
        if name in ("reverb", "delay"):
            what = "reverb decay" if name == "reverb" else "delay time"
            # the backends round the length to whole samples: under half a
            # sample it rounds to 0 and the effect would silently do nothing
            if not values[0] > 0 or round(values[0] * EFFECT_SAMPLE_RATE) < 1:
                raise SemanticError(
                    f"{what} must be positive and at least one sample "
                    f"(1/{EFFECT_SAMPLE_RATE} s)", line)
            # the tail adds the decay (reverb) or 4 delay times (delay) to
            # the buffer: keep it bounded
            if values[0] > MAX_EFFECT_TAIL_SEC:
                raise SemanticError(
                    f"{what} must be at most {MAX_EFFECT_TAIL_SEC:g} seconds", line)
        if name == "reverb":
            if not 0.0 <= values[1] <= 1.0:
                raise SemanticError("reverb mix must be between 0 and 1", line)
            self._feature("reverb", line)
        if name == "delay":
            # a feedback above 1 in size grows every repeat until the
            # samples overflow
            if not -1.0 <= values[1] <= 1.0:
                raise SemanticError("delay feedback must be between -1 and 1", line)
        return values

    def _collect_effect(self, stmt: EffectStmt):
        values = self._effect_values(stmt.name, stmt.args, stmt.line)
        if stmt.target is None:
            self.effects.append((stmt.name, values))
        else:
            self.track_effects.append((stmt, values))

    def _scoped_fx(self, stmts):
        """Checked `with` effects of a play or pattern: [(name, [float])]."""
        out = []
        for stmt in stmts:
            out.append((stmt.name, self._effect_values(stmt.name, stmt.args, stmt.line)))
            self._feature("track_effects", stmt.line)
        return out

    def _collect_decls(self):
        for stmt in self.program.statements:
            if isinstance(stmt, TempoStmt):
                bpm = self._check_bpm(self._eval(stmt.bpm), stmt.line)
                self.tempo_stmts.append((stmt, bpm))
            elif isinstance(stmt, TempoRampStmt):
                self.tempo_ramps.append(self._ramp_bpms(stmt) + (None,))
            elif isinstance(stmt, TimeSigStmt):
                self.time_stmts.append(stmt)
            elif isinstance(stmt, InstrumentDecl):
                self._collect_instrument(stmt)
            elif isinstance(stmt, LetStmt):
                if stmt.name in self.let_vars:
                    raise SemanticError(f"variable {stmt.name!r} redeclared", stmt.line)
                self.let_vars[stmt.name] = self._eval(stmt.expr)
                self.let_q[stmt.name] = self._evalq(stmt.expr)
            elif isinstance(stmt, PatternDecl):
                if stmt.name in self.patterns:
                    raise SemanticError(f"pattern {stmt.name!r} redeclared", stmt.line)
                self.patterns[stmt.name] = stmt
                if stmt.effects:
                    try:
                        self.pattern_fx[stmt.name] = self._scoped_fx(stmt.effects)
                    except SemanticError as e:
                        if stmt.call_line:
                            e.note_call(stmt.name, stmt.call_line)
                        raise
            elif isinstance(stmt, PlayStmt):
                self.top_plays.append(stmt)
            elif isinstance(stmt, SectionDecl):
                if stmt.name in self.sections:
                    raise SemanticError(f"section {stmt.name!r} redeclared", stmt.line)
                self.sections[stmt.name] = stmt
                self._feature("arrangement", stmt.line)
            elif isinstance(stmt, SongDecl):
                if self.song is not None:
                    raise SemanticError("only one song block is allowed", stmt.line)
                self.song = stmt
                self._feature("arrangement", stmt.line)
            elif isinstance(stmt, EffectStmt):
                self._collect_effect(stmt)
            elif isinstance(stmt, HumanizeStmt):
                self.humanize_stmts.append(stmt)
            elif isinstance(stmt, (EqStmt, CompressStmt, DuckStmt, MasterStmt)):
                self.mix_stmts.append(stmt)
            elif isinstance(stmt, (AutomateStmt, FadeStmt)):
                self.auto_stmts.append(stmt)
                self._feature("automation", stmt.line)
            elif isinstance(stmt, BusStmt):
                self._collect_bus(stmt)
            elif isinstance(stmt, SendStmt):
                self.send_stmts.append(stmt)
            else:
                raise SemanticError(f"unexpected top-level node {type(stmt).__name__}")
        self._collect_humanize()

        for stmt, values in self.track_effects:
            if stmt.target in self.buses:
                self.buses[stmt.target].effects.append((stmt.name, values))
                continue
            if stmt.target not in self.info:
                raise SemanticError(
                    f"effect {stmt.name!r} targets undeclared instrument {stmt.target!r}", stmt.line)
            self.info[stmt.target].effects.append((stmt.name, values))
            self._feature("track_effects", stmt.line)
        self._collect_mixing()
        self._collect_sends()

        # legacy: the last plain `tempo` is the tempo at beat 0
        for stmt, bpm in self.tempo_stmts:
            if stmt.at is None:
                self.tempo_bpm = bpm
        if self.tempo_bpm is None:
            self.tempo_bpm = 120.0  # sensible default if not specified

    # -- pass 2: flatten each pattern body into template events --

    def _resolve_velocity(self, velocity_expr, line):
        if velocity_expr is None:
            return 1.0
        v = self._eval(velocity_expr)
        if not v >= 0:
            raise SemanticError("velocity must be non-negative", line)
        if v > MAX_VELOCITY:
            raise SemanticError(f"velocity must be at most {MAX_VELOCITY:g}, got {v:g}", line)
        return v

    def _cap_velocity(self, v, line):
        # nested @ values multiply: the product has the same limit as one @
        if v > MAX_VELOCITY:
            raise SemanticError(f"combined velocity {v:g} is over {MAX_VELOCITY:g} "
                                f"(nested @ values multiply)", line)
        return v

    def _dur(self, expr, st: _FlatState, scale, what, line):
        d = self._evalq(expr) if st.exact else self._eval(expr)
        if d <= 0:
            raise SemanticError(f"{what} duration must be positive", line)
        return d * scale if scale != 1 else d

    def _no_pending_tie(self, st: _FlatState, what, line):
        if st.pending:
            names = ", ".join(midi_to_pitch_name(m) for m in st.pending)
            raise SemanticError(f"tied {names} must continue into a note or chord, "
                                f"not a {what}", line)

    def _emit_pitched(self, st: _FlatState, midis, dur, vel, tie, line):
        """Emit one note per MIDI number, or extend a tied note of the same
        pitch (one event, no re-attack)."""
        pending = st.pending
        new_pending = {}
        for m in midis:
            ev = pending.pop(m, None)
            if ev is not None:
                if ev.vel != vel:
                    raise SemanticError(f"tied {midi_to_pitch_name(m)} continues with a "
                                        "different velocity", line)
                ev.dur += dur
            else:
                ev = _TEv(st.t, dur, m, None, vel, line=line)
                st.events.append(ev)
            if tie:
                new_pending[m] = ev
        if pending:
            names = ", ".join(midi_to_pitch_name(m) for m in pending)
            raise SemanticError(f"tie: the statement after a tie lacks tied pitch {names}", line)
        st.pending = new_pending
        if tie:
            st.pending_line = line
            if st.exact:
                self._feature("tie", line)

    def _flatten(self, body, st: _FlatState, scale, transpose: int, vel_mul: float):
        """Flatten a pattern body into st.events. Velocity-0 notes stay in
        the template (vel 0) and are dropped when a track is instantiated:
        a note with velocity 0 contributes exactly zero to the final mix
        (multiplied by 0 in every backend), so its synthesis is
        unobservable and safe to elide entirely -- the same "dead store
        elimination" reasoning a compiler applies to a write whose value
        is provably never used, applied at the DSL's semantic level.
        Timing bookkeeping (t += dur) is NOT eliminated -- later notes'
        start times depend on it, exactly like a classic DCE pass keeps a
        side-effecting statement even when its result is discarded.

        st.last_midi tracks the most recently emitted pitched statement,
        threaded through repeat unrolling and `use`, so `slide` can find
        its start pitch: whatever note immediately preceded it in
        performance order."""
        for stmt in body:
            if isinstance(stmt, NoteStmt):
                midi = self._midi(stmt.pitch, transpose)
                dur = self._dur(stmt.duration, st, scale, "note", stmt.line)
                vel = self._cap_velocity(self._resolve_velocity(stmt.velocity, stmt.line) * vel_mul, stmt.line)
                st.pitched_line = st.pitched_line or stmt.line
                vib = bend = None
                if stmt.vibrato is not None or stmt.bend is not None:
                    if stmt.tie or midi in st.pending:
                        raise SemanticError("vib and bend cannot apply to a tied note "
                                            "(write one longer note instead)", stmt.line)
                    if stmt.vibrato is not None:
                        vib = self._vibrato(stmt.vibrato, stmt.line) or ()
                    bend = self._bend(stmt.bend, stmt.line) if stmt.bend else None
                self._emit_pitched(st, [midi], dur, vel, stmt.tie, stmt.line)
                if vib is not None or bend is not None:
                    st.events[-1].vib = vib     # () = `vib 0 0`: no vibrato on this note
                    st.events[-1].bend = bend
                st.last_midi = midi
                st.t += dur
            elif isinstance(stmt, ChordStmt):
                dur = self._dur(stmt.duration, st, scale, "chord", stmt.line)
                vel = self._cap_velocity(self._resolve_velocity(stmt.velocity, stmt.line) * vel_mul, stmt.line)
                midis = [self._midi(p, transpose) for p in stmt.pitches]
                st.pitched_line = st.pitched_line or stmt.line
                self._emit_pitched(st, midis, dur, vel, stmt.tie, stmt.line)
                if midis:
                    st.last_midi = midis[-1]
                st.t += dur
            elif isinstance(stmt, RestStmt):
                self._no_pending_tie(st, "rest", stmt.line)
                dur = self._dur(stmt.duration, st, scale, "rest", stmt.line)
                st.events.append(_TEv(st.t, dur, None, None, 1.0, line=stmt.line))
                st.t += dur
            elif isinstance(stmt, SlideStmt):
                self._no_pending_tie(st, "slide", stmt.line)
                if st.last_midi is None:
                    raise SemanticError(
                        "slide requires a preceding pitched note/chord/slide "
                        "in the same pattern to glide from", stmt.line,
                    )
                midi_to = self._midi(stmt.pitch, transpose)
                dur = self._dur(stmt.duration, st, scale, "slide", stmt.line)
                vel = self._cap_velocity(self._resolve_velocity(stmt.velocity, stmt.line) * vel_mul, stmt.line)
                st.pitched_line = st.pitched_line or stmt.line
                st.events.append(_TEv(st.t, dur, midi_to, None, vel,
                                      slide_from=st.last_midi, line=stmt.line))
                st.last_midi = midi_to
                st.t += dur
            elif isinstance(stmt, StrumStmt):
                self._no_pending_tie(st, "strum", stmt.line)
                dur = self._dur(stmt.duration, st, scale, "strum", stmt.line)
                delay_sec = self._eval(stmt.delay) if stmt.delay is not None else DEFAULT_STRUM_DELAY_SEC
                if delay_sec < 0:
                    raise SemanticError("strum delay must be non-negative", stmt.line)
                if scale != 1:
                    delay_sec = delay_sec * float(scale)
                vel = self._cap_velocity(self._resolve_velocity(stmt.velocity, stmt.line) * vel_mul, stmt.line)
                st.pitched_line = st.pitched_line or stmt.line
                for i, p in enumerate(stmt.pitches):
                    midi = self._midi(p, transpose)
                    st.events.append(_TEv(st.t, dur, midi, None, vel, strum_i=i,
                                          strum_sec=delay_sec, line=stmt.line))
                    st.last_midi = midi
                # timing for what follows advances by the strum's nominal
                # duration only (matches how a chord advances timing) --
                # individual notes may ring slightly past that into the
                # next event, which is how a real strum's tail behaves
                st.t += dur
            elif isinstance(stmt, HitStmt):
                self._no_pending_tie(st, "hit", stmt.line)
                if transpose:
                    raise SemanticError("transpose cannot apply to drum hits", stmt.line)
                for name in stmt.names:
                    if name not in KIT_GM_NOTES:
                        raise SemanticError(f"unknown kit piece {name!r} (expected one of "
                                            f"{', '.join(sorted(KIT_GM_NOTES))})"
                                            f"{_did_you_mean(name, KIT_GM_NOTES)}", stmt.line)
                dur = self._dur(stmt.duration, st, scale, "hit", stmt.line)
                vel = self._cap_velocity(self._resolve_velocity(stmt.velocity, stmt.line) * vel_mul, stmt.line)
                st.hit_line = st.hit_line or stmt.line
                for name in stmt.names:
                    st.events.append(_TEv(st.t, dur, None, name, vel, line=stmt.line))
                st.t += dur
            elif isinstance(stmt, RepeatStmt):
                count = self._eval(stmt.count)
                if count != int(count) or count < 0:
                    raise SemanticError("repeat count must be a non-negative integer", stmt.line)
                for _ in range(int(count)):
                    st.steps += 1
                    _check_unrolled(st.steps + st.moved + len(st.events), stmt.line)
                    self._flatten(stmt.body, st, scale, transpose, vel_mul)
            elif isinstance(stmt, TupletStmt):
                n = self._eval_int(stmt.n, "tuplet note count", stmt.line, 1)
                m = self._eval_int(stmt.m, "tuplet time count", stmt.line, 1)
                inner = scale * Fraction(m, n) if st.exact else scale * (m / n)
                if st.exact:
                    self._feature("tuplet", stmt.line)
                self._flatten(stmt.body, st, inner, transpose, vel_mul)
            elif isinstance(stmt, UseStmt):
                if stmt.pattern not in self.patterns:
                    raise SemanticError(f"use references undeclared pattern {stmt.pattern!r}"
                                        f"{self._pattern_hint(stmt.pattern)}", stmt.line)
                if stmt.pattern in st.stack:
                    chain = st.stack[st.stack.index(stmt.pattern):] + [stmt.pattern]
                    raise SemanticError("pattern cycle: " + " -> ".join(chain), stmt.line)
                fx = self.pattern_fx.get(stmt.pattern)
                tr = transpose
                if stmt.transpose is not None:
                    tr += self._eval_int(stmt.transpose, "use transpose", stmt.line)
                    if st.exact:
                        self._feature("transpose", stmt.line)
                vm = vel_mul
                if stmt.velocity is not None:
                    vm = self._cap_velocity(vel_mul * self._resolve_velocity(stmt.velocity, stmt.line), stmt.line)
                if st.exact:
                    self._feature("use", stmt.line)
                st.stack.append(stmt.pattern)
                if fx:
                    self._flatten_part(stmt, fx, st, scale, tr, vm)
                else:
                    self._flatten_pattern(stmt.pattern, st, scale, tr, vm)
                st.stack.pop()
                _check_unrolled(st.steps + st.moved + len(st.events), stmt.line)
            else:
                raise SemanticError(f"unexpected pattern-body node {type(stmt).__name__}")

    def _flatten_pattern(self, name: str, st: _FlatState, scale, transpose: int,
                         vel_mul: float):
        """Flatten pattern `name`'s body; an error inside a template instance
        also names the call that made it (the template line alone does not
        say which arguments failed)."""
        pat = self.patterns[name]
        if not pat.call_line:
            self._flatten(pat.body, st, scale, transpose, vel_mul)
            return
        try:
            self._flatten(pat.body, st, scale, transpose, vel_mul)
        except SemanticError as e:
            e.note_call(name, pat.call_line)
            raise

    def _flatten_part(self, stmt: UseStmt, fx, st: _FlatState, scale, transpose, vel_mul):
        """`use` of a pattern with `with` effects: its notes keep their place
        in time but go to a part of their own (one track each, after the
        play tracks), whose chain is the pattern's effects, then those of
        every enclosing used pattern. A tie cannot cross the part boundary,
        since the two notes would sound on different tracks. The legacy
        float view (note_events) keeps every note in the pattern's list."""
        if st.pending:
            names = ", ".join(midi_to_pitch_name(m) for m in st.pending)
            raise SemanticError(f"tied {names} cannot continue into pattern {stmt.pattern!r}: "
                                "its `with` effects give its notes a track of their own",
                                stmt.line)
        saved_events, saved_chain = st.events, st.chain
        if st.exact:
            st.chain = tuple((n, tuple(v)) for n, v in fx) + saved_chain
            st.events = st.parts.setdefault((stmt.pattern, st.chain), [])
        n0 = len(st.events)
        self._flatten_pattern(stmt.pattern, st, scale, transpose, vel_mul)
        if st.pending:
            names = ", ".join(midi_to_pitch_name(m) for m in st.pending)
            raise SemanticError(f"tie dangles at the end of pattern {stmt.pattern!r}: "
                                f"tied {names} cannot continue out of it, since its `with` "
                                "effects give its notes a track of their own", st.pending_line)
        if st.exact:
            st.moved += len(st.events) - n0
            st.events, st.chain = saved_events, saved_chain

    def _template(self, name: str, exact: bool) -> _Template:
        """Flatten pattern `name` once (cached): exact Fraction positions for
        tracks, legacy float arithmetic for the note_events view."""
        cache = self._tpl_exact if exact else self._tpl_float
        if name not in cache:
            st = _FlatState(exact, name)
            self._flatten_pattern(name, st, Fraction(1) if exact else 1.0, 0, 1.0)
            if st.pending:
                raise SemanticError(f"tie dangles at the end of pattern {name!r}", st.pending_line)
            parts = [(pat, [(n, list(v)) for n, v in chain], evs)
                     for (pat, chain), evs in st.parts.items()]
            cache[name] = _Template(st.events, st.t, st.pitched_line, st.hit_line, parts)
        return cache[name]

    def _legacy_events(self, name: str, instrument: str,
                       count_dce: bool = True) -> List[NoteEvent]:
        """note_events view of pattern `name` as `instrument` plays it:
        beat-0 float flatten with that player's waveform/envelope, v2 fields
        unset. Counts DCE (legacy meaning: once per pattern) if count_dce.
        The template cache is instrument-free, so keying it by pattern
        name alone is correct (ARCH-005)."""
        tpl = self._template(name, exact=False)
        info = self.info[instrument]
        waveform, attack_sec, release_sec = info.waveform, info.attack_sec, info.release_sec
        assert self.tempo_bpm is not None  # set by _collect_decls before any flatten
        delay_scale = self.tempo_bpm / 60.0
        events = []
        for te in tpl.events:
            if te.midi is None and te.drum is None:
                events.append(NoteEvent(None, te.pos, te.dur, waveform))
                continue
            if not te.vel > 0:
                if count_dce:
                    self.dce_eliminated += 1
                continue
            start = te.pos
            if te.strum_i is not None:
                start = te.pos + te.strum_i * (te.strum_sec * delay_scale)
            if te.drum is not None:
                events.append(NoteEvent(None, start, te.dur, waveform, te.vel, drum=te.drum))
                continue
            assert te.midi is not None  # rests and hits took the branches above
            slide_from = midi_to_freq(te.slide_from) if te.slide_from is not None else None
            events.append(NoteEvent(midi_to_freq(te.midi), start, te.dur, waveform, te.vel,
                                    slide_from_freq=slide_from,
                                    attack_sec=attack_sec, release_sec=release_sec,
                                    vibrato=_note_vibrato(te, info), bend=te.bend))
        return events

    # -- pass 3: layout (time-signature map, sections, song, positions) --

    @staticmethod
    def _bar_len(sig) -> Fraction:
        return Fraction(sig[2] * 4, sig[3])

    def _sig_at_beat(self, beat):
        sig = self._sigs[0]
        for cand in self._sigs[1:]:
            if cand[0] <= beat:
                sig = cand
        return sig

    def _bar_to_beat_q(self, bar, line) -> Fraction:
        if bar < 1:
            raise SemanticError(f"bar numbers are 1-based, got {float(bar):g}", line)
        sig = self._sigs[0]
        for cand in self._sigs[1:]:
            if cand[1] <= bar:
                sig = cand
        return sig[0] + (bar - sig[1]) * self._bar_len(sig)

    def _beat_to_bar_q(self, beat) -> Fraction:
        sig = self._sig_at_beat(beat)
        return sig[1] + (beat - sig[0]) / self._bar_len(sig)

    def _pos_q(self, at, line, base=None) -> Fraction:
        """Resolve an `at` position to an absolute beat. With `base` (a
        section start), beats are relative and bar 1 is the section's
        first bar."""
        kind, expr = at
        v = self._evalq(expr)
        if kind == "beat":
            if v < 0:
                raise SemanticError("position must be non-negative", line)
            return v if base is None else base + v
        if base is None:
            return self._bar_to_beat_q(v, line)
        if v < 1:
            raise SemanticError(f"bar numbers are 1-based, got {float(v):g}", line)
        return self._bar_to_beat_q(self._beat_to_bar_q(base) + v - 1, line)

    def _check_sig(self, stmt):
        if stmt.num < 1:
            raise SemanticError(f"invalid time signature {stmt.num}/{stmt.den} "
                                "(numerator must be >= 1)", stmt.line)
        if not _is_pow2(stmt.den):
            raise SemanticError(f"invalid time signature {stmt.num}/{stmt.den} "
                                "(denominator must be a power of 2)", stmt.line)
        self._feature("time", stmt.line)

    def _add_sig(self, beat, num, den, line):
        last = self._sigs[-1]
        if beat < last[0]:
            raise SemanticError("time signature changes must come in increasing order", line)
        bars = (beat - last[0]) / self._bar_len(last)
        if bars.denominator != 1:
            raise SemanticError("time signature change must land on a bar boundary", line)
        if beat == last[0]:
            last[2], last[3] = num, den
        else:
            self._sigs.append([beat, last[1] + int(bars), num, den])

    def _pattern_hint(self, name) -> str:
        """Did-you-mean hint over declared pattern names (not template instances)."""
        names = {n for n in self.patterns if "(" not in n} | self.template_names
        return _did_you_mean(name, names)

    def _play_entry(self, play: PlayStmt, base=None, song_transpose=0):
        """Validate one play and turn it into a schedule entry
        [instrument, pattern, start, transpose, vel_mul, repeat, line]."""
        if play.instrument not in self.instruments:
            raise SemanticError(f"play references undeclared instrument {play.instrument!r}"
                                f"{_did_you_mean(play.instrument, self.instruments)}", play.line)
        if play.pattern not in self.patterns:
            raise SemanticError(f"play references undeclared pattern {play.pattern!r}"
                                f"{self._pattern_hint(play.pattern)}", play.line)
        info = self.info[play.instrument]
        start = Fraction(0) if base is None else base
        if play.at is not None:
            start = self._pos_q(play.at, play.line, base)
            self._feature("arrangement", play.line)
        transpose = 0
        if play.transpose is not None:
            if info.is_drums:
                raise SemanticError(f"transpose cannot apply to kit instrument "
                                    f"{play.instrument!r}", play.line)
            transpose = self._eval_int(play.transpose, "transpose", play.line)
            self._feature("transpose", play.line)
        if song_transpose and not info.is_drums:     # kit: song transpose is ignored
            transpose += song_transpose
        repeat = 1
        if play.repeat is not None:
            repeat = self._eval_int(play.repeat, "play repeat count", play.line, 0)
            self._feature("arrangement", play.line)
        vel_mul = 1.0
        if play.vel is not None:
            vel_mul = self._resolve_velocity(play.vel, play.line)
        fx = self.pattern_fx.get(play.pattern, []) + self._scoped_fx(play.effects)
        return [play.instrument, play.pattern, start, transpose, vel_mul, repeat, play.line, fx]

    def _section_len(self, sec: SectionDecl, start, entries) -> Fraction:
        bar_len = self._bar_len(self._sig_at_beat(start))
        if sec.bars is not None:
            bars = self._evalq(sec.bars)
            if bars.denominator != 1 or bars < 1:
                raise SemanticError("section bars must be a positive integer", sec.line)
            return bars * bar_len
        end = Fraction(0)
        for e in entries:
            end = max(end, e[2] - start + self._template(e[1], True).length * e[5])
        return math.ceil(end / bar_len) * bar_len

    def _layout(self):
        """Build the time-signature map, lay out the song, and return the
        schedule (top-level plays in source order, then song plays) plus
        the song tempo points and the song end."""
        song_items = self.song.items if self.song is not None else []
        song_has_time = any(isinstance(i, TimeSigStmt) for i in song_items)
        if song_has_time and any(s.at is not None for s in self.time_stmts):
            assert self.song is not None  # song_has_time: song_items came from the song
            raise SemanticError("use either `time ... at` or `time` inside song, not both",
                                self.song.line)
        for stmt in self.time_stmts:              # plain: beat 0, last wins
            self._check_sig(stmt)
            if stmt.at is None:
                self._sigs[0][2], self._sigs[0][3] = stmt.num, stmt.den
        for stmt in self.time_stmts:              # positioned, in source order
            if stmt.at is not None:
                self._add_sig(self._pos_q(stmt.at, stmt.line), stmt.num, stmt.den, stmt.line)

        song_entries, song_tempos = [], []
        cursor = Fraction(0)
        for item in song_items:
            if isinstance(item, SongSection):
                if item.name not in self.sections:
                    raise SemanticError(f"song references undeclared section {item.name!r}"
                                        f"{_did_you_mean(item.name, self.sections)}", item.line)
                sec = self.sections[item.name]
                transpose = 0
                if item.transpose is not None:
                    transpose = self._eval_int(item.transpose, "transpose", item.line)
                    self._feature("transpose", item.line)
                count = 1
                if item.repeat is not None:
                    count = self._eval_int(item.repeat, "section repeat count", item.line, 0)
                _check_unrolled(count + len(song_entries), item.line)
                for _ in range(count):
                    entries = [self._play_entry(p, cursor, transpose) for p in sec.plays]
                    song_entries.extend(entries)
                    cursor += self._section_len(sec, cursor, entries)
            elif isinstance(item, TempoStmt):
                bpm = self._check_bpm(self._eval(item.bpm), item.line)
                song_tempos.append((cursor, bpm, item.line))
            elif isinstance(item, TempoRampStmt):
                self.tempo_ramps.append(self._ramp_bpms(item) + (cursor,))
            elif isinstance(item, TimeSigStmt):
                self._check_sig(item)
                self._add_sig(cursor, item.num, item.den, item.line)
        # sections only reachable outside the song are still checked
        for sec in self.sections.values():
            for p in sec.plays:
                if p.instrument not in self.instruments:
                    raise SemanticError(
                        f"play references undeclared instrument {p.instrument!r}"
                        f"{_did_you_mean(p.instrument, self.instruments)}", p.line)
                if p.pattern not in self.patterns:
                    raise SemanticError(f"play references undeclared pattern {p.pattern!r}"
                                        f"{self._pattern_hint(p.pattern)}", p.line)
                self._scoped_fx(p.effects)
        top_entries = [self._play_entry(p) for p in self.top_plays]
        return top_entries + song_entries, song_tempos, cursor

    def _ramp_bpms(self, stmt: TempoRampStmt):
        """(stmt, start bpm or None, end bpm) with both tempos checked."""
        start = None
        if stmt.start is not None:
            start = self._check_bpm(self._eval(stmt.start), stmt.line)
        target = self._check_bpm(self._eval(stmt.target), stmt.line)
        return (stmt, start, target)

    @staticmethod
    def _check_bpm(bpm, line):
        lo, hi = TEMPO_RANGE_BPM
        if not bpm > 0:
            raise SemanticError("tempo must be positive", line)
        if bpm < lo:
            raise SemanticError(f"tempo must be at least {lo:g} bpm, got {bpm:g}", line)
        if bpm > hi:
            raise SemanticError(f"tempo must be at most {hi:g} bpm, got {bpm:g}", line)
        return bpm

    def _where(self, beat) -> str:
        """A beat position for messages: `bar N` on a bar line, else `beat B`."""
        bar = self._beat_to_bar_q(Fraction(beat))
        if bar.denominator == 1:
            return f"bar {bar.numerator}"
        return f"beat {float(beat):g}"

    def _ramp_span(self, stmt: TempoRampStmt, cursor) -> Tuple[Fraction, Fraction]:
        """Start and end beat of a ramp: `at` / `from` (or the song cursor,
        or beat 0), then `over N bars|beats` through the bar map, or `to`."""
        if cursor is not None:
            b0 = cursor
        elif stmt.at is not None:
            b0 = self._pos_q(stmt.at, stmt.line)
        else:
            b0 = Fraction(0)
        if stmt.until is not None:
            b1 = self._pos_q(stmt.until, stmt.line)
        else:
            assert stmt.over is not None  # the parser requires `over` or `from ... to`
            unit, expr = stmt.over
            n = self._evalq(expr)
            if n <= 0:
                raise SemanticError(f"tempo ramp length must be positive, got {float(n):g} "
                                    f"{unit}", stmt.line)
            if unit == "beats":
                b1 = b0 + n
            else:
                b1 = self._bar_to_beat_q(self._beat_to_bar_q(b0) + n, stmt.line)
        if b1 <= b0:
            raise SemanticError(f"a tempo ramp must end after it starts (from "
                                f"{self._where(b0)} to {self._where(b1)})", stmt.line)
        return b0, b1

    def _tempo_map(self, song_tempos) -> List[TempoPoint]:
        points = []
        for stmt, bpm in self.tempo_stmts:
            beat = Fraction(0) if stmt.at is None else self._pos_q(stmt.at, stmt.line)
            points.append((beat, bpm, stmt.line))
        points.extend(song_tempos)
        points.sort(key=lambda p: p[0])            # stable: same beat -> last wins
        merged = []
        for p in points:
            if merged and merged[-1][0] == p[0]:
                merged[-1] = p
            else:
                merged.append(p)
        if not merged or merged[0][0] != 0:
            merged.insert(0, (Fraction(0), 120.0, 0))
        if not self.tempo_ramps:                   # step map only: unchanged path
            tempo_map = [TempoPoint(0.0, merged[0][1], 0.0)]
            for beat, bpm, line in merged[1:]:
                b = float(beat)
                tempo_map.append(TempoPoint(b, bpm, _beat_to_sec(tempo_map, b)))
                self._feature("tempo_map", line)
            return tempo_map
        return self._ramped_tempo_map(merged)

    def _ramped_tempo_map(self, steps) -> List[TempoPoint]:
        """Tempo map with ramps (ARCH-016). `steps` are the merged step
        points (beat, bpm, line), one at beat 0. Each ramp becomes a ramp
        point at its start plus a constant point at its end; a step may
        sit on a ramp's start (accel/rit start from it) or end (a jump
        after the ramp), but not inside it, and ramps may not overlap."""
        ramps = []
        for stmt, start, target, cursor in self.tempo_ramps:
            b0, b1 = self._ramp_span(stmt, cursor)
            ramps.append((b0, b1, start, target, stmt))
        ramps.sort(key=lambda r: (r[0], r[1]))
        for prev, r in zip(ramps, ramps[1:]):
            if r[0] < prev[1]:
                raise SemanticError(
                    f"tempo ramp from {self._where(r[0])} to {self._where(r[1])} overlaps "
                    f"the tempo ramp at line {prev[4].line} (from {self._where(prev[0])} to "
                    f"{self._where(prev[1])})", r[4].line)
        for beat, _, line in steps:
            for b0, b1, _, _, stmt in ramps:
                if b0 < beat < b1:
                    raise SemanticError(
                        f"tempo change at {self._where(beat)} falls inside the tempo ramp "
                        f"from {self._where(b0)} to {self._where(b1)} (line {stmt.line}); "
                        "move it to the ramp's start or end", line)
        # walk steps and ramp starts in beat order (a step before a ramp
        # at the same beat, so accel/rit start from that step)
        items = sorted([(p[0], 0, i) for i, p in enumerate(steps)]
                       + [(r[0], 1, i) for i, r in enumerate(ramps)])
        tempo_map: List[TempoPoint] = []
        step_line_at = {}                          # beat -> source line of a step there
        for beat, is_ramp, i in items:
            b = float(beat)
            if not is_ramp:
                _, bpm, line = steps[i]
                if tempo_map and tempo_map[-1].beat == b:
                    tempo_map[-1].bpm = bpm        # a step on a ramp end: jump after it
                else:
                    sec = _beat_to_sec(tempo_map, b) if tempo_map else 0.0
                    tempo_map.append(TempoPoint(b, bpm, sec))
                if line:
                    step_line_at[b] = line
                    if b > 0:
                        self._feature("tempo_map", line)
                continue
            b0, b1, start, target, stmt = ramps[i]
            in_force = tempo_map[-1].bpm           # every earlier point is at or before b
            if start is None:
                start = in_force
                if stmt.kind == "accel" and not target > start:
                    raise SemanticError(f"accel must raise the tempo (it is {start:g} bpm at "
                                        f"{self._where(b0)}, target {target:g})", stmt.line)
                if stmt.kind == "rit" and not target < start:
                    raise SemanticError(f"rit must lower the tempo (it is {start:g} bpm at "
                                        f"{self._where(b0)}, target {target:g})", stmt.line)
            elif b in step_line_at and in_force != start:
                raise SemanticError(
                    f"two tempos at {self._where(b0)}: `tempo {in_force:g}` (line "
                    f"{step_line_at[b]}) and a ramp starting at {start:g}; use `accel` or "
                    "`rit` to ramp from the tempo in force", stmt.line)
            ramp_to = target if target != start else None
            ramp_end = float(b1) if ramp_to is not None else None
            if tempo_map and tempo_map[-1].beat == b:
                tempo_map[-1].bpm, tempo_map[-1].ramp_to = start, ramp_to
                tempo_map[-1].ramp_end = ramp_end
            else:
                tempo_map.append(TempoPoint(b, start, _beat_to_sec(tempo_map, b),
                                            ramp_to, ramp_end))
            self._feature("tempo_map", stmt.line)
            if ramp_to is not None:           # equal ends: just a step at b0
                e = float(b1)
                tempo_map.append(TempoPoint(e, target, _beat_to_sec(tempo_map, e)))
                self._feature("tempo_ramp", stmt.line)
        return tempo_map

    # -- pass 4: instantiate one track per schedule entry --

    def _instantiate(self, index, entry, tempo_map, part=None) -> Tuple[Track, Fraction]:
        """One track of a schedule entry: the played pattern's own events,
        or (with `part`) one scoped `use` part of it, whose chain runs
        before the play's pattern and play effects."""
        instrument, pattern, start, transpose, vel_mul, repeat, line, fx = entry
        info = self.info[instrument]
        tpl = self._template(pattern, exact=True)
        tpl_events = tpl.events
        if part is not None:
            pattern, chain, tpl_events = part
            fx = chain + list(fx)
        if info.is_drums and tpl.pitched_line:
            raise SemanticError(f"kit instrument {instrument!r} can only play hit patterns "
                                f"(pattern {pattern!r} has pitched notes)", tpl.pitched_line)
        if not info.is_drums and tpl.hit_line:
            raise SemanticError(f"hit needs a kit instrument; {instrument!r} is "
                                f"{info.waveform!r} (play at line {line})", tpl.hit_line)
        waveform, attack_sec, release_sec = info.waveform, info.attack_sec, info.release_sec
        _check_unrolled(repeat * max(1, len(tpl_events)), line)
        end = start + repeat * tpl.length
        _check_song_length(tempo_map, end, line)
        events = []
        for rep in range(repeat):
            base = start + rep * tpl.length
            for te in tpl_events:
                pos = float(base + te.pos)
                dur = float(te.dur)
                if te.midi is None and te.drum is None:
                    events.append(NoteEvent(None, pos, dur, waveform))
                    continue
                vel = te.vel * vel_mul
                self._cap_velocity(vel, line)
                if not vel > 0:
                    # DCE (counted once, in note_events); a rest keeps the
                    # timeline, so a trailing velocity-0 note still counts
                    events.append(NoteEvent(None, pos, dur, waveform))
                    continue
                if te.strum_i:              # the first strum note (0) stays put
                    p, k, d = pos, te.strum_i, te.strum_sec
                    pos = _shift_beat(tempo_map, p, k * d,
                                      lambda bpm: p + k * (d * (bpm / 60.0)))
                if te.drum is not None:
                    tune = info.tune_hz if te.drum in TUNED_KIT_PIECES else None
                    events.append(NoteEvent(None, pos, dur, "kit", vel,
                                            midi_note=KIT_GM_NOTES[te.drum], drum=te.drum,
                                            drum_tune=tune))
                    continue
                midi = te.midi + transpose
                if transpose and not 0 <= midi <= 127:
                    raise SemanticError(f"transpose {transpose} puts a note outside MIDI "
                                        "range 0..127", te.line)
                slide_from = None
                if te.slide_from is not None:
                    slide_from = midi_to_freq(te.slide_from + transpose)
                    self._feature("slide", te.line)
                if attack_sec is not None or release_sec is not None:
                    self._feature("envelope", self.inst_lines[instrument])
                vibrato = _note_vibrato(te, info)
                if vibrato is not None:
                    self._feature("vibrato", te.line if te.vib else self.inst_lines[instrument])
                if te.bend is not None:
                    self._feature("bend", te.line)
                events.append(NoteEvent(midi_to_freq(midi), pos, dur, waveform, vel,
                                        slide_from_freq=slide_from,
                                        attack_sec=attack_sec, release_sec=release_sec,
                                        midi_note=midi, vibrato=vibrato, bend=te.bend))
        hum = self.humanize.get(instrument, self.humanize.get(None))
        if hum is not None and (hum[0] > 0 or hum[1] > 0):
            _humanize(events, hum, index, tempo_map)
        _finish_track_events(events, instrument, index, tempo_map)
        if info.is_drums:
            self._feature("kit", self.inst_lines[instrument])
        return Track(index, instrument, pattern, float(start), transpose, events, list(fx)), end

    def analyze(self) -> SemanticResult:
        self._collect_decls()
        schedule, song_tempos, song_end = self._layout()
        tempo_map = self._tempo_map(song_tempos)
        self.tempo_bpm = tempo_map[0].bpm

        # legacy view: note_events per (instrument, pattern) pair, each with
        # that player's own waveform/envelope (ARCH-005); the bare pattern
        # name keeps the first player's view. plays: one entry per play
        note_events = NoteEventsView()
        plays: List[Tuple[str, str]] = []
        for instrument, pattern, *_ in schedule:
            plays.append((instrument, pattern))
            key = (instrument, pattern)
            if key not in note_events.by_play:
                first = pattern not in note_events
                events = self._legacy_events(pattern, instrument, count_dce=first)
                note_events.by_play[key] = events
                if first:
                    note_events[pattern] = events

        tracks: List[Track] = []
        total = song_end
        _check_song_length(tempo_map, total, self.song.line if self.song is not None else 0)
        for index, entry in enumerate(schedule):
            track, end = self._instantiate(index, entry, tempo_map)
            tracks.append(track)
            total = max(total, end)
        # scoped `use` parts come after every play track, so the play tracks
        # keep their indices (humanize seeds) whether or not parts exist
        for entry in schedule:
            for part in self._template(entry[1], exact=True).parts:
                track, end = self._instantiate(len(tracks), entry, tempo_map, part)
                tracks.append(track)
                total = max(total, end)
        total_beats = max([float(total)]
                          + [ev.start_beat + ev.duration_beats for t in tracks for ev in t.events])
        self._resolve_automation(tempo_map, total_beats)

        features = frozenset(self.feature_lines)
        return SemanticResult(
            tempo_bpm=self.tempo_bpm,
            instruments=self.instruments,
            note_events=note_events,
            plays=plays,
            effects=self.effects,
            dce_eliminated=self.dce_eliminated,
            tempo_map=tempo_map,
            time_sigs=[TimeSig(float(b), bar, num, den) for b, bar, num, den in self._sigs],
            instrument_info=self.info,
            tracks=tracks,
            total_beats=total_beats,
            total_sec=_beat_to_sec(tempo_map, total_beats),
            features=features,
            stereo=any(i.pan != 0 for i in self.info.values()),
            feature_lines=dict(self.feature_lines),
            master=self.master,
            buses=list(self.buses.values()),
            master_volume=self.master_volume,
        )


def _note_vibrato(te, info):
    """A note's own `vib` wins over the instrument default; `vib 0 0` is ()."""
    if te.vib is not None:
        return te.vib or None
    return info.vibrato


_M64 = (1 << 64) - 1


def _mix64(x: int) -> int:
    """splitmix64 finalizer: a fixed, platform-independent integer hash."""
    x = (x + 0x9E3779B97F4A7C15) & _M64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _M64
    return x ^ (x >> 31)


def humanize_unit(seed: int, track: int, ordinal: int, channel: int) -> float:
    """Deterministic jitter in [-1, 1) for one event (channel 0 = timing,
    1 = velocity). Pure integer hashing: the same program gives the same
    jitter on every machine and Python version."""
    h = _mix64(_mix64(_mix64(_mix64(seed) ^ track) ^ ordinal) ^ channel)
    return (h >> 11) * (2.0 / (1 << 53)) - 1.0


def _check_unrolled(count, line):
    if count > MAX_UNROLLED_EVENTS:
        raise SemanticError(f"repeat and use unroll into more than {MAX_UNROLLED_EVENTS} events", line)


def _check_song_length(tempo_map, end_beat, line):
    # no tempo is above TEMPO_RANGE_BPM[1], so a bound in beats comes first
    # (it also keeps float() of a huge Fraction from overflowing)
    if (end_beat > MAX_SONG_SEC * TEMPO_RANGE_BPM[1] / 60.0
            or _beat_to_sec(tempo_map, float(end_beat)) > MAX_SONG_SEC):
        raise SemanticError(f"song would last more than {MAX_SONG_SEC / 60:g} minutes", line)


def _humanize(events, hum, track, tempo_map):
    """Seeded timing and velocity jitter on one track's sounding events.
    Starts never go below beat 0, and an event never moves before one
    whose written start was earlier (same-start notes may swap)."""
    timing, vel_spread, seed = hum
    events.sort(key=lambda ev: ev.start_beat)
    floor = 0.0          # latest new start among earlier-written events
    group_orig = None
    group_max = 0.0
    ordinal = 0
    for ev in events:
        if is_rest(ev):
            continue
        orig = ev.start_beat
        if group_orig is None or orig != group_orig:
            floor = max(floor, group_max)
            group_orig = orig
            group_max = 0.0
        if timing > 0:
            u = humanize_unit(seed, track, ordinal, 0)
            moved = _shift_beat(tempo_map, orig, timing * u,
                                lambda bpm: orig + timing * u * (bpm / 60.0))
            ev.start_beat = max(0.0, floor, moved)
        group_max = max(group_max, ev.start_beat)
        if vel_spread > 0:
            ev.velocity = max(0.0, ev.velocity * (1.0 + vel_spread
                                                  * humanize_unit(seed, track, ordinal, 1)))
        ordinal += 1


def analyze(program: Program) -> SemanticResult:
    try:
        # compile-time patterns, conditionals and loops become plain AST first
        templates = [s.name for s in program.statements
                     if isinstance(s, PatternDecl) and s.params]
        return Analyzer(expand(program), templates).analyze()
    except ExpandError as e:
        raise SemanticError(e.msg, e.line) from None
    except RecursionError:
        raise SemanticError("expression or pattern nested too deeply") from None
