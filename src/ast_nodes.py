"""
Tune DSL — AST node definitions.

Kept as plain dataclasses (no behavior) so the parser, semantic analyzer,
and codegen stages can all import the same shapes without coupling.
"""

from dataclasses import dataclass, field
from typing import List, Union


# ---- expressions ----

@dataclass
class Num:
    value: Union[int, float]
    line: int = 0
    col: int = 0


@dataclass
class Ident:
    name: str
    line: int = 0
    col: int = 0


@dataclass
class Pitch:
    name: str  # e.g. "C4", "Cs4", "Bb3"
    line: int = 0
    col: int = 0


@dataclass
class BinOp:
    op: str          # '+' '-' '*' '/'
    left: object
    right: object
    line: int = 0
    col: int = 0


@dataclass
class UnaryOp:
    op: str          # '-'
    operand: object
    line: int = 0
    col: int = 0


# ---- top-level statements ----

# A position is `at <expr>` (beats) or `at bar <expr>` (1-based bars):
# stored as a (kind, expr) tuple with kind 'beat' or 'bar', or None.

@dataclass
class TempoStmt:
    bpm: object
    line: int = 0
    at: object = None         # position tuple, or None -> beat 0 (legacy)


# A tempo ramp: `tempo A to B over N bars|beats [at <pos>]`,
# `tempo A to B from <pos> to <pos>`, and `accel|rit to B ...` (which
# start from the tempo in force). bpm is linear in beats across the ramp.
@dataclass
class TempoRampStmt:
    target: object            # end tempo (expr)
    line: int = 0
    start: object = None      # start tempo (expr) for `tempo A to B`; None for accel/rit
    kind: str = "tempo"       # 'tempo' | 'accel' | 'rit'
    over: object = None       # ('bars' | 'beats', expr), or None with `from ... to`
    at: object = None         # start position tuple, or None -> beat 0 / song cursor
    until: object = None      # end position tuple of `from ... to <pos>`, else None


@dataclass
class TimeSigStmt:
    num: int
    den: int
    at: object = None         # position tuple, or None -> beat 0
    line: int = 0


@dataclass
class InstrumentDecl:
    name: str
    waveform: str
    attack: object = None     # expr (seconds) or None -> use default envelope
    release: object = None    # expr (seconds) or None -> use default envelope
    line: int = 0
    gain: object = None       # expr or None -> 1.0
    pan: object = None        # expr (-1 left .. 1 right) or None -> 0.0
    program: object = None    # expr (1-based GM program) or None
    vibrato: object = None    # VibratoSpec or None -> no default vibrato
    tune: object = None       # pitch name (kit only: tabla/mridangam tuning) or None


@dataclass
class LetStmt:
    name: str
    expr: object
    line: int = 0


@dataclass
class PatternDecl:
    name: str
    body: List[object] = field(default_factory=list)
    line: int = 0


@dataclass
class PlayStmt:
    instrument: str
    pattern: str
    line: int = 0
    at: object = None         # position tuple, or None -> beat 0 (legacy)
    transpose: object = None  # expr (semitones) or None
    repeat: object = None     # expr (play count) or None -> 1
    vel: object = None        # expr (velocity multiplier) or None -> 1.0


@dataclass
class SectionDecl:
    name: str
    bars: object = None       # expr or None -> length from its plays
    plays: List[object] = field(default_factory=list)
    line: int = 0


@dataclass
class SongSection:
    name: str
    transpose: object = None
    repeat: object = None
    line: int = 0


@dataclass
class SongDecl:
    items: List[object] = field(default_factory=list)  # SongSection | TempoStmt | TempoRampStmt | TimeSigStmt
    line: int = 0


# ---- pattern-body statements ----

@dataclass
class VibratoSpec:
    """`vib <rate> <depth> [delay <sec>]` (rate in Hz, depth in semitones)."""
    rate: object
    depth: object
    delay: object = None      # expr (seconds) or None -> 0
    line: int = 0


@dataclass
class BendSpec:
    """`bend [t:s, ...]` (t = fraction of the note 0..1, s = semitones) or
    the shorthand `bend <s>`, which means `bend [0:0, 1:s]`."""
    points: List[tuple] = field(default_factory=list)   # [(time_expr, semis_expr)]
    line: int = 0


@dataclass
class NoteStmt:
    pitch: Pitch
    duration: object
    velocity: object = None   # expr or None (defaults to 1.0 in semantic analysis)
    line: int = 0
    tie: bool = False         # `~`: continue into the next statement
    vibrato: object = None    # VibratoSpec or None
    bend: object = None       # BendSpec or None


@dataclass
class ChordStmt:
    pitches: List[Pitch]
    duration: object
    velocity: object = None
    line: int = 0
    tie: bool = False


@dataclass
class RestStmt:
    duration: object
    line: int = 0


@dataclass
class RepeatStmt:
    count: object
    body: List[object] = field(default_factory=list)
    line: int = 0


@dataclass
class TupletStmt:
    n: object                 # `tuplet n:m` plays n notes in the time of m
    m: object
    body: List[object] = field(default_factory=list)
    line: int = 0


@dataclass
class UseStmt:
    pattern: str
    transpose: object = None  # expr (semitones) or None
    velocity: object = None   # expr (velocity multiplier) or None
    line: int = 0


@dataclass
class HitStmt:
    names: List[str]          # drum-kit piece names, e.g. ["kick", "hihat"]
    duration: object
    velocity: object = None
    line: int = 0


@dataclass
class EffectStmt:
    name: str
    args: List[object] = field(default_factory=list)
    line: int = 0
    target: str = None        # `on <instrument>`, or None -> master bus


@dataclass
class SlideStmt:
    pitch: Pitch
    duration: object
    velocity: object = None
    line: int = 0


@dataclass
class StrumStmt:
    pitches: List[Pitch]
    duration: object
    delay: object = None      # expr (seconds) or None -> default strum delay
    velocity: object = None
    line: int = 0


@dataclass
class HumanizeStmt:
    """`humanize [timing <t> [ms|s]] [velocity <v>] [seed <n>] [on <instrument>]`."""
    timing: object = None     # expr or None -> 0
    timing_ms: bool = False   # True when the timing was written in milliseconds
    velocity: object = None   # expr (relative velocity spread) or None -> 0
    seed: object = None       # expr (integer) or None -> 1
    target: str = None        # `on <instrument>`, or None -> every instrument
    line: int = 0


@dataclass
class EqStmt:
    """`eq <band> <freq> [gain <dB>] [q <q>] [on <instrument>]`."""
    band: str
    freq: object
    gain: object = None       # expr (dB) or None
    q: object = None          # expr or None -> 0.7071
    target: str = None        # `on <instrument>`, or None -> master bus
    line: int = 0


@dataclass
class CompressStmt:
    """`compress <opt>* [on <instrument>]`; opts maps option word -> expr."""
    opts: dict = field(default_factory=dict)
    units_ms: dict = field(default_factory=dict)   # time option -> True if written in ms
    target: str = None        # `on <instrument>`, or None -> master bus (glue)
    line: int = 0


@dataclass
class DuckStmt:
    """`duck from <key> [<piece> | [<piece>, ...]] <opt>* on <instrument>`."""
    key: str
    pieces: List[str] = field(default_factory=list)
    opts: dict = field(default_factory=dict)
    units_ms: dict = field(default_factory=dict)
    target: str = None
    line: int = 0


@dataclass
class MasterStmt:
    """`master [<preset>] <opt>*`."""
    preset: str = None
    opts: dict = field(default_factory=dict)
    units_ms: dict = field(default_factory=dict)
    line: int = 0


@dataclass
class AutomateStmt:
    """`automate volume [<point>, ...] [on <instrument>]`; a point is
    `<pos> : <level>`. pos: ('bar', expr) | ('beat', expr) | ('sec', expr)
    (seconds; `ms` already folded into the 'ms' kind: ('ms', expr)).
    level: expr in dB, or None for -inf."""
    param: str
    points: List[tuple] = field(default_factory=list)   # [(pos, level, line)]
    target: str = None        # `on <instrument>`, or None -> master bus
    line: int = 0


@dataclass
class FadeStmt:
    """`fade in|out <length> <unit> [at <pos>] [on <instrument>]`."""
    direction: str            # 'in' or 'out'
    length: object            # expr
    unit: str                 # 'bars', 'beats', 's' or 'ms'
    at: tuple = None          # start position like an automation point, or None
    target: str = None
    line: int = 0


@dataclass
class BusStmt:
    """`bus <name> = <effect> <args>`."""
    name: str
    effect: str
    args: List[object] = field(default_factory=list)
    line: int = 0


@dataclass
class SendStmt:
    """`send <instrument> to <bus> [<level> [dB]] [pre]`."""
    source: str
    bus: str
    level: object = None      # expr (dB) or None -> 0 dB
    pre: bool = False         # True: before the volume automation
    line: int = 0


@dataclass
class Program:
    statements: List[object] = field(default_factory=list)