# Interfaces

The data shapes that cross module boundaries. If you're modifying one
module and need to know what another module expects from or hands to
it, this is the file to check.

## `Token` (produced by `lexer.py`, consumed by `parser.py`)

```
Token:
  type:  TokType   # INT, FLOAT, IDENT, PITCH, one per keyword,
                    #   one per symbol, NEWLINE, EOF
  value: str | float | int
  line:  int
  col:   int
```

`parser.py` never looks at source text directly — everything it needs
(including error positions) comes from `Token`.

## AST nodes (`ast_nodes.py`, produced by `parser.py`, consumed by `semantic.py`)

Plain dataclasses, one per grammar production in
[../language/03_LANGUAGE_REFERENCE_MANUAL.md §3.2](../language/03_LANGUAGE_REFERENCE_MANUAL.md#32-grammar):
expression nodes (`Num`, `Ident`, `Pitch`, `BinOp`, `UnaryOp`),
top-level nodes (`TempoStmt`, `InstrumentDecl`, `LetStmt`,
`PatternDecl`, `PlayStmt`, `EffectStmt`), and pattern-body nodes
(`NoteStmt`, `ChordStmt`, `RestStmt`, `RepeatStmt`, `SlideStmt`,
`StrumStmt`), rooted at `Program(statements)`. v2 adds `TimeSigStmt`,
`SectionDecl`, `SongSection`, `SongDecl` (top level) and `TupletStmt`,
`UseStmt`, `HitStmt` (pattern body); `TempoStmt` gains `at`,
`InstrumentDecl` gains `gain`/`pan`/`program`, `PlayStmt` gains
`at`/`transpose`/`repeat`/`vel`, `NoteStmt`/`ChordStmt` gain `tie`, and
`EffectStmt` gains `target`. Every node carries
`line`/`col` for error messages. No node has behavior — `semantic.py`
is the only module that interprets them.

## `NoteEvent` (produced and consumed within `semantic.py`; consumed by every backend)

```
NoteEvent:
  freq_hz:          float | None   # None = rest
  start_beat:       float
  duration_beats:   float
  waveform:         str            # one of the 6 waveform names
  velocity:         float = 1.0
  slide_from_freq:  float | None = None   # set only for a slide event
  attack_sec:       float | None = None   # None = use the backend's default (~5ms)
  release_sec:      float | None = None
```

This is **the** representation every synthesis backend renders from —
none of them ever sees the AST. A backend can therefore be written
knowing only this shape and
[03_LANGUAGE_REFERENCE_MANUAL.md §3.5](../language/03_LANGUAGE_REFERENCE_MANUAL.md#35-pattern-body-statements)'s
description of what produced each field.

## `SemanticResult` (produced by `semantic.py`; consumed by every backend, `midi_export.py`, and `gui/app.py`)

```
SemanticResult:
  tempo_bpm:        float
  instruments:      dict[str, str]                 # name -> waveform
  note_events:      dict[str, list[NoteEvent]]      # pattern name -> flattened events
  plays:            list[tuple[str, str]]           # (instrument, pattern) pairs
  effects:          list[tuple[str, list[float]]]   # (effect name, args), in declared order
  dce_eliminated:   int                              # count of velocity-0 events elided
```

A backend renders `plays`: for each `(instrument, pattern)` pair, look
up `note_events[pattern]` and mix it in (all `play`s start at beat 0 —
see
[03_LANGUAGE_REFERENCE_MANUAL.md §3.3](../language/03_LANGUAGE_REFERENCE_MANUAL.md#33-top-level-statements)).
`effects` is applied once, to the whole finished mix, in list order.

**Per-player view ([DECISIONS.md, ARCH-005](DECISIONS.md#arch-005-one-flattened-event-list-per-pattern-name-not-per-instrumentpattern-pair), resolved 2026-12-14):**
`note_events[(instrument, pattern)]` returns the pattern as that
instrument plays it (its own waveform and envelope), so a backend
walking `plays` should look up `note_events[(instrument, pattern)]`.
The bare key `note_events[pattern]` still works and returns the first
player's view; iterating `note_events` still yields pattern names only.

## NoteEvent v2 (contract for arrangement, MIDI/SoundFont and transcription work)

Every field below has a default, so every older construction
(`NoteEvent(440.0, 0.0, 1.0, "sine")`, `SemanticResult(tempo, instruments,
note_events, plays)`) keeps working. The legacy fields above (`tempo_bpm`,
`instruments`, `note_events`, `plays`, `effects`, `dce_eliminated`) keep
their exact meaning and contents; new code reads `tracks` instead.

```
NoteEvent (8 legacy fields unchanged, in order, then):
  start_sec:   float | None = None   # absolute seconds via tempo_map; None -> start_beat*60/tempo
  dur_sec:     float | None = None   # seconds; one tempo segment -> duration_beats*(60/bpm)
  midi_note:   int | None = None     # exact MIDI key (after transpose); GM drum key for hits
  drum:        str | None = None     # kit piece name; freq_hz is None for hits
  instrument:  str | None = None     # playing instrument
  track:       int | None = None     # index into SemanticResult.tracks
  vibrato:     tuple | None = None   # (rate_hz, depth_semis, delay_sec) after the instrument default; None = none
  bend:        tuple | None = None   # ((frac 0..1, semis), ...) increasing fracs; None = no bend
  drum_tune:   float | None = None   # kit `tune` Hz for the 12 tabla/mridangam pieces, else None
  # semantic.pitch_offset_semis(ev, t) gives the combined offset (ARCH-012)
  # rest <=> freq_hz is None and drum is None   (semantic.is_rest(ev))

InstrumentInfo:
  name: str; waveform: str               # 'kit' for drums
  attack_sec: float | None = None; release_sec: float | None = None
  gain: float = 1.0                      # >= 0
  pan: float = 0.0                       # -1 left .. 1 right
  program: int | None = None             # 1-based GM program (kit: GM drum kit, 1 = Standard)
  effects: list = []                     # [(name, [float])] per-track chain, in order
  vibrato: tuple | None = None           # default (rate_hz, depth_semis, delay_sec) for its notes
  tune_hz: float | None = None           # kit only: treble-head pitch of the Indian pieces (ARCH-013)
  eq: list[mixing.EqBand] = []           # `eq ... on <inst>` bands, in order (ARCH-014)
  compressor: mixing.Compressor | None   # `compress ... on <inst>`
  duck: mixing.Compressor | None         # `duck from ...`: .key (instrument), .key_pieces (tuple | None),
                                         #   .max_reduction_db (depth)
  volume: list | None = None             # `automate` / `fade ... on <inst>` segments (ARCH-015)
  sends: list = []                       # [(bus index, linear gain, pre: bool)], in order
  is_drums -> bool                       # property: waveform == "kit"

Track:
  index: int; instrument: str; pattern: str
  start_beat: float; transpose: int = 0
  events: list[NoteEvent]                # absolute beats, sorted by start_beat; rests included

TempoPoint: beat: float; bpm: float; sec: float
            ramp_to: float | None = None; ramp_end: float | None = None
            # tempo ramp (ARCH-016): bpm goes linearly in beats from `bpm` at `beat`
            # to `ramp_to` at `ramp_end` (= the next point's beat); None = constant
TimeSig:    beat: float; bar: int (1-based); num: int; den: int   # bar = num*4/den beats

SemanticResult (legacy fields, then):
  tempo_map:       list[TempoPoint]      # sorted; [0] is at beat 0. Default [TempoPoint(0.0, tempo_bpm, 0.0)]
  time_sigs:       list[TimeSig]         # sorted. Default [TimeSig(0.0, 1, 4, 4)]
  instrument_info: dict[str, InstrumentInfo]
  tracks:          list[Track]           # ALWAYS filled: legacy programs get 1 track per play, at beat 0
  total_beats:     float                 # max track end, trailing rests included
  total_sec:       float
  features:        frozenset[str]        # subset of slide, envelope, kit, pan, track_effects, reverb,
                                         #   tempo_map, time, tie, tuplet, use, arrangement,
                                         #   transpose, gain, program, vibrato, bend, humanize,
                                         #   eq, compress, duck, master, automation, bus,
                                         #   tempo_ramp
  stereo:          bool = False          # True iff any instrument pan != 0
  feature_lines:   dict[str, int]        # feature -> first source line using it (0 = unknown)
  master:          mixing.Master | None  # master bus (ARCH-014); None -> peak normalize to 0.95
  buses:           list[mixing.Bus]      # send buses in declaration order (ARCH-015); [] if none
  master_volume:   list | None           # master `automate` / `fade` segments; None if none

mixing.EqBand:     kind (highpass|lowpass|lowshelf|highshelf|peak), freq: Hz, gain_db, q
mixing.Compressor: threshold_db, ratio, attack_sec, release_sec, makeup_db, knee_db,
                   max_reduction_db (200 = unlimited), key, key_pieces
mixing.Master:     preset, eq: list[EqBand], compressor: Compressor | None, width,
                   loudness_lufs, ceiling_db, lookahead_sec, release_sec,
                   multiband: Multiband | None, drive_db (0 = no saturation), drive_mix
mixing.Multiband:  lo_hz, hi_hz (crossovers), bands: list[Compressor] (low, mid, high)
mixing.Bus:        name, effects: [(name, [float])] in order, line
```

Units: 1 beat = 1 quarter note; seconds come from the tempo map as
`seg.sec + (beat - seg.beat) * (60.0 / seg.bpm)`, which with one tempo
point is bit-identical to the backends' `beats * (60.0 / tempo_bpm)`.

Each track's events use that track's **own** instrument waveform and
envelope (as does `note_events[(instrument, pattern)]`, ARCH-005). The
analyzer fills `midi_note` from the pitch name exactly; a hand-built
`SemanticResult` that passes only the legacy fields gets `tracks`
derived from `plays`/`note_events` (`midi_note` = nearest key of
`freq_hz`), plus default `tempo_map`, `time_sigs`, `instrument_info`,
totals and `features`.

Helpers exported from `semantic.py`: `beat_to_sec(result, beat)`,
`bar_to_beat(result, bar)` (1-based, fractional allowed), `is_rest(ev)`,
`KIT_GM_NOTES: dict[str, int]`. `pitch.py` adds `pitch_to_midi(name)` and
`midi_to_freq(midi)` (`pitch_to_freq(n) == midi_to_freq(pitch_to_midi(n))`
exactly).

## What each backend additionally needs from `SemanticResult`

- **`reference.py`** needs nothing beyond the shape above; it renders
  directly from it. Its v2 entry points:

  | Function | Returns |
  |---|---|
  | `render_tracks(result, sample_rate=44100, stereo=None)` | mix of `result.tracks`, peak 0.95 (or the master bus output when `result.master` is set): float32 `(N,)` mono, or `(N, 2)` when `stereo` (default `result.stereo`). Mono path is v1-identical when no instrument pans, has effects or is a `kit` |
  | `render_program(result, sample_rate=44100)` | `render_tracks(result, sample_rate)` |
  | `render_key(result, duck, sample_rate=44100)` | a duck's sidechain key: the key instrument's events (only `duck.key_pieces`, if set) at `velocity * gain`, no effects; float64 mono |
  | `render_track_stem(result, track_index, sample_rate=44100)` | one track, float64 mono, not normalized, at `velocity * gain`, with that instrument's own effects; no pan, no master effects |
  | `kit_voice(name, sample_rate=44100, tune_hz=None)` | the synthesized drum sample for a `KIT_GM_NOTES` name, peak 1.0, cached; `tune_hz` pitches the tabla/mridangam pieces |
  | `apply_reverb(buffer, decay_sec, mix, sample_rate=44100)` | `(1-mix)*dry + mix*wet`, `round(decay_sec*sr)` samples longer; seeded noise IR, so deterministic |
  | `write_wav(path, samples, sample_rate=44100)` | 16-bit PCM; 1 channel for `(N,)`, 2 for `(N, 2)`; other shapes raise `ValueError` |

- **`codegen.py`** / **`codegen_mlir.py`** accept every feature
  `reference.py` renders (`slide`, `envelope`, `kit`/`hit`, `pan`/
  `stereo`, per-instrument effects, master `reverb`); since 2026-12-11
  neither calls `check_unsupported_features` (still defined in
  `codegen.py`) nor raises an unsupported-feature error (ARCH-004,
  ARCH-011). They render `backend_events(result)` (every track's
  events), with `event_sample_range` (rounded from
  `start_sec`/`dur_sec`) and `event_amplitude` (`velocity * gain`).
  `codegen.generate_cpp(result)` has one renderer for every program
  (shared buffer or per-track stems, as `render_tracks` chooses);
  `codegen_mlir._needs_stems(result)` picks the MLIR stem path. Both
  precompute, per event,
  `start_sample`/`n_samples` (rounded in Python — see
  [DECISIONS.md, ARCH-001](DECISIONS.md#arch-001-round-durations-in-python-not-c)),
  a waveform-id integer, and an effect-id integer, then bake those into
  generated source.
- **`midi_export.py`** needs `tracks`, `instrument_info`, `tempo_map`
  (every tempo point, ramps as a staircase) and `time_sigs` — `effects` is read by nothing downstream of it, since MIDI has
  no representation for audio effects. The mixing fields (`eq`,
  `compressor`, `duck`, `master`) are ignored for the same reason.
- **`mixing.py`** (ARCH-014) is shared by `reference.py` and `sf2_render.py`
  (`process_track(chs, info, key, sr)`, `master_bus(chs, master, sr)`)
  and supplies the coefficient tables the C++ and MLIR generators bake in
  (`biquad_coeffs`, `comp_constants`, `limiter_constants`, `tp_kernels`,
  `kweight_coeffs`, `crossover_coeffs`, `saturation_constants`,
  `automation_pieces`). ARCH-015 adds `master_bus(..., volume)` (master
  automation pieces), `apply_automation(x, pieces)`, `multiband(chs, mb,
  sr)` and `saturate(x, k)`. Measurement helpers for tests and reports:
  `integrated_lufs`, `true_peak_db`, `sample_peak_db`, `crest_factor_db`.

## `chord_theory.resolve_chord()` (produced by `chord_theory.py`, consumed by `chordsheet.py`)

```
resolve_chord(symbol: str, base_octave: int) -> list[str]   # pitch names, e.g. ["C4","E4","G4"]
```

Input is a chord symbol as described in
[03_LANGUAGE_REFERENCE_MANUAL.md §3.10](../language/03_LANGUAGE_REFERENCE_MANUAL.md#310-chord-sheets)
(`"Am7"`, `"C/E"`, ...). Output is a list of Tune-syntax pitch names
(`s`/`b` spelling, matching `pitch.py`'s expectations) — a slash chord
prepends one extra bass pitch, one octave below `base_octave`.

## `chordsheet_to_tune()` (produced by `chordsheet.py`, consumed by `chordsheet_cli.py`, which feeds it back into `lexer.py`)

```
chordsheet_to_tune(text: str, instrument_key: str,
                    instrument_name: str | None = None,
                    pattern_name: str | None = None,
                    include_tempo: bool = True) -> str    # Tune DSL source text
```

`instrument_key` must be one of `INSTRUMENT_DEFAULTS`'s file
extensions (§3.10). The returned string is plain Tune source — it is
not a distinct AST or intermediate form; `chordsheet_cli.py` runs it
through the exact same `lexer.py`/`parser.py`/`semantic.py` pipeline as
any hand-written `.tune` file.

## HTTP JSON shapes (`gui/app.py`)

`POST /api/compile` request: `{"source": str, "backend": "python"|"cpp"|"mlir"}`.
Success response: `{"ok": true, "audio_url": str, "warning": str|None,
"tempo": float, "duration": float, "dce_eliminated": int,
"num_instruments": int, "num_plays": int}` — every field beyond
`audio_url` is read directly off `SemanticResult` plus the rendered
buffer's length, not recomputed independently.
Failure response: `{"ok": false, "error": str}`.
See [../architecture/06_COMPILER_ARCHITECTURE.md §6.7](06_COMPILER_ARCHITECTURE.md#67-the-gui-is-not-a-separate-implementation).
