# 3. Tune DSL Language Reference Manual

> This file is the normative baseline for Tune v1, plus the opt-in v2
> arrangement extensions in §3.11. It must stay in
> sync with [00_WHITEPAPER.md](00_WHITEPAPER.md)'s design principles
> and with [05_LANGUAGE_EVOLUTION.md](05_LANGUAGE_EVOLUTION.md)'s frozen
> scope boundary. A behavior change to the parser or semantic analyzer
> should be reflected here.

## 3.0 Statement Quick Reference

| Statement | Where | Meaning |
|---|---|---|
| [`tempo` (3.3)](#33-top-level-statements) | top level | global BPM (default 120) |
| [`instrument` (3.3)](#33-top-level-statements) | top level | name a waveform, optional envelope override |
| [`let` (3.3)](#33-top-level-statements) | top level | compile-time constant |
| [`pattern` (3.3)](#33-top-level-statements) | top level | named sequence of pattern-body statements |
| [`play` (3.3)](#33-top-level-statements) | top level | schedule a pattern on an instrument, from beat 0 |
| [`effect` (3.3)](#33-top-level-statements) | top level | append to the global post-processing chain |
| [`note` (3.5)](#35-pattern-body-statements) | pattern body | one pitch for a duration |
| [`chord` (3.5)](#35-pattern-body-statements) | pattern body | several pitches, same start/duration |
| [`rest` (3.5)](#35-pattern-body-statements) | pattern body | silence for a duration |
| [`slide` (3.5)](#35-pattern-body-statements) | pattern body | glide from the previous pitch to a new one |
| [`strum` (3.5)](#35-pattern-body-statements) | pattern body | chord with staggered onsets |
| [`repeat` (3.5)](#35-pattern-body-statements) | pattern body | unroll a body N times |
| [`tempo ... at` (3.11)](#311-v2-arrangement-extensions) | top level / `song` | tempo change at a bar or beat |
| [`tempo A to B`, `accel`, `rit` (3.11)](#tempo-ramps-accel-rit-tempo-a-to-b) | top level / `song` | gradual tempo change (accelerando / ritardando) |
| [`time` (3.11)](#311-v2-arrangement-extensions) | top level / `song` | time signature (default 4/4) |
| [`section` / `song` (3.11)](#311-v2-arrangement-extensions) | top level | named blocks of `play` lines, played in sequence |
| [`tuplet` / `triplet` (3.11)](#311-v2-arrangement-extensions) | pattern body | squeeze N notes into the time of M |
| [`use` (3.11)](#311-v2-arrangement-extensions) | pattern body | inline another pattern, optionally transposed |
| [`hit` (3.11)](#311-v2-arrangement-extensions) | pattern body | drum hit(s) on a `kit` instrument |
| [`humanize` (3.12)](#312-expressive-pitch-and-timing) | top level | seeded timing / velocity jitter |
| [`vib` / `bend` (3.12)](#312-expressive-pitch-and-timing) | `note` option | vibrato and pitch-bend curves |
| [`eq` (3.13)](#313-mixing-and-mastering) | top level | parametric EQ band on an instrument or the master bus |
| [`compress` (3.13)](#313-mixing-and-mastering) | top level | compressor on an instrument, or the master glue compressor |
| [`duck` (3.13)](#313-mixing-and-mastering) | top level | sidechain ducking keyed from another instrument |
| [`master` (3.13)](#313-mixing-and-mastering) | top level | mastering chain: EQ, multiband, glue, saturation, width, loudness target, limiter |
| [`automate` / `fade` (3.13)](#313-mixing-and-mastering) | top level | volume automation of an instrument or the master |
| [`bus` / `send` (3.13)](#313-mixing-and-mastering) | top level | send/return bus with its own effects, fed by track sends |
| [`pattern p(a, b)` (3.14)](#314-compile-time-patterns-conditionals-and-loops) | top level | pattern with parameters, copied per call `play i p(C4, 0.8)` / `use p(...)` |
| [`if` / `else` (3.14)](#314-compile-time-patterns-conditionals-and-loops) | anywhere a statement goes | keep one branch, chosen at compile time |
| [`for` (3.14)](#314-compile-time-patterns-conditionals-and-loops) | anywhere a statement goes | copy a block once per list item or integer in `a..b` |

## 3.1 Lexical Structure

**Whitespace/comments.** Spaces, tabs, `\r` are insignificant between
tokens. `#` starts a line comment. Newlines are significant — they are
emitted as explicit `NEWLINE` tokens and terminate most statements (a
statement may also legally end right before `EOF` or a closing `}`
with no `NEWLINE` required, so `pattern m { note C4 : 1/4 }` is legal
on one line).

**Identifiers.** `[A-Za-z_][A-Za-z0-9_]*`, except where the same text
also matches the pitch pattern below, in which case it lexes as
`PITCH` instead.

**Pitch literals.** One letter `A`-`G`, optionally `s` (sharp) or `b`
(flat), followed by exactly one octave digit, with no further
alphanumeric/`_` character immediately after: `C4`, `Cs4`, `Bb3`,
`Ds5`. (This `s`/`b` spelling is specific to Tune source pitch
literals — chord *symbols* in chord sheets use ordinary `#`/`b`
notation instead; see §6.2, a separate mini-syntax resolved before any
Tune source is generated.)

**Numbers.** `INT ::= [0-9]+`. `FLOAT ::= [0-9]+ "." [0-9]+` (a digit
must follow the `.`).

**Keywords** (reserved):
```
tempo  instrument  pattern  note  chord  rest  repeat
play   let          effect   slide  strum  envelope
```

**Symbols:** `{ } [ ] ( ) : , / + - * = @ ~` (`~` is the v2 tie mark),
and for §3.14 `..` (range) and the comparisons `== != < <= > >=`.

**Contextual words** (v2). `at`, `bar`, `time`, `on`, `gain`, `pan`,
`program`, `transpose`, `use`, `hit`, `tuplet`, `triplet`, `section`,
`bars`, `song` and `with` are plain identifiers that the parser recognises only
in the positions shown in §3.11, so older programs that use these names
for instruments, patterns or `let` constants still compile. The §3.14
words `if`, `else`, `for`, `in`, `and`, `or` and `not` are contextual in
the same way.

## 3.2 Grammar

```text
program        := stmt*
stmt           := tempo_stmt | time_stmt | instrument_decl | let_stmt
                | pattern_decl | play_stmt | effect_stmt
                | section_decl | song_decl | humanize_stmt | NEWLINE

tempo_stmt     := "tempo" expr [pos] NEWLINE | ramp_stmt
ramp_stmt      := ("tempo" expr | "accel" | "rit") "to" expr ramp_tail NEWLINE
ramp_tail      := "over" expr ("bars" | "beats") [pos] | "from" pos_body "to" pos_body
time_stmt      := "time" INT "/" INT [pos] NEWLINE
pos            := "at" pos_body
pos_body       := ["bar"] expr
instrument_decl:= "instrument" IDENT "=" IDENT inst_opt* NEWLINE
inst_opt       := "envelope" expr expr | "gain" expr | "pan" expr | "program" expr
                | ("vibrato" | "vib") vib_args | "tune" PITCH
vib_args       := expr expr ["delay" expr]
humanize_stmt  := "humanize" hum_opt+ ["on" IDENT] NEWLINE
hum_opt        := "timing" expr ["ms" | "s"] | "velocity" expr | "seed" expr
let_stmt       := "let" IDENT "=" expr NEWLINE
pattern_decl   := "pattern" IDENT ["(" [IDENT ("," IDENT)*] ")"] [with_fx] "{" NEWLINE* pattern_body "}" NEWLINE
play_stmt      := "play" IDENT IDENT [args] play_opt* NEWLINE
play_opt       := pos | "transpose" expr | "repeat" expr | "@" expr | with_fx
with_fx        := "with" IDENT fx_arg* ("," IDENT fx_arg*)*     # scoped effects (§3.11)
                  # on a play, effect args stop at the next play_opt word
effect_stmt    := "effect" IDENT fx_arg* ["on" IDENT] NEWLINE
fx_arg         := term     # `*`, `/` and a leading `-` allowed; a bare `+`/`-`
                           # between two args is an error: write (500 + 100) or (-0.3)
section_decl   := "section" IDENT ["bars" expr] "{" play_stmt* "}"
song_decl      := "song" "{" song_item* "}"
song_item      := IDENT ("transpose" expr | "repeat" expr)* | tempo_stmt | time_stmt
                  # a ramp_stmt in a song starts at the cursor: `over` form, no pos

pattern_body   := pattern_stmt*
pattern_stmt   := note_stmt | chord_stmt | rest_stmt | repeat_stmt
                | slide_stmt | strum_stmt | hit_stmt | use_stmt | tuplet_stmt

note_stmt      := "note" PITCH ":" expr note_opt* ["~"] NEWLINE
note_opt       := "@" expr | ("vib" | "vibrato") vib_args | "bend" bend_spec
bend_spec      := "[" expr ":" expr ("," expr ":" expr)* "]" | ["+"] expr
chord_stmt     := "chord" "[" PITCH ("," PITCH)* "]" ":" expr ["@" expr] ["~"] NEWLINE
rest_stmt      := "rest" ":" expr NEWLINE
slide_stmt     := "slide" PITCH ":" expr ["@" expr] NEWLINE
strum_stmt     := "strum" "[" PITCH ("," PITCH)* "]" ":" expr
                    [IDENT("delay") expr] ["@" expr] NEWLINE
repeat_stmt    := "repeat" expr "{" NEWLINE* pattern_body "}" NEWLINE
hit_stmt       := "hit" (IDENT | "[" IDENT ("," IDENT)* "]") ":" expr ["@" expr] NEWLINE
use_stmt       := "use" IDENT [args] ("transpose" expr | "@" expr)* NEWLINE
tuplet_stmt    := ("tuplet" expr ":" expr | "triplet") "{" pattern_body "}"

expr           := term (("+"|"-") term)*
term           := factor (("*"|"/") factor)*
factor         := "-" factor | INT | FLOAT | IDENT | "(" expr ")"

# §3.14 compile-time constructs; each may stand wherever a statement of the
# enclosing block may (top level, pattern body, section body, song body),
# and its body holds statements of that same block
if_stmt        := "if" cond "{" item* "}" ["else" ("{" item* "}" | if_stmt)]
for_stmt       := "for" IDENT "in" ("[" value ("," value)* "]" | expr ".." expr | IDENT)
                  "{" item* "}"
cond           := and_cond ("or" and_cond)*
and_cond       := not_cond ("and" not_cond)*
not_cond       := "not" not_cond | value [("==" | "!=" | "<" | "<=" | ">" | ">=") value]
args           := "(" [value ("," value)*] ")"
value          := PITCH | "[" value ("," value)* "]" | expr
# in note, chord, slide and strum an IDENT may stand for PITCH (a parameter
# or loop variable bound to a pitch)
```

Notes:

- `/` is purely arithmetic division to the parser; the "duration in
  beats" reading is a semantic convention, not a separate grammar rule.
- Each `note_opt` and `hum_opt` may appear at most once, in any order.
  `vib`, `vibrato`, `bend`, `humanize`, `timing`, `seed` and `ms` are
  contextual identifiers too.
- `strum`'s `delay` clause is a *contextual* identifier — the parser
  matches an `IDENT` token whose text is `"delay"`, not a reserved
  keyword.
- `effect` statements may appear anywhere among top-level statements;
  they apply to the whole final mix in declaration order regardless of
  where they're written relative to `instrument`/`pattern`/`play`.
- Inside a pattern body a statement's `NEWLINE` may be left out when
  the next pattern statement follows on the same line, so
  `triplet { note C4 : 1  note D4 : 1  note E4 : 1 }` is one line.
  Section and song bodies work the same way:
  `section s { play d h  play a m }` and
  `song { tempo 60  intro  chorus repeat 2 }` are one line each. At top
  level, every statement still needs its own line.

## 3.3 Top-Level Statements

### `tempo <expr>`
Global BPM (1 beat = 1 quarter note). Must evaluate `> 0`. Defaults to
**120** if never declared. If several plain `tempo` lines appear, the
last one wins. `tempo <bpm> at ...` (v2, §3.11) adds a tempo change
instead.

### `instrument <name> = <waveform> [envelope <attack> <release>]`
`<waveform>` is one of `sine, square, saw, triangle, pulse, noise`, or
one of the timbres `supersaw, warmpad, subbass, epiano, flute, bowed`
(§3.8.2).
`attack`/`release` (seconds, each `>= 0`) override the default 5ms
linear fade-in/out for notes played by this instrument. **Only the
Python backend renders a custom envelope** — see §5. Instrument names
must be unique. v2 adds the waveform `kit` and the options `gain`,
`pan` and `program` (§3.11).

### `let <name> = <expr>`
A compile-time constant, fully resolved during semantic analysis. Must
be declared before any expression that references it. Names must be
unique. There is no runtime mutation — `let` is not a variable in the
imperative sense.

### `pattern <name> { ... }`
A named sequence of pattern-body statements (§3.5). Inert until
referenced by `play`; an unused `pattern` is not an error. Names must
be unique.

### `play <instrument> <pattern>`
Schedules `pattern` on `instrument`, **starting at beat 0**. Multiple
`play` statements overlap/layer rather than concatenate. Both names
must already be declared. v2 options (`at`, `transpose`, `repeat`,
`@`) place, transpose, loop and scale a play (§3.11).

### `effect <name> <args...>`
Appends to the global effect chain, applied to the entire mixed buffer,
in declaration order, before final peak normalization:

| Effect | Args | Meaning |
|---|---|---|
| `lowpass` | 1 | cutoff Hz — one-pole IIR low-pass |
| `highpass` | 1 | cutoff Hz — one-pole IIR high-pass |
| `distortion` | 1 | drive — tanh soft-clip, peak-preserving |
| `tremolo` | 2 | rate Hz, depth 0-1 — sine-LFO amplitude modulation |
| `delay` | 2 | time sec, feedback 0-1 — feedback delay line |
| `reverb` | 2 | decay sec `> 0`, mix 0-1 — convolution with a decaying-noise impulse response (v2) |

`effect <name> <args...> on <instrument>` (v2) applies the effect to
that instrument's part only, before panning and mixing (§3.11).
`play ... with <effect> <args...>` and `pattern <name> with ...` scope
an effect to one play or to the plays of one pattern (§3.11).

## 3.4 Expressions

Standard precedence: `* /` bind tighter than `+ -`; unary `-` binds
tightest. All values are floats (ints coerce). Division by zero is a
semantic error. There is no boolean, string, or comparison support —
expressions exist only to compute numeric durations, tempos, effect
parameters, and `let` constants.

```tune
let base = 4
note C4 : 1 / base          # 0.25 beats
note C4 : (1 + 1) / 8       # 0.25 beats, different expression, same value
```

## 3.5 Pattern-Body Statements

### `note <pitch> : <duration> [@ <velocity>]`
`duration` must be `> 0`. `velocity` defaults to `1.0`, must be `>= 0`.
**A velocity-exactly-0 event is compiled away entirely** (dead-code
eliminated — it still advances the pattern's timeline, but is never
synthesized on any backend; see
[../architecture/DECISIONS.md](../architecture/DECISIONS.md)).

### `chord [<pitch>, ...] : <duration> [@ <velocity>]`
Two or more pitches, same start beat, same duration/velocity.

### `rest : <duration>`
Advances the timeline with no sound. No velocity clause.

### `slide <pitch> : <duration> [@ <velocity>]`
A linear frequency glide from the most recently emitted pitched event
**in the same pattern** (tracked through `repeat` unrolling) to
`<pitch>`. Requires a preceding pitched event — using `slide` first in
a pattern is a semantic error. Phase is computed as the true
time-integral of the linearly-ramping frequency, not `freq(t)*t`, so
the glide doesn't click. Rendered by all three backends (§3.8).

### `strum [<pitch>, ...] : <duration> [delay <seconds>] [@ <velocity>]`
Like `chord`, but each pitch starts `delay` seconds after the previous
one (default `0.02`s, converted to beats via the current tempo). The
pattern's timeline still only advances by `duration` beats — later
notes in the strum may ring past that, matching a real strum's tail.

### `repeat <count> { ... }`
Unrolls its body `count` times (must evaluate to a non-negative
integer), with the timeline and `slide`'s "last pitch" state continuing
across iterations. Nests freely.

## 3.6 Pitch Names and Frequency

`<letter>[s|b]<octave>` under 12-tone equal temperament, A4 = 440Hz:

```
MIDI note number = (octave + 1) * 12 + semitone_within_octave(pitch_class)
freq_hz = 440.0 * 2 ^ ((midi - 69) / 12)
```

`Cs4`/`Db4`, `Ds4`/`Eb4`, `Fs4`/`Gb4`, `Gs4`/`Ab4`, `As4`/`Bb4` are
enharmonic pairs mapping to the same frequency. The octave increments
at `C` (`B3` is just below `C4`).

## 3.7 Semantic Rules Summary

- Every expression is fully constant-folded during semantic analysis;
  no backend ever evaluates an expression.
- `tempo` defaults to 120 if never declared.
- Instrument/pattern/`let` names must each be unique; referencing an
  undeclared one is an error, as is `play`ing an undeclared instrument
  or pattern.
- A `pattern` is only flattened into concrete events if referenced by
  at least one `play`.
- A program with zero `play` statements still compiles, with a warning,
  producing silence.
- v2 checks (§3.11): pattern cycles, dangling or mismatched ties, `hit`
  on a non-`kit` instrument and pitched statements on a `kit`, unknown
  drum pieces, `transpose` on a `kit`, transposed pitches outside MIDI
  0..127, option ranges (`gain >= 0`, `pan` in -1..1, `program` 1..128),
  `tune` on a non-`kit` instrument,
  `reverb` decay `> 0` and mix in 0..1, `effect ... on` an undeclared
  instrument, the same effect checks on `play ... with` and
  `pattern ... with`, a tie into or out of a `use` of a pattern that
  has `with` effects, time signatures off a bar boundary or with a
  non-power-of-two denominator, and unknown section names in `song`.
- Tempo ramp checks (§3.11): positive tempos and length, the end after
  the start, `accel` raising and `rit` lowering the tempo in force, no
  two ramps overlapping, no step `tempo` strictly inside a ramp, and no
  `tempo A to B` whose start differs from a step `tempo` at the same
  position.
- Expressive checks (§3.12): vibrato rate 0..100 Hz, depth 0..12
  semitones, delay `>= 0`; bend times in 0..1 and strictly increasing,
  amounts within -24..24 semitones; no `vib`/`bend` on a tied note or
  on a `kit`; `humanize` timing 0..1 s, velocity in [0, 1), integer
  seed `>= 0`, at most one global and one per instrument, and its `on`
  target must be declared.

## 3.8 Backend Feature Matrix

All three backends consume the same flattened `SemanticResult` (see
[../architecture/INTERFACES.md](../architecture/INTERFACES.md)); the
front end is entirely backend-agnostic. Select with
`--backend {python,cpp,mlir}` (default `python`).

| Feature | `python` | `cpp` | `mlir` |
|---|:---:|:---:|:---:|
| All 6 waveforms, velocity, all 5 effects, `strum` | ✅ | ✅ | ✅ |
| `slide` | ✅ | ✅ | ✅ |
| Timbres `supersaw`, `warmpad`, `subbass`, `epiano`, `flute`, `bowed` (§3.8.2) | ✅ | ✅ | ✅ |
| Per-instrument `envelope` | ✅ | ✅ | ✅ |
| v2 timing: tempo map, `time`, ties, tuplets, `use`, `transpose`, `play ... at/repeat/@`, `section`/`song` | ✅ | ✅ | ✅ |
| v2 instrument `gain` | ✅ | ✅ | ✅ |
| v2 `program` | ignored (MIDI/SF2 only) | ignored | ignored |
| v2 `pan` / stereo output (`--stereo`) | ✅ | ✅ | ✅ |
| v2 `kit` / `hit` (all 27 pieces, `tune`) | ✅ | ✅ | ✅ |
| v2 `effect ... on <instrument>` | ✅ | ✅ | ✅ |
| `play ... with` / `pattern ... with` scoped effects | ✅ | ✅ (0 LSB) | ✅ (0 LSB) |
| v2 `reverb` | ✅ | ✅ | ✅ |
| `vib` / `vibrato`, `bend` curves | ✅ | ✅ | ✅ |
| `humanize` (resolved in semantic analysis) | ✅ | ✅ | ✅ |
| `eq`, `compress`, `duck`, `master` (§3.13) | ✅ | ✅ (0 LSB) | ✅ (≤ 3 LSB) |
| `--bandlimit` (polyBLEP `saw`/`square`/`pulse`, §3.8.1) | ✅ | ✅ (0 LSB) | ✅ (0 LSB) |
| `--polish` release stage (§3.8.1, runs on the written WAV) | ✅ | ✅ | ✅ |
| `--renderer sf2` (SoundFont) | ✅ | ❌ error | ❌ error |
| External toolchain | none (numpy only) | `g++` | `mlir-opt-21`, `mlir-translate-21`, `llc-21`, `gcc` |

`cpp` and `mlir` render every language feature the `python` backend
renders. Programs that use `slide`, `envelope`, `kit`, `pan`/stereo,
per-instrument effects or `reverb` take a per-track stem path that
mirrors the Python mixer (equal-power pan, per-track then master
effects, FFT-convolution reverb, normalize to 0.95); the C++ output
matches Python with 0 LSB difference on the feature tests, MLIR within
the 3 LSB test budget (see
[../architecture/DECISIONS.md](../architecture/DECISIONS.md), ARCH-011).
The C++ backend uses this renderer for every program (0 LSB on every
bundled example); MLIR keeps its single-buffer path for the others. Only
`--renderer sf2` is Python-only: `--backend cpp`/`mlir` with it fails
with `error: --renderer sf2 is not supported by --backend cpp; use
--backend python`. The v2 timing features need no backend work: the
semantic stage resolves them into absolute event times.

### 3.8.1 Release Polish and Band-Limited Oscillators

By default the CLI writes the raw render: peak-normalized to 0.95, no
loudness target, no room. Two opt-in flags make the output closer to a
release master. Both are deterministic (same input, same bytes).

`--bandlimit` renders `saw`, `square` and `pulse` with polyBLEP
(two-sample polynomial band-limited step) corrections at each
discontinuity. Aliasing (energy off the harmonic series) drops by about
15 dB: saw C4 -21.4 to -36.2 dB, C7 -12.1 to -27.6 dB re the harmonics;
square and pulse alike. `sine`, `triangle` and `noise` are unchanged.
The correction width follows the pitch sample by sample: a fixed note
uses frequency / sample rate, a `slide` the instantaneous glide
frequency, a note with `vib` or `bend` the same per-sample step its
phase adds. With the flag the 25 % `pulse` is also lifted by 0.5 to zero
mean (it averages -0.5), so its notes no longer start and stop with a
DC step (a low thump). All three backends render it identically (C++
and MLIR 0 LSB vs Python). Without the flag the output is bit-identical
to before.

`--polish` runs a release stage on the written WAV, after any backend or
renderer (`python`, `cpp`, `mlir`, `--renderer sf2`):

1. Reverb send: send filtered to 180 Hz - 8 kHz, convolved with a
   synthetic hall (20 ms predelay, 12 early reflections, 3-band
   decaying tail: lows 1.2x, highs 0.45x the decay time), mixed back at
   `--reverb` level. Stereo files use a different impulse response per
   side, so the reverb widens the image. The file grows by the tail.
   `--reverb-preset gs` uses the send a GS module gives every channel by
   default (CC91 = 40 of 127, 2.0 s). TuneDSL sends no CC91/CC93, so all
   channels carry the same send, and tinysoundfont (`--renderer sf2`)
   applies none; the default chorus send (CC93 = 0) adds nothing.
2. Tilt EQ: the octave-band levels (63 Hz - 8 kHz) are fitted with a
   line in dB per octave; a linear-phase FIR tilts the mix `--tilt` of
   the way toward a -2.5 dB/oct target, a little darker than pink noise
   (at most 6 dB at either end, pivot 1 kHz). Measured on 3 songs, a
   flat 0 dB/oct target made polished renders less spectrally similar
   to the originals than the raw renders; -2.5 keeps them level.
3. Width: mid/side, side times `--width` (stereo files only). With
   `--stereo` a mono render becomes stereo first, so reverb and width
   can open it up.
4. Master bus (§3.13 `master`, preset `--master-preset`): EQ, glue
   compression, saturation, then a lookahead true-peak limiter, aimed so
   the result lands on `--loudness` LUFS (BS.1770 integrated) with true
   peak at most `--ceiling` dBTP. Peaky material (a bare drum loop) is
   re-aimed until within 0.2 LU. A program with its own `master`
   statement keeps it unless `--master-preset` is given; it is only
   trimmed back under `--ceiling` if reverb and width pushed it over.
5. 20 ms fade at the end (no end click), then 16-bit TPDF dither (fixed
   seed) or 24-bit.

Memory: the reverb and tilt convolutions run as block-wise overlap-add,
and the loudness meter, limiter and true-peak detector work block by
block. The master front end (EQ, compression, saturation) runs once per
song; only the limiter part repeats while the loudness is re-aimed. The
stage peaks at about 3.3 copies of the float64 input.

| Flag | Default | Range | Meaning |
|---|---|---|---|
| `--polish` | off | | turn the stage on (also turns on `--bandlimit`) |
| `--master-preset` | `default` | `default`, `pop`, `loud`, `clean`, `none` | master bus preset; `none` = reverb and fade only |
| `--loudness` | -14 | -40 to -3 LUFS | integrated loudness target |
| `--ceiling` | -1 | -12 to 0 dBTP | true-peak ceiling |
| `--reverb` | 0.25 | 0 to 1 | reverb send level (0 = dry) |
| `--reverb-time` | 1.8 | 0.1 to 10 s | reverb decay (RT60, mid band) |
| `--reverb-preset` | none | `gs` | GS default send (40/127, 2.0 s); `--reverb`/`--reverb-time` override |
| `--tilt` | 0.5 | 0 to 1 | share of the tilt toward -2.5 dB/oct (0 = off) |
| `--width` | 1.3 | 0 to 2 | mid/side width (1 = unchanged) |
| `--bits` | 16 | 16, 24 | output word length |

Any of these flags implies `--polish`. `polish.count_clicks` counts
clicks for tests and measurements: a burst above 6 kHz in a 1 ms frame,
10 dB over the 20 ms before, gone 2-4 ms later, and not at a musical
onset (full-band energy rising and staying up), so waveform edges and
drum attacks do not count. Out-of-range values print
`error: ...` and exit 1. Example:

```
python tune.py song.tune -o song.wav --stereo --polish --loudness -16 --reverb 0.25
```

prints `polished song.wav (12.40s, -16.0 LUFS, -1.4 dBTP, 16-bit)`.

### 3.8.2 Timbres

Six extra waveform names give richer tones. They are opt-in: a program
that does not name them renders bit-identical to before. They work with
every note form (`note`, `chord`, `slide`, `vib`, `bend`), `gain`,
`pan` and `envelope`, and all three backends render them identically
(C++ and MLIR 0 LSB vs Python). Nothing is random: detuned voices get
fixed start phases.

```
instrument lead = supersaw gain 0.6
instrument pad  = warmpad
instrument bass = subbass gain 0.8
instrument keys = epiano envelope 0.002 0.3
```

| Timbre | Sound | Recipe (phase p in cycles) |
|---|---|---|
| `supersaw` | wide trance/EDM lead | 3 saws at ratios 1, 1.007, 0.993 (+-12 cents), levels 1, 0.7, 0.7, times 0.42 |
| `warmpad` | soft pad | 3 soft voices (sine + 0.25 2nd + 0.08 3rd harmonic) at ratios 1, 1.004, 0.996, levels 1, 0.4, 0.4, times 0.5; default envelope 0.3 s attack, 0.5 s release |
| `subbass` | round bass | sine + 0.5 sine an octave below + 0.3 2nd + 0.15 3rd harmonic, times 0.7 |
| `epiano` | electric piano | FM, ratio 1: sin(2πp + I sin 2πp), index I from 1.9 falling to 0.3 (-60 dB in 0.8 s), level -60 dB in 3 s |
| `flute` | soft sung lead | harmonic stack: harmonics 2-8 at -21, -24, -24, -26, -33, -36, -42 dB, times 1 / sqrt(1 + sum w²) |
| `bowed` | bright string lead | harmonic stack: harmonics 2-8 at -8, -16, -22, -28, -32, -38, -35 dB |

A detuned voice's phase is frac(cycles x ratio + offset), where cycles
is the note's unwrapped phase, so detune follows `slide`, `vib` and
`bend`. The `epiano` decay starts at each note's onset. `flute`
and `bowed` sum the first eight harmonics at fixed levels,
fitted to separated stems of a recording (SOUNDFONT.md §4.4); they
have the RMS of a sine, so swapping one in keeps the level. `warmpad`
takes its slow envelope only when the instrument gives no `envelope`;
an explicit `envelope` wins. With `--bandlimit`, `supersaw` gets a
polyBLEP correction on each of its saws; the others are smooth
(no steps), so they need none. A misspelt name gets a hint:
`unknown waveform 'supersaws' ...; did you mean 'supersaw'?`. Like the
other waveforms, a timbre cannot take `tune`. The MIDI export and
`--renderer sf2` play timbres through the instrument's `program` (as
for any waveform). Tests: `tests/test_timbres.py`.

## 3.9 MIDI Export

`--export-midi <path>.mid` (available regardless of `--backend`,
always derived from the semantic result rather than backend-specific
rendering) writes a Format-1 Standard MIDI File: one track per `play`
statement, PPQ 480, tempo meta-event on the first track only.
**`effect` statements are not exported** — MIDI represents notes, not
audio signal processing; this is a property of the MIDI format, not an
exporter limitation. See
[../architecture/06_COMPILER_ARCHITECTURE.md §5](../architecture/06_COMPILER_ARCHITECTURE.md)
for the byte-level writer details.
The mixing statements of §3.13 (`eq`, `compress`, `duck`, `master`)
are not exported either, for the same reason: the MIDI file carries the
notes, and the mix is a property of the rendered audio.

A tempo ramp becomes a staircase of tempo meta-events, one every 1/16
note across the ramp. Each step holds its average tempo (its beats over
its exact duration), so every step boundary falls on the exact ramp
time and the file lasts as long as the audio; only the microsecond
rounding of the tempo event remains.

Notes with `vib` or `bend` become pitch-bend messages, sampled every
10 ms over the note and reset to center at its note-off. Such a channel
first sets its pitch-bend range (RPN 0) at tick 0 to the largest bend
plus vibrato depth, rounded up, at least 2 semitones. `--renderer sf2`
sends the same bends to the synthesizer. Pitch bend is per channel, so
notes sounding together on that channel share the bend.

## 3.10 Chord Sheets

A separate, higher-level, whitespace-delimited mini-format (`.guitar`,
`.bass`, `.keyboard`, ...) for chord progressions, converted to Tune
source by `chordsheet.py`. A file:

```
# comments start with #
tempo 96
beats_per_chord 4

C G Am F
C G F C:2 Am:2
```

- `tempo <bpm>` — optional.
- `beats_per_chord <n>` — optional, default `4`.
- `C:2` — this chord gets 2 beats instead of the default.
- `C*2` — repeats this chord for 2 full bars.

**Chord symbols** (`chord_theory.py`) use standard notation: root
`A`-`G` with optional `#`/`b`, optional quality suffix, optional
slash-bass (`C/E`). Supported qualities: `(none)/maj, m/min, 7, maj7/M7,
m7/min7, sus2, sus4, dim, dim7, aug, 5, 6, m6, 9, add9`.

**Instrument extensions** (`INSTRUMENT_DEFAULTS`) map a file extension
to a waveform, base octave, and whether only the chord's root note is
played:

| Ext | Waveform | Base octave | Root-only |
|---|---|---|:---:|
| `.guitar` | pulse | 3 | |
| `.keyboard`/`.piano` | sine | 4 | |
| `.veena`/`.sitar` | saw | 4 | |
| `.violin`/`.sarangi` | sine | 4 | |
| `.flute` | triangle | 5 | |
| `.mandolin` | pulse | 4 | |
| `.bass` | square | 2 | ✅ |
| `.harmonium` | triangle | 3 | |
| `.santoor` | pulse | 5 | |
| `.shehnai` | square | 5 | |
| `.synth` | saw | 4 | |
| `.tabla` | noise | 2 | ✅ |

**Honest scope note, stated directly by the module itself:** a chord
symbol carries harmony, not rhythm, tempo, or a specific voicing — the
user supplies tempo and per-chord durations by ear. This format does
not attempt physical-modeling synthesis of any real instrument's
timbre; each preset is a deliberate approximation using Tune's existing
6-waveform palette.

`chordsheet_cli.py` compiles one or more chord-sheet files (each
becoming its own uniquely-named instrument/pattern pair, layered
together) with the same `--backend`/`--export-midi`/`-o` flags as
`tune.py`, plus `--to-tune` to print the generated Tune source without
compiling it.

## 3.11 v2 Arrangement Extensions

All v2 syntax is optional. A program that uses none of it means exactly
what it meant in v1 and renders the same samples. Bars are 1-based;
beats count quarter notes from 0, as before.

### Tempo map: `tempo <bpm> at [bar] <pos>`

```
tempo 106            # plain: tempo at beat 0 (several plain tempos: last wins)
tempo 96 at bar 33   # step change at the start of bar 33
tempo 90 at 128      # step change at absolute beat 128
```

Changes are step changes, sorted by position; at the same position the
later line wins. Every event gets `start_sec`/`dur_sec` from the map, so
a note that crosses a change is timed piecewise. A `strum`'s `delay` is
in seconds and is converted with the tempo in force at the strum.

### Tempo ramps: `accel`, `rit`, `tempo A to B`

```
accel to 132 over 2 bars at bar 3          # from the tempo in force up to 132
rit to 70 over 8 beats at 56               # down to 70 over 8 beats from beat 56
tempo 96 to 120 over 4 bars at bar 9       # names both ends
tempo 132 to 70 from bar 7 to bar 9        # same, by start and end position
song {
  verse
  rit to 60 over 1 bar                     # in a song: starts at the cursor
  outro
}
```

`accelerando` and `ritardando` are accepted as long forms of `accel` and
`rit`. A ramp without `at` starts at beat 0 (top level) or at the song
cursor (inside `song`, where `at` / `from` are not allowed). `over N bars`
counts bars through the time-signature map from the ramp's start, so a
ramp may cross a `time` change. After the ramp the tempo stays at its
target until the next change.

**Timing.** The tempo changes evenly per beat: over a ramp of `L` beats
from `p0` to `p1` bpm starting at beat `b0` and second `t0`,
`bpm(b) = p0 + (p1 - p0)(b - b0)/L`, and a beat lasts `60 / bpm(b)`
seconds, so a note at beat `b` starts at the exact integral

```
t(b) = t0 + 60 L / (p1 - p0) * ln(bpm(b) / p0)
```

The whole ramp takes `60 L ln(p1/p0) / (p1 - p0)` seconds. With
`p1 = p0` it is a plain tempo change. Note starts and lengths (ties and
tuplets included), `play ... at`, sections, automation and fade
positions in bars or beats all go through this formula, so every
backend gets the same seconds and sample positions. `strum` delays and
`humanize` timing stay in seconds inside a ramp; vibrato and bends are
in seconds or note fractions already and are unaffected.

**Rules.** Ramps may touch (one ends where the next starts) but not
overlap. A step `tempo ... at` may sit on a ramp's start (`accel`/`rit`
then start from it) or its end (the tempo jumps after the ramp), not
inside it. `accel` must raise and `rit` must lower the tempo in force.
Errors name the line and the positions:

```
SemanticError at line 12: tempo change at bar 5 falls inside the tempo ramp
from bar 3 to bar 7 (line 9); move it to the ramp's start or end
```

### Time signatures: `time N/D [at bar B]`

```
time 3/4              # at beat 0 (default 4/4)
time 6/8 at bar 17    # must start on a bar boundary
```

`D` must be a power of two. A bar holds `N * 4 / D` beats. Changes must
be in increasing bar order. The signature has no effect on the sound:
it sets what `at bar`, section lengths and MIDI time-signature events
mean. Top-level `time ... at` cannot be mixed with `time` inside `song`.

### Ties: `~`

```
note C4 : 2 ~
note C4 : 1/2        # one C4 event of 2.5 beats
chord [C4, Eb4] : 4 ~
chord [C4, Eb4] : 4  # each tied pitch continues
```

A tied pitch must be played by the next pitched statement (a `rest`
before it is an error), with the same velocity. Ties carry across
`repeat` and `use` boundaries. A tie left open at the end of a pattern
is an error ("tie dangles at the end of pattern").

### Tuplets: `tuplet N:M { ... }`, `triplet { ... }`

```
tuplet 3:2 { note C4 : 1/2  note D4 : 1/2  note E4 : 1/2 }   # 3 notes in 1 beat
triplet { note C4 : 1  note D4 : 1  note E4 : 1 }             # = tuplet 3:2 (2 beats)
```

Every duration inside is scaled by `M/N`, using exact fractions, so a
triplet of 1-beat notes starts at beats 0, 2/3 and 4/3 exactly. Tuplets
nest.

### Pattern reuse: `use <pattern> [transpose n] [@ v]`

```
pattern riff { note C4 : 1/2  note Eb4 : 1/2 }
pattern line {
  use riff
  use riff transpose -2 @ 0.8   # semitones; velocity multiplier
}
```

`use` inlines the named pattern at the cursor and advances by its
length. Transposition works on MIDI numbers, so `transpose 2` on `C4`
gives exactly the frequency of `D4`. A transposed pitch must stay in
MIDI 0..127. A pattern that uses itself, directly or through others, is
an error ("pattern cycle: a -> b -> a").

### Play options: `play <inst> <pattern> [at [bar] p] [transpose n] [repeat k] [@ v]`

```
play bass bassline at bar 9 transpose -2 repeat 4 @ 0.9
```

`at` sets the start (default beat 0), `repeat` plays the pattern `k`
times back to back, and `@` multiplies every velocity. `transpose` is an
error on a `kit` instrument.

### Sections and song

```
section intro bars 4 { play pad pad_line }
section chorus {                 # only play lines; `at` is relative to the section
  play drums beat repeat 8
  play bass bassline at bar 2
}
song {
  intro
  chorus
  chorus transpose 2             # transposes pitched plays (kit plays are not transposed)
  tempo 96                       # tempo change at the song cursor
  time 3/4                       # time change at the song cursor
  chorus repeat 2
}
```

A section's length is `bars N` when given, else its longest play
rounded up to whole bars of the time signature at its start. The song
lays sections end to end from beat 0. Top-level `play` lines still run
at their own `at` and layer with the song. At most one `song` block is
allowed; a section that the song never names is checked but not played.

### Instrument options: `gain`, `pan`, `program`, `kit`

```
instrument bass  = square envelope 0.005 0.05 gain 0.8 pan -0.2 program 34
instrument drums = kit gain 0.9
```

Options follow the waveform in any order, each at most once.

| Option | Range | Default | Meaning |
|---|---|---|---|
| `gain` | `>= 0` | 1.0 | amplitude multiplier for the instrument |
| `pan` | -1 (left) .. 1 (right) | 0.0 | equal-power stereo position |
| `program` | integer 1..128 | none | General MIDI program (1-based, as in GM charts); for `kit` the GM drum kit. Only the MIDI export and SoundFont renderer use it |
| `tune` | a pitch name (`D4`, `Cs4`, ...) | `Cs4` (277.18 Hz) | `kit` only: treble-drum pitch of the tabla and mridangam pieces (see below) |

Any `pan` other than 0 makes the output WAV stereo. A `kit` instrument
cannot take an `envelope`. `tune` on a tonal instrument is a
`SemanticError` (`tune applies only to a kit instrument`); `tune`
followed by a number or given twice is a `ParseError`.

The highest tabla partial sits at 12.6x `tune`, so a high `tune` (from
A6 and up) would put partials above the 22050 Hz Nyquist limit, where
they fold back as inharmonic tones. Every backend drops such partials
from the recipe. At the usual tunes (C4 to D5) nothing is dropped.

### Drum hits: `hit <piece> | hit [<piece>, ...]`

```
instrument drums = kit
pattern beat {
  repeat 2 {
    hit [kick, hihat] : 1/2
    hit hihat : 1/2
    hit [snare, hihat] : 1/2 @ 0.9
    hit hihat : 1/2
  }
}
play drums beat repeat 8
```

Pieces and their General MIDI notes: `kick` 36, `rim` 37, `snare` 38,
`clap` 39, `hihat` 42, `pedalhat` 44, `lowtom` 45, `openhat` 46,
`midtom` 47, `crash` 49, `hitom` 50, `ride` 51, `tambourine` 54,
`cowbell` 56, `shaker` 82. The duration only advances the cursor: each
hit rings for its synthesized sample's natural length. `hit` is legal
only in patterns played by a `kit` instrument, and a `kit` instrument
can play only `hit` (and `rest`) statements. An unknown piece is a
`SemanticError` with the line number and the list of valid pieces.

### Tabla and mridangam pieces

The same `kit` plays 12 strokes of the tabla and the mridangam. They are
synthesized as decaying modal partials of a tuned membrane, plus an
optional pitch glide (the bass head's "wah") and optional filtered
noise for the finger slap (recipes in `src/indian_kit.py`). `T` is the
`tune` pitch (treble head, default `Cs4`); the bass head sits at `0.4 T`.

| Piece | Drum | Sound | Length | Synthesis | GM note |
|---|---|---|---|---|---|
| `na` | tabla dayan | sharp rim stroke | 1.0 s | rim mode 2 x T + attack partials 4.75-9.22 x T + low thump | 65 Low Timbale |
| `tin` | tabla dayan | open ringing stroke | 1.8 s | modes 1, 1.783, 2.643 x T + attack partials 8.9-12.6 x T | 63 Open Hi Conga |
| `tun` | tabla dayan | open centre stroke | 3.0 s | fundamental T (T60 3 s) + attack partials + low thump | 60 Hi Bongo |
| `ge` | tabla bayan | open bass, pitch bends down | 3.0 s | glide 0.877 to 0.81 x bass over 0.12 s + attack partials | 64 Low Conga |
| `ka` | tabla bayan | closed bass slap | 0.6 s | bass modes 0.4-0.7 x T + attack partials + thump + noise | 62 Mute Hi Conga |
| `dha` | both | `na` + `ge` | 3.0 s | `na` rim modes + bayan glide 0.667 to 0.622 x bass + attack partials | 66 High Timbale |
| `dhin` | both | `tin` + `ge` | 2.5 s | dayan T + bayan glide 0.956 to 0.893 x bass + attack partials | 61 Low Bongo |
| `tha` | mridangam left | short bass slap | 0.2 s | bass partials 1, 1.6 | 41 Low Floor Tom |
| `thom` | mridangam left | open bass, pitch falls | 0.7 s | glide 1.1 to 1.0 x bass over 0.05 s | 43 High Floor Tom |
| `nam` | mridangam right | rim stroke | 0.7 s | partials 1, 2, 3.01, 4.02 x T + slap noise | 65 Low Timbale |
| `dheem` | mridangam right | open ringing stroke | 1.0 s | partials on T, long decay | 63 Open Hi Conga |
| `chapu` | mridangam right | ringing harmonic | 0.7 s | loudest partial at 3 T | 67 High Agogo |

```
instrument tabla     = kit tune D4         # dayan at D4, bayan at 0.4 x D4
instrument mridangam = kit tune G3 pan 0.3
pattern theka { hit dha : 1/2  hit dhin : 1/2  hit [ka, tin] : 1/2  hit na : 1/2 }
```

- `tune` changes only these 12 pieces; `kick`, `snare` and the other
  drum-kit pieces in the same `kit` sound the same with or without it.
- Python, C++ and MLIR give the same samples (0 LSB in the tests).
- General MIDI has no tabla or mridangam, so the MIDI export and the
  SoundFont renderer send the closest GM hand drums from the table, on
  channel 10 like the other kit pieces. `tune` and the `ge`/`thom`
  glides are not sent. Several kits may play together only if they share
  one `program` (all kits use one MIDI channel).
- Recorded tabla (SoundFont renderer only): when `setup.sh` has
  downloaded the Deolekar tabla strokes dataset (CC-BY-4.0) into
  `samples/tabla_deolekar/`, `--renderer sf2` plays `na`, `tin`, `tun`,
  `ge`, `ka`, `dha` and `dhin` from those recordings, pitch-shifted to the
  kit's `tune` (velocity scales the level, `gain`/`pan`/effects/mixing
  apply as to the rest of the kit). The mridangam strokes keep their GM
  notes. Without the samples, or with `TUNE_TABLA_SAMPLES=0`, the GM hand
  drums play. The MIDI file and the synth backends are not affected
  (docs/architecture/SOUNDFONT.md, section 4.2).

### Per-instrument effects and reverb

```
effect delay 0.25 0.3                # whole mix, as in v1
effect reverb 1.8 0.25 on pad        # only on instrument `pad`
effect lowpass 2000 on pad
```

Each instrument's effects run on its own part in declaration order,
before panning. The master chain then runs on the mix (per channel in
stereo). `reverb <decay_sec> <mix>` convolves with a fixed, seeded
exponentially decaying noise impulse response, so it is deterministic;
it lengthens the buffer by `decay_sec`.

### Effects scoped to one play or one pattern (`with`)

```
pattern fill with delay 0.15 0.4 { note G4 : 1/2  note A4 : 1/2 }
play lead verse
play lead verse at bar 3 with reverb 1.2 0.35, lowpass 1800
play lead fill at bar 4                      # the pattern's delay applies
section s { play lead verse with distortion 3  play pad chords }
```

`with <effect> <args...> ("," <effect> <args...>)*` lists effects for
one `play` (top level or in a `section`), or for every play of a
`pattern`. The effect names, argument counts and value ranges are those
of `effect` (§3.3), with the same errors. On a `play`, `with` may stand
anywhere among the options, at most once: its arguments run to the next
option word (`at`, `transpose`, `repeat`, `@`), the end of the line, or
the next `play` in a one-line section, so `play lead a with lowpass 900
at 2` and `play lead a at 2 with lowpass 900` are the same. A variable
named `at` or `transpose` in an effect argument must be parenthesized.
The first word after `with` (and after each comma) must be an effect
name: `with at 2` is a parse error that lists the effect names.
Effect arguments are separated by spaces, so a bare `+` or `-` between
two arguments is a parse error, here and in `effect` and `bus`:
`with reverb 0.5 -0.3` would otherwise read as the one argument 0.2.
Write `(0.5 - 0.3)` for one argument or `(-0.3)` for a negative one. A
minus leading the first argument, `*` and `/` need no parentheses.
Effect arguments may use parameters and loop variables
(`pattern riff(root, cut) with lowpass cut { ... }`,
`for c in [600, 1200] { play lead a with lowpass c }`); they are
replaced at compile time and range-checked like literals.

The scoped effects run on that play's own stem only: first the
instrument's `effect ... on` chain, then the pattern's `with` effects,
then the play's, all before the studio chain (`eq`, `compress`, `duck`),
volume automation, sends, panning and the master effects. Other plays of
the same instrument are not touched. A delay or reverb tail of a scoped
play rings past the end of that play, as it would on an instrument.

A pattern with `with` effects may be inlined by `use`. Its notes keep
their place in time, but they sound on a track of their own, so its
effects touch only those notes:

```
pattern fill with delay 0.12 0.4 { note G4 : 1/2  note A4 : 1/2 }
pattern verse { note C4 : 1  use fill  note E4 : 1 }
play lead verse with reverb 0.6 0.3
```

Here C4 and E4 run through the reverb; G4 and A4 run through the
delay, then the reverb. The chain of such a track is the used pattern's
`with` effects, then those of every enclosing used pattern (innermost
first), then the played pattern's and the play's, all after the
instrument's own chain. Every `use` of the same pattern with the same
chain inside one play shares one track. These tracks come after all
the play tracks, one play after another, so adding a scoped `use`
never changes how other plays are humanized; a scoped `use` is
humanized as its own track. Because the enclosing effects run once per
track, a nonlinear one (`distortion`) acts on each track alone rather
than on their sum. A tie cannot run into or out of such a `use` (a
semantic error), since its two notes would sound on different tracks.
`note_events[<pattern>]` still lists every note of the pattern,
inlined ones included. MIDI export ignores scoped effects, as it ignores
`effect`: a scoped play exports exactly as the same play without
`with` (a controller such as CC74 would act on the whole channel, that
is on every play of the instrument). The `--renderer
sf2` path gives such a play a stem of its own as well.

## 3.12 Expressive Pitch and Timing

### Vibrato: `vib <rate> <depth> [delay <sec>]`

```
instrument flute = sine vibrato 5.5 0.2 delay 0.15
pattern m { note E4 : 1/2 vib 6 0.3  note G4 : 1 vib 0 0 }
```

`rate` is in Hz, `depth` in semitones (peak), `delay` in seconds from
the note's onset (default 0). On an `instrument` line it is the default
for every pitched event of that instrument (notes, chords, strums,
slides); a note's own `vib` replaces it, and `vib 0 0` turns it off for
that note. The pitch offset is `depth * sin(2*pi*rate*(t - delay))` for
`t >= delay`, else 0.

### Bend curves: `bend [t:s, ...]`, `bend [+|-]s`

```
note A4 : 1 bend [0:-1, 0.25:0]        # scoop up into A4
note B4 : 1 bend [0:0, 0.6:0, 1:-1]    # fall at the end
note G4 : 1 bend +2                    # = bend [0:0, 1:2]
```

`t` is a fraction of the note (0..1, strictly increasing), `s` is
semitones from the written pitch. The offset is piecewise linear
through the points and holds the first value before the first point and
the last value after the last one. With `vib` too, the offsets add.

### Sound

For a note of `n` samples, `T = n/sr` and `u = t/T`, the frequency is
`f(t) = base(t) * 2^((bend(u) + vib(t))/12)`, where `base` is the note's
frequency (or the `slide` ramp). The phase is the integral of the
frequency: the running sum of `f/sr`, sample by sample, so the pitch
moves without clicks. The Python, C++ and MLIR backends compute the
same sum in the same order (C++ 0 LSB, MLIR within 3 LSB of Python).

### Humanize: `humanize [timing <t> [ms|s]] [velocity <v>] [seed <n>] [on <inst>]`

```
humanize timing 8 ms velocity 0.08 seed 7     # every instrument
humanize timing 4 ms on drums                 # replaces it for `drums`
```

Each sounding note and drum hit moves by `timing * u1` seconds and its
velocity is scaled by `1 + velocity * u2`, where `u1`, `u2` in [-1, 1)
come from a fixed integer hash (splitmix64) of the seed, the track, the
event's order in the track and the channel (timing or velocity). The
same program renders the same way on every machine. A moved event never
starts before beat 0 nor before an event written earlier; notes written
at the same time may swap order. Humanize is applied during semantic
analysis, so every backend and the MIDI export see the same times.

## 3.13 Mixing and Mastering

Without these statements a render is the plain sum of the tracks, peak
normalized to 0.95. The mixing statements add a studio stage: each
instrument can get EQ, a compressor and a sidechain duck, and `master`
replaces the peak normalize with a mastering chain that sets the
loudness of the song. All four are top-level statements, written
anywhere in the program; their order only matters for EQ bands, which
run in the order written. The Python, C++ and MLIR backends and
`--renderer sf2` apply the same processing; MIDI export ignores it
(§3.9).

### Signal flow

```
track: synth -> effect ... on <inst> -> eq bands -> compress -> duck
       -> pre-fader sends -> volume automation -> post-fader sends -> pan
bus:   sum of its sends -> bus effects -> return (centered)
mix:   sum of tracks, then bus returns -> master effects -> master bus
master bus: trim to -20 LUFS -> eq bands -> multiband -> glue compress
            -> saturation -> width -> loudness gain -> lookahead limiter
            -> master volume automation -> true-peak trim
```

Without a master bus, the mix is peak normalized to 0.95 as before.

### `eq <band> <freq> [gain <dB>] [q <q>] [on <inst>]`

```
eq highpass 40 on bass                 # cut rumble below 40 Hz
eq peak 250 gain -2 q 1.2 on bass      # take out mud
eq highshelf 8000 gain 2 on keys       # air
eq lowshelf 90 gain 1                  # no target: master bus
```

| Band | Gain | Meaning |
|---|---|---|
| `highpass` | none | 12 dB/octave high-pass; `q` sets the resonance (0.7071 = Butterworth) |
| `lowpass` | none | 12 dB/octave low-pass |
| `lowshelf` | required | boost or cut below `freq`; half the gain at `freq` |
| `highshelf` | required | boost or cut above `freq`; half the gain at `freq` |
| `peak` | required | bell around `freq`, bandwidth from `q` (higher = narrower) |

Each band is an RBJ-cookbook biquad. `freq` is 10 to 20000 Hz, `gain`
-24 to 24 dB, `q` 0.1 to 10 (default 0.7071). Several bands on one
instrument run in the order written.

### `compress <opt>* [on <inst>]`

```
compress threshold -20 ratio 4 attack 5 ms release 120 ms makeup 2 on bass
compress threshold -12 ratio 2           # no target: master glue compressor
```

| Option | Range | Default | Meaning |
|---|---|---|---|
| `threshold` | -60 to 0 dB | -18 | level where compression starts |
| `ratio` | 1 to 50 | 3 | dB in per dB out above the threshold |
| `attack` | 0 to 1 s | 10 ms | how fast gain reduction starts |
| `release` | 1 ms to 5 s | 100 ms | how fast it recovers |
| `knee` | 0 to 24 dB | 6 | soft-knee width around the threshold |
| `makeup` | -24 to 24 dB | 0 | gain added after compression |

Times take `ms` or `s` (default seconds; `attack 5` is an error with a
"did you mean 5 ms?" hint). The detector is the peak of all channels of
the track, so a stereo stem is compressed linked. One `compress` per
instrument and one for the master bus.

### `duck from <key> [<piece> | [<piece>, ...]] <opt>* on <inst>`

```
duck from drums kick depth 6 release 90 ms on bass
duck from drums [kick, snare] depth 3 on pad
duck from vocal depth 4 on gtr
```

Lowers `<inst>` while `<key>` plays: a compressor on `<inst>` whose
detector is the key instrument's dry synth signal (note velocities and
`gain`, no effects). With a kit key, the piece names restrict the key to
those pieces. Options are those of `compress` without `makeup`, plus
`depth` (0.1 to 48 dB, default 6): the most the duck can reduce. Defaults
for a duck: threshold -24, ratio 10, attack 1 ms, release 120 ms, knee 6.
An instrument cannot duck from itself; one `duck` per instrument.

### `master [<preset>] <opt>*`

```
master pop
master default loudness -12 ceiling -0.5 width 1.2
master loud
master pop multiband 1 drive 6
```

| Preset | EQ | Glue compressor | Saturation | Width | Loudness | Ceiling |
|---|---|---|---|---|---|---|
| `default` | high-pass 25 Hz | -16 dB, 1.5:1, 30/250 ms | off | 1.0 | -14 LUFS | -1 dBFS |
| `pop` | high-pass 30, low shelf 90 +1.5, peak 300 -1.5, peak 3k +1, high shelf 10k +2 | -14 dB, 2:1, 20/150 ms | off | 1.15 | -11 LUFS | -1 dBFS |
| `loud` | as `pop` | as `pop` | drive 12 dB | 1.15 | -9 LUFS | -1 dBFS |
| `clean` | none | none | off | 1.0 | -14 LUFS | -1 dBFS |

`master` alone is `master default`. Options override the preset:
`loudness` (-40 to -6 LUFS), `ceiling` (-12 to 0 dBFS), `width` (0 to 3;
0 = mono, 1 = unchanged), `lookahead` (0.5 to 50 ms, default 5 ms),
`release` (5 ms to 2 s, limiter release), `drive` (0 to 24 dB, soft
saturation drive; 0 = off) and `multiband` (1 = on, 0 = off; no preset
turns it on). Master-bus `eq` and `compress`
lines add to the preset's EQ and replace its compressor; without a
`master` line they use a plain chain (no EQ, no compressor, width 1,
-14 LUFS, -1 dBFS).

The master bus works in these steps:

1. Trim: scale the mix to -20 LUFS, so the glue compressor's threshold
   means the same for quiet and loud arrangements.
2. EQ bands, then the multiband compressor (if on), then the glue
   compressor (linked over L and R).
   The multiband compressor splits the mix at 200 Hz and 2.5 kHz with
   Linkwitz-Riley 4th-order crossovers (two Butterworth biquads in
   series per side; the low band also passes a 2.5 kHz allpass so the
   three bands are in phase). Each band has its own compressor: low
   -24 dB 3:1 30/200 ms, mid -28 dB 2:1 15/150 ms, high -30 dB 2:1
   5/100 ms, knee 6 dB. The bands sum back; while no band compresses,
   the sum is an allpass of the input, so the magnitude response is flat.
3. Saturation (if `drive` > 0): a cubic soft clipper per sample,
   `u = clamp(x*k, -1.5, 1.5)`, `y = (u - 4/27*u^3) / k` with
   `k = 10^(drive/20)`. Small signals pass at unity gain; peaks are
   rounded off smoothly, so the limiter after it needs less gain
   reduction. There is no oversampling: harmonics of content above
   7.35 kHz alias. An 18 kHz Butterworth lowpass after the saturator
   removes what lands near Nyquist, where it would raise inter-sample
   peaks.
4. Width (stereo only): mid `M = (L+R)/2` and side `S = (L-R)/2`, side
   scaled by `width`. The mono sum `L+R` does not change.
5. Loudness: integrated loudness per ITU-R BS.1770-4 (K-weighting,
   400 ms blocks with 75 % overlap, -70 LUFS absolute and -10 LU
   relative gates). The gain to the target is applied, the limiter runs,
   and the gain is re-aimed and the limiter run again (4 passes), since
   the limiter lowers loudness.
6. Limiter: lookahead brickwall limiter on the peak of both channels,
   with a true-peak detector (8x oversampling with a 128-tap windowed
   sinc). The sample peak never passes the ceiling.
7. Master volume automation (`automate` / `fade` without `on`), after
   the loudness is set, so a fade-out does not change the loudness gain.
8. True-peak check: the detector runs once more on the limited output.
   If the true peak is above the ceiling minus 0.4 dB, the whole output
   is scaled down to that level, so inter-sample peaks stay under the
   ceiling too.

The result lands within about 0.1 LU of the target when the limiter
does little; a heavily limited song lands up to about 0.5 LU under it,
because of the true-peak trim. A program too short to measure (under
400 ms) or silent keeps a loudness gain of 1.

`master loud` against `pop` pushed to the same target, on
`examples/songs/kangal_irandal_full.tune` (mix before the master): pop
at `loudness -9` lands at -9.6 LUFS with the limiter taking up to 9.7 dB
off the peaks; `loud` lands at -9.4 LUFS with at most 3.6 dB of limiting
and a 0.2 dB lower crest factor, true peak -1.36 dBTP. The multiband
compressor changed loudness and crest by under 0.05 dB on that song and
added limiting, so `loud` leaves it off.

### `automate volume [<pos>: <level>, ...] [on <inst>]`

```
automate volume [bar 1: -inf, bar 3: 0 dB] on keys      # swell in over two bars
automate volume [8: 0 dB, 10: -6 dB, 4.5 s: -6 dB, 5 s: 0 dB] on lead
automate volume [bar 9: 0 dB, bar 11: -12 dB]           # no target: the master
```

A volume curve through the listed points. A position is `bar <n>`
(1-based, fractions allowed), `<x> s` or `<x> ms` (seconds from the song
start), or a plain number (beats from the start); bars and beats follow
the tempo map and time signatures. A level is in dB (`dB` optional) or
`-inf` (silence): -96 to 12 dB on an instrument, -96 to 0 dB on the
master. Points must be in time order; one point is a constant level.

Between two points the level moves linearly in dB, so a ramp sounds even.
A ramp to or from `-inf` moves linearly in gain instead (a dB ramp never
reaches silence). Before the first point the first level holds; after
the last point the last level holds.

On an instrument the curve runs after its `eq`, `compress` and `duck`,
before the pan. Without `on` it is master automation: after the limiter
and the loudness gain, before the true-peak trim; without a `master`
line it runs before the peak normalize. Several `automate` / `fade`
lines on one target are allowed if their time ranges do not overlap.

### `fade in|out <length> bars|beats|s|ms [at <pos>] [on <inst>]`

```
fade in 2 bars on pad          # from the song start
fade out 4 bars                # the last four bars of the song, on the master
fade out 3 s at bar 31 on lead
```

Shorthand for `automate volume`: `fade in` goes from `-inf` to 0 dB,
`fade out` from 0 dB to `-inf`, both linear in gain. `at` sets the start
(same positions as `automate`). Without `at`, a fade in starts at the
song start and a fade out ends at the song end (the end of the last
`play`). After a fade out the level stays at silence, which also cuts
the effect tails that ring past the song end.

### `bus <name> = <effect> <args...>` and `send <inst> to <bus> [<level> [dB]] [pre]`

```
bus room = reverb 1.8 1.0
effect lowpass 4000 on room          # more effects on the bus, in order
bus echo = delay 0.45 0.35
send keys to room -8 dB
send lead to room -10 dB
send lead to echo -12 dB pre
```

A bus is a shared effect: tracks send a copy of their signal to it, the
copies sum, the bus effects run on the sum once, and the result returns
to the mix. One reverb bus places several instruments in the same room
and costs one reverb instead of one per track. The bus effects are the
`effect` ones (§3.3, §3.11), with the same arguments; `effect ... on
<bus>` adds more. A `reverb` on a bus uses its mix argument as given, so
`1.0` makes the return wet only (the dry signal reaches the mix through
the track). A `delay` on a bus returns the echoes only, the first one at
the feedback level.

The send level is -60 to 12 dB (default 0 dB). A send is post-fader by
default: it takes the track after its volume automation, so a fade
also fades what the track sends. `pre` takes the track before the
automation, so the bus keeps the signal while the track fades (a reverb
that stays after the dry sound goes). Both are taken before the pan;
the return is centered (equal-power pan 0 in a stereo mix). Returns are
added in declaration order after the tracks, before the master effects
and the master bus. Every bus needs at least one send; a bus cannot
have an instrument's name; one send per instrument and bus.
`--renderer sf2` runs each bus per channel and returns it at gain 1 on
both channels.

### Tutorial: mixing a song

Start from an arrangement with drums, bass, keys and a pad
(`examples/features/mixing.tune`). Render it first with no mixing
statements: everything is summed and normalized, the kick and the bass
fight in the low end, and the song is quieter than commercial releases.

1. Clean the low end. Every part except kick and bass has energy under
   150 Hz that only adds mud; high-pass them, and the bass at 35 Hz:

   ```
   eq highpass 35 on bass
   eq highpass 150 on keys
   eq highpass 200 on pad
   ```

2. Carve space. A small cut where the bass is boxy (200-300 Hz) and a
   lift on top of the keys:

   ```
   eq peak 250 gain -2 q 1.2 on bass
   eq highshelf 6000 gain 2 on keys
   ```

3. Control dynamics. A compressor holds the bass at an even level:

   ```
   compress threshold -20 ratio 4 attack 5 ms release 120 ms makeup 2 on bass
   ```

4. Make the kick punch through. Duck the bass on the kick only, and the
   pad a little on every kick:

   ```
   duck from drums kick depth 6 release 90 ms on bass
   duck from drums kick depth 3 on pad
   ```

5. Master. `master pop` sets loudness near -11 LUFS with a -1 dBFS
   ceiling, a gentle smile EQ and a slightly wider image:

   ```
   master pop
   ```

Compare the two renders at the same playback level. If the mastered one
sounds squashed, lower `loudness` (for example `master pop loudness
-13`); if the stereo image feels thin in mono, keep `width` at 1.
`examples/songs/kangal_irandal_full.tune` uses the same steps on a full
arrangement, plus a shared reverb bus, an intro swell, a fade-out and
`master loud` (see `examples/features/automation.tune` for a short
example of automation and buses).

## 3.14 Compile-Time Patterns, Conditionals and Loops

Parameterized patterns, `if` / `else` and `for` are expanded by the
front end (`src/expand.py`) before semantic analysis: the analyzer and
all three backends see only the plain statements of §3.3-§3.13, so a
program using them renders exactly like the same program written out by
hand. A program that uses none of them is not touched.

### Parameterized patterns: `pattern p(a, b) { ... }`, `play i p(x, y)`, `use p(x, y)`

```
pattern riff(root, vel) {
  note root : 1/4 @ vel
  chord [root, G4] : 1/4
  rest : 1/2
}
pattern pulse(root, n) { repeat n { note root : 1/4 } }
pattern verse { use riff(C4, 0.9)  use riff(E4, 0.6) transpose 5 }
play lead verse
play bass pulse(C2, 8) at bar 2
```

- A parameter can stand for a number expression (durations, velocities,
  `repeat` counts, `transpose`, positions inside the pattern), for a
  pitch (in `note`, `chord`, `slide` and `strum`, where a name takes the
  place of a pitch literal), for a kit piece name in `hit`
  (`for s in [dha, tin, na] { hit s : 1/4 }`), or for a list
  (`[C4, E4, G4]`, used by `for`).
- An argument is a pitch, a `[...]` list or an expression; a bare name
  passes on an enclosing parameter or loop variable as it is.
- Each distinct argument list makes one ordinary pattern named after the
  call, e.g. `riff(C4, 0.9)`; calls with the same arguments share it.
  Arguments are substituted as written, so `riff(C4, 1/3)` keeps the exact
  value `1/3`. `play` options (`at`, `transpose`, `repeat`, `@`) follow
  the arguments.
- Parameters are visible only inside their pattern and hide a `let` of
  the same name there. A pattern with parameters must be declared at top
  level (not inside `if` or `for`) and cannot be played or used without
  arguments.

Errors: wrong argument count (`pattern 'riff' takes 2 parameters (root,
vel), got 1`), arguments to a pattern without parameters, a number where
a pitch is needed or the other way round, an unknown pitch name, a
parameter given twice. A pattern that calls itself with the same
arguments is the usual `pattern cycle` error; one that calls itself with
growing arguments stops after 32 nested instances.

### Conditionals: `if <cond> { ... } else { ... }`

```
let with_fill = 1
pattern bar_of(root, bar) {
  note root : 1/2
  if bar == 4 { note G4 : 1/4  note A4 : 1/4 }
  else if root == C3 { note G3 : 1/2 }
  else { note root : 1/2 @ 0.6 }
}
section verse {
  play lead bar_of(E4, 1)
  if with_fill { play bass bar_of(C3, 4) }
}
song { verse  if with_fill > 0 { verse transpose 2 } else { verse } }
```

- The condition is evaluated at compile time from numbers, pitches,
  top-level `let` constants, pattern parameters and loop variables (so a
  loop over bar or section numbers can choose per bar). It is a
  comparison (`== != < <= > >=`), `and` / `or` / `not` of conditions
  (`and` binds tighter than `or`; `not a == b` means `not (a == b)`), or
  a number (non-zero is true). Pitches compare by MIDI note, so `C4 < E4` and `Cs4 == Db4`.
  Parentheses group arithmetic only, not `and` / `or`.
- The statements of the chosen branch take the block's place; the other
  branch is dropped (it must still parse). `else` may start the line
  after the `}`; `else if` chains.
- `if` may appear at top level, in a pattern body, in a section body and
  in a song body; its branches hold statements of that same kind.

Errors: a name that is not a compile-time constant (`'x' is not a
compile-time constant`), a pitch used as the whole condition, a pitch
compared with a number, division by zero.

### Loops: `for x in [..] { ... }`, `for i in a..b { ... }`

```
pattern arp(notes, steps) {
  for i in 0..steps {
    for n in notes { note n : 1/8 @ 0.5 + i / 8 }
  }
}
pattern walk { for p in [C3, E3, G3, A3] { note p : 1/4 } }
for k in 0..4 { play lead arp([C4, E4, G4], 2) at bar 1 + k transpose k * 2 }
section low { for b in 1..3 { play bass walk at bar b } }
song { for t in [0, 5] { low transpose t } }
```

- `a..b` runs over the integers `a, a+1, ..., b-1` (the end is
  excluded; `a..a` is empty). The bounds are compile-time integers. A
  list holds pitches, numbers or expressions; a list parameter can be
  looped over by name.
- The body is copied once per value with the loop variable replaced by
  the value, exactly as if written out. The variable is visible only in
  the body and hides a parameter or `let` of the same name.
- `for` may appear wherever `if` may. A pattern, section or `let`
  declared inside a loop body would be declared twice, so loops are for
  notes, `play` lines and song items.

Errors: a range with non-integer bounds or more than 10000 values, a
loop over a name that is not a list, and loops that together produce
more than 200000 statements. The usual per-pattern event limit
(`MAX_UNROLLED_EVENTS`) still applies after expansion.

See `examples/features/param_patterns.tune`, `conditionals.tune` and
`loops.tune`.
