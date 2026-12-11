# 2. Tune DSL Language Tutorial

A practical, example-driven walkthrough. Every example here is a
complete, valid, runnable `.tune` program — try compiling any of them
with `python3 tune.py <file>.tune`. For the precise, normative grammar
behind everything shown here, see
[03_LANGUAGE_REFERENCE_MANUAL.md](03_LANGUAGE_REFERENCE_MANUAL.md).

## 2.1 A Minimal Program

```tune
tempo 120
instrument lead = sine
pattern melody {
  note A4 : 1
}
play lead melody
```

Every program needs at least an `instrument`, a `pattern`, and a `play`
statement to produce audible output. `tempo` is optional (defaults to
120 BPM). Note that `1` here is **1 beat**, not 1 second — at 120 BPM,
one beat is 0.5 seconds, so this renders half a second of a 440Hz sine
tone.

## 2.2 Durations as Fractions of a Beat

Since `/` is ordinary division, write durations the way you'd read
music notation:

```tune
note C4 : 1     # quarter note (1 beat)
note C4 : 1/2   # eighth note
note C4 : 1/4   # sixteenth note
note C4 : 2     # half note
note C4 : 4     # whole note
```

## 2.3 Multiple Instruments Playing Together

```tune
tempo 100

instrument lead = sine
instrument bass = square

pattern melody {
  note C4 : 1/4
  note D4 : 1/4
  note E4 : 1/2
}

pattern bassline {
  note C3 : 1/2
  note G2 : 1/2
}

play lead melody
play bass bassline
```

**Every `play` statement starts at beat 0.** Multiple `play` lines
layer on top of each other rather than concatenating — this is how an
arrangement with several voices is built.

## 2.4 Chords

```tune
pattern chords {
  chord [C4, E4, G4] : 1        # C major
  chord [A3, C4, E4] : 1        # A minor
  chord [F3, A3, C4] : 1        # F major
  chord [G3, B3, D4] : 1        # G major
}
```

## 2.5 Velocity (Dynamics)

```tune
pattern dynamics {
  note C4 : 1/4 @ 1.0    # full volume
  note C4 : 1/4 @ 0.5    # half volume
  note C4 : 1/4 @ 0.1    # very quiet
  note C4 : 1/4 @ 0      # silent -- compiled away entirely, timing still advances
}
```

## 2.6 `let` Constants

```tune
let base_tempo = 96
let swing = 0.015

tempo base_tempo
effect delay swing 0.25
```

`let` is a compile-time constant, not a variable — it can't be
reassigned, and it must be declared before anything that references it.

## 2.7 `repeat` for Rhythmic Figures

```tune
pattern hats {
  repeat 8 {
    note C5 : 1/8 @ 0.3
  }
}
```

Repeats nest freely:

```tune
pattern figure {
  repeat 2 {
    note G4 : 1/8
    repeat 2 {
      note A4 : 1/16
    }
  }
}
```

## 2.8 Rests for Timing/Offsets

Since every `play` starts at beat 0, use `rest` to delay when a
particular instrument's part actually starts:

```tune
pattern late_entry {
  rest : 2            # wait two beats
  note C4 : 1/2
  note E4 : 1/2
}
```

## 2.9 `slide` (Pitch Glide)

```tune
instrument lead = sine
pattern lick {
  note C4 : 1/2
  slide G4 : 1/2       # smooth glide from C4 up to G4
}
play lead lick
```

`slide` needs a preceding pitched event **in the same pattern** to
glide from — using it as a pattern's first statement is a compile
error. It only renders on `--backend python`.

## 2.10 `strum` (Rolled Chords)

```tune
instrument guitar = pulse
pattern strummed {
  strum [C3, E3, G3] : 1 delay 0.03 @ 0.7
  strum [F3, A3, C4] : 1 delay 0.03 @ 0.7
}
play guitar strummed
```

Omit `delay` for the 20ms default: `strum [C3, E3, G3] : 1 @ 0.7`.

## 2.11 Per-Instrument Envelopes

```tune
instrument pad = pulse envelope 0.05 0.3   # slow attack, longer release
pattern padline {
  chord [C3, G3] : 4 @ 0.3
}
play pad padline
```

Without `envelope`, every backend uses a fixed short 5ms linear
fade-in/out — just enough to prevent clicks at note boundaries. Custom
`envelope` overrides only render on `--backend python`.

## 2.12 Global Effects

```tune
tempo 100

effect highpass 150
effect distortion 3
effect tremolo 5 0.4
effect lowpass 3000
effect delay 0.18 0.3

instrument lead = square
pattern riff {
  note C3 : 1/4 @ 0.9
  note E3 : 1/4 @ 0.7
  note G3 : 1/4 @ 0.9
  note C4 : 1/4 @ 1.0
}
play lead riff
```

Effects apply to the **entire final mix**, in declaration order, before
normalization — there's no syntax to scope an effect to one instrument
or pattern.

## 2.13 A Complete Example

```tune
tempo 100

effect lowpass 1800
effect delay 0.2 0.35

instrument lead = sine
instrument bass = square
instrument perc = noise
instrument pad  = pulse

pattern melody {
  note C4 : 1/4 @ 0.8
  note E4 : 1/4 @ 0.6
  chord [C4, E4, G4] : 1/2 @ 0.9
  repeat 2 {
    note G4 : 1/8 @ 0.4
    note A4 : 1/8 @ 0.4
  }
  note C5 : 1/2 @ 1.0
}

pattern bassline {
  note C3 : 1/2 @ 1.0
  note G2 : 1/2 @ 0.7
  note A2 : 1/2 @ 0.9
  note F2 : 1/2 @ 0.7
}

pattern hits {
  note C4 : 1/8 @ 0.3
  rest : 1/8
  note C4 : 1/8 @ 0.25
  rest : 1/8
}

pattern padline {
  chord [C3, G3] : 2 @ 0.25
}

play lead melody
play bass bassline
play perc hits
play pad padline
```

## 2.14 Writing Chord Progressions Instead of Notes

If you already know a song's chord progression by ear, the chord-sheet
format skips writing individual `note`/`chord` lines entirely — see
[03_LANGUAGE_REFERENCE_MANUAL.md §6](03_LANGUAGE_REFERENCE_MANUAL.md#6-chord-sheets)
for the full format:

```
# demo_song.guitar
tempo 96
beats_per_chord 4

C G Am F
C G F C:2 Am:2
```

```bash
python3 chordsheet_cli.py demo_song.guitar
# wrote demo_song.wav
```

## 2.15 Arranging a Whole Song (v2)

The v2 extensions turn a set of loops into a song with a structure.
They are all optional; see
[03_LANGUAGE_REFERENCE_MANUAL.md §3.11](03_LANGUAGE_REFERENCE_MANUAL.md#311-v2-arrangement-extensions)
for the exact rules.

```
tempo 100
time 4/4

instrument drums = kit gain 0.9
instrument bass  = square envelope 0.005 0.05 gain 0.8 pan -0.2
instrument pad   = triangle gain 0.5 pan 0.3
instrument lead  = sine envelope 0.02 0.15

effect reverb 1.5 0.3 on pad      # reverb on the pad only
effect delay 0.3 0.2              # whole mix

pattern beat {
  hit [kick, hihat] : 1/2
  hit hihat : 1/2
  hit [snare, hihat] : 1/2
  hit hihat : 1/2
}
pattern riff { note C2 : 1/2  note C2 : 1/2  note Eb2 : 1/2  note G2 : 1/2 }
pattern bassline { use riff  use riff transpose 5 }   # same shape, up a fourth
pattern chords { chord [C4, Eb4, G4] : 4 ~
                 chord [C4, Eb4, G4] : 4 }             # tie: one 8-beat chord
pattern hook { triplet { note G4 : 1  note Ab4 : 1  note G4 : 1 }  note Eb4 : 2 }

section intro bars 2 { play pad chords }
section verse {
  play drums beat repeat 8
  play bass bassline repeat 4
  play pad chords repeat 2
}
section chorus {
  play drums beat repeat 8
  play bass bassline repeat 4
  play lead hook repeat 4 @ 0.8
}

song {
  intro
  verse
  chorus
  verse transpose 2       # drums are not transposed
  tempo 90                # slow down for the last chorus
  chorus
}
```

What each piece does:

- `kit` with `hit` plays synthesized drums; `[kick, hihat]` hits both at once.
- `use riff transpose 5` reuses a pattern at another pitch.
- `~` ties a note or chord into the next one; `triplet { }` fits three
  notes into two beats.
- `section` groups `play` lines; `song` plays sections one after another,
  and can change the tempo or time signature between them.
- `pan` places an instrument left or right, which makes the WAV stereo.
  `gain` sets its level.

All three backends (Python, C++, MLIR) render all of this, `kit`,
`pan` and effects included, with the same samples.

### Speeding up and slowing down

`tempo 90 at bar 17` jumps to a new tempo. To get there gradually, use
a ramp:

```
tempo 90
accel to 132 over 2 bars at bar 3       # bars 3-4 speed up from 90 to 132
rit to 70 over 2 bars at bar 7          # bars 7-8 slow down to 70
```

`accel` and `rit` start from the tempo in force; `tempo 96 to 120 from
bar 9 to bar 13` names both ends. Inside a `song`, `rit to 60 over 1 bar`
starts where the song cursor is, which suits a slow last bar. The tempo
changes evenly per beat, and every note lands at its exact time on all
backends. [examples/features/tempo_ramp.tune](../../examples/features/tempo_ramp.tune)
plays both directions.

## 2.16 Vibrato, Bends and Humanize

Film-music leads rarely sit on a flat pitch. Three opt-in options add
that movement; programs that do not use them render exactly as before.

```
humanize timing 8 ms velocity 0.08 seed 7      # every instrument
humanize timing 4 ms on drums                  # this one instead

instrument flute = sine vibrato 5.5 0.2 delay 0.15   # default for its notes
instrument drums = kit

pattern line {
  note E4 : 1 vib 6 0.3            # this note: 6 Hz, +-0.3 semitones
  note G4 : 1 bend [0:-1, 0.25:0]  # scoop up from a semitone below
  note A4 : 1 bend +2              # glide up two semitones over the note
  note B4 : 2 vib 0 0 @ 0.8        # no vibrato on this one
}
```

- `vib <rate> <depth> [delay <sec>]` (or `vibrato`) wobbles the pitch by
  `depth` semitones, `rate` times a second, starting `delay` seconds
  into the note. On an `instrument` line it is the default for every
  note, chord, strum and slide of that instrument; a note's own `vib`
  replaces it.
- `bend [t:s, ...]` moves the pitch along straight lines through the
  points: `t` is the position in the note (0 = start, 1 = end), `s` is
  semitones from the written pitch. Before the first point the pitch
  holds its value; after the last it holds too. `bend +2` means
  `bend [0:0, 1:2]`. This is how to write a gamaka.
- `vib`, `bend` and `@` can come in any order after the duration. They
  cannot go on a tied note: write one longer note instead.
- `humanize` nudges each note and drum hit by up to `timing` (in `ms`,
  or seconds without a unit) and scales its velocity by up to
  `+-velocity`. The jitter comes from `seed` (default 1), so the same
  file always renders the same performance. `on <instrument>` gives one
  instrument its own setting.

All backends render these: Python, C++ and MLIR give the same samples,
and the MIDI and SoundFont paths send pitch-bend messages. See
`examples/features/vibrato_bend.tune` and `examples/features/humanize.tune`.

## 2.17 Tabla and Mridangam

A `kit` also plays tabla and mridangam strokes. Write the bols as kit
pieces, and use `tune` to pitch the drum, usually to the song's tonic:

```
tempo 84
instrument tabla = kit tune D4

pattern theka {                   # teentaal: 16 matras
  hit dha : 1/2  hit dhin : 1/2  hit dhin : 1/2  hit dha : 1/2
  hit dha : 1/2  hit dhin : 1/2  hit dhin : 1/2  hit dha : 1/2
  hit dha : 1/2  hit tin : 1/2   hit tin : 1/2   hit na : 1/2
  hit na : 1/2   hit dhin : 1/2  hit dhin : 1/2  hit dha : 1/2
}

play tabla theka repeat 4
```

- Tabla: `na`, `tin`, `tun` ring on the dayan (treble drum); `ge` is
  the open bayan (bass drum) with its rising "wah"; `ka` is a closed
  bayan slap; `dha` = `na` + `ge` and `dhin` = `tin` + `ge`.
- Mridangam: `tha` (short bass slap), `thom` (open bass, falling
  pitch), `nam`, `dheem` and `chapu` (treble strokes; `chapu` rings on
  the third harmonic).
- `tune <pitch>` sets the treble drum's pitch (default `Cs4`); the bass
  drum sits at 0.4 times that. Without `tune` the pieces use the
  default. Western pieces in the same kit (`kick`, `snare`, ...) are not
  affected.
- All backends render them (Python, C++ and MLIR give the same
  samples). In MIDI they map to the nearest General MIDI hand drums
  (congas, bongos, timbales), so `tune` and the `ge` glide are lost
  there. See `examples/features/tabla.tune`.
- With `--renderer sf2` and the tabla samples installed (`setup.sh`
  downloads the Deolekar tabla strokes dataset, CC-BY-4.0), the tabla
  strokes play real recordings tuned to your `tune`:
  `python3 tune.py examples/features/tabla.tune --renderer sf2`.
  `TUNE_TABLA_SAMPLES=0` switches back to the GM hand drums.

## 2.18 Fades, Send Buses and a Loud Master

The studio statements of §3.13 shape a finished song. Volume automation
draws a level curve over time; a send bus shares one effect between
several tracks; `master loud` brings the song to commercial loudness.

```
bus room = reverb 1.8 1.0              # a shared room, wet only
send keys to room -8 dB                # how much of each track goes in
send lead to room -12 dB

automate volume [bar 1: -inf, bar 3: 0 dB] on keys   # keys swell in
fade in 4 beats at bar 3 on lead
fade out 2 bars                        # the whole song fades at the end

master loud
```

- Positions are `bar <n>`, seconds (`4.5 s`, `300 ms`) or plain beats;
  levels are in dB or `-inf`. A curve moves linearly in dB between
  points, and linearly in gain when one end is `-inf`.
- A send takes the track after its automation (post-fader); add `pre`
  to take it before, so the reverb keeps ringing while the track fades.
- `fade out` without `at` ends at the song end and holds silence after
  it, so effect tails stop there too.
- `master loud` is `master pop` with a soft saturator before the
  limiter and a -9 LUFS target; `drive <dB>` and `multiband 1` adjust
  the saturator and turn on a 3-band compressor.

See `examples/features/automation.tune` for a short song using all of
these.

## 2.19 Common Mistakes

| Symptom | Cause |
|---|---|
| `LexError: unexpected character` | Used a character like `♯`/`♭` instead of `s`/`b` in a pitch, or `#` in a non-comment position |
| `ParseError: expected NEWLINE, got ...` | Two top-level statements on one line (inside a pattern, section or song body, statements may share a line) |
| `SemanticError: ... tie dangles at the end of pattern` | A `~` on the last note of a pattern, with nothing to continue into |
| `SemanticError: hit needs a kit instrument` | A pattern with `hit` was played by a tonal instrument |
| `SemanticError: line N: unknown kit piece 'dhaa'` | A misspelled drum piece or bol; the message lists the valid ones |
| `SemanticError: ... tune applies only to a kit instrument` | `tune` was set on a tonal instrument |
| `error: --renderer sf2 is not supported by --backend cpp; use --backend python` | Used `--renderer sf2` (or `--soundfont`) with `--backend cpp`/`mlir`; the SoundFont renderer runs only on the Python backend |
| `SemanticError: undefined variable` | Used a `let` name before declaring it, or misspelled it |
| `SemanticError: slide requires a preceding pitched note...` | `slide` was the first statement in its pattern |
| Output is silent | No `play` statement references your pattern, or every note has `@ 0` |
| `SemanticError: bus 'room' has no sends` | A `bus` with no `send ... to room` line |
| `SemanticError: volume automation overlaps ...` | Two `automate`/`fade` lines on one target cover the same time |

## 2.20 Where to Go Next

- [03_LANGUAGE_REFERENCE_MANUAL.md](03_LANGUAGE_REFERENCE_MANUAL.md) —
  the full grammar, every statement's exact semantics, backend feature
  matrix.
- [../architecture/06_COMPILER_ARCHITECTURE.md](../architecture/06_COMPILER_ARCHITECTURE.md) —
  how the compiler itself is put together, if you want to modify it.
