# 5. Tune DSL — Scope Freeze and Evolution

## 5.1 Purpose

This file records what Tune v1 deliberately does and does not include,
so a gap is legible as "out of scope by design" rather than filed as a
bug. See [../testing/KNOWN_BUGS.md](../testing/KNOWN_BUGS.md) for the
distinction in practice.

## 5.2 v1 — Frozen Scope

Everything in
[03_LANGUAGE_REFERENCE_MANUAL.md](03_LANGUAGE_REFERENCE_MANUAL.md) is
the frozen v1 language: `tempo`, `instrument` (+ optional `envelope`),
`let`, `pattern`, `play`, `effect`, and the six pattern-body statements
(`note`, `chord`, `rest`, `slide`, `strum`, `repeat`), plus the
chord-sheet companion format and MIDI export.

## 5.3 Explicitly Out of Scope for v1

(Several of these limits are lifted by the v2 extensions in §5.5.)

- **No runtime variables, loops-over-data, or conditionals.** `let` is
  a compile-time constant; `repeat` unrolls at compile time. There is
  no way for a `.tune` program's behavior to depend on anything not
  known when it's compiled.
- **No functions or parameterized patterns.** A `pattern` cannot take
  arguments; there's no way to write one melodic shape and instantiate
  it transposed/scaled without literally rewriting it.
- **No tempo changes mid-song.** `tempo` is a single global value for
  the whole program. (Lifted in v2: step changes `tempo <bpm> at
  [bar] <pos>` and `tempo` inside `song`, plus linear ramps `accel` /
  `rit` / `tempo A to B`, on all three backends, §5.5. Tempo still
  cannot change inside a pattern body.)
- **No per-instrument or per-pattern effect scoping.** `effect` always
  applies to the entire final mix. (Partly lifted in v2:
  `effect ... on <instrument>` on all three backends, §5.5. Per-pattern
  and per-`play` scoping still do not exist.)
- **No stereo/spatial audio.** Every backend renders mono. (Lifted in v2:
  `pan` and stereo output on all three backends, §5.5.)
- **No physical-modeling instrument timbres.** Both core Tune
  waveforms and the chord-sheet's instrument presets are simple,
  clearly-scoped approximations (6 basic waveforms), not simulations of
  how a real guitar/veena/tabla/etc. actually produces sound.
- **`slide` and per-instrument `envelope` were Python-backend-only.**
  This was a backend-completeness gap rather than a language-scope
  decision, closed on 2026-12-11 — see §5.4.

## 5.4 Known Backend Asymmetry (Not a Language Boundary)

**Resolved (2026-12-11).** Unlike the items in §5.3, `slide` and
per-instrument `envelope` *are* part of the frozen v1 language; for a
time they ran only on the Python backend, and `codegen.py` and
`codegen_mlir.py` raised a clear, backend-specific error rather than
silently ignoring them (ARCH-004). The v2 mixing features (`pan`/stereo,
`kit`, per-instrument effects, `reverb`) had the same gap. Both
backends now render all of them: the C++ backend through its full
per-track renderer (0 LSB from Python on the feature tests), the MLIR
backend through its legacy path (`slide`/`envelope`, at most 1 LSB) or
its stem path (bit-exact on its tests). See
[../architecture/DECISIONS.md](../architecture/DECISIONS.md) ARCH-011.
The only remaining asymmetry is `--renderer sf2`, a SoundFont renderer
rather than a synth backend, which runs on the Python backend only.

## 5.5 v2 — Arrangement Extensions (Implemented)

v2 lifts several of the §5.3 limits. Every v1 program keeps its meaning
and renders sample-identical audio; all new syntax is opt-in (see
[03_LANGUAGE_REFERENCE_MANUAL.md §3.11](03_LANGUAGE_REFERENCE_MANUAL.md)
and [../architecture/DECISIONS.md](../architecture/DECISIONS.md)
ARCH-011):

| v1 limit (§5.3) | v2 construct |
|---|---|
| single global tempo | `tempo <bpm> at [bar] <pos>` tempo map |
| 4/4 implied | `time N/D [at bar B]` time signatures |
| no reuse at a new pitch | `use <pattern> [transpose n] [@ v]`, `play ... transpose n` |
| every `play` starts at beat 0 | `play ... at [bar] <pos> repeat <n> @ <v>`, `section` / `song` |
| no notes across statements | ties (`~`), `tuplet N:M { }` / `triplet { }` |
| effects only on the mix | `effect ... on <instrument>`, plus `reverb` |
| mono only | per-instrument `gain`, `pan` (stereo WAV), `program` (MIDI/SF2) |
| tonal waveforms only | `kit` instrument with `hit` drum statements |
| flat pitch, rigid machine timing | `vib`/`vibrato`, `bend [t:s, ...]` pitch curves, seeded `humanize` (§3.12) |
| raw sum, peak normalized to 0.95 | per-instrument `eq`, `compress`, sidechain `duck`; `master` bus with loudness target and limiter (§3.13) |
| static levels, effects only per track or on the mix | `automate volume` / `fade` on tracks and the master; `bus` / `send` shared effect buses; `master loud`, `drive`, `multiband` (§3.13) |
| step tempo changes only | tempo ramps: `accel` / `rit to <bpm> over <n> bars`, `tempo A to B from bar X to bar Y` (§3.11, ARCH-016) |

Compile-time constructs (§3.14, ARCH-016b/c/d) lift the "no
parameterized patterns" and "no conditionals or loops" limits of §5.3
at compile time only: `pattern riff(root, v) { note root ... @ v }` with
`use riff(C4, 0.8)`, `if` / `else if` / `else` on constant conditions,
and `for x in [list]` / `for i in a..b`. They are expanded in the front
end into plain v2 statements, so all three backends render them
unchanged.

Still deliberately absent: runtime variables and runtime conditionals,
tempo curves other than a linear-in-beats ramp, and tempo or time
changes inside a pattern body.

## 5.6 Likely v3 Candidates

None of these are committed or scheduled:

- Tempo ramps moved to §5.5 (implemented, ARCH-016). Curved ramps
  (exponential or eased tempo curves) remain a candidate.

## 5.7 Permanently Out of Scope (Not Just "Not Yet")

- **Physical-modeling synthesis of real instrument timbres.** This
  would be a fundamentally different (and much larger) project than a
  6-waveform synthesizer with a fixed effect chain; it's not a
  "someday" item for this codebase.
- **MIDI *input*, or any real-time/live-performance mode.** Tune is,
  by design, a batch compiler for a static score (see
  [00_WHITEPAPER.md §2](00_WHITEPAPER.md)) — real-time behavior is a
  different problem with a different architecture, not an extension of
  this one.
