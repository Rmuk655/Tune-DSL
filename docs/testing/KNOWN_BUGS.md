# Known Bugs and Limitations

## A note on how this file was produced

This document was written by reading the source and running the actual
test suite (current counts in
[TEST_MATRIX.md](TEST_MATRIX.md)), not from a historical bug tracker —
none exists for this project. There are accordingly no dated,
numbered `BUG-XXX` entries here with a "reported by / fixed by" trail;
everything below is either a **known limitation by design** (stated
in the code itself) or a **known asymmetry** (a documented, detected
gap between backends). No open defect was found during this review.

## Known Limitations (by design, not bugs)

These are intentional v1 scope boundaries — see
[../language/05_LANGUAGE_EVOLUTION.md](../language/05_LANGUAGE_EVOLUTION.md)
for the full list and rationale. Listed here so they aren't mistaken
for defects:

- No runtime variables, loops-over-data, or conditionals — `let` is a
  compile-time constant and `repeat` unrolls at compile time.
- No functions or parameterized patterns — a `pattern` can't take
  arguments.
- No tempo change inside a pattern body. Tempo changes live in the
  arrangement only (v2, all three backends): step changes
  `tempo <bpm> at [bar] <pos>`, `tempo` lines inside `song`, and linear
  ramps `accel`/`rit to <bpm> over <n> bars` or
  `tempo A to B from bar X to bar Y` (see
  `examples/eval/g7_tempo_change.tune`). Ramps are linear in beats; no
  other tempo curve exists.
- No per-pattern or per-`play` effect scoping. `effect` applies to the
  whole final mix, or (v2, all three backends) to one instrument with
  `effect <name> <args...> on <instrument>`.
- No spatial audio beyond equal-power stereo `pan` (v2; all three backends).
- No physical-modeling instrument timbres, in the core language or in
  the chord-sheet instrument presets — both use a small, fixed set of
  basic waveforms as a stated, deliberate approximation.

## Known Backend Asymmetry (documented, detected, not silent)

- **Resolved (2026-12-11): `slide`, per-instrument `envelope` and the
  v2 mixing features (`pan`/stereo, `kit`, per-instrument effects,
  `reverb`) used to render only on `--backend python`.** `--backend
  cpp` and `--backend mlir` failed with a specific error (ARCH-004).
  Both now render every one of these features; parity is checked by
  `tests/test_cpp_v2_parity.py` (1 LSB) and
  `tests/test_mlir_v2_parity.py` (3 LSB). See
  [../architecture/DECISIONS.md, ARCH-011](../architecture/DECISIONS.md) and
  [../language/05_LANGUAGE_EVOLUTION.md §5.4](../language/05_LANGUAGE_EVOLUTION.md#54-known-backend-asymmetry-not-a-language-boundary).
- **`--renderer sf2` runs only on `--backend python`.** It is a
  SoundFont renderer, not a synth backend; with `--backend cpp`/`mlir`
  the CLI exits with `--renderer sf2 is not supported by --backend
  <backend>; use --backend python`.
- **Resolved (2026-12-11): legacy C++ path one-sample edge flips.**
  Programs that used none of the features above went through the
  original single-buffer C++ template (`-ffast-math`, `float`
  frequencies), whose phase drifted by a few LSB and occasionally moved
  a square/saw edge by one sample (single-sample diffs up to ~34587 LSB
  on `examples/eval/g2_melody_bass.tune`, `g6_riff_tempos.tune`,
  `g7_tempo_change.tune`). That template was removed: every program now
  uses the one C++ renderer, which matches the Python reference at
  0 LSB on every bundled example; all C++ parity tests use a 1 LSB
  tolerance (`tests/test_codegen.py`, `tests/test_cpp_v2_parity.py`).
- **The MLIR backend requires a real, version-pinned external
  toolchain** (`mlir-opt-21`, `mlir-translate-21`, `llc-21`, `gcc`)
  that may simply not be installed on a given machine. Both the CLI and
  the test suite detect this and fail/skip cleanly with a named-tool
  error rather than crashing — see
  [../development/DEPENDENCIES.md](../development/DEPENDENCIES.md) and
  [TEST_MATRIX.md](TEST_MATRIX.md#skip-conditions).

## A Documented Sharp Edge (resolved 2026-12-14)

- **Resolved (2026-12-14): pattern-flattening cache keyed by pattern
  name alone, not by `(instrument, pattern)`** (see
  [../architecture/DECISIONS.md, ARCH-005](../architecture/DECISIONS.md#arch-005-one-flattened-event-list-per-pattern-name-not-per-instrumentpattern-pair)).
  The legacy `note_events` view gave a pattern `play`ed by two
  different instruments the first player's waveform/envelope. Rendering
  had already used per-play `tracks` since ARCH-011; now
  `note_events[(instrument, pattern)]` also gives each player its own
  settings, and `note_events[pattern]` stays the first player's view
  for older callers. `tests/test_pattern_per_instrument.py` checks one
  pattern on two instruments on all three backends (C++ 1 LSB, MLIR
  3 LSB, skipped without the toolchain); every bundled example renders
  byte-identical WAVs before and after.

## Format for Filing a Future Bug

If a real defect is found, the useful fields to capture (matching what
[TEST_MATRIX.md](TEST_MATRIX.md) already tracks per module) are:

```text
Title:
Phase:      lexer | parser | semantic | reference | codegen | codegen_mlir
            | midi_export | chord_theory | chordsheet | gui
Severity:   blocker | major | minor
Repro:      minimal .tune (or chord-sheet) source, or a failing test name
Expected:
Actual:
Status:     open | fixed
```

Once a real defect exists, add a regression test alongside the fix in
the matching file under `tests/` (see [TEST_MATRIX.md](TEST_MATRIX.md)
for which file owns which module) rather than only fixing the code.
