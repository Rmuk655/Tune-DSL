# Tune DSL Architecture Decision Records

> Each record: Problem, Options, Decision, Rationale, Affected modules,
> Consequences. Language-level decisions (what the syntax can express)
> are covered by [../language/00_WHITEPAPER.md](../language/00_WHITEPAPER.md)
> and frozen by [../language/05_LANGUAGE_EVOLUTION.md](../language/05_LANGUAGE_EVOLUTION.md);
> these are *compiler-implementation* decisions.

---

## ARCH-001 — Round durations in Python, not C++

**Problem.** Converting a beat-based duration to a sample count
requires rounding a float to an integer. If both the Python reference
backend and the generated C++ backend each do this rounding
independently, they can disagree.

**Options.** (a) Let each backend round independently, in its own
language's native way; (b) round once, in Python, during code
generation, and bake the resulting integer sample counts into the
generated C++ source as literals.

**Decision.** (b).

**Rationale.** Python's `round()` is round-half-to-even; C++'s
`llround()` is round-half-away-from-zero. Musical durations land on
exact `.5`-sample boundaries often enough that this difference is not
academic — it can shift a note's start sample by one between backends,
which is audible as a shifted waveform phase for that note's entire
duration. Removing the second rounding decision entirely (there's
nothing left for the generated C++ to round) removes the disagreement
at the source, rather than trying to make two independent roundings
agree.

**Affected.** `src/codegen.py` (and, by the same reasoning,
`src/codegen_mlir.py`, which also precomputes sample counts in Python).

**Consequences.** The generated C++/MLIR source contains precomputed
integer literals rather than runtime duration→sample-count arithmetic.
This is slightly less "generic" generated code, but it's what makes the
backends diffable sample-for-sample against `reference.py` at all.

---

## ARCH-002 — `-ffast-math` for the C++ hot loop

**Problem.** The C++ backend's per-sample synthesis loop needs to
auto-vectorize to be worth generating C++ for at all. `-ffast-math`
enables that, but it also permits floating-point reassociation.

**Options.** (a) Compile without `-ffast-math`, keeping strict IEEE
semantics but losing auto-vectorization; (b) compile with
`-ffast-math`, accepting a documented, rare correctness tradeoff.

**Decision.** (b), documented directly in the generated file's own
header comment.

**Rationale.** The whole point of the C++ backend is speed via
vectorization; a backend that doesn't vectorize its hot loop has little
reason to exist alongside the Python reference. The tradeoff is small
and specific: reassociation can, in rare cases, flip a comparison at an
exact phase tie — a single, inaudible (~22µs) event — not a systematic
divergence.

**Affected.** `src/codegen.py`'s compile invocation and its generated
header comment.

**Consequences.** If bit-exact determinism against the Python reference
ever matters more than throughput for some future use case, compiling
with `-fno-math-errno` alone (instead of `-ffast-math`) is documented
as the alternative — at the cost of losing auto-vectorization.

**Update (2026-12-11).** The tradeoff is gone. Every program now goes
through the one renderer (`generate_cpp`, formerly the full renderer
`_generate_cpp_full`); the old single-buffer template and its
one-sample waveform-edge flips (single-sample diffs of up to ~34587 LSB
on `examples/eval/g2_melody_bass.tune`, `g6_riff_tempos.tune`,
`g7_tempo_change.tune`) were removed. `-ffast-math` stays on the
command line, but only so that glibc declares its SIMD `sin` (libmvec)
and the sine note loop vectorizes. The note loop opts out of the
unsafe-math rewrites and FMA contraction with a GCC `optimize`
attribute (`no-unsafe-math-optimizations`, `fp-contract=off`, plus
`no-trapping-math` and `no-math-errno`, which keep it vectorizable),
and the rest of the program is compiled under `no-fast-math`. Checked
with `g++ -O3 -march=native -fopt-info-vec-optimized`: the note loop
vectorizes with 32-byte (AVX2) vectors for every waveform, the sine
loop through `_ZGVdN4v_sin`. Output matches the Python backend at
0 LSB on every bundled example, with or without `-ffast-math`.

**Update (2026-12-12).** Parity is now checked on the float64 output
before the normalize (bit for bit, not only at int16), and that check
found three last-bit sources. (1) libmvec's SIMD `sin` and `tanh`
differ from scalar libm by about 1 ulp, so the generated C++ now does
`#undef __FAST_MATH__` before its includes: glibc no longer declares
the SIMD variants and every `sin`/`tanh` is the scalar libm call. The
sine note loop no longer vectorizes; a 52 s, 4-voice sine benchmark
went from 0.04 s to 0.12 s. (2) crtfastmath turns on FTZ/DAZ under
`-ffast-math`; `main` clears both MXCSR bits so subnormals behave as
in the reference and MLIR. (3) numpy's SIMD `np.tanh` and `np.exp2`
differ from libm (15543 of 200k random `tanh` inputs, 232 of 200k
`exp2`), so the reference computes distortion and the vibrato/bend
frequency with `math.tanh`/`math.exp2` element by element.

---

## ARCH-003 — `std::fmod` avoided for phase wrapping

**Problem.** Wrapping a running phase value into `[0,1)` can be written
as `std::fmod(raw, 1.0)` or as `raw - std::floor(raw)`.

**Decision.** `raw - std::floor(raw)`.

**Rationale.** `std::fmod` has errno side effects (for edge-case
inputs like `fmod(x, 0)`), and compilers generally can't auto-vectorize
a loop containing a call that might set `errno` — verified empirically
during backend development. `std::floor` has no such side effect and
vectorizes cleanly.

**Affected.** `src/codegen.py`'s generated per-sample loop.

**Consequences.** None functionally (both expressions are mathematically
equivalent for the phase ranges this loop produces); purely a
vectorization enabler.

---

## ARCH-004 — Hard error, not silent feature drop, for backend gaps

**Problem.** `slide` and per-instrument `envelope` overrides are
implemented only on the Python backend. What should `--backend cpp`/
`mlir` do with a source file that uses either?

**Options.** (a) Silently ignore the feature (e.g. render a `slide` as
a plain `note` with no glide); (b) fail immediately, before generating
any code, with a message naming the exact unsupported feature and
pointing at `--backend python`.

**Decision.** (b).

**Rationale.** Silently dropping a feature would produce audio that
compiles and runs successfully but doesn't match what the same source
renders as on the Python backend — the worst kind of bug, since nothing
about the output *looks* wrong until it's compared closely. A loud,
specific, actionable error was judged strictly better than a backend
that's quietly wrong for a subset of otherwise-valid programs.

**Affected.** `src/codegen.py` (`CppBackendError`), `src/codegen_mlir.py`
(`MlirBackendError`).

**Consequences.** These two features are effectively Python-backend-only
in practice, tracked explicitly as a known gap rather than a silent one
— see
[../language/05_LANGUAGE_EVOLUTION.md §5.4](../language/05_LANGUAGE_EVOLUTION.md#54-known-backend-asymmetry-not-a-language-boundary).

**Superseded (2026-12-11).** The gap is closed: the C++ and MLIR
backends now render `slide` and per-instrument `envelope` (and every
other feature the Python backend renders), so the error path described
here is no longer reached. In C++ such programs go through the full
renderer `_generate_cpp_full`; in MLIR the legacy single-buffer path
renders them within 1 LSB of the reference. The principle stands for
any future backend gap: fail loudly rather than drop a feature. See
ARCH-011.

---

## ARCH-005 — One flattened event list per pattern *name*, not per (instrument, pattern) pair

**Problem.** A `pattern`'s flattening (resolving pitches, applying an
instrument's waveform/envelope, unrolling `repeat`) depends on which
instrument plays it. Should the flattened result be cached by pattern
name alone, or by the `(instrument, pattern)` pair?

**Decision.** By pattern name alone — the first `play` statement that
references a given pattern determines the flattening used for it; a
later `play` of the *same* pattern name (even with a different
instrument) reuses that cached result rather than re-flattening.

**Rationale.** This was the simpler cache key to implement, and no
current example or test plays one pattern with two different
instruments, so the distinction never surfaces in practice.

**Affected.** `src/semantic.py`'s pattern-flattening cache.

**Consequences.** If a future program does `play lead melody` and
`play pad melody`, both would (incorrectly) use `lead`'s
waveform/envelope for `melody`. This is a known, documented sharp edge
— see
[../ProjectMgmt/09_CONCLUSIONS_LESSONS_LEARNED.md §9.3](../ProjectMgmt/09_CONCLUSIONS_LESSONS_LEARNED.md#93-what-would-be-done-differently)
— not a silent miscompilation of anything currently tested or
documented as supported.

**Superseded for `tracks` (ARCH-011).** `SemanticResult.tracks` builds
one track per scheduled play, each with its own instrument's waveform
and envelope, and every renderer reads `tracks`; so `play lead melody`
plus `play pad melody` now sounds as written. The legacy
`note_events` view keeps the behaviour above unchanged, for callers
that still read it.

**Resolved (2026-12-14).** Every per-pattern cache is now keyed so
that two instruments playing one pattern each get their own waveform,
envelope and settings:

- The flattening cache (`_template`, exact and float) holds
  instrument-free template events, so it stays keyed by pattern name;
  every instrument setting is applied per play when a track is built
  (`_instantiate`).
- The legacy view is built per `(instrument, pattern)` pair:
  `note_events[(instrument, pattern)]` gives that player's events.
  `note_events` is a `NoteEventsView` (a `dict` subclass) whose own
  keys are still pattern names, so `note_events[pattern]`, `in`,
  iteration and `len` behave as before (first player's view).
  Velocity-0 notes count once per pattern in `dce_eliminated`, as
  before.
- The C++ and MLIR generators read `tracks` only and keep no
  per-pattern cache (their only per-name cache, MLIR's automation
  pieces, is keyed by instrument), so no codegen change was needed.

`tests/test_pattern_per_instrument.py` plays one pattern on a sine and
on a square with an envelope and gain: it checks the per-player
`note_events`, each part's own timbre in the Python output, that the
output equals the same program with the pattern duplicated under a
second name, and C++/MLIR parity with Python. Every bundled example
renders byte-identical WAVs before and after (Python and C++ backends).

---

## ARCH-006 — Velocity-0 dead-code elimination

**Problem.** Should a `note`/`chord`/`slide` event with `velocity = 0`
be synthesized at all?

**Decision.** No — it's elided during semantic analysis (counted in
`SemanticResult.dce_eliminated`), while its timing side effects (beat
advancement, "last pitched frequency" for a following `slide`) are
still applied exactly as if it had been kept.

**Rationale.** A velocity-0 event contributes exactly zero to every
backend's summed mix — this is provably safe, the same reasoning a
general-purpose compiler applies to eliminating a dead store. It's a
genuine (if narrow) optimization rather than just parsing/codegen work.

**Affected.** `src/semantic.py`'s pattern-flattening pass.

**Consequences.** None observable — output is bit-identical to keeping
the event and multiplying by zero, just without doing the multiplying.

---

## ARCH-007 — No custom MLIR dialect

**Problem.** Build a `tune` MLIR dialect for these operations, or lower
directly to existing standard dialects?

**Decision.** Lower directly to `func`/`arith`/`scf`/`memref`/`math`/
`index`.

**Rationale.** A custom dialect needs TableGen op definitions and a
custom conversion pass — real, multi-day infrastructure work with no
payoff for what this project's operations actually need to express (a
handful of parameterized synthesis/effect functions). Nothing in the
frozen v1 feature set needs a high-level op to survive lowering.

**Affected.** `src/codegen_mlir.py`.

**Consequences.** Simpler backend to build and maintain; a dialect
remains an option later if a future pass ever needs to preserve a
high-level pattern through lowering, but nothing currently requires it.

---

## ARCH-008 — Generic MLIR functions, called per event, not per-event specialized code

**Problem.** For N note events, generate N independent, specialized
blocks of IR (each with its constants baked in), or one small,
parameterized function library called N times?

**Decision.** The latter: one `@synth_event` function (with a genuine
runtime `scf.index_switch` for waveform dispatch) and one `@apply_*`
function per effect, called once per event/effect from a driving
function.

**Rationale.** Per-event specialized IR would duplicate the same
arithmetic N times and would make waveform dispatch a compile-time
choice baked separately into each call site — the opposite of what
makes this backend interesting to have built at all (see
[../ProjectMgmt/01_INTRODUCTION.md §1.2](../ProjectMgmt/01_INTRODUCTION.md#12-project-objective)).
A shared, parameterized library with real runtime dispatch is *more*
general than the C++ backend's compile-time template dispatch, not
less — a deliberate point of differentiation between the two backends
rather than a redundant reimplementation.

**Affected.** `src/codegen_mlir.py`.

**Consequences.** Slightly more IR-level indirection (an indirect-ish
call through a switch) per event than a fully unrolled specialization
would have; judged an acceptable cost for the design goal above.

---

## ARCH-009 — MLIR function library verified standalone before integration

**Problem.** How to gain confidence that a hand-written MLIR function
library is numerically correct, given the multi-stage external
toolchain (`mlir-opt-21` → `mlir-translate-21` → `llc-21` → `gcc`)
between writing the IR and hearing the result?

**Decision.** Build and verify each piece of the function library as a
standalone `.mlir` prototype first (`mlir_test/synth_event_prototype.mlir`,
`mlir_test/effects_prototype.mlir`, and intermediate artifacts from
running them through the real pipeline), numerically diffed against
`reference.py` one waveform and one effect at a time, *before*
embedding any of it into `codegen_mlir.py`'s generator.

**Rationale.** Debugging a full multi-event, multi-effect program
through an opaque four-stage external toolchain, all at once, makes it
very hard to localize a mismatch to a specific waveform or effect.
Isolating each piece first turns "the MLIR backend sounds wrong
somewhere" into a much smaller, addressable question.

**Affected.** `mlir_test/`, `src/codegen_mlir.py`.

**Consequences.** Slower initial development (each function verified
twice — once standalone, once integrated), but the integration step
itself landed correctly on the first pass as a result.

---

## ARCH-010 — Chord sheets state their own scope honestly

**Problem.** A chord-sheet file (`.guitar`, `.bass`, etc.) could be
presented as reproducing a real song's arrangement.

**Decision.** Document plainly, in the module itself, that a chord
symbol carries harmony only — not rhythm, tempo, or a specific
voicing — and that instrument-extension presets are simple waveform
approximations, not physical models of real instrument timbres.

**Rationale.** The format genuinely can't derive tempo or exact
voicings from chord names alone, and doesn't attempt real instrument
modeling. Overselling either would mislead a user about what the tool
actually does.

**Affected.** `src/chordsheet.py`'s module docstring;
[../language/03_LANGUAGE_REFERENCE_MANUAL.md §3.10](../language/03_LANGUAGE_REFERENCE_MANUAL.md#310-chord-sheets)
repeats this note where a user of the format will see it.

**Consequences.** None functional — purely a documentation-honesty
decision.

---

## ARCH-011 — v2 arrangement features: resolve timing in semantic, gate mixing per backend

**Problem.** v2 adds a tempo map, time signatures, ties, tuplets,
`use`/`transpose`, play placement, sections/song, instrument
`gain`/`pan`/`program`, a drum `kit`, per-instrument effects and
`reverb`. Which of these must each backend implement, and how do old
programs keep their exact output?

**Decision.**

1. The semantic stage resolves every timing feature. It flattens each
   pattern once into a template (exact `Fraction` positions, so
   triplets land on 2/3 and 4/3 exactly), lays out the schedule (top
   `play` lines plus the song cursor) and instantiates one `Track` per
   scheduled play. Every event carries absolute `start_sec`/`dur_sec`
   from the tempo map. With one tempo these equal the legacy
   `beats * (60 / tempo)` bit for bit.
2. Backends read `start_sec`/`dur_sec` and round to samples in Python
   (ARCH-001), so the C++ and MLIR backends get the tempo map, ties,
   tuplets, transposition and sections with no generated-code change.
   `gain` folds into each event's amplitude in every synth backend.
   `program` is ignored by the synth backends (it selects a General
   MIDI timbre for MIDI export and SoundFont rendering only).
3. `pan`/stereo, `kit`, `effect ... on <instrument>` and `reverb` run
   only on the Python backend. The C++ and MLIR backends reject them up
   front, following ARCH-004, with
   `'<feature>' is not supported by the C++ backend (line N); use --backend python`
   (`MLIR backend` for MLIR). The line is the feature's first source
   line, kept in `SemanticResult.feature_lines`.
4. `reference.render_tracks` keeps the v1 mono path (one buffer, no
   per-track work) whenever no instrument pans, has its own effects or
   is a `kit`. Only then does it render per-track stems: synth at
   `velocity * gain`, track effects, equal-power pan, master effects
   per channel, peak-normalize to 0.95.

**Rationale.** Timing is score logic and belongs before any backend,
where one implementation serves all three backends and the MIDI and
SoundFont paths. Stereo buffers, per-track effect buses, convolution
reverb and drum synthesis would each be a large parity port in the
single-buffer C++/MLIR drivers; a clear error beats a backend that is
quietly different (ARCH-004).

**Affected.** `src/semantic.py` (templates, layout, tempo map, tracks),
`src/reference.py` (`render_tracks`, `render_track_stem`, `kit_voice`,
`apply_reverb`, stereo `write_wav`), `src/codegen.py` and
`src/codegen_mlir.py` (`check_unsupported_features`,
`backend_events`, `event_sample_range`, `event_amplitude`).

**Consequences.** Every v1 example renders the same samples as before
(checked against pre-change WAVs). ARCH-005 is superseded for `tracks`:
each track uses its own instrument, while the legacy `note_events` view
kept the ARCH-005 behaviour (until 2026-12-14, when it gained
per-`(instrument, pattern)` keys; see ARCH-005). The C++ backend first embedded
frequencies as `float`, so long high notes drifted a few LSB from the
reference; it now embeds exact doubles and every parity test requires
0 LSB (see the updates below).

**Update (2026-12-11).** Point 3 is superseded: the C++ and MLIR
backends now render `pan`/stereo (and accept `--stereo`), `kit`/`hit`
(all 15 pieces), `effect ... on <instrument>` (all 5 types plus reverb)
and global `reverb`, as well as `slide` and `envelope`. Neither raises
the `'<feature>' is not supported` error any more;
`check_unsupported_features` still exists in `codegen.py` but neither
backend calls it. Only `--renderer sf2` stays Python-only (it is a
renderer, not a synth backend). How:

- C++: programs that use any of these features go through
  `_generate_cpp_full`, a port of `render_tracks` (per-track stems,
  per-track effects, equal-power pan `L = cos((p+1)*pi/4)`,
  `R = sin((p+1)*pi/4)`, sum, master effects, normalize to 0.95, int16,
  stereo WAV; `reverb` is a radix-2 FFT convolution in the generated
  code; since 2026-12-12 all three backends run the same FFT: forward
  decimation in frequency, spectra multiplied in bit-reversed order,
  inverse decimation in time with conjugate twiddles, twiddles from
  libm `cos`/`sin`, the IR energy summed sequentially, so the reverb is
  bit-identical by construction, not by rounding luck). Measured 0 LSB difference from Python on every v2 feature
  test, `examples/features`, `examples/eval` and
  `examples/songs/kangal_irandal_full.tune` (C++ 1.33 s vs Python
  4.82 s). Other programs keep the original vectorized single-buffer
  template unchanged, with its known 1-sample `-ffast-math` edge flips.
- MLIR: the same split. Legacy programs keep the old path (0 LSB from
  the reference since its driver quantizes as the reference does, see
  ARCH-016; including `slide`/`envelope`); the rest
  take a stem path where `@run_program` does everything, including
  delay and FFT reverb (separate re/im memrefs), in standard dialects.
  Bit-exact (0 LSB) on the stem-path tests including kangal (MLIR
  5.69 s including compile).
- Tests: `tests/test_cpp_v2_parity.py` and
  `tests/test_mlir_v2_parity.py`, both at 0 LSB tolerance.

**Update (2026-12-11).** The C++ split is gone: every program uses the
renderer above, now `generate_cpp` itself (`uses_full_renderer` and
the single-buffer template were removed). Programs that used the old
template now also match the reference at 0 LSB (they had one-sample
edge flips, see ARCH-002), and a program with no events writes an
empty WAV as the reference does. Timing on this machine: kangal C++
1.37 s vs Python 4.96 s, `examples/eval/g4_full_band.tune` C++ 15 ms
vs Python 73 ms (both already used the renderer, so unchanged);
`g2_melody_bass.tune` C++ 8.1 ms before vs 9.9 ms after (Python
26 ms). All C++ parity tests (`tests/test_codegen.py`, including every
bundled example, and `tests/test_cpp_v2_parity.py`) use a 0 LSB
tolerance. The MLIR split is unchanged.

---

## ARCH-012 — Expressive pitch and timing: one phase model, humanize in semantic

**Problem.** Film-score leads need vibrato, pitch bends (gamaka) and
slightly loose timing. Every backend must render them identically, and
programs that do not use them must keep byte-identical audio.

**Options.** (a) Per-sample frequency formulas written separately in
Python, C++ and MLIR; (b) one phase model, defined once and copied
term by term into each backend; (c) apply humanize in each backend's
scheduler versus (d) once in the semantic stage.

**Decision.**

1. One phase model (b). For a note of `n` samples, `u = s / n`, the
   bend is a piecewise-linear curve in semitones (segments
   `(x, y, slope)`, last slope 0), vibrato adds
   `depth * sin(2*pi*rate*(t - delay))` for `t >= delay`, and the
   frequency is `base * exp2(semis / 12)` where `base` is the note
   (or the `slide` line). Phase is the running sum of `freq / sr`,
   wrapped with `x - floor(x)`, so phase is the integral of frequency
   and has no jumps. `reference.mod_phase`, the C++ `synth_mod`
   kernel and the MLIR `@mod_phase` function follow the same order of
   operations; the reference calls `math.exp2` per element (numpy's
   SIMD `exp2` can differ from libm in the last bit) and `sin` matches
   libm bit for bit in the test environment.
2. Only notes with vibrato or a bend take the new path. The C++ event
   table gains a trailing `mod` column (-1 when unused) and the `Mod`
   and `Pt` tables are empty for legacy programs. MLIR adds
   `@mod_phase` and `@synth_event_phased` only when a note uses them.
3. Humanize (d) runs in `semantic._instantiate`: a splitmix64 hash of
   (seed, track, event ordinal, channel) gives each event a timing and
   a velocity offset. Backends see ordinary `start_sec` and
   `velocity` values and need no change. An event never moves before
   0 or before an event that was written earlier.
4. MIDI carries bends and vibrato as pitch-wheel events every 10 ms
   with an RPN 0 bend range per channel (at least 2 semitones); the
   SoundFont renderer sends the same values to `pitchbend`.

**Rationale.** A single model keeps parity at 0 LSB on both C++ and
MLIR without per-backend tuning. Humanize in semantic makes
the jitter deterministic and identical everywhere for free.

**Affected modules.** `parser.py`, `ast_nodes.py`, `semantic.py`,
`reference.py`, `codegen.py`, `codegen_mlir.py`, `midi_export.py`,
`sf2_render.py`.

**Consequences.** Vibrato and bends are not allowed on tied notes or
kit instruments. Modulated notes use a scalar loop in C++ (the phase
sum is sequential), so they are slower than plain notes; programs
without them are unchanged. Tests: `tests/test_expressive.py`.

## ARCH-013 — Tabla and mridangam: one recipe table, tuned kit voices

**Problem.** Film songs in Tamil and Hindi lean on tabla and mridangam,
which a Western drum kit cannot fake. The strokes are pitched (the
treble head is tuned to the song's tonic), some glide in pitch (the
bayan "wah" of `ge`), and all three backends must still give the same
samples. MIDI has no such instruments.

**Options.** (a) A new `tabla` waveform with its own statement;
(b) more pieces in the existing `kit`, with a `tune` option on the
instrument; (c) sampled strokes from recordings.

**Decision.** (b), with modal synthesis.

1. `src/indian_kit.py` (no numpy) holds the 12 strokes as data: length,
   partials `(head, ratio, amp, decay)` on the treble head (`T`, the
   `tune` pitch, default C#4) or the bass head (`0.4 T`), an optional
   glide (exponential approach from `r0` to `r1` of the bass pitch,
   phase from a running sum) and optional noise (one-pole highpassed
   and/or lowpassed, or plain). Since round 9 the 7 tabla strokes use
   modes, T60s, attack band and crest measured on the recorded takes
   (`tabla_samples`): a cluster of fast-decaying partials at the
   recordings' 1.2-3.5 kHz attack peaks, gain fitted to the share of
   energy above 2 kHz in the first 10 ms, a short bass-head thump, and
   a bayan glide that bends down as recorded. Round 11 also fits `na`
   and `ka` to the recordings' -20 dB time, 500-1000 Hz share and
   crest: `na` gets a long quiet tail (3.4 s bass-head mode, 1.8 s
   voice), `ka` a 500-1000 Hz body and no thump (SOUNDFONT.md §4.2).
   Round 12 fits `na`, `dha`, `tin`, `dhin` and `tun` to the
   recordings' band shares in the 30-100, 100-200 and 200-400 ms
   windows (`na`'s bass-head mode is now quieter and 6.2 s, its
   1.345 T mode louder): each change was kept only if its band gap shrank, the
   stroke's other targets held and the Kangal Irandal render's
   S did not fall (2.075 before and after every step).
   `kit_recipe(name, tune_hz)` turns this into absolute frequencies in
   Python floats.
2. All backends build the voice from `kit_recipe`: `reference.kit_voice`
   sums the parts in table order; the C++ template gets them as rows of
   a `Part` table plus glide and noise columns on the kit row; MLIR emits
   one `@kit_<piece>` function per (piece, tune) pair. Same terms, same
   order, same seeds as the existing kit pieces, so the noise and the
   decays are bit-identical.
3. `tune` is resolved in semantic analysis into `NoteEvent.drum_tune`,
   set only for the 12 tuned pieces; a kit voice is keyed by
   `(drum, drum_tune)`, so Western pieces in a tuned kit and untuned
   programs keep their old voices and audio.
4. MIDI and the SoundFont renderer map each stroke to the nearest GM
   hand drum (congas, bongos, timbales, floor toms, agogo) on
   channel 10. Tuning and glides are not sent.

**Rationale.** A kit piece already has the right semantics (one-shot,
duration only moves the cursor, `@` velocity), so no new statement or
check was needed. Data in one table keeps the three backends in step:
the parity tests show 0 LSB on C++ and on MLIR. Synthesis needs no
sample files and stays deterministic; samples (c) would add licensed
assets and break parity with the compiled backends.

**Affected modules.** `indian_kit.py` (new), `parser.py`, `ast_nodes.py`,
`semantic.py`, `reference.py`, `codegen.py`, `codegen_mlir.py`.

**Consequences.** The strokes are an approximation of the real drums
(no syahi resonance model, no finger damping; round 9 matches the
recordings' attack and decays per stroke, not the full spectrum); the MIDI and SoundFont
paths lose the tuning. Each distinct tune adds a voice per stroke used
(memory and one MLIR function each). Tests: `tests/test_indian_kit.py`.


## ARCH-014 — Mixing and mastering: one DSP module, master bus replaces the normalize

**Problem.** A render was the raw sum of the tracks, peak normalized to
0.95. Songs came out with the kick and bass fighting, no control of
dynamics, and a loudness that depended on the arrangement (about
-13 LUFS for the Kangal Irandal arrangement, against -9 to -11 LUFS for
commercial pop). The fix must keep the three backends in step (C++
and MLIR at 0 LSB) and leave every existing program
bit-identical.

**Options.** (a) Effects in the existing `effect` chain (one positional
argument list per effect); (b) dedicated statements with named options
(`eq`, `compress`, `duck`, `master`) and a separate stage after the
per-track effects; (c) render stems and leave mixing to an external
tool.

**Decision.** (b).

1. `src/mixing.py` (numpy) holds the DSP and its constants: RBJ biquads,
   a feed-forward compressor with soft knee and a duck depth cap, the
   BS.1770-4 integrated loudness, mid/side width, and a lookahead
   brickwall limiter with a true-peak detector. Every coefficient is
   designed there in Python floats (`biquad_coeffs`, `comp_constants`,
   `limiter_constants`, `tp_kernels`, `kweight_coeffs`) and handed to
   the C++ template as tables and to MLIR as constants, so the backends
   run the same arithmetic on the same numbers.
2. Semantic analysis resolves the statements into
   `InstrumentInfo.eq/.compressor/.duck` and `SemanticResult.master`
   (presets expanded, options checked, times in seconds).
3. Per track the order is synth, `effect ... on`, EQ bands, compressor,
   duck, pan. The duck's key is the key instrument's dry synth render
   (only the chosen kit pieces), so it does not depend on the key's
   effects or on render order.
4. The master bus runs only when the program has one: trim to -20 LUFS,
   EQ, glue compressor, width, then loudness gain plus limiter in 4
   passes, with the gain re-aimed at the target after each pass
   (2 passes landed about 0.5 LU short; 4 land within about 0.1 LU).
   Without it, the 0.95 normalize stays.
5. Bit-exact recursions: the biquad is transposed direct form II in the
   order of `scipy.signal.lfilter` (the Python fast path when it gives
   the same bits), compressor smoothing and limiter release are
   sequential loops, sums are sequential in a fixed order, `log10`/`pow`
   come from libm in every backend, and the C++ mixing code is compiled
   with `no-fast-math` and `fp-contract=off` under the CLI's
   `-ffast-math`.
6. The limiter holds a lookahead window minimum of the needed gain,
   releases exponentially and averages over the window, so the gain is
   at or below the need at every sample; a final clip makes the ceiling
   strict. Its peak detector takes the larger of the sample and seven
   interpolated points between samples (8x oversampling, 128-tap
   Hann-windowed sinc, DC gain 1), measured once on the limiter input
   and scaled by each pass's gain. After the last pass a true-peak check
   runs the same detector on the output; if it is above the ceiling
   minus 0.4 dB, the whole output is scaled down to that level.
7. `--renderer sf2` runs the same `process_track` on the SoundFont stems
   of instruments with mixing and the same `master_bus` on the sum.
   MIDI export ignores the stage.

**Rationale.** Named options read like a mixing console and allow
ranges and hints per option ("did you mean 5 ms?"), which the
positional `effect` syntax cannot give. Keeping all design math in one
module means a new backend only reimplements a few loops. Gating on
`has_track_mixing` and `result.master` keeps old programs on their old
code path, so their audio does not change.

**Affected modules.** `mixing.py` (new), `ast_nodes.py`, `parser.py`,
`semantic.py`, `reference.py`, `codegen.py`, `codegen_mlir.py`,
`sf2_render.py`.

**Consequences.** Mixing is offline and whole-song: the loudness stage
needs the full mix, and the master costs about 4 limiter passes plus
loudness measurements (a few seconds for a 75 s song in Python). The
final true-peak trim keeps the output under the ceiling on a 4x
polyphase meter, ffmpeg's EBU R128 meter and an ideal (FFT) 8x meter;
the 0.4 dB margin covers content right at the Nyquist frequency, which
any finite interpolator under-reads. The trim costs about 0.4 LU, so a
limited song lands about 0.4 LU under its loudness target. There
is no per-track saturation; volume automation, send buses, multiband
compression and master saturation came later (ARCH-015). Tests:
`tests/test_mixing.py`.

## ARCH-015 — Automation, send buses and master polish: piecewise gains, returns before the master

**Problem.** After ARCH-014 every mix setting was constant for the whole
song: no fades, no swells, and a reverb on several tracks meant one
reverb per track, each in its own room. The `pop` master reached
-11.4 LUFS on the Kangal Irandal arrangement, against -9 to -10 LUFS
for loud commercial pop; pushing its loudness target to -9 made the
limiter do 9.7 dB of gain reduction. The Python master also took about
30 s, 28 s of it in the true-peak detector. Constraints as in ARCH-014:
C++ and MLIR 0 LSB, existing programs bit-identical, true
peak at or under the ceiling.

**Options.** For automation: (a) per-sample curves evaluated by each
backend from the points; (b) curves resolved in semantic into pieces
of closed form, evaluated per sample by one small function. For buses:
(a) per-track `effect` copies (the old way); (b) named buses fed by
sends, returned before the master. For loudness: (a) raise the `pop`
target; (b) a new preset with saturation (and optionally multiband
compression) before the limiter, keeping `pop` as it is.

**Decision.** (b) in all three.

1. `automate volume [<pos>: <level>, ...] [on <inst>]` and
   `fade in|out <len> [at <pos>] [on <inst>]`. Semantic resolves the
   points to time segments; `mixing.automation_pieces` turns them into
   pieces `(s0, s1, kind, a, b)` over sample ranges:
   kind 0 is linear gain `a + b*j` (ramps to or from `-inf`), kind 1 is
   a dB ramp `10^((a + b*j)/20)`. Coefficients are computed once in
   Python and emitted as tables, so the backends only evaluate a
   formula per sample in the same operation order. A track curve runs
   after `eq`/`compress`/`duck`, before the pan; a master curve runs
   after the limiter and loudness gain, before the true-peak trim, so
   a fade never pushes the peak up.
2. `bus <name> = <effect> <args>`, `effect ... on <bus>` and
   `send <inst> to <bus> [<dB>] [pre]`. Sends are post-automation by
   default (`pre` taken before it), both before the pan. The bus sums
   its sends, runs its effect chain once (a bus `delay` returns echoes
   only; a bus `reverb` uses its mix as given) and returns centered
   after the tracks, before the master effects. Bus buffers are sized
   with the effect tails, so a reverb tail extends the song.
3. `master ... drive <dB> multiband 0|1` and a `master loud` preset.
   Saturation is a cubic soft clip, `u = clip(x*k, -1.5, 1.5)`,
   `y = x*dry + (u - (4/27)*u^3)/k * wet`, followed by an 18 kHz
   Butterworth lowpass that removes the aliased and near-Nyquist
   content the true-peak meter under-reads. Multiband is a 3-band
   Linkwitz-Riley 4th-order split (200 Hz, 2.5 kHz) with the low band
   passed through the second crossover's allpass, so the band sum is
   an allpass (flat within 1.5e-12 dB) when no band compresses. It
   runs before the glue compressor; saturation runs after it.
4. `loud` = `pop` + drive 12 dB, loudness target -9 LUFS, no multiband.
   On the Kangal premaster: `pop` -11.42 LUFS / 12.66 dB crest / 6.2 dB
   peak limiter gain reduction; `pop` at -9 gives -9.63 LUFS / 9.7 dB;
   `loud` gives -9.43 LUFS / 10.63 dB crest / 3.6 dB. Adding the
   multiband gave -9.44 LUFS (no gain), so it stays off in every preset
   and is an option. `pop` is unchanged, so existing programs keep
   their audio.
5. `tp_level` runs in blocks of 16384 samples with the same per-sample
   operation order, bit-identical to the old single-pass version. The
   Python master on Kangal went from 29.8 s to 7.5 s.
6. `--renderer sf2` applies track automation and sends per channel and
   returns each bus at gain 1 on both channels.

**Rationale.** Resolving curves into closed-form pieces in semantic
keeps one source of truth for times and dB math, so C++ matches Python
bit for bit and MLIR needs only one extra library function. A bus is the
standard console way to share one reverb; returning it before the
master keeps the master chain unchanged. Saturation lowers the crest
factor before the limiter, so the same loudness needs less limiting
(3.6 dB instead of 9.7 dB) and transients keep their shape. A new
preset instead of a changed `pop` leaves every existing render
bit-identical.

**Affected modules.** `mixing.py`, `ast_nodes.py`, `parser.py`,
`semantic.py`, `reference.py`, `codegen.py`, `codegen_mlir.py`,
`sf2_render.py`.

**Consequences.** Only volume is automatable; pan, sends and effect
parameters are fixed. Saturation is not oversampled; the 18 kHz lowpass
handles aliasing at the drive levels allowed (0 to 24 dB). `loud` lands
about 0.5 LU under its -9 LUFS target (the true-peak trim, as in
ARCH-014). A reverb bus on a song's last notes adds about 1 s to the
render. The sf2 renderer returns buses at gain 1 rather than with an
equal-power pan. Tests: `tests/test_automation.py`.

## ARCH-015a — Effects scoped to one play or pattern: a per-track chain, no new backend code

**Problem.** Effects applied either to the whole mix (`effect`) or to
every play of an instrument (`effect ... on`). A reverb on one chorus,
or a delay on one fill, needed a copy of the instrument. Constraints:
C++ and MLIR 0 LSB, existing programs bit-identical.

**Options.** (a) clone the instrument per scoped play in semantic, so
the backends see a new instrument; (b) put the chain on the `Track`
(one per play) and let the backends append it to the instrument chain
they already run per track stem; (c) an effect block inside a pattern
body that switches effects mid-pattern.

**Decision.** (b), with the syntax `play ... with <fx> <args>, ...`
and `pattern <name> with ... { }`. Every backend already renders one
stem per track when any instrument has effects, and runs a list of
`(name, [float])` on it; `Track.effects` (pattern effects, then play
effects) is appended to the instrument's list, and a non-empty
`Track.effects` selects the per-track path like an instrument effect
does. The effect code, the delay/reverb length rounding and the MLIR
buffer growth are unchanged, so parity holds by construction. Effect
values go through the same `_effect_values` checks as `effect`. A
`with` pattern inlined by `use` gets a track of its own (see the
update below). The SoundFont renderer gives each
such track its own stem. On a `play`, `with` may come anywhere among
the options: effect arguments end at the next option word (`at`,
`transpose`, `repeat`, `@`), which an expression cannot start with
unless parenthesized, so the split is unambiguous. Parameters and
loop variables in effect arguments are replaced by expand.py like
any other expression. MIDI export leaves scoped effects out, as it
does `effect`: a controller such as CC74 is per channel, and a
channel carries every play of the instrument, so it would not stay
scoped.

**Why not (a).** A cloned instrument would split `duck` keys, volume
automation and MIDI channels, and every mixing feature that names an
instrument would need a rule for clones. **Why not (c).** Effects with
tails (delay, reverb) do not have a clean switch-off point inside one
stem; splitting a stem mid-pattern would need new backend code.

**Consequence.** Programs without `with` give the same SemanticResult
(empty `Track.effects`) and render bit-identically. A scoped play costs
one stem, as an instrument effect does.

**Update: `use` of a `with` pattern.** This was first a semantic
error, because a `use` merges notes into the outer track while scoped
effects run on a whole stem. It now splits: the exact template flatten
sends the used pattern's notes to a part keyed by (pattern, chain),
where the chain is its `with` effects followed by those of each
enclosing used `with` pattern; each part becomes one `Track` whose
`effects` are that chain, then the play's pattern and play effects.
Constraints were that every program valid before renders
byte-identically, and that track indices (which seed humanize) stay.
So part tracks are appended after all play tracks, in schedule order,
then first-use order within a play; play tracks keep indices
0..N-1, and a program without a scoped `use` has no parts, so its
result is unchanged (checked by rendering every example on the Python
and C++ backends before and after: identical md5). The float template
behind the legacy `note_events` view does not split, so
`note_events[pattern]` still lists every note. A tie may not cross a
part boundary (the two notes would be on different tracks). The
backends needed no change: a part is an ordinary track with a
non-empty chain. Trade-offs: an enclosing effect runs once per track,
so a nonlinear one (distortion) acts on each part alone rather than on
the sum, and a part is humanized as its own track index.

## ARCH-016 — Tempo ramps: linear in beats, exact integral in semantic, MIDI staircase

**Problem.** The tempo map of ARCH-011 had only step changes, so an
accelerando or a closing ritardando had to be faked with many small
`tempo ... at` lines. A ramp needs a time formula that every backend
shares, positions in bars and beats (notes, `play ... at`, sections,
automation, fades) that follow it, a MIDI form, and no change at all
for programs without ramps (C++ and MLIR 0 LSB, existing
renders bit-identical).

**Options.** For the curve: (a) tempo linear in beats; (b) tempo
linear in time; (c) seconds per beat linear in beats. For where the
math lives: (a) each backend integrates the ramp; (b) semantic resolves
every onset to seconds, as for step changes. For MIDI: (a) one tempo
event at the ramp start (wrong timing); (b) a staircase of tempo
events.

**Decision.** Curve (a), semantic (b), MIDI (b).

1. Syntax: `tempo A to B over N bars|beats [at <pos>]`,
   `tempo A to B from <pos> to <pos>`, and `accel` / `rit` (also
   `accelerando` / `ritardando`) `to B ...` with the same tails,
   starting from the tempo in force. In a `song` a ramp starts at the
   cursor and takes the `over` form only. `over N bars` is counted
   through the time-signature map from the start.
2. On a ramp of `L` beats from `p0` to `p1`, `bpm(b) = p0 + d x / L`
   with `d = p1 - p0`, `x = b - b0`. Since `dt/db = 60 / bpm(b)`,
   `t(b) = t0 + 60 L / d * ln(bpm(b) / p0)`, computed as
   `60 L / d * log1p(d x / (L p0))`; the inverse is
   `x = L p0 / d * expm1(d (t - t0) / (60 L))`. `p1 = p0` is stored as a
   plain step, so `d` is never 0 in the formula.
3. `TempoPoint` gains `ramp_to` and `ramp_end` (both None on a constant
   segment). A ramp is a ramp point at its start plus a constant point
   at its end. `_beat_to_sec`, `_span_sec`, `_sec_to_beat` and the new
   `_tempo_at` branch on `ramp_to`; the constant branch keeps the old
   expressions, and a program without ramps takes the old map-building
   path unchanged.
4. Strum delays and humanize shifts are seconds: inside a ramp they go
   through seconds and back (`_shift_beat`), outside it they keep the
   old `bpm / 60` product bit for bit.
5. Errors (with the line): overlapping ramps, a step strictly inside a
   ramp, `accel` not raising or `rit` not lowering the tempo in force,
   non-positive tempo or length, end not after start, and a
   `tempo A to B` whose `A` differs from a step at the same position.
   A step on a ramp's start or end is allowed.
6. MIDI: one FF51 per 1/16 note (PPQ / 4 ticks) across the ramp, each
   holding the step's average tempo `(beats) * 60 / (exact seconds)`,
   so step boundaries land on the exact ramp times and the file's
   length equals the render; only the microsecond rounding of FF51
   remains. Pitch-bend ticks of notes map seconds back through the
   ramp.

**Rationale.** Musicians write a ramp over bars, and tempo linear in
beats has a closed-form time and inverse, so it is exact and
deterministic with no numerical integration. Option (b) is the
DAW-automation view (it makes the ramp linear on a time ruler), but
its endpoints are in seconds that depend on the ramp itself, which is
awkward for a bar-based score. Option (c) is linear time per beat
(onsets a quadratic in beats), simple but it makes the tempo change
slowly at first and fast at the end of an accelerando, which sounds
uneven. Resolving in semantic keeps ARCH-011's single source of truth:
backends still read `start_sec`/`dur_sec` and round in Python
(ARCH-001), so C++ and MLIR need no generated-code change. The average
tempo per MIDI step keeps the exported file in sync with the audio
rather than drifting as a sampled instantaneous tempo would.

**Affected modules.** `ast_nodes.py`, `parser.py`, `semantic.py`,
`midi_export.py`. `reference.py`, `codegen.py`, `codegen_mlir.py` and
`sf2_render.py` are unchanged; they read the resolved seconds.

**Consequences.** Only linear-in-beats ramps exist; curved ramps are a
v3 candidate. A DAW reading the MIDI sees a 1/16-note staircase rather
than a smooth ramp (inaudible at that step size). The legacy
`note_events` view still uses the beat-0 tempo, as it did for step
changes. Measured on the test programs: C++ 0 LSB, MLIR 0 LSB. The
earlier 1 LSB MLIR gap was not ramp timing: the MLIR legacy
single-buffer driver (mono, no kit, no per-instrument effects) scaled
by `0.95 / peak` and rounded with `lround` in double, while
`reference.py` computes `x / peak * 0.95`, casts to float32 and
truncates. The driver now quantizes as the reference and the stem path
do, so every MLIR parity program and bundled example measures 0 LSB.
Tests: `tests/test_tempo_ramps.py`.

## ARCH-017 — Recorded tabla in the SoundFont renderer: CC-BY samples outside the repo, mixed into the kit's stem

**Problem.** General MIDI has no tabla, so `--renderer sf2` played the
kit's tabla strokes on congas, bongos and timbales (ARCH-013's GM map),
losing the kit `tune`, the bayan and the dayan's ring. A real-sounding
tabla needs recordings, but the repository ships no audio, the renders
must stay deterministic, and the synth backends (python/cpp/mlir) and
every program without tabla strokes must not change.

**Options.** For the sound: (a) a tabla SoundFont (none found under a
clear free license with all the bols); (b) a CC-BY recorded stroke set
played by Tune's own code; (c) better synthesis. For where the samples
enter: (a) a second synth fed by a generated .sf2; (b) numpy voices
added into the kit's stem after the synth renders it. For takes: (a)
one fixed take; (b) a seeded random take; (c) a fixed round robin.

**Decision.** Sound (b): the "Tabla strokes dataset" by S. Deolekar
(Zenodo, DOI 10.5281/zenodo.4327350, CC-BY-4.0), takes 01-12 of its 13
classes, downloaded by `setup.sh` (md5-checked, gitignored
`samples/tabla_deolekar/`, ATTRIBUTION.txt). Entry (b): `sf2_render`
leaves the seven tabla strokes out of the note schedule and adds the
voices from `src/tabla_samples.py` (`vel/127 * gain/max gain * 0.32`,
with vel the MIDI velocity the GM notes get, which tinysoundfont plays
linearly; 0.32 matches the GM hand drums' K-weighted loudness; panned
with tinysoundfont's exact CC10 law) into the same stem, so effects,
mixing, sends and the master chain apply unchanged. Takes (c), as
velocity layers: each class keeps one recording session at every tune
(the two sessions differ by 7-13 dB and in dayan tuning; the usable
session with the most takes, so the timbre does not jump with the
tune), drops clipped takes (Na and Di 06-12) and takes where another
200-400 Hz mode beats the ring by under 3 dB (Tin 1, 4, 10, 11, 12;
Dh 10), and orders the rest soft to hard by strike strength (RMS of
the first 10 ms plus RMS of the first 50 ms, both as z-scores;
spectral hardness measures disagree with loudness between sessions,
rank correlation -1.0 to +0.7). Velocity picks one of three
overlapping windows of three takes; hits round-robin inside the
window in time order, and a gain trim of at most 3 dB pulls each take
toward the pool's median level (K-weighted energy over the first
0.4 s, the window the level match uses; on the earlier 50 ms RMS,
Tin's soft band came out 2.0-2.2 dB loud at A3-A4, now every band is
within 0.15 dB of the hard band; the level is measured on the take as
it plays, unfaded and with its ring continued, so a file that stops
early does not read low). A `ka` hit chokes the bayan part of
earlier ringing `ge`, `dha` and `dhin` hits on the same instrument
below 0.8 x the dayan tune (Ka's own low band falls 20 dB in 57 ms; a
smooth gain from 1, so no click). The melodic GM presets get the SF2
default velocity-to-cutoff modulator that tinysoundfont lacks, as 16
velocity layers written into their instruments before loading (soft
notes darker: energy above 4 kHz at velocity 32, piano -2.8 to
-23.1 dB, guitar -6.5 to -25.0 dB, lead -8.8 to -28.0 dB vs velocity
127); drum-kit instruments are untouched. Same program, same output.

1. Mapping by spectra (energy bands, decay, peaks; SOUNDFONT.md 4.2):
   na = Na, tin = N (was Tin, whose 532-1052 Hz partials beat the
   ring in 9 of 12 takes), tun = Di (the dataset's Tu is a short 774 Hz
   stroke), ge = Ge, ka = Ka, dha = Da (Na rim + bayan), dhin = Dh
   (open ring + bayan).
2. Pitch: each take's own ring is measured (N, Di, Dh: the peak in
   270-320 Hz; Na, Da: the 600-900 Hz rim mode over 2.63, the ratio
   measured in both sessions) and the take is resampled by
   `tune / ring` in one band-limited FFT resample. Na and Da instead
   put the rim mode (their strongest partial) on the octave of the tune
   nearest it, so the loudest pitch heard is the written note. Tin used to ring at
   its 324-328 Hz mode on some takes (up to +105 cents). The ring drifts
   over a hit, so the built voice's ring (50-350 ms) is measured and the
   shift corrected once: every take of tin, tun, dhin and the na/dha
   rim now lands within 1.1 cents of the tune from A3 to A4 (tin was
   10 cents off at C4, -20 to +108 at A3; the na rim +21 cents).
3. Decay: every file stops mid-ring (13-44 dB below its peak), so the
   ring is first continued with decaying partials fitted to the last
   100 ms plus noise shaped like what the partials leave over, matched
   in level to the file's last 30 ms (`extend_tail`), after a 30 Hz
   high-pass removes recording rumble; with partials only, Ka's level
   stepped down 2.6-5.2 dB at the junction and Na's 1.5-3.5 dB, now
   both are within the measure's own scatter (Ka mean +0.6, Na -0.7
   dB). Above a 1 semitone shift the resample also scales the decay
   rate; `fix_decay` maps the envelope (not one fitted slope, which
   missed tin's two-stage decay) back to the take's as if shifted by
   1 semitone, then the voice is cut where it reaches -60 dB (before,
   A4 voices were cut 33-44 dB down and A3 voices rang 0.85 s past
   -60 dB). Fitted T20 of the hard band vs the recording: 0.92-1.07
   for all seven strokes at A3, C4, C#4, D4 and A4 (tin at A3 was
   0.77); vs the expected 1-semitone decay, 0.946-1.017. Tin's 1.06x
   mode is the dayan's (it scales with the ring in every open class)
   and is kept; a per-band decay mapping for it was tried and dropped
   (SOUNDFONT.md 4.2), a band-pass split was not built (one narrow
   enough to separate it rings as long as the mode), and an offline
   matrix-pencil pole split was built and dropped: the re-inserted mode
   decays as expected, but weaker modes beside it keep the voice's
   measured mode life unchanged (SOUNDFONT.md 5).
4. Mridangam: no recorded set is used. The sf2 renderer plays tha, nam,
   dheem and chapu with the kit's own synth voices (`reference.kit_voice`,
   same tune) at `MRIDANGAM_LEVEL` 0.37 (matched like the tabla level),
   since their GM notes (tom, timbale, agogo bell) are further off in
   spectrum and decay; thom keeps its GM floor tom: with no mridangam
   recording to compare against, a synthesized open bass stroke could
   not be shown closer to the real one (SOUNDFONT.md 4.3).
5. `TUNE_TABLA_SAMPLES=0` or `render_sf2(..., tabla_samples_on=False)`
   keeps the GM tabla notes; missing samples print one line and keep
   them. `TUNE_MRIDANGAM_SYNTH=0` or `mridangam_synth_on=False` keeps
   the GM mridangam notes.

**Consequences.** sf2 renders of programs with tabla or mridangam
strokes change (`examples/features/tabla.tune`,
`examples/songs/kangal_irandal_full.tune`; no example uses mridangam);
every other sf2 render and every synth-backend render is bit-identical
(all examples hashed on the four renderers before and after). The MIDI
export is unchanged. The layers come from one player, so soft and hard
takes differ less than a real dynamic range; the bands' loudness rises
with velocity in every class. Voices last up to about 3.1 s (the
continued ring, down to -60 dB), and the ring past each file's end is
a model. One session per class means a larger shift for the other
session's tuning (up to 1.5 semitones from A3 to A4), measured as no
larger than the spread between takes.
Mridangam stays synthetic. Tests:
`tests/test_tabla_samples.py`.

## ARCH-018 — Opt-in timbres: new waveform names, one formula in three backends

**Problem.** The six oscillators (sine, square, saw, triangle, pulse,
noise) sound thin as leads, pads and bass. Richer tones must not change
any existing render, must stay deterministic, and must render
identically on python, cpp and mlir.

**Options.** For the syntax: (a) new waveform names; (b) a new
instrument option (`timbre rich`) on top of a waveform; (c) layered
instruments in the program. For detune: (a) seeded random phases;
(b) fixed ratios and fixed start offsets. For the supersaw's aliasing:
(a) none; (b) polyBLEP per saw under `--bandlimit`, as for `saw`.

**Decision.** Syntax (a): `supersaw`, `warmpad`, `subbass` and `epiano`
are waveform names (ids 9-12 in both code generators), so the parser is
unchanged and a program opts in by naming one. Detune (b): each voice's
phase is frac(raw x ratio + offset), raw being the note's unwrapped
phase in cycles, so slide, vib and bend move all voices together and
no seed is needed. Aliasing (b): with `--bandlimit` each supersaw saw
subtracts `poly_blep(p, dt, idt)` with the note's dt; the others have
no steps. The formulas are written once per backend in the same
operation order (sin/cos/exp from libm, no fused multiply-add), so C++
and MLIR match Python to 0 LSB. `warmpad` without an `envelope` gets
0.3 s / 0.5 s in semantic analysis, so all backends see the same
envelope. Misspelt names get a difflib hint.

The same round adds a Nyquist guard to the kit: `kit_recipe` drops any
partial at or above 22050 Hz (the tabla's top partial is 12.6x `tune`,
so tunes from A6 up crossed it and folded back). The guard sits in the
one recipe function all backends share, so they stay identical; at the
tunes in use (C4, D4) no partial is dropped.

**Consequences.** Every .tune in the repo that names no timbre renders
the same bytes on python and cpp before and after (md5 over all
examples and song inputs). The three non-saw timbres are not
band-limited and a supersaw without `--bandlimit` aliases like `saw`.
The guard assumes the 44100 Hz render rate all backends use. MIDI and
`--renderer sf2` ignore the waveform, as before. Tests:
`tests/test_timbres.py` (parity per timbre and backend, semantic
errors, spectral checks, the guard).

**Addendum (stem-fitted timbres).** `flute` and `bowed` (ids 13, 14)
are fixed eight-harmonic stacks whose weights are fitted to the Demucs
stems of the Kangal Irandal replica (SOUNDFONT.md §4.4), the same
waveform-name route as above, so the parser and every existing program
are untouched; a `reed` stack was fitted too and dropped because it
lowered the replica's score at every level.

## ARCH-016b/c/d — Compile-time patterns, conditionals and loops: front-end expansion

**Problem.** Writers repeat a melodic shape at several pitches and
levels, and want small variations (an extra fill on the last pass, a
loop over a list of roots) without copying pattern bodies by hand. The
three backends must not change, and every existing program must render
the same bytes.

**Options.** (a) Teach the semantic pass, the C++ generator and the
MLIR generator about parameters, `if` and `for`; (b) expand them in the
front end, before semantic analysis, into the plain v2 syntax the
backends already handle.

**Decision.** (b). `src/expand.py` runs at the start of
`semantic.analyze()`. It instantiates `pattern name(params)` once per
distinct argument list (instance named like `riff(C4, 0.8)`, placed
where the template was; unused templates vanish), keeps only the chosen
branch of an `if`, and copies a `for` body once per value. Arguments are
substituted as AST nodes, so `1/3` stays the exact fraction. Conditions,
range bounds and loop lists must be compile-time constants (numbers,
pitches, top-level lets, parameters, loop variables). Limits: instances
nested at most 32 deep (catches recursion with changing arguments; a
call with the same arguments is the existing "pattern cycle" error), at
most 10000 values per loop, at most 200000 expanded statements. A
program that uses none of the constructs is returned unchanged (the
same object), so nothing downstream sees a difference.

**Consequences.** Codegen and MLIR consume the semantic result only, so
they are unchanged and parity holds by construction. All .tune files in
the repo render the same bytes on python and cpp before and after (md5).
Errors carry the source line of the construct. There are no runtime
variables: every decision is made at compile time. Tests:
`tests/test_compile_time.py` (parser, semantic errors, equivalence with
hand-expanded programs, cpp and mlir parity per feature).
