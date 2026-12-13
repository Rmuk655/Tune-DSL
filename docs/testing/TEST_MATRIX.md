# Test Matrix

729 test functions across 41 files (1235 collected test cases once
parametrized tests are expanded). Run of 2026-12-13 in WSL with
`venv/bin/python -m pytest -q`:

```text
1228 passed, 7 skipped
```

(seven skips: four slow fuzz soaks, which run with `TUNE_SLOW=1`, and
three torch-vs-numpy Deep Salience checks, because the WSL venv has no
torch. That environment had `g++`, the MLIR toolchain, the optional
SoundFont extras and the optional transcription extras installed. On a
machine without them, the gated tests skip; see "Skip conditions" below.
An older run, before the v2 language, gave `232 passed, 19 skipped`.)

Every file a test writes (WAV, MIDI, generated C++/MLIR, executables)
goes under pytest's `tmp_path` / `tmp_path_factory`, never a fixed path,
so several pytest runs can share one checkout at the same time. The fuzz
harness in `test_fuzz_backends.py` makes its scratch directories under the
test's `tmp_path` too; only when run as a script does it use the system
temp directory.

## Coverage by file

| Test file | Tests | Covers | Notable coverage |
|---|---:|---|---|
| `test_pitch.py` | 12 | `src/pitch.py` | A4=440 exactly; octave doubling; sharp/flat enharmonic equivalence; the B3→C4 octave boundary; invalid pitch class raises |
| `test_lexer.py` | 16 | `src/lexer.py` | Pitch-vs-identifier disambiguation; sharp/flat pitch tokens; float literals; comments ignored; line/col tracking; unexpected-character error |
| `test_parser.py` | 29 | `src/parser.py` | Every statement type; operator precedence (`*`/`/` over `+`/`-`); unary minus; nested `repeat`; blank lines and comments ignored between statements; missing-newline error |
| `test_semantic.py` | 42 (50 cases) | `src/semantic.py` | Tempo default/override; instrument/waveform validation; undeclared-instrument/pattern errors on `play`; note timing accumulation; chord events sharing a start beat; `repeat` unrolling (incl. nested); `let` resolution; undefined-`let` and division-by-zero errors; tempo limits (1 to 2400 bpm, ramps included) and velocity limit (10) rejected outside, accepted at the ends |
| `test_reference.py` | 29 | `src/reference.py` | Render length matches duration; rest silence regions; output never clips; sine frequency verified via FFT; square-wave bimodality; click-avoiding envelope; all waveform shapes; unknown-waveform error; WAV header correctness and out-of-range clipping; multi-`play` mixing; pulse's 25% duty cycle; noise's determinism and boundedness |
| `test_codegen.py` | 14 (53 cases) | `src/codegen.py` | Generated C++ is well-formed (exact embedded frequencies, every template slot filled) and compiles without warnings; rests emit no event but keep the buffer length; a program with no events gives an empty WAV, as the reference does; Python-style rounding (not naive multiply) for sample counts; shared-buffer vs per-track choice follows `render_tracks`; printed duration includes the delay tail; **numeric match against `reference.py`, tolerance 0 LSB (bit for bit)** for a single note, an arpeggio, a chord, every waveform (incl. noise's bit-exact hash), velocity, each of the 5 effects and their chains, a multi-instrument song, a square edge built without `-ffast-math`, and every bundled example (`examples/*.tune`, `examples/features`, `examples/eval`, `examples/songs`); vectorization status of the note loop |
| `test_arrangement.py` | 45 (50 cases) | `src/semantic.py`, `src/reference.py` (v2) | Tempo map, time signatures, ties, tuplets (exact Fraction starts), `use`/transpose and cycle errors, play placement, sections/song, gain/pan/program, drum kit voices (kick FFT peak, hihat centroid), per-instrument effects and reverb, the multi-track stereo renderer; several plays (section) or items (song) on one line; separate numerator/denominator time-signature errors |
| `test_arrangement_backends.py` | 6 (17 cases) | `src/codegen.py`, `src/codegen_mlir.py` (v2) | C++/MLIR parity with the Python reference on tempo map, ties, tuplets, transpose, sections/song and gain; the formerly rejected `kit`, `pan`, track effects and reverb now render on C++ and MLIR at 0 LSB; the CLI renders `kit` and `pan` with `--backend cpp` |
| `test_contract_v2.py` | 12 | `src/semantic.py` | NoteEvent/SemanticResult v2 fields; `tracks` always filled; helper functions; legacy fields keep their exact contents |
| `test_codegen_mlir.py` | 15 (28 cases) | `src/codegen_mlir.py` | Generated MLIR is a genuine shared function library (no duplicated per-event waveform math); all 6 waveforms and all 5 effects covered; rests produce no synth call; output is valid MLIR and compiles through the real toolchain; **numeric match against `reference.py`, 0 LSB** per waveform, per effect, and for a full stress-test song; missing-tool error reported cleanly |
| `test_cpp_v2_parity.py` | 5 (49 cases) | `src/codegen.py` | C++ vs Python sample by sample, tolerance 0 LSB: `slide`, `envelope`, every one of the 15 kit pieces, pan/stereo, all per-instrument effect types plus reverb, global reverb; kit table matches the reference; a feature program compiles without warnings; kangal renders in stereo |
| `test_mlir_v2_parity.py` | 13 (63 cases) | `src/codegen_mlir.py` (stem path) | MLIR vs Python, tolerance 0 LSB, lengths and channel counts exact: formerly rejected features generate; legacy programs keep the single-buffer entry point; `slide` per waveform, `envelope`, slide/envelope in stereo stems, every kit piece (and a kit tail past the song end), pan, each per-instrument effect and a stereo effect chain, master reverb, master effects per channel in stereo, the bundled example programs |
| `test_indian_kit.py` | 17 (55 cases) | `src/indian_kit.py`, `src/semantic.py`, `src/parser.py`, `src/reference.py`, `src/codegen.py`, `src/codegen_mlir.py`, `src/midi_export.py` | The 12 tabla/mridangam strokes: each renders and is deterministic; dayan strokes peak at the `tune` pitch (default C#4, D4, A3, within 1%); `chapu` rings on the 3rd harmonic; `ge` glides up to 1.2x the bass head, `thom` glides down; `dha` = `na` + `ge`; an octave of `tune` doubles the pitch and leaves `kick` unchanged; `tune` sets `drum_tune` only on tuned pieces; unknown stroke and `tune` errors with line numbers; GM notes in the exported MIDI; C++ and MLIR parity 0 LSB per stroke and for a three-kit stereo program; one MLIR function per (stroke, tune) |
| `test_expressive.py` | 26 (76 cases) | `src/parser.py`, `src/semantic.py`, all backends (ARCH-012) | `vib`, `bend` and `humanize` parsing; parse and semantic errors with line numbers; feature detection; instrument vibrato defaults and per-note overrides; measured frequency of constant and linear bends and of vibrato rate, depth and delay; phase continuity; humanize hash values, determinism, bounds, order and per-instrument override; C++ parity (and no `-Wall -Wextra` warnings) and MLIR parity at 0 LSB on seven expressive programs; MLIR emits the modulation functions only when used; MIDI pitch-wheel events and RPN bend range; SoundFont bend schedule and render; legacy examples have no expressive events and unchanged MIDI |
| `test_mixing.py` | 23 (57 cases) | `src/mixing.py`, `src/parser.py`, `src/semantic.py`, `src/reference.py`, `src/codegen.py`, `src/codegen_mlir.py` (ARCH-014) | `eq`/`compress`/`duck`/`master` parsing, presets and option overrides; parse and semantic errors with hints; biquad responses against the RBJ design and on a sine; the `lfilter` fast path equal bit for bit to the loop; compressor static curve (hard and soft knee, makeup), duck depth cap; limiter sample and true-peak ceiling, no start overshoot; master renders (three programs and `mixing.tune`) under the ceiling on a 4x and an ideal FFT 8x true-peak meter; BS.1770 loudness on EBU Tech 3341 sines and both gates; width keeps the mono sum; master render lands near its loudness target; C++ and MLIR parity 0 LSB on four mixing programs |
| `test_automation.py` | 19 (48 cases) | `src/mixing.py`, `src/parser.py`, `src/semantic.py`, `src/reference.py`, `src/codegen.py`, `src/codegen_mlir.py`, `src/sf2_render.py` (ARCH-015) | `automate`/`fade`/`bus`/`send` and `master ... drive`/`multiband` parsing; parse and semantic errors (time order, overlap, level and drive ranges, undeclared bus or instrument, duplicate send, bus without sends, bus named like an instrument); resolved fields and positions in bars, beats and seconds; dB ramps and linear ramps to silence; fade in and fade out (with a reverb bus tail); pre and post sends; a bus delay returns echoes only; Linkwitz-Riley crossover -6 dB at the split and a flat band sum; multiband flat on an impulse; saturation curve; `master loud` louder than `pop` with a lower crest factor, under the true-peak ceiling; drive 0 and multiband 0 equal to `pop` bit for bit; C++ and MLIR parity 0 LSB on five automation, bus and loud-master programs |
| `test_tempo_ramps.py` | 28 (43 cases) | `src/parser.py`, `src/semantic.py`, `src/midi_export.py`, `src/reference.py`, `src/codegen.py`, `src/codegen_mlir.py` (ARCH-016) | `tempo A to B over/from-to`, `accel`/`rit` (and long names) parsing, song ramps at the cursor, a section named `accel`; parse errors and semantic errors with line numbers (overlapping ramps, a step inside a ramp, accel down / rit up, zero length, end before start, non-positive tempo, two tempos at one position); onsets, durations and total length against the analytic integral (rel 1e-13); instantaneous tempo and the seconds-to-beat inverse; equal ends = a step; step-only maps unchanged; `over N bars` across a time signature change; ties, strum spacing in seconds, humanize shifts in seconds, automation and fades inside a ramp; MIDI 1/16-note tempo staircase whose step boundaries land on the exact ramp times; C++ and MLIR parity 0 LSB |
| `test_tabla_samples.py` | 39 (100 cases) | `src/tabla_samples.py`, `src/sf2_render.py` | Recorded tabla strokes: every tabla stroke mapped to dataset classes, mridangam strokes not sampled; FFT pitch shift moves a sine by the ratio (1 %); trim, 16-bit WAV reading, `TUNE_TABLA_SAMPLES=0`; with the samples: every stroke builds a voice, the sample's spectral peak follows the kit `tune` within 2 %, medoid take order and voices deterministic, round robin cycles takes; through `render_sf2`: missing samples fall back to the GM render with a one-line note, sampled renders deterministic and switchable, non-tabla programs unchanged |
| `test_midi_export.py` | 26 | `src/midi_export.py` | Frequency→MIDI-note conversion round-trips every pitch; tempo meta-event matches source; note timing/pitch/velocity mapping; chords produce simultaneous note-ons; rests produce no note events; one track per `play`; DCE-eliminated notes correctly absent from the export; a program with zero `play`s still produces a valid file; `repeat`-unrolled notes all present; v2: program changes, CC7/CC10, drums on channel 9, tempo map and time-signature events, track names; `MidiExportError` for a tempo below about 3.58 bpm, a time-signature numerator over 255, and two kits with different programs |
| `test_sf2_render.py` | 22 | `src/sf2_render.py` | SoundFont renderer: C4 fundamental within 3 Hz, kick energy below 150 Hz, stereo shape, default soundfont lookup order (`$TUNE_SOUNDFONT`, then GeneralUser GS, then FluidR3_GM, then TimGM6mb) and a missing `$TUNE_SOUNDFONT` reported; GeneralUser GS plays all 128 GM programs and the GS kits (skips when not downloaded); missing-soundfont and missing-dependency errors; channel-layout errors (16 melodic instruments, two kits with different programs) raised as `Sf2RenderError` |
| `test_chord_theory.py` | 19 | `src/chord_theory.py` | Major/minor/dominant-7th/major-7th/minor-7th/sus/dim/aug/power chords; sharp and flat root spellings; slash chords; minor-seventh not confused with bare minor; invalid chord symbol raises |
| `test_chordsheet.py` | 20 | `src/chordsheet.py` | Progression parsing incl. `tempo`/`beats_per_chord` directives, explicit beat overrides, bar repeats, comments/blank lines; conversion produces parseable Tune source; unknown-instrument and bad-chord-symbol errors; every instrument preset produces valid Tune output; `.bass` plays root only, not the full chord |
| `test_chordsheet_cli.py` | 9 | `chordsheet_cli.py` | Single- and multi-instrument compilation; `--to-tune` mode; unrecognized-extension and bad-chord-symbol errors; missing-file error; conflicting-tempo warning (compiles anyway); MIDI export alongside WAV |
| `test_cli.py` | 16 | `tune.py` | End-to-end compile to WAV; missing-file and syntax-error handling; default output filename derivation; both the C++ and MLIR backends end to end (incl. effects and non-default waveforms on MLIR); MIDI export; `--renderer sf2`, `--soundfont`, `--stereo` (also on the C++ and MLIR backends); `--renderer sf2` with `--backend cpp` exits 1 pointing at `--backend python`; an unwritable MIDI tempo exits 1 without a traceback |
| `test_audio_compare.py` | 6 | `src/audio_compare.py` | Metrics between two WAVs, report rendering, error cases |
| `test_audio_io.py` | 12 (15 cases) | `src/audio_io.py` | 32-bit float and 24-bit WAV loading equal to the int16 source within 1e-3; WAVE_FORMAT_EXTENSIBLE; `load_audio` |
| `test_audio_transcribe.py` | 16 | `src/audio_transcribe.py` | Legacy monophonic transcription API and output shapes; beat-tracked tempo (no 240 bpm clamp) |
| `test_transcribe_poly.py` | 19 (21 cases) | `src/transcribe_poly.py` | Polyphonic pipeline: CQT fallback, tempo-octave correction, grid quantization, triplet choice, voice split, emitted `.tune` compiles |
| `test_transcribe_eval.py` | 11 | `src/transcribe_eval.py` | Note matching and precision/recall/F1 on hand-made lists; cross-check against `mir_eval` when installed; tempo error |
| `test_stems.py` | 19 | `src/stems.py`, `transcribe_audio.py` | Demucs discovery order (`TUNE_DEMUCS_PYTHON`, python on PATH, `python.exe` through WSL interop, clear error when none), runner cache, 44.1 kHz stereo input prep, stem cache by file hash and one run for several files, stem-folder lookup; `--stems`, `--stems-dir`, `--vocals-as-melody` flags and their errors, end to end on synthetic stems; one real Demucs separation (skips when Demucs is not available) |
| `test_transcribe_drums.py` | 15 | `src/transcribe_poly.py` (drums, stems), `src/transcribe_eval.py` | Drum-hit F1 on synthetic kit renders (synth 0.75 and sf2 0.65 gates, measured 0.84 and 0.77), class scoring, grid quantization of hits; `transcribe_stems` on synthetic stems: drum part, gains, quiet stems skipped, emitted `kit` part compiles in v2 and legacy syntax; percussive share of kit vs pitched audio, and the fallback that finds a kit Demucs left in "other" |
| `test_transcribe_voicing.py` | 11 | `src/transcribe_poly.py` (voice split, tempo) | Lead path keeps the lead over louder upper partials, skips notes under a held lead and avoids octave excursions; skyline still used when the path is off; sub-octave chord echoes dropped; tempo tracker check swaps an untrackable tempo candidate and keeps a trackable one; a 100 to 80 bpm click track |
| `test_transcribe_grid.py` | 8 | `src/transcribe_poly.py` (beat grid, mono merge, drums) | Steady-tempo check on a short clip and on a clip with a tempo change; the constant grid takes the middle of tied tempos; mono merge joins tremolo pulses only; a kick on a snare body is dropped; the kick onset moves to the click; quiet hihats use the lower threshold; CQT notes above the cap are dropped |
| `test_transcribe_mono.py` | 11 | `src/transcribe_poly.py` (mono method), `src/audio_transcribe.py` | Low-pass helper; `min_hz` limits the period search; on a mix the mono method reads the bass and the lead from two bands (F1 0.9 or more each, no zero-length ghost at a note change) and a lone melody is left alone; on stems each stem is read on its own; CQT drops 7th/8th-harmonic ghosts, keeps a weak fundamental with a strong 3rd harmonic and still rejects subharmonics |
| `test_transcribe_salience.py` | 28 (32 cases) | `src/melody_salience.py`, `src/transcribe_poly.py` | Deep Salience melody: HCQT shape, range, resampling and folded bands; convolution, chunked and folded forward passes against plain NumPy; weight layout; torch and NumPy forward passes agree (tones and one eval song) and TF32 stays off; salience memo; f0 decoding (ridge, voicing, one-frame jumps, range) and note segmentation; melody split and lead-path steering; unknown model error and the fallback when the weights are missing (weight and torch cases skip without them) |
| `test_transcribe_tempo_octave.py` | 11 (14 cases) | `src/transcribe_poly.py` (tempo, mono onsets) | Half-time choice: an unsubdivided pulse with weak alternate beats is halved, accented, even or subdivided pulses are not, a half below the range is not taken, a riff and accented quarters at 120 bpm keep their tempo; the mono onset refinement moves a late onset back to the envelope peak, never forward or far, and soft attacks are not late |
| `test_transcribe_upper.py` | 10 | `src/transcribe_poly.py` (upper-band lead) | FFT high-pass; lead-only candidates through `upper_band_candidates`, `quantize` (no triplet votes, merge clears the flag), `split_voices` and `upper_split` (adds the missing lead note, skips a low lead and the switch); onset-only basic-pitch decode; salience level scaling and rank weight |
| `test_integration_v2.py` | 7 | all v2 parts | One song with every v2 feature through the synth, SoundFont, MIDI writer and transcriber; the C++ backend renders it in stereo (peak 0.95); transcriber ghost filter and bass pick |
| `test_examples.py` | 11 (64 cases) | `examples/**/*.tune`, `draft.tune` | Every example compiles and renders on the Python backend; every one also renders on the C++ backend (parity in `test_codegen.py`); the `drums` (mono) and `mix_pan_fx` (stereo) demos render with the right channel count on C++; feature demos use their feature; Kangal Irandal full arrangement: melody-slot disclaimer, slot notes equal the old `lead_3`, structure, stereo synth render length and peak, MIDI programs and drum channel, SoundFont render. The MIDI file has one `MTrk` per scheduled play (30 for this song: 6 instruments, drums split over 10 plays, pad over 5), not one per instrument; this keeps the legacy one-track-per-`play` layout (see `docs/architecture/SOUNDFONT.md` §3) |
| `test_gui.py` | 18 | `gui/app.py` | Index page loads; examples endpoint lists bundled `.tune` files; compile endpoint on all three backends; lex/parse/semantic error reporting as JSON; no-`play` warning; DCE stats surfaced; MIDI export endpoint and its error handling; unknown-backend fallback |
| `test_fuzz_backends.py` | 14 (58 cases) | all stages, `src/reference.py`, `src/codegen.py`, `src/codegen_mlir.py` | Seeded differential fuzz: random valid programs (every v2 feature) rendered by all three backends at 0 LSB and with bit-identical float64 output before the normalize; extreme but valid values (octaves 0 and 8, velocity 0 and above 1, tempos up to 2400, notes shorter than one sample, every effect argument at both ends of its range) at 0 LSB, as generated programs and seven hand-picked ones; long songs (60 to 240 bars) with tempo ramps over many bars at 0 LSB; front-end mutation fuzz (lexer, parser and semantic either accept or raise their own error); out-of-range effect arguments rejected with the parameter named, limits accepted; a negative effect argument without parentheses gets a hint; soak runs with more seeds behind `TUNE_SLOW=1` |

## Cross-backend numeric verification

The single most load-bearing pattern in the suite, given the project's
own design goal (see
[../ProjectMgmt/09_CONCLUSIONS_LESSONS_LEARNED.md §9.1](../ProjectMgmt/09_CONCLUSIONS_LESSONS_LEARNED.md#91-what-went-well)):
`test_codegen.py` and `test_codegen_mlir.py` each render the same
`SemanticResult` on their respective backend and on `reference.py`,
then assert the resulting sample arrays are numerically close — per
individual waveform, per individual effect, and for a full
multi-instrument song. `test_cpp_v2_parity.py` and
`test_mlir_v2_parity.py` do the same for `slide`, `envelope`, `kit`,
pan/stereo, per-instrument effects and reverb, and `test_indian_kit.py`
for the tuned tabla and mridangam strokes. This is what makes "the fast backend sounds
right" a CI assertion instead of a listening exercise.

## Skip conditions

| Condition | Tests affected |
|---|---|
| `g++` not on `PATH` | Would skip C++-backend tests, including `test_cpp_v2_parity.py` and the per-example C++ cases in `test_examples.py` (none were skipped in the verified run above, since `g++` was present) |
| `mlir-opt-21`/`mlir-translate-21`/`llc-21`/`gcc` not all on `PATH` | All MLIR-backend tests in `test_codegen_mlir.py` and `test_mlir_v2_parity.py`, plus the MLIR-backend cases in `test_cli.py`, `test_gui.py` and `test_arrangement_backends.py` (19 tests in the older run) |
| `tinysoundfont` or a default soundfont missing (`requirements-sf2.txt`) | SoundFont tests in `test_sf2_render.py`, `test_cli.py`, `test_integration_v2.py` and `test_examples.py` |
| `soundfonts/GeneralUser-GS.sf2` not downloaded (`setup.sh`) | Only `test_generaluser_gs_plays_every_gm_program_and_the_drum_kits` in `test_sf2_render.py`; the other SoundFont tests fall back to FluidR3_GM or TimGM6mb |
| `g++` / MLIR toolchain missing | Also the C++ and MLIR parity cases in `test_indian_kit.py` |
| `samples/tabla_deolekar/` not downloaded (`setup.sh`) | The dataset cases in `test_tabla_samples.py` (the signal-helper and fallback cases still run) |
| `basic-pitch` (and the other `requirements-transcribe.txt` extras) missing | basic-pitch cases in `test_transcribe_poly.py` and `test_integration_v2.py`; `mir_eval` cross-check in `test_transcribe_eval.py` |

All these conditions are detected and reported as a clean `pytest` skip with
a stated reason (e.g. `"mlir-opt-21/mlir-translate-21/llc-21/gcc not
all available on this machine"`), not a failure — a machine without
a toolchain or an optional extra still gets a fully-passing run for
everything that it does not gate.

## What isn't covered by an automated test

- **Perceptual/listening quality** — the suite verifies numerical
  correctness (matches the reference backend, correct shapes/lengths,
  correct header bytes) but has no notion of "sounds good," which is
  out of scope for an automated test by nature.
- **The bundled `venv/`'s portability** to a machine other than the one
  it was built for — see
  [DEPENDENCIES.md](../development/DEPENDENCIES.md) for building a
  fresh one instead.
