# Tune DSL

[![CI](https://github.com/Rmuk655/Tune-DSL/actions/workflows/ci.yml/badge.svg)](https://github.com/Rmuk655/Tune-DSL/actions/workflows/ci.yml)

A small domain-specific language for writing music as text and
compiling it to real audio. You declare a tempo, one or more
instruments, and named patterns of notes/chords/rests; the compiler
resolves everything at compile time and renders a finished `.wav` file
(or exports a Standard MIDI File). There is no runtime and no live
playback engine — a `.tune` program is a fixed, finite score.

```mermaid
flowchart LR
    S[source.tune] --> L[lexer] --> P[parser] --> A[AST] --> SE[semantic analysis]
    SE --> E[flattened note events]
    E --> R[Python/NumPy reference<br/>ground truth]
    E --> C[generated C++<br/>g++ -O3]
    E --> M[generated MLIR, standard dialects<br/>mlir-opt, mlir-translate, llc]
    E --> F[SoundFont renderer]
    E --> MI[MIDI export]
    R & C & M --> W[song.wav]
    F --> W
    C -. sample-level diff tests .- R
    M -. sample-level diff tests .- R
```

## Highlights

- **Three independently implemented synthesis backends**, numerically
  cross-checked against each other: a Python/NumPy reference
  implementation (ground truth), a generated-and-compiled C++ backend,
  and a generated-and-lowered MLIR backend built entirely on standard
  MLIR dialects (no custom "Tune dialect"). All three render the full
  language, v2 arrangement features included.
- 6 waveforms, 5 global audio effects, velocity, chord/strum/slide
  syntax, per-instrument envelope overrides.
  Effect limits: `lowpass`/`highpass` cutoff 10 to 20000 Hz, `distortion` drive above 0 up
  to 100, `tremolo` rate above 0 up to 100 Hz and depth above 0 up to 1, `delay` time and
  `reverb` decay from one sample up to 30 s (`MAX_EFFECT_TAIL_SEC`), delay feedback -1 to 1,
  reverb mix 0 to 1; write a negative argument in parentheses (`effect delay 0.3 (-0.5)`).
  Tempo is 1 to 2400 bpm (`tempo`, ramps and tempo changes), velocity (`@`) 0 to 10.
- **Song arrangement** (v2): tempo changes (`tempo 96 at bar 17`),
  time signatures, ties (`~`), triplets and other tuplets, a 27-piece
  `kit` (15 drum-kit pieces plus 12 tabla and mridangam strokes such as
  `dha`, `dhin`, `ge`, `thom`, pitched with `kit tune D4`) with `hit`
  statements, per-instrument `gain`/`pan`/GM
  `program`, per-instrument effects (`effect ... on bass`), `reverb`,
  stereo output, pattern reuse at a new pitch (`use riff transpose 5`),
  scheduled plays (`play ... at bar 9 repeat 4`) and `section`/`song`
  blocks. [examples/songs/kangal_irandal_full.tune](examples/songs/kangal_irandal_full.tune)
  is a full multi-track arrangement.
- **Expressive playing**: per-note or per-instrument vibrato (`vib 5.5 0.3`),
  pitch-bend curves for gamakas (`bend [0:-1, 0.3:0]`) and seeded
  `humanize` timing and velocity, matched across all backends and MIDI.
- **Mixing and mastering**: per-instrument parametric EQ (`eq peak 250 gain -2 on bass`),
  compressors, sidechain ducking from the kick (`duck from drums kick on bass`) and a
  `master pop` / `master default` bus with glue compression, stereo width, a BS.1770
  loudness target and a true-peak-aware lookahead limiter, bit-exact on the C++ and MLIR backends.
- **Automation and send buses**: volume curves and fades per instrument or on the master
  (`automate volume [bar 1: -18 dB, bar 5: 0 dB] on pad`, `fade out 4 bars`), shared
  reverb/delay buses fed by sends (`bus room = reverb 2.0 1.0`, `send pad to room -9 dB`),
  and a `master loud` preset with soft saturation and optional 3-band multiband compression.
- **Tempo ramps**: accelerando and ritardando (`accel to 132 over 2 bars at bar 3`,
  `rit to 70 over 2 bars`, `tempo 132 to 70 from bar 7 to bar 9`), timed by the exact
  integral of a tempo that changes evenly per beat, identical on every backend and
  exported to MIDI as a 1/16-note tempo staircase.
- **SoundFont rendering** (`--renderer sf2`) for realistic General MIDI
  instrument sounds, using FluidR3_GM when installed. Tabla strokes play
  recorded samples (the Deolekar tabla strokes dataset, CC-BY-4.0,
  pitch-shifted to the kit's `tune`) when `setup.sh` has downloaded them.
- **Audio transcription**: `transcribe_audio.py` turns a recording
  (WAV/MP3/FLAC) into a `.tune` file with melody, bass and chord tracks
  (polyphonic note detection, beat tracking); `eval_transcription.py`
  scores it with note-level F1 against known scores.
  `--stems` first splits the mix with Demucs and adds a drum-kit part.
- A companion **chord-sheet** mini-format (`.guitar`, `.bass`,
  `.keyboard`, ...) for turning a chord progression worked out by ear
  into a real, compiled, multi-instrument arrangement.
- **MIDI export** for taking a program's notes into a DAW.
- A **Flask web GUI** that runs the exact same compiler pipeline as the
  command line.
- A `pytest` suite of 1,000 test functions (1,750 cases passed in the latest
  full run), including sample-level numeric diffs between backends.

This is a personal/hackathon project (not a graded team project). See
[docs/ProjectMgmt/01_INTRODUCTION.md](docs/ProjectMgmt/01_INTRODUCTION.md)
for the fuller motivation.

## Setup

Ubuntu/WSL (needs sudo): `bash setup.sh` installs g++ and, if your apt sources have them, the optional `llvm-21` and `mlir-21-tools` for the MLIR backend (`MLIR_TOOLS=0 bash setup.sh` skips those). It creates `.venv`, installs `requirements-dev.txt` (numpy, flask, mido, matplotlib, pytest) and runs the test suite; MLIR tests are skipped when the tools are absent. Then `source .venv/bin/activate`.

Optional extras:

- SoundFont renderer: `pip install -r requirements-sf2.txt` then `pip install --no-deps tinysoundfont==0.3.7`; `setup.sh` downloads the default GeneralUser GS soundfont (S. Christian Collins) into `soundfonts/` (`SOUNDFONT=0` skips it; `TUNE_SOUNDFONT=path` overrides; FluidR3_GM, then TimGM6mb, are the fallbacks). It also downloads recorded tabla strokes (S. Deolekar, "Tabla strokes dataset", Zenodo, DOI 10.5281/zenodo.4327350, CC-BY-4.0) into `samples/tabla_deolekar/` for the sf2 renderer (`TABLA_SAMPLES=0` skips them; `TUNE_TABLA_SAMPLES=0` turns them off at render time).
- Transcription: `pip install -r requirements-transcribe.txt` then `pip install --no-deps basic-pitch==0.4.0` (about 230 MB); `ffmpeg` on PATH also reads MP3.

## Quickstart

Needs Python 3.11 or newer.

```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt        # numpy + flask (core and web GUI)
# for the test suite: pip install -r requirements-dev.txt

python3 tune.py examples/melody.tune
# wrote examples/melody.wav (1.64s, tempo 110 bpm)
```

```tune
tempo 110
instrument lead = sine
pattern melody {
  note C4 : 1/4
  note D4 : 1/4
  note E4 : 1/2
}
play lead melody
```

```bash
python3 tune.py examples/songs/kangal_irandal_full.tune --renderer sf2   # SoundFont instruments
python3 tune.py examples/songs/kangal_irandal_full.tune --export-midi song.mid  # for a DAW
python3 transcribe_audio.py recording.mp3 -o recording.tune             # audio -> .tune
```

See [docs/language/02_LANGUAGE_TUTORIAL.md](docs/language/02_LANGUAGE_TUTORIAL.md)
to start writing songs, or
[docs/development/BUILD.md](docs/development/BUILD.md) for the full
setup (including the optional C++/MLIR toolchains).

## Documentation map

| Doc | What's in it |
|---|---|
| [docs/ProjectMgmt/01_INTRODUCTION.md](docs/ProjectMgmt/01_INTRODUCTION.md) | Motivation, objectives, scope, known limitations |
| [docs/ProjectMgmt/09_CONCLUSIONS_LESSONS_LEARNED.md](docs/ProjectMgmt/09_CONCLUSIONS_LESSONS_LEARNED.md) | What building three independent audio backends actually taught |
| [docs/ProjectMgmt/12_PROJECT_FAQ.md](docs/ProjectMgmt/12_PROJECT_FAQ.md) | Design defense / demo script / anticipated questions |
| [docs/language/00_WHITEPAPER.md](docs/language/00_WHITEPAPER.md) | Why a music DSL, why these design choices |
| [docs/language/02_LANGUAGE_TUTORIAL.md](docs/language/02_LANGUAGE_TUTORIAL.md) | Learn Tune by writing songs, example by example |
| [docs/language/03_LANGUAGE_REFERENCE_MANUAL.md](docs/language/03_LANGUAGE_REFERENCE_MANUAL.md) | The normative grammar and semantics |
| [docs/language/05_LANGUAGE_EVOLUTION.md](docs/language/05_LANGUAGE_EVOLUTION.md) | v1 scope freeze, the v2 arrangement extensions, what's still out |
| [docs/tooling/TRANSCRIPTION.md](docs/tooling/TRANSCRIPTION.md) | Audio-to-`.tune` transcription, its accuracy gates and measured F1 |
| [docs/architecture/SOUNDFONT.md](docs/architecture/SOUNDFONT.md) | The SoundFont renderer and soundfont lookup |
| [docs/architecture/06_COMPILER_ARCHITECTURE.md](docs/architecture/06_COMPILER_ARCHITECTURE.md) | Pipeline stages, module map, the three backends |
| [docs/architecture/DECISIONS.md](docs/architecture/DECISIONS.md) | Architecture Decision Records — the *why* behind non-obvious code |
| [docs/architecture/INTERFACES.md](docs/architecture/INTERFACES.md) | The data shapes that cross module boundaries (`Token`, AST nodes, `SemanticResult`, `NoteEvent`) |
| [docs/development/BUILD.md](docs/development/BUILD.md) | Install, build, run, per-backend requirements |
| [docs/development/DEPENDENCIES.md](docs/development/DEPENDENCIES.md) | Every dependency and why it's needed |
| [docs/testing/TEST_MATRIX.md](docs/testing/TEST_MATRIX.md) | What the 645-function test suite actually covers, file by file |
| [docs/testing/KNOWN_BUGS.md](docs/testing/KNOWN_BUGS.md) | Known, by-design limitations (there are no open defects at time of writing) |

## Project layout

```
TuneDSL/
├── tune.py                  # CLI: compile a .tune file to .wav / .mid
├── chordsheet_cli.py         # CLI: chord-sheet file(s) -> audio
├── play_my_song.py            # standalone example script
├── transcribe_audio.py        # CLI: recording -> .tune
├── eval_transcription.py      # transcription accuracy (note F1)
├── src/
│   ├── lexer.py  ast_nodes.py  parser.py  pitch.py  semantic.py
│   ├── reference.py                # backend 1: Python/NumPy (ground truth)
│   ├── codegen.py                   # backend 2: generates + compiles C++
│   ├── codegen_mlir.py               # backend 3: generates + lowers MLIR
│   ├── midi_export.py  sf2_render.py
│   ├── audio_io.py  audio_transcribe.py  transcribe_poly.py  transcribe_eval.py
│   └── chord_theory.py  chordsheet.py
├── gui/            # Flask web GUI over the same src/ pipeline
├── examples/       # sample .tune programs and chord sheets
│   ├── songs/      # full arrangements
│   ├── features/   # one demo per v2 feature
│   └── eval/       # transcription test scores
├── mlir_test/      # standalone MLIR prototypes, verified before embedding
└── tests/          # pytest suite (815 test functions, one file per module)
```
