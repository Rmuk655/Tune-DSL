# Building and Running Tune DSL

## Canonical platform

Pure Python 3.11 or newer (the Python backend calls `math.exp2`, new
in 3.11; developed/tested at 3.12) plus NumPy for the core
compiler and Python backend — this runs on Linux, macOS, or Windows
with no OS-specific steps. The optional C++ and MLIR backends need
their respective external toolchains (§3 below) and are most easily
set up on Linux (the project's own bundled `venv/` targets Linux
x86_64/Python 3.12).

## 1. Core setup (always required)

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt      # numpy (+ flask for the web GUI)
```

This alone is enough for `--backend python` (the default), the
chord-sheet CLI, and MIDI export.

## 2. Optional: web GUI

```bash
pip install flask
python3 gui/app.py
# open http://127.0.0.1:5000
```

## 3. Optional: C++ backend

Needs `g++` on `PATH` (any recent GCC with C++17 support). No pip
package required — `codegen.py` shells out to `g++` directly.

```bash
sudo apt install g++          # Debian/Ubuntu
# or: xcode-select --install  # macOS
```

```bash
python3 tune.py examples/melody.tune --backend cpp
```

`tune.py` compiles the generated file with `g++ -O3 -march=native
-ffast-math -flto -funroll-loops`. `-ffast-math` only lets glibc's SIMD
`sin` vectorize the sine note loop; the generated source turns the
unsafe-math rewrites off for every loop, so the WAV matches the Python
backend sample for sample with or without the flag. To see what
vectorizes: `g++ -O3 -march=native -ffast-math -fopt-info-vec-optimized
-c song.cpp`.

If `g++` isn't found on `PATH`, `tune.py` reports this clearly rather
than failing with a raw `subprocess` error.

## 4. Optional: MLIR backend

Needs the LLVM/MLIR 21 command-line tools, specifically
`mlir-opt-21`, `mlir-translate-21`, and `llc-21`, plus `gcc` for the
final link step:

```bash
sudo apt install llvm-21 mlir-21-tools    # exact package names vary by distro/release
```

```bash
python3 tune.py examples/melody.tune --backend mlir
```

Any missing tool is detected and reported by name, rather than the
pipeline failing partway through with an opaque `subprocess` error.
This is the one dependency where the exact major version matters —
`codegen_mlir.py`'s generated IR is written against MLIR 21's syntax.

## 5. Optional: SoundFont renderer

Renders through a General MIDI SoundFont instead of the built-in
waveforms: each instrument plays its GM `program`, a `kit` plays the GM
drum kit. Only `--backend python` runs it (it is a renderer, not a synth
backend; the C++ and MLIR backends render every language feature with
the built-in waveforms); the output WAV is stereo.

```bash
pip install -r requirements-sf2.txt              # pretty_midi (default TimGM6mb.sf2)
pip install --no-deps tinysoundfont==0.3.7       # --no-deps: skips the unused pyaudio
# or, with setup.sh:  EXTRAS=sf2 bash setup.sh
```

```bash
python3 tune.py examples/melody.tune --renderer sf2
python3 tune.py examples/melody.tune --soundfont /path/to/GeneralUser.sf2   # implies sf2
```

Default soundfont, first match wins: `--soundfont PATH`, then
`$TUNE_SOUNDFONT`, then `soundfonts/GeneralUser-GS.sf2` (GeneralUser GS
by S. Christian Collins, about 31 MB; `setup.sh` downloads it unless
`SOUNDFONT=0`), then `/usr/share/sounds/sf2/FluidR3_GM.sf2`
(`apt install fluid-soundfont-gm`), then pretty_midi's `TimGM6mb.sf2`.
A missing package or soundfont file exits with code 1
and a message naming the fix. Details:
[../architecture/SOUNDFONT.md](../architecture/SOUNDFONT.md).

Recorded tabla strokes: `setup.sh` also downloads 156 WAVs (about 10 MB)
of the "Tabla strokes dataset" by S. Deolekar (Zenodo, DOI
10.5281/zenodo.4327350, CC-BY-4.0) into the gitignored
`samples/tabla_deolekar/`, md5-checked, resuming where it stopped
(`TABLA_SAMPLES=0` skips the step). With them, `--renderer sf2` plays
the tabla strokes from the recordings; `TUNE_TABLA_SAMPLES=0` turns that
off for one render. Without them the GM hand drums play, after a
one-line note.

## 5b. Optional: melody salience model (audio transcription)

`transcribe_audio.py` picks the lead melody with the help of the Deep
Salience "melody2" model (Bittner et al., ISMIR 2017, MIT licence) when
its weights are there; without them it uses the note-path melody alone.
The weights (about 1.7 MB, SHA-256 checked) go into the gitignored
`models/deepsalience/`, read with h5py as plain arrays:

```bash
pip install -r requirements-transcribe.txt     # includes h5py
python -m src.melody_salience --download       # melody2.h5 + LICENSE
python -m src.melody_salience --check          # loads the weights, prints the layer shapes
```

Details: [../tooling/TRANSCRIPTION.md](../tooling/TRANSCRIPTION.md).

## 6. Optional: test suite

```bash
pip install -r requirements-dev.txt   # adds pytest and mido
pytest tests/
```

`mido` is used only as an independent MIDI-file *reader*, to validate
`midi_export.py`'s output against a library other than the one that
wrote it — never to write MIDI in the project itself. Without the C++
and MLIR toolchains installed, the corresponding tests are skipped
(not failed) — see
[../testing/TEST_MATRIX.md](../testing/TEST_MATRIX.md#skip-conditions)
for exactly which tests that affects and why.

## Canonical commands, once set up

```bash
# compile a .tune program to .wav
python3 tune.py song.tune
python3 tune.py song.tune -o out.wav
python3 tune.py song.tune --backend cpp
python3 tune.py song.tune --backend mlir
python3 tune.py song.tune --export-midi song.mid
python3 tune.py song.tune --renderer sf2          # GM SoundFont render (stereo)
python3 tune.py song.tune --stereo                # stereo WAV from the synth

# compile a chord progression to .wav
python3 chordsheet_cli.py song.guitar
python3 chordsheet_cli.py song.guitar song.bass song.keyboard   # layered
python3 chordsheet_cli.py song.guitar --to-tune                 # inspect generated source only

# run the test suite
pytest tests/

# run the web GUI
python3 gui/app.py
```

## Verifying your setup

A minimal end-to-end check that doesn't depend on any optional
toolchain:

```bash
python3 tune.py examples/melody.tune -o /tmp/check.wav
# wrote /tmp/check.wav (...s, tempo 110 bpm)
```

If you've installed the C++ and/or MLIR toolchains, cross-check them
against the Python backend for the same source — this is the whole
reason the project keeps three independent backends (see
[../architecture/06_COMPILER_ARCHITECTURE.md §6.5](../architecture/06_COMPILER_ARCHITECTURE.md#65-the-three-backends)):

```bash
python3 tune.py examples/melody.tune --backend cpp -o /tmp/check_cpp.wav
python3 tune.py examples/melody.tune --backend mlir -o /tmp/check_mlir.wav
```

All three should sound identical and be numerically close, sample for
sample (the test suite's `*_matches_python_reference` tests assert
this directly rather than relying on listening).
