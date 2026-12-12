# Audio transcription

`transcribe_audio.py` turns a recording into a draft `.tune` file. The
draft is a starting point to fix by ear, not a finished score.

```
python3 transcribe_audio.py my_song.wav -o draft.tune
python3 tune.py draft.tune --compare-to my_song.wav
python3 transcribe_audio.py my_song.mp3 --stems -o draft.tune   # Demucs stems first, adds drums
```

## Pipeline

1. **Read** (`src/audio_io.py`). WAV is parsed in pure numpy: PCM 8/16/24/32-bit,
   IEEE float 32/64-bit, `WAVE_FORMAT_EXTENSIBLE`, any channel count (mixed to
   mono). Other formats (FLAC, OGG, MP3) go through `soundfile` if installed,
   else an `ffmpeg` binary on PATH; with neither, the error says what to
   install. Audio is resampled to 22050 Hz (scipy `resample_poly`, else
   linear interpolation).
2. **Notes** (`src/transcribe_poly.py`, `--method`):
   - `basic-pitch`: Spotify's basic-pitch model (`nmp.onnx`, shipped in the
     `basic-pitch` wheel) run with onnxruntime. The note decoder is a numpy
     port of basic-pitch's own (onset peaks, frame tracking, 5-frame minimum).
     TensorFlow and librosa are not used. A note is dropped as a harmonic
     ghost when it starts while a note 12, 19, 24 or 28 semitones lower
     (harmonics 2-5) sounds at more than twice its amplitude.
   - `cqt`: numpy constant-Q transform (36 bins/octave, A0 to C8), harmonic
     sum over 5 partials, peak picking with onset gating. No extra
     dependencies.
   - `mono`: one pitch at a time (spectral-flux segmentation plus
     autocorrelation pitch), for a hummed or whistled line.
   - `auto` (default): `basic-pitch` when available, else `cqt`.
3. **Beats**. Spectral-flux onset envelope; autocorrelation tempogram; the
   strongest period and its binary and ternary relatives are scored with a
   log-Gaussian tempo prior (110 bpm, 0.6 octave) and folded into 60-180 bpm;
   a half-time check doubles the tempo when off-beats are as strong as beats.
   When the beat tracker cannot hold the winner (more than a quarter of
   its beat intervals 15% off the period) but holds another candidate
   with at least 0.3 of its score (under 5% off), that candidate is
   taken: a triplet line at 72 bpm also reads as even eighths at 108, and
   the tracker keeps slipping at 108. A tempo change makes every
   candidate drift, and then the winner stays.
   The chosen period is refined to a fraction of a frame (summed
   autocorrelation over its first 8 multiples). A dynamic-programming beat
   tracker (Ellis 2007) follows local tempo drift; the local period keeps
   the global one unless another lag is clearly stronger (below 0.8 of the
   peak). When every 16 s window agrees with the global tempo within 3%
   (or holds a 2:3 / 3:4 polyrhythm of it), the tempo is taken as steady
   and the beats are a constant grid at the best phase instead: the DP
   tracker could slip a third of a beat at triplet or dotted accents and
   emit tempo changes that are not in the music.
   The downbeat is the beat phase with the most low-band (kick/bass) energy
   when one phase clearly wins, else the first onset. When the median bar
   tempo over the next 8 bars moves more than 4% away from the current
   tempo, a `tempo X at bar N` is emitted.
4. **Quantize**. Onsets and offsets snap to a per-beat grid of 1/4 beat or
   1/3 beat. `--triplets auto` uses 1/3 only on beats with off-beat onsets
   whose 1/3-grid error is at most 0.6 of the 1/4-grid error; `on` takes
   whichever grid fits better; `off` never uses 1/3. Triplet beats are
   written as `tuplet 3:2 { ... }`.
5. **Split** (`--no-split` turns it off). Per onset group, the strongest
   note (velocity times length, lowest on ties) below MIDI 52 (E3) is bass,
   so a short kick-drum ghost does not replace the bass note. The melody
   is one monophonic path through the notes from MIDI 55 (G3) up, found by
   dynamic programming over the onsets (like a Viterbi decode): each onset
   offers its 3 highest non-bass notes; a note earns 1, minus 0.8 per
   note above it at its onset (a quieter note at a harmonic interval
   above it does not count, it can be its own partial), minus 0.2 times
   its harmonic-ghost score, plus 0.2 times its velocity; each step pays
   0.7 per octave of leap beyond 2 semitones (half after a rest over 2
   beats); a step down to a note that starts under a held path note is
   not allowed. The per-onset skyline (the highest note above everything
   sounding) took the upper partials of a clarinet or guitar as the
   melody. A melody note needs a melody neighbour within a beat. The
   rest are chords; a chord note with a note an octave up at the same
   onset that is at least 0.9 as loud and held at least 1.5 times as
   long is dropped as the model's octave-below echo.
   With the Deep Salience weights (`--melody-model`, below), a melody
   salience map steers the path: the "melody2" model of Bittner et al.
   (ISMIR 2017, MIT licence; port in `src/melody_salience.py`) reads a
   harmonic CQT (6 harmonics 0.5-5, 60 bins per octave from C1, hop 256
   at 22.05 kHz) and outputs, per frame, how likely each pitch is the
   melody. Each candidate's score is its mean salience at its pitch
   (plus or minus 2/5 semitone) from 30 to 300 ms after its onset, or half
   the salience an octave away if that is higher (the model makes octave
   errors). A candidate under 0.3 (the model's voicing threshold) loses
   3 times the shortfall. Salience only takes reward away: the model also
   hears held chord tones as melody, and a bonus put a synth pad's E4
   on the g4 melody. The detected notes are not changed; only which notes
   are melody changes.
   Two rules make the salience usable on a song where the model hears the
   lead only faintly (every candidate under 0.3, so the penalty is the
   same for all). First, when the 90th percentile of the melody-range
   candidates' scores is under 0.6, all scores are scaled up so it reads
   0.6 (gain at most 6, capped at 1). Second, a higher note's 0.8 rank
   cost shrinks by the candidate's salience lead over it and is gone at a
   lead of 0.6: an upper partial of a chord tone that the model does not
   hear no longer outranks a lead note it does hear.
   **Upper-band pass.** A bright lead over a full band is under-read by
   basic-pitch: on g4 (sf2) the saw lead alone gives onset posteriors near
   0.8 and frame posteriors near 0.7, and 33 of its 34 notes; in the mix
   the loud bass, pad and guitar pull them to about 0.45 and 0.2, and only
   18 notes pass the thresholds. So after the first split, the audio is
   high-passed (zero-phase FFT filter, 8th-order Butterworth magnitude) 2
   semitones under the 10th percentile of the first-pass melody's pitches,
   and basic-pitch runs again on it with onset-only decoding (no notes from
   frame activation alone, no onset backtracking: both put early or stray
   onsets on the filtered audio). New notes at or above that corner, not
   already found by the first pass, are added as lead-only candidates; the
   voices are re-quantized (lead-only notes do not vote for triplet beats)
   and re-split, and the lead-only notes the melody path does not take are
   dropped, so the extra pass adds melody notes only. The pass is skipped
   when the corner would fall under E4 (a low lead's register holds the
   accompaniment too) or the first pass found under 4 melody notes. With
   `--stems` it reads the Demucs "other" stem, not the bass+other sum the
   first pass uses, since the bass masks the lead again in the sum.
   Simultaneous notes in a voice become `chord [...]`.
6. **Emit**. New syntax (`time`, `tempo ... at bar`, `program`, `tuplet`,
   `play ... at bar` in 4-bar blocks, repeated blocks reused) when this
   checkout's compiler accepts it (`--syntax auto`), else the legacy subset
   (one pattern per voice, tempo changes as a comment). Instruments:
   `melody = triangle program 74`, `bass = triangle program 34`,
   `chords = triangle program 1`; `--waveform` overrides the melody waveform.
   Triangle has weak odd harmonics, so re-transcribing the rendered `.tune`
   finds the same notes (a square bass added ghost notes in the melody range,
   and a sine melody above C6 was often missed).
   `--midi-out` writes the same notes as a MIDI file.

## Stems (`--stems`)

`--stems` splits the mix with Demucs 4 (`htdemucs`, `src/stems.py`) into
drums, bass, other and vocals, then transcribes from the stems
(`transcribe_poly.transcribe_stems`):

- **Separation.** The input is converted to a 44.1 kHz stereo WAV and run
  through an interpreter that can import demucs: `TUNE_DEMUCS_PYTHON`,
  then `python`/`python3` on PATH, then `python.exe` through WSL interop
  (paths converted with `wslpath -w`), then this venv. The device is cuda
  when that torch sees a GPU. Stems are cached under `--stems-dir`
  (default `build/stems`) by a hash of the input bytes; a `--stems-dir`
  that already holds `drums.wav`, `bass.wav`, ... is used as is. When no
  interpreter has Demucs, the error says how to install it.
- **Which stems count.** A stem quieter than 0.1 of the loudest stem (RMS)
  is not used. Synthetic renders often leave everything in `other`.
- **Notes.** basic-pitch runs on the pitched stems summed back (bass +
  other, without drums and vocals). A note that the bass stem owns (it
  also shows up when the bass stem is transcribed alone) goes to the bass
  voice, one note at a time; the rest is split into melody and chords as
  above. Transcribing each stem on its own scored lower (mean sf2 F1
  0.70): separation artefacts in `other` read as high notes, and bass
  bleed doubles notes.
- **Vocals.** Ignored by default. `--vocals-as-melody` takes the lead
  melody from the vocals stem.
- **Drums.** The drum stem goes through `detect_drums`: KL-divergence NMF
  on a 40-band log spectrogram (magnitude to the power 0.7) from measured
  kick, snare and hihat templates, peak picking per component, a snare
  check (noise above 1 kHz; at a kick, the 150-400 Hz body must stand out
  over the kick band), and hihat hits that ring long relabeled `openhat`
  or `crash`. Hits snap to the 1/4-beat grid and are written as a
  `kit` instrument with `hit` statements in 4-bar patterns. The drum
  stem's onsets are added to the beat-tracking envelope. When the drum
  stem does not count but `other` is clearly percussive (at least 4% of
  its spectral energy percussive by median-filter harmonic/percussive
  separation; pitched parts measure 0.02 or less), the separator has left
  the kit in `other`, and the hits come from the mix of the stems instead
  (they do not anchor the beat grid).
- **Gains.** Each part gets `gain` from its stem's RMS relative to the
  loudest used stem (clamped to 0.25-1).

`--legacy` runs the old monophonic transcriber (`src/audio_transcribe.py`)
unchanged in output format; it now uses the beat tracker for its tempo.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `-o PATH` | stdout | where to write the `.tune` |
| `--method {auto,basic-pitch,cqt,mono}` | auto | note detector |
| `--tempo BPM` | estimated | fix the tempo; the beat grid is still tracked |
| `--time N/D` | 4/4 | time signature of the audio |
| `--triplets {auto,on,off}` | auto | triplet quantization |
| `--no-split` | off | keep every note in one `chords` voice |
| `--midi-out PATH` | none | also write a MIDI file |
| `--syntax {auto,v2,legacy}` | auto | output syntax |
| `--waveform W` | triangle | melody waveform |
| `--legacy` | off | old monophonic transcriber |
| `--stems` | off | separate with Demucs first; adds a `kit` drum part and gains |
| `--stems-dir DIR` | `build/stems` | stem cache, or a folder that already holds one track's stems |
| `--vocals-as-melody` | off | with `--stems`: lead melody from the vocals stem |
| `--melody-model {path,salience,auto}` | auto | lead melody: `path` is the note path alone, `salience` steers it with the Deep Salience model (falls back to `path` with a warning when the weights are missing), `auto` uses salience when the weights are there |

## Install

```
venv/bin/pip install -r requirements-transcribe.txt
venv/bin/pip install --no-deps basic-pitch==0.4.0
```

About 225 MB in total: onnxruntime 78 MB, scipy 137 MB, basic-pitch 2.5 MB,
soundfile 3.6 MB, mir_eval 1 MB. Without them `--method cqt` and `mono`
still work on WAV files.

The melody salience model needs h5py (in requirements-transcribe.txt,
12 MB) and its weights, `melody2.h5` (1.7 MB) from
[rabitt/ismir2017-deepsalience](https://github.com/rabitt/ismir2017-deepsalience)
(Rachel Bittner, MIT licence, kept in `models/deepsalience/LICENSE`):

```
venv/bin/python -m src.melody_salience --download
```

The file goes into the gitignored `models/deepsalience/` and is checked
against its SHA-256. It is read with h5py as weight arrays only (no
Keras, no pickle); the forward pass is numpy (or PyTorch when it is
installed), about 0.6x real time on a CPU. `TUNE_SALIENCE_WEIGHTS`
points at another copy; `TUNE_SALIENCE_CACHE` caches salience maps
(`eval_transcription.py` uses `build/eval_salience`).

The port was checked against the original: the HCQT matches librosa's
`cqt` on music within 0.001 (log-scaled) on harmonics 1-5; a 440 Hz tone
peaks at bin 225 (A4) in every harmonic channel and in the output
(salience 0.95).

`--stems` also needs Demucs in some Python with PyTorch (not this venv):
`pip install torch torchaudio demucs==4.0.1` there (CUDA torch about
2.5 GB, the htdemucs model about 80 MB on first use), then point
`TUNE_DEMUCS_PYTHON` at it if it is not on PATH. Tested with demucs 4.0.1
and torch 2.5.1+cu121 on a Windows Python reached from WSL.

## Accuracy

`eval_transcription.py` renders each song in `examples/eval/` (original
compositions written for the suite), transcribes the audio and scores it
against the score it came from: note F1, onset within 50 ms, exact pitch, no
offset check (`src/transcribe_eval.py`, checked against `mir_eval` in the
tests).

```
python3 eval_transcription.py --renderer synth,sf2 --roundtrip --json results.json
```

| Song | Content |
|---|---|
| g1 | monophonic melody, 100 bpm |
| g2 | melody + bass, 90 bpm |
| g3 | chords + melody + bass, 106 bpm |
| g4 | full band: drum kit, bass, strummed guitar, pad, lead, 120 bpm |
| g5 | triplet melody, 72 bpm |
| g6 | one riff rendered at 60, 85, 106, 128, 150 and 174 bpm |
| g7 | 16 bars, 100 bpm then `tempo 80 at bar 9` |

Measured on 2026-12-11. "synth" is the built-in reference renderer,
"sf2" is the SoundFont renderer with FluidR3_GM.

F1 per song; each cell is "measured (gate) pass/MISS". The mono method
has no gate.

| Song | synth basic-pitch | synth cqt | synth mono | sf2 basic-pitch | sf2 cqt |
|---|---|---|---|---|---|
| g1 | 1.000 (0.90) pass | 0.968 (0.90\*) pass | 0.984 | 0.806 (0.90) MISS | 0.725 (0.85) MISS |
| g2 | 0.952 (0.90\*) pass | 0.800 (0.75\*) pass | 0.753 | 0.719 (0.80) MISS | 0.393 (0.65) MISS |
| g3 | 0.710 (0.70) pass | 0.755 (0.70\*) pass | 0.031 | 0.765 (0.70) pass | 0.706 (0.65\*) pass |
| g4 | 0.739 (0.65\*) pass | 0.465 (0.40) pass | 0.000 | 0.670 (0.60) pass | 0.227 (0.40) MISS |
| g5 | 1.000 (0.95\*) pass | 0.992 (0.90\*) pass | 1.000 | 0.913 (0.80\*) pass | 0.882 (0.80\*) pass |
| g6 (6 tempos) | 0.94-0.98 | 0.61-0.66 | | 0.84-0.88 | 0.15-0.17 |
| g7 | 0.895 | 0.728 | 0.377 | 0.812 | 0.361 |

\* Gate raised on 2026-12-11. The spec's first gates were one number per
song for both renderers (basic-pitch g1 0.90, g2 0.80, g3 0.70, g4 0.60,
g5 0.75; cqt g1 0.85, g2 0.65, g3 0.50, g4 0.40, g5 0.60), to be raised
when beaten by more than 0.1. The gates are now per renderer, and each
gate beaten by more than 0.1 was raised to the measured F1 rounded down
to 0.05, minus a 0.05 margin. Gates that were missed are kept as they
are, not lowered.

Gates missed, and why:

| Gate | Measured | Reason |
|---|---|---|
| g1 sf2 basic-pitch, 0.90 | 0.806 | Soft, breathy attack of the SoundFont flute (program 74): onsets drift past the 50 ms window or split in two. Onset backtracking (below) and the steadier local beat period took it from 0.746. |
| g1 sf2 cqt, 0.85 | 0.725 | Same soft attack, plus harmonic ghosts the filter keeps (49 notes found for 31, precision 0.59). |
| g2 sf2 basic-pitch, 0.80 | 0.719 | The SoundFont clarinet (program 72) has strong odd harmonics that read as notes a twelfth up. The lead path (step 5) keeps them out of the melody (melody track 0.55 to 0.99, bass track 0.94), but they stay in the output as chord notes, so precision is still low. |
| g2 sf2 cqt, 0.65 | 0.393 | Same clarinet harmonics, which the numpy CQT cannot separate from the melody (melody track 0.0, precision 0.27). |
| g4 sf2 cqt, 0.40 | 0.227 | Full mix with a soft-attack pad and strummed guitar: the numpy CQT misses most onsets (recall 0.17). |
| g4 split melody, sf2 basic-pitch, 0.60 | 0.597 | The loud bass, pad and guitar pull the saw lead's basic-pitch onset and frame values under the decoder thresholds (18 of 34 lead notes found in the mix, 33 with the lead alone), and the guitar's upper partials fill the lead's register. The lead path raised it from 0.390, the melody salience model to 0.437, and the upper-band pass with the salience level and rank rules (step 5) to 0.597. Of the 14 lead notes still missed, 7 are not found even on the high-passed audio and 4 are found but lose the path to a guitar partial; a second, low-threshold decode of the full mix found more lead notes but added more false notes than it gained, and a lower frame threshold in the upper-band decode (0.2, 0.25) did the same. Stems: 0.411 (from 0.290). |
| g6 at 60 bpm, tempo | 120 | Every beat of the riff is subdivided evenly, so the tracker is just as steady at 120 as at 60, and the tempo prior prefers 120. |

Onset backtracking (2026-12-11): basic-pitch onsets of melody-range
notes (MIDI 55 and up) move back to where the note's energy starts to
rise, at most 40 ms, which fixes late onsets on soft attacks. With the
beat-grid changes in step 3 it raised sf2 basic-pitch g1 from 0.746 to
0.806 and the g4 melody from 0.268 to 0.390; the synth results did not
change by more than 0.01.

The harmonic-ghost filter (2026-12-11) raised the basic-pitch mean over
these 14 song/renderer pairs from 0.799 to 0.828; g3 and g4 on the synth
renderer lost 0.03-0.04 (an octave-doubled chord tone now reads as a ghost)
and stay above their targets.

Other checks:

| Check | Result |
|---|---|
| g4 split, synth basic-pitch | melody 0.986 (gate 0.70\*) pass, bass 0.730 (gate 0.70) pass |
| g4 split, sf2 basic-pitch | melody 0.597 (gate 0.60) MISS, bass 0.810 (gate 0.75\*) pass |
| g5 triplet beats emitted as `tuplet` (gate 80%) | synth 100% (all methods) pass; sf2 92% (basic-pitch), 83% (cqt) pass, 75% (mono) |
| g6 tempo set (60, 85, 106, 128, 150, 174) | 5/6 within 2%, 60 read as 120 (1 octave error), every renderer and method |
| g7 `tempo 80 at bar 9` | found by every renderer and method |
| g5 tempo, sf2 | 72.0 (was 97.1 before the tracker check in step 3) |

### With stems

`eval_transcription.py --stems` separates every render with Demucs once
(cached in `build/eval_stems`) and adds a `+stems` row per song, with
per-track F1 and, for g4, drum-hit F1 (onset within 50 ms, same piece
class: kick, snare, hihat, openhat, crash).

```
python3 eval_transcription.py --renderer synth,sf2 --methods basic-pitch --stems
```

Mean over the 12 song/tempo rows, basic-pitch, measured 2026-12-12:

| Renderer | Run | F1 | Melody | Bass | Chords |
|---|---|---|---|---|---|
| synth | mix | 0.927 | 0.969 | 0.924 | 0.621 |
| synth | stems | 0.937 | 0.946 | 0.962 | 0.568 |
| sf2 | mix | 0.829 | 0.926 | 0.950 | 0.637 |
| sf2 | stems | 0.835 | 0.896 | 0.948 | 0.558 |

Per song, F1 (mix / stems), sf2:

| Song | Mix | Stems | Note |
|---|---|---|---|
| g1 | 0.806 | 0.800 | one stem (other) |
| g2 | 0.719 | 0.699 | bass stem used; melody 1.00 / 1.00 |
| g3 | 0.786 | 0.751 | melody 0.98 / 0.98 |
| g4 | 0.687 | 0.645 | all four stems used; melody 0.60 / 0.41, bass 0.81 / 0.91, drums 0.60 |
| g5 | 0.913 | 0.892 | tempo 72.0 in both |
| g6 @ 60-174 | 0.84-0.88 | 0.84-0.93 | g6 @ 106: 0.870 / 0.925 |
| g7 | 0.812 | 0.805 | tempo change found in both |

#### Melody salience model, before and after

Melody F1 with `--melody-model path` (before) and the default `auto`
(the Deep Salience weights present), basic-pitch, measured 2026-12-11
(`build/eval_stems_final.json` and `build/eval_salience_final.json`).
Overall F1 is the same in every row; synth melody did not change.

| Song | sf2 mix | sf2 stems |
|---|---|---|
| g1 | 0.769 / 0.769 | unchanged |
| g2 | 0.986 / 1.000 | 0.986 / 1.000 |
| g3 | 0.921 / 0.921 | unchanged |
| g4 | 0.417 / 0.437 | 0.278 / 0.290 |
| g5 | 0.943 / 0.943 | unchanged |
| g6 @ 60 | 0.940 / 0.989 | 0.871 / 0.928 |
| g6 @ 85 | 0.970 / 0.990 | 0.898 / 0.938 |
| g6 @ 106 | 0.938 / 1.000 | 0.928 / 0.979 |
| g6 @ 128 | 0.833 / 1.000 | 0.828 / 0.959 |
| g6 @ 150 | 0.875 / 0.957 | 0.833 / 0.957 |
| g6 @ 174 | 0.842 / 0.957 | 0.833 / 0.860 |
| g7 | 0.892 / 0.917 | unchanged |
| Mean | 0.861 / 0.907 | 0.837 / 0.875 |

The one other change: g4 sf2 chords F1 0.667 to 0.654 (mix) and 0.574
to 0.583 (stems), as a note the path no longer calls melody is now a
chord note. Two other ways to use the model were measured and dropped:
lead notes taken from the model's own f0 track (Viterbi decode, kept as
`SALIENCE_MODE = "notes"` in `src/transcribe_poly.py`) lowered the sf2
mix means to melody 0.682 and F1 0.771 (synth: 0.816 and 0.894), and a salience bonus as well as the penalty
moved held synth chord tones into the g4 melody (synth melody 0.857 to
0.72).

#### Upper-band pass, before and after

The upper-band pass, the salience level scaling and the salience-weighted
rank cost (step 5), basic-pitch, measured 2026-12-12
(`build/eval_lead_before.json` and `build/eval_lead_m64.json`). Every row
not listed is unchanged.

| Row | F1 | Melody | Chords |
|---|---|---|---|
| g3 synth mix | 0.710 / 0.754 | 0.719 / 0.870 | 0.514 / 0.535 |
| g3 synth stems | 0.699 / 0.737 | 0.807 / 0.937 | 0.474 / 0.459 |
| g3 sf2 mix | 0.765 / 0.786 | 0.921 / 0.984 | same |
| g4 synth mix | 0.739 / 0.767 | 0.857 / 0.986 | same |
| g4 sf2 mix | 0.670 / 0.687 | 0.437 / 0.597 | same |
| g4 sf2 stems | 0.642 / 0.645 | 0.290 / 0.411 | same |
| g6 @ 60 sf2 mix | same | 0.989 / 1.000 | same |
| g6 @ 60, 85, 106, 174 sf2 stems | same | 0.928 / 0.948, 0.938 / 1.000, 0.979 / 1.000, 0.860 / 0.882 | same |

The one loss, g3 synth stems chords (0.474 to 0.459), is a chord-tone
note that the path now calls melody; that row's F1 rises 0.038. Each part
was measured alone on the mix rows: without the upper-band pass the
salience rules leave g4 sf2 at 0.417, so the extra notes are what lifts
it; the level scaling alone took g4 sf2 from 0.541 to 0.571 and the rank
rule to 0.597. On the stems the first-pass melody reaches down to G4
(chord tones of "other" taken as melody), so the pass floor is E4.

Stems help most where a bass line sits under other parts (g3 synth bass
0.91 to 0.97, g6 sf2 up to +0.06 F1) and give g4 a drum part. They help
the g4 lead melody less than the mix: the vocals stem holds part of the
SoundFont lead and part of the pad, so the lead is weaker in "other" (with
`--vocals-as-melody` the g4 melody F1 is 0.0, the vocals stem is not the
lead). Chords lose 0.03 (synth) to 0.09 (sf2), because separation smears soft chord
tones.

Drum-hit F1 (onset within 50 ms, same class):

| Audio | F1 | Note |
|---|---|---|
| kit only, synth render | 0.84 | `tests/test_transcribe_drums.py` gate 0.75 |
| kit only, sf2 render | 0.77 | gate 0.65 |
| kit + bass + keys, synth, Demucs drum stem | 0.70 | |
| kit + bass + keys, sf2, Demucs drum stem | 0.72 | |
| g4 sf2, Demucs drum stem, quantized in the `.tune` | 0.60 | any piece 0.68; bass bleed doubles the kicks (32 found for 16) |
| g4 synth | 0.54 | Demucs leaves the synth drums in "other" (drum stem RMS 0.001); the mix fallback finds them (any piece 0.59; was 0.00) |

Tempo with stems matched the mix run on every song (including the one
miss: g6 at 60 read as 120); the drum stem's onsets
matter more on real recordings (below).

### Real recording

`song_inputs/local_forecast_elevator.mp3` (instrumental, 189 s, steady
109.3 bpm):

| Run | Tempo | Notes |
|---|---|---|
| mix, before the steady-grid change | 106, then `tempo` changes to 103, 108, 94, 108 | the DP tracker slipped a third of a beat at triplet and dotted accents, dropped beats and emitted tempo changes |
| mix / `--stems`, now | 109.3 / 109.4, no tempo changes | constant grid; the 128-152 s section, where the dotted-quarter period is strongest, counts as a 3:2 polyrhythm of the same tempo |

With `--stems` the draft has 2097 notes (melody, bass, chords) and a kit
part with 650 hits (hihat 429, kick 210, crash 8, openhat 3) at gain
0.43; it compiles and renders to 190.5 s with
`tune.py --backend python --renderer sf2`. Re-run on 2026-12-11 from the WAV
with the melody salience model: 109.4 bpm, no tempo changes, 2095 notes;
the salience model takes the melody from 626 notes (`--melody-model
path`) to 418 and gives the rest to chords (915 to 1123). The track has
no reference score, so whether the shorter melody is closer is not
measured. The snare component stays below
the 4% level gate on this track, so no snare is written.

Round trip (render the emitted `.tune`, transcribe again, F1 against the
first transcription in beats), basic-pitch, measured 2026-12-11 with
`eval_transcription.py --renderer synth,sf2 --methods basic-pitch --roundtrip`:

| Song | synth | sf2 |
|---|---|---|
| g1 | 1.000 | 0.822 |
| g2 | 0.904 | 0.760 |
| g3 | 0.853 | 0.853 |
| g4 | 0.846 | 0.805 |
| g5 | 1.000 | 0.062 |
| g6 (6 tempos) | 0.94-0.98, but 0.069 at 150 bpm | 0.89-0.94 |
| g7 | 0.861 | 0.917 |

The two low scores are grid slips, not note errors: the second pass reads
the emitted tempo at a 3:2 relative (sf2 g5: 72 read as 108.5; synth g6
at 150: read as 100), so every note lands on another beat number. Passing
the known emitted tempo to the second pass was tried earlier and broke g7
(tempo change), so it is not done.

The numbers are on rendered audio, which is far cleaner than a real
recording (no reverb, no noise, no mixing): treat them as upper bounds.

## Limits

- Without `--stems`, drums are not transcribed, and with basic-pitch a
  kick drum can show up as a low bass note.
- With `--stems`, drums are only as good as the separation: Demucs leaves
  the synth renderer's drums in `other`, and the fallback to the mix
  (g4 synth drum F1 0.54) is less exact than a drum stem; bass bleeding
  into the drum stem reads as extra kicks.
- Strong odd harmonics (square or clarinet-like timbres) are sometimes read
  as extra notes a twelfth up, and they can mask a melody note at that pitch.
- Soft attacks (bowed strings, pads) blur onsets; the tempo estimate is then
  less reliable.
- A run of identical, unaccented notes has no audible beat level, so the
  tempo can come out as any metrical relative (for example 133 instead of
  100 for even sixteenths).
- Very slow music (60 bpm and below) is often read at double tempo.
- The voice split is by pitch only: a bass line at or above MIDI 52 or a
  melody below the chords is assigned wrongly.
