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
     dependencies. A note needs `CQT_OWN_MIN` (0.3) of its harmonic sum
     at its own pitch, or `CQT_OWN_LOW` (0.2) when its 2nd and 3rd
     harmonics are both there and it is a peak across pitch.
   - `mono`: one pitch at a time (spectral-flux segmentation plus
     autocorrelation pitch), for a hummed or whistled line. A segment's
     onset moves back to the onset envelope's peak when that peak comes
     up to 40 ms earlier: the coarse segmentation flux peaks late on a
     soft attack. On a full mix (`MONO_BANDS`) it reads a bass line from
     the band under 180 Hz and a lead from a high-passed band when both
     play at once; with `--stems` it reads each stem on its own
     (`STEM_PITCH_MONO`).
   - `auto` (default): `basic-pitch` when available, else `cqt`.
3. **Beats**. Spectral-flux onset envelope; autocorrelation tempogram; the
   strongest period and its binary and ternary relatives are scored with a
   log-Gaussian tempo prior (110 bpm, 0.6 octave) and folded into 60-180 bpm;
   a half-time check doubles the tempo when off-beats are as strong as beats.
   The opposite check halves it when nothing falls between its beats
   (midpoint onset strength under 0.2 of the beats') while the half-speed
   pulse has played but weaker off-beats (0.3-0.8), the half is at least
   58 bpm and the tracker holds it: an unsubdivided pulse with weak
   alternate beats is the subdivision of a slower beat.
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
has no gate; its column was measured again on 2026-12-13, after the fixes
under "Ghost notes, bass in other, fast drums" below.

| Song | synth basic-pitch | synth cqt | synth mono | sf2 basic-pitch | sf2 cqt |
|---|---|---|---|---|---|
| g1 | 1.000 (0.90) pass | 0.968 (0.90\*) pass | 0.984 | 0.806 (0.90) MISS | 0.725 (0.85) MISS |
| g2 | 0.952 (0.90\*) pass | 0.800 (0.75\*) pass | 1.000 | 0.943 (0.85†) pass (0.719 before 2026-12-14) | 0.393 (0.65) MISS |
| g3 | 0.710 (0.70) pass | 0.755 (0.70\*) pass | 0.520 | 0.765 (0.70) pass | 0.706 (0.65\*) pass |
| g4 | 0.739 (0.65\*) pass | 0.465 (0.40) pass | 0.275 | 0.670 (0.60) pass | 0.227 (0.40) MISS |
| g5 | 1.000 (0.95\*) pass | 0.992 (0.90\*) pass | 1.000 | 0.913 (0.80\*) pass | 0.882 (0.80\*) pass |
| g6 (6 tempos) | 0.94-0.98 | 0.61-0.66 | 0.95-1.00 | 0.84-0.88, 0.96-0.98 since 2026-12-14 | 0.15-0.17 |
| g7 | 0.895 | 0.728 | 0.836 | 0.812, 0.932 since 2026-12-14 | 0.361 |

\* Gate raised on 2026-12-11. The spec's first gates were one number per
song for both renderers (basic-pitch g1 0.90, g2 0.80, g3 0.70, g4 0.60,
g5 0.75; cqt g1 0.85, g2 0.65, g3 0.50, g4 0.40, g5 0.60), to be raised
when beaten by more than 0.1. The gates are now per renderer, and each
gate beaten by more than 0.1 was raised to the measured F1 rounded down
to 0.05, minus a 0.05 margin. Gates that were missed are kept as they
are, not lowered.

† Gate raised on 2026-12-15 from 0.80 to 0.85 by the same rule
(0.943 rounds down to 0.90, minus the 0.05 margin).

Gates missed, and why:

| Gate | Measured | Reason |
|---|---|---|
| g1 sf2 basic-pitch, 0.90 | 0.806 | Soft, breathy attack of the SoundFont flute (program 74): onsets drift past the 50 ms window or split in two. Onset backtracking (below) and the steadier local beat period took it from 0.746. |
| g1 sf2 cqt, 0.85 | 0.725 | Same soft attack, plus harmonic ghosts the filter keeps (49 notes found for 31, precision 0.59). |
| g2 sf2 basic-pitch, 0.80 | 0.719, now 0.943 (pass) | The SoundFont clarinet (program 72) has strong odd harmonics that read as notes a twelfth up. The lead path (step 5) keeps them out of the melody (melody track 0.55 to 0.99, bass track 0.94), but they stayed in the output as chord notes. Since 2026-12-14 the partial-only chord filter drops them (see "Partial-only chord parts" below); on 2026-12-15 the gate was raised to 0.85. |
| g2 sf2 cqt, 0.65 | 0.393 | Same clarinet harmonics, which the numpy CQT cannot separate from the melody (melody track 0.0, precision 0.27). |
| g4 sf2 cqt, 0.40 | 0.227 | Full mix with a soft-attack pad and strummed guitar: the numpy CQT misses most onsets (recall 0.17). |
| g4 split melody, sf2 basic-pitch, 0.60 | 0.597 | The loud bass, pad and guitar pull the saw lead's basic-pitch onset and frame values under the decoder thresholds (18 of 34 lead notes found in the mix, 33 with the lead alone), and the guitar's upper partials fill the lead's register. The lead path raised it from 0.390, the melody salience model to 0.437, and the upper-band pass with the salience level and rank rules (step 5) to 0.597. Of the 14 lead notes still missed, 7 are not found even on the high-passed audio and 4 are found but lose the path to a guitar partial; a second, low-threshold decode of the full mix found more lead notes but added more false notes than it gained, and a lower frame threshold in the upper-band decode (0.2, 0.25) did the same. Stems: 0.411 (from 0.290). |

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
| g5 triplet beats emitted as `tuplet` (gate 80%) | synth 100% (all methods) pass; sf2 92% (basic-pitch), 83% (cqt) pass, 92% (mono) |
| g6 tempo set (60, 85, 106, 128, 150, 174) | 6/6 within 2%, every renderer and method, mix and stems (60 was read as 120 before the halving check in step 3) |
| g7 `tempo 80 at bar 9` | found by every renderer and method |
| g5 tempo, sf2 | 72.0 (was 97.1 before the tracker check in step 3) |

Tempo halving and mono onsets (2026-12-12), before and after, from
`eval_transcription.py --renderer synth,sf2 --methods basic-pitch,mono --stems`
(F1 / melody / bass; every row not listed moved by under 0.001):

| Row | Before | After | Note |
|---|---|---|---|
| g6 @ 60 tempo, all 8 renderer/method/mix-stems runs | 119.9-120.1 | 59.9-60.0 | halving check (step 3) |
| g6 @ 60 synth basic-pitch | 0.941 / 1.000 / 0.865 | 0.941 / 1.000 / 0.914 | |
| g6 @ 60 sf2 basic-pitch | 0.842 / 1.000 / 0.985 | 0.847 / 1.000 / 1.000 | |
| g6 @ 60 sf2 basic-pitch, stems | 0.843 / 0.948 / 0.889 | 0.848 / 0.948 / 0.914 | |
| g6 @ 60 cqt, synth / sf2 | 0.602 / 0.160 | 0.605 / 0.166 | melody sf2 0.00 to 0.14 |
| g5 sf2 mono | 0.308 / 0.301 | 0.744 / 0.755 | triplet beats 75% to 92%; mono onset refinement |
| g5 sf2 mono, stems | 0.321 / 0.316 | 0.731 / 0.742 | triplet beats 75% to 83% |
| g1 sf2 mono, mix / stems | 0.369 / 0.350 | 0.376 / 0.376 | |
| g4 mono, stems, drum F1 synth / sf2 | 0.498 / 0.603 | 0.538 / 0.589 | the drums sit on the grid, which the mono onsets calibrate |

The g5 regression came from the mono detector: its segmentation flux
(2048-sample frames, linear magnitude) peaks 30-50 ms into the SoundFont
flute's soft attack, and the grid is calibrated to the detector's
median onset, so the whole grid sat about 47 ms late. With the given
tempo (`--tempo 72`) the grid is exactly periodic and the notes stayed
just inside the 50 ms window (0.756); the tracked grid wobbles by
10-15 ms, which pushed most notes out. Refined onsets put the median lag
at +14 ms (sf2) and -21 ms (synth, was -5 ms), and both grids now land
inside the window (`--tempo 72`: 0.761).

#### Grid, mono merge, drums and cqt, before and after

Second pass (2026-12-12), same command as above (F1 / part F1; cqt rows
from `--methods cqt`, before = after the grid changes, so they show
the cqt changes alone). Every row not listed moved by under 0.0005.

| Row | Before | After | Cause of the change |
|---|---|---|---|
| g1 sf2 basic-pitch | 0.806 / mel 0.769 | 0.896 / mel 0.844 | steady grid on a short clip, tie fix |
| g1 sf2 mono, mix / stems | 0.376 / 0.376 | 0.667 / 0.521 | mono merge, steady grid |
| g5 sf2 basic-pitch, mix / stems | 0.913 / 0.892 | 0.961 / 0.938 | steady grid (triplet beats 92% to 100%) |
| g5 sf2 mono, mix / stems | 0.744 / 0.731 | 0.922 / 0.915 | mono merge, steady grid |
| g4 sf2 drum F1, basic-pitch / mono, stems | 0.603 / 0.589 | 0.702 / 0.702 | kick filter, kick onset, hihat threshold |
| g4 synth drum F1, basic-pitch / mono, stems | 0.536 / 0.538 | 0.546 / 0.551 | same |
| g4 synth basic-pitch | 0.767 / bass 0.730 | 0.771 / bass 0.750 | steady grid |
| g4 synth basic-pitch, stems | 0.748 / chords 0.677 | 0.744 / chords 0.670 | steady grid |
| g4 sf2 basic-pitch, stems | 0.645 / mel 0.411 / chords 0.583 | 0.636 / mel 0.438 / chords 0.569 | steady grid |
| g4 sf2 mono, mix / stems | 0.168 / 0.204 | 0.171 / 0.206 | mono merge |
| g2 synth basic-pitch | 0.952 / bass 0.941 | 0.952 / bass 0.914 | steady grid |
| g3 synth mono, mix / stems | 0.031 / 0.031 | 0.033 / 0.033 | mono merge |
| g6 @ 85 sf2 basic-pitch | 0.879 | 0.884 | tie fix |
| g6 @ 106 / 128 sf2 mono (mix and stems) | 0.375 | 0.370 | mono merge (bass up, melody down) |
| g6 @ 150 sf2 mono (mix and stems) | 0.375 | 0.355 | mono merge: repeated eighths at 200 ms |
| g6 @ 174 sf2 mono, mix / stems | 0.328 / 0.344 | 0.315 / 0.333 | same, 172 ms |
| g2 sf2 cqt | 0.382 / mel 0.727 | 0.430 / mel 0.828 | cqt pitch cap |
| g6 sf2 cqt (60, 85, 106, 128, 150, 174) | 0.137-0.166 | 0.188-0.228 | cqt pitch cap, high-harmonic ghosts |
| g6 synth cqt (60, 85, 106, 150) | 0.605-0.649 | 0.615-0.656 | high-harmonic ghosts |
| g4 synth / sf2 cqt | 0.474 / 0.227 | 0.478 / 0.220 | high-harmonic ghosts |
| g7 sf2 cqt | 0.361 | 0.364 | |

Causes and fixes:

- Halving false positives (`HALF_GAP_CHECK`). An accented 120 bpm piece
  (every beat played, beats 2 and 4 at 0.5-0.7 of beats 1 and 3) has
  the profile of a subdivided 60 bpm pulse, so the halving check read it
  as 60. A real subdivision leaves some weak beats empty: halving now
  also needs the share of empty weak beats (peak under 0.2 of the strong
  beats' median) to exceed the share of empty strong beats by
  `HALF_GAP` (0.25). g6 at 60 has 0.48-0.50 and still halves; the
  accented 120 pieces have 0 and stay at 120; g6 at 128 stays 128.
- Short clips never got the steady grid (`STEADY_SHORT`). The steadiness
  test needs two 16 s windows, so g1 and g5 (triplets), both under
  32 s, kept the DP tracker's wobbling beats. A clip under 32 s now uses
  windows of half its length (at least 8 s). A 4/3 window ratio counts
  as dotted accents only if the window keeps `STEADY_POLY_MIN` (0.4) of
  its peak at the beat period, so a 100-to-75 bpm change in a 22 s clip
  is still a tempo change.
- The constant grid read 0.1-0.2% slow (`CONST_GRID_TIES`). The beat
  strength takes the envelope peak within a frame either side, so a band
  of tempos and phases scores the same and the first strict maximum won
  (99.82 bpm for 100: 40 ms off over 20 s). Grids within 1% of the best
  are ties; the middle tempo and its middle phase win.
- Mono splits on a held note (`MONO_MERGE`). The segmenter splits a
  SoundFont flute on every vibrato or tremolo pulse (g1: 74 segments
  for 31 notes). Same-pitch segments now merge when the level does not
  dip under half the quieter side's peak and the split comes within
  `MONO_MERGE_MAX` (280 ms) of the previous one. Level alone does not
  tell a pulse from a re-played SoundFont bass note (g7 lost 0.11 with
  no time limit), and the limit cannot tell a pulse from fast repeats:
  same-pitch eighths at 150-174 bpm (g6) merge, -0.01 to -0.02.
- g4 drum F1 on the sf2 drum stem (`DRUM_KICK_LOW`, `DRUM_KICK_ONSET`,
  `DRUM_HAT_THRESH`). Three causes: a snare's 150-400 Hz body fires the
  kick component (a false kick has under 0.5 of the body band's attack
  below 150 Hz, a real kick 6 or more); the kick activation peaks
  46-52 ms after the click, so a kick moves back to the broadband flux
  peak up to 70 ms before it; plain hihats sit at 0.18-0.4 of a
  snare-boosted strong level, under the 0.3 threshold (0.2 for hihat).
  Calibrating the grid to the drum hits instead of the mono onsets
  (`DRUM_GRID_CALIB`, off) did not help: the grids differed by 4-6 ms.
- cqt on sf2 (`CQT_MAX_MIDI`, `CQT_HIGH_GHOSTS`). The SoundFont guitar
  and bass have strong 7th-8th harmonics: 60% of the g6 cqt notes were
  ghosts at midi 91-105 or 34-36 semitones over a sounding note. Notes
  above C7 are dropped (the test songs reach 88), and a note 34 or 36
  semitones over a note with 3x its salience is a ghost (2x, as for the
  lower harmonics, cost g4 sf2 0.014).
- Synth mono onsets read about 21 ms early (the centred 2048-sample
  flux window peaks before a sharp attack). The grid is calibrated to
  the median onset, so the offset cancels and the synth mono rows stay
  at 0.97-1.0; no change was made.

#### Mono on mixes and stems, cqt weak fundamentals, drum fallback, before and after

Third pass (2026-12-12), same commands as above (F1 / part F1). Before
is the second pass's result. Every row not listed moved by under 0.0005;
basic-pitch notes did not move at all.

| Row | Before | After | Change |
|---|---|---|---|
| g6 mono, mix, synth (all 6 tempos) | 0.125-0.156, melody 0.00 | 1.000 | `MONO_BANDS` |
| g6 mono, mix, sf2 (all 6 tempos) | 0.315-0.422, melody 0.00 | 0.962-0.988 | `MONO_BANDS` |
| g6 mono, stems, synth (all 6 tempos) | 0.125-0.172 | 0.963-1.000 | `STEM_PITCH_MONO` |
| g6 mono, stems, sf2 (all 6 tempos) | 0.333-0.422 | 0.975 | `STEM_PITCH_MONO` |
| g2 mono, mix, synth / sf2 | 0.753 / 0.356 | 1.000 / 0.833 | `MONO_BANDS` |
| g2 mono, stems, synth / sf2 | 0.753 / 0.360 | 0.833 / 0.907 | `STEM_PITCH_MONO` (synth bass 0.560 to 0.550) |
| g3 mono, mix, synth / sf2 | 0.033 / 0.193 | 0.542 / 0.544 | `MONO_BANDS` |
| g3 mono, stems, synth / sf2 | 0.033 / 0.193 | 0.329 / 0.575 | `STEM_PITCH_MONO` (sf2 chords 0.036 to 0.000) |
| g4 mono, mix, synth / sf2 | 0.000 / 0.171 | 0.114 / 0.264 | `MONO_BANDS` (bass) |
| g4 sf2 mono, stems | 0.206 | 0.254 | `STEM_PITCH_MONO` (bass 0.720 to 0.833) |
| g7 mono, mix, synth / sf2 | 0.377 / 0.480 | 0.867 / 0.887 | `MONO_BANDS` |
| g7 mono, stems, synth / sf2 | 0.377 / 0.460 | 0.869 / 0.730 | `STEM_PITCH_MONO` |
| g4 synth drum F1, basic-pitch / mono, stems | 0.546 / 0.551 | 0.642 / 0.642 | `DRUM_FALLBACK_HPSS`, `DRUM_FALLBACK_THRESH` |
| g6 sf2 cqt (60, 85, 106, 128, 150, 174) | 0.188-0.228 | 0.252-0.410 | `CQT_OWN_LOW` (bass 0.60-0.80 to 0.81-0.93) |
| g2 sf2 cqt | 0.430 | 0.516 | `CQT_OWN_LOW` (bass 0.538 to 0.867) |
| g3 sf2 / synth cqt | 0.721 / 0.769 | 0.740 / 0.781 | `CQT_OWN_LOW` (bass) |
| g4 sf2 / synth cqt | 0.220 / 0.478 | 0.298 / 0.484 | `CQT_OWN_LOW` (sf2 bass 0.480 to 0.724) |
| g7 sf2 cqt | 0.364 | 0.484 | `CQT_OWN_LOW` (bass 0.489 to 0.667) |
| g2 synth cqt | 0.817 | 0.800 | `CQT_OWN_LOW`: one bass note read 90 ms late |
| g6 @ 150 / 174 synth cqt | 0.638 / 0.628 | 0.630 / 0.586 | `CQT_OWN_LOW`: bass notes found, but quantized a 16th late |

Net over all rows: mono F1 +22.19 (melody +31.24, bass +16.15), cqt F1
+1.13 (bass +1.79), drum F1 +0.19.

Causes and fixes:

- Mono on stems read the summed stems (`STEM_PITCH_MONO`). With
  `STEM_PITCH = "hybrid"` the notes come from the stems summed back, and
  a one-f0 detector reads only the louder bass from that sum: every mono
  stems row had melody F1 0.00. The mono method now reads each stem on
  its own (`STEM_PITCH_MONO = "stems"`; empty string: follow
  `STEM_PITCH`).
- Mono on a mix locked onto the bass (`MONO_BANDS`). Autocorrelation
  picks the bass period, or a 2nd-4th bass harmonic, whenever bass and
  lead sound together. When the band under `MONO_BAND_LOW_HZ` (180 Hz)
  holds at least `MONO_BAND_MIN_RMS` (0.15) of the mix level and gives
  4 or more bass notes, the lead is read from the mix high-passed at
  `MONO_BAND_HARM` (3.5) times the median bass f0 (at least 200 Hz),
  searching f0 down to `MONO_BAND_FLOOR` (0.7) of that corner, and the
  split is kept only if at least `MONO_BAND_OVERLAP` (0.5) of the lead
  notes sound over a bass note. A corner at 3.0x the bass and a floor of
  0.9 gave g3 sf2 0.444 and g7 sf2 0.790; 3.5x / 0.7 gives 0.544 and
  0.887, but costs g7 synth 0.026 (its triangle lead has weak upper
  harmonics, so some notes fall under the high-pass).
- Synth drums on the mix fallback (`DRUM_FALLBACK_HPSS`,
  `DRUM_FALLBACK_THRESH`). With the drum stem silent, the three drum
  components took the strums, pad and lead as well: the pitched parts
  alone gave 138 hits. A soft median-filter percussive mask
  (`DRUM_HPSS_TIME` 0.2 s against `DRUM_HPSS_BINS` 17 bins,
  `DRUM_HPSS_POWER` 1) removes the held partials, and the peak
  thresholds are doubled, as the masked mix still keeps strum attacks.
  The mask alone gave 0.588, the doubled thresholds without it 0.43.
  Hits 60-70 ms apart from the summed synth parts, which quantize to the
  16ths between the eighth-note hihats, are the main remaining error.
- cqt missed weak fundamentals (`CQT_OWN_LOW`, `CQT_ODD_RATIO`). The
  SoundFont saw bass and guitar carry more energy at the 2nd harmonic
  than at the fundamental, so the own-energy gate (0.3 of the harmonic
  sum) dropped the real note and kept its octave. Lowering the gate to
  0.2 for all notes gained 0.56 net but brought sub-harmonic ghosts
  back on synth (g2 synth bass 0.903 to 0.690). The lower gate now needs
  both the 2nd and 3rd harmonics at comparable levels (each at least
  0.3 of the other) and a peak across pitch: the ghost a 12th or an
  octave under a real note lacks one of the two partials, and a low
  note's spread into the next semitone is no peak.
- Lower harmonic-ghost ratio for bass notes, tried and dropped. Removing
  basic-pitch notes 24 or 28 semitones over a bass note at 1.4x (not
  2x) its amplitude cut g4 chord false positives (sf2 chords +0.015)
  but also melody notes two octaves over the bass (g6 melody 1.00 to
  0.96, g7 synth 0.78 to 0.44; net F1 -0.67; at 1.0x, -3.23).
- g4 sf2 lead (basic-pitch melody 0.597 mix, 0.438 stems) is not a
  selection error: 8 of the missed lead notes are not in basic-pitch's
  output at all, and the melody salience at those pitches is 0.00-0.09.
  The saw lead is masked by the guitar and pad in the SoundFont mix. 3
  more are lead notes the split gives to chords. The g4 sf2 chord part
  has 158 notes for 108; most false ones are re-onsets of held pad and
  guitar notes (39) and bass harmonics (13); onset-posterior features did not separate the
  re-onsets from real re-strikes.

#### Ghost notes, bass in other, fast drums

Measured on 2026-12-13 with `--methods mono --stems` on g4, g6 and g7,
both renderers (32 runs), before and after these changes:

- Ghost notes. A segment no longer than the attack lead puts its onset
  at its own end, so it became a zero-length note, mostly at the pitch
  of the note before it, just before each note change (a mono bass read
  0.865 F1 in `tests/test_transcribe_mono.py`). `detect_mono` now drops
  such a segment when it repeats the previous pitch, unless the merge or
  glide steps extend it.
- Bass in "other". Demucs leaves a synth render all in "other" (no bass
  stem). With no bass stem, "other" is now read as a mix, so the mono
  method splits it into bass and lead bands (`MONO_BANDS`).
- Fast drums. The duplicate-hit drop (`DRUM_DUP_GAP`, 0.1 s) would also
  drop real 16ths over 120 bpm. `transcribe_stems` re-detects the hits
  with a gap of `DRUM_DUP_16TH` (0.8) of a 16th at the fastest tempo
  when that is shorter (a 170 bpm 16th hihat test keeps 90% of hits;
  the 0.1 s gap keeps fewer).
- Grid ties. `_constant_grid` sorts a tied run of beat candidates by
  their real offset (no change on the songs).
- Bass under a low pad. The g4 pad holds E3/F3 (165-175 Hz), inside the
  bass band (under `MONO_BAND_LOW_HZ`, 180 Hz), and pulls the bass f0
  off (C3 read as D3, G2 as F2; 6 of 32 bass notes right on synth).
  Each bass segment is read again through a 140 Hz low-pass
  (`MONO_BASS_ALT_HZ`); that reading wins when it is under C3
  (`MONO_BASS_ALT_MAX_HZ`) and not an octave of the first one. g4 synth
  mono (mix): bass F1 0.19 to 0.69, note F1 0.114 to 0.283; no other
  run of the 24 mono runs on g1-g7 changes. Tried and dropped: a fixed
  140 or 150 Hz corner (g4 bass 0.93, but g2 and g6 bass lines reach
  the pad's range: mean F1 -0.002 to -0.004); letting the 140 Hz
  reading win on octaves too (g4 sf2 bass 0.81, g7 sf2 F1 0.804 to
  0.695, mean -0.003); the same trick on the lead band, a second band
  high-passed at 500-700 Hz (it reads the 3rd harmonic of lower leads:
  g6 sf2 melody to 0.0, mean F1 -0.15 to -0.26).
- Kick on the bass attack. The g4 kick lands on every bass downbeat
  and its 50-55 Hz thump read as the bass (C3 and A2 read as G#1 and
  A1); the hihat 8ths then split the held note into same-pitch pieces
  that no longer merge with the mis-read head. A bass-band segment's
  f0 is now read from 0.12 s after its start (`MONO_BASS_PITCH_SKIP`,
  when the segment is long enough). Bass F1 on the 24 mono mix runs:
  g2 sf2 0.938 to 1.0 (no drums: the SoundFont bass's attack), g4 sf2
  0.714 to 0.829, g6 sf2 at 60 bpm 0.969 to 1.0, g4 synth 0.688 to
  0.656; mean note F1 0.8385 to 0.8407. Skips of 0.05-0.2 s were
  tried; 0.12 is best. A kick that rings 150 ms or longer still wins
  (a synthetic test: bass F1 0.0-0.18 with the skip, 0.0-0.33
  without), so this helps short kicks and bass attacks only.

- Missing fundamental in the bass band. The pad's chord tones leak
  under the 180 Hz low-pass, and a bass note plus a pad tone a fifth or
  a third above it repeat at their common sub-harmonic (A2 + E3 at A1,
  F2 + A3 at F1), which the autocorrelation reads for the whole
  segment. A bass-band reading whose own band holds under
  `MONO_BASS_OWN_MIN` (0.04) of the energy one octave up moves up an
  octave (`_fill_fundamental`, up to two steps). Played bass notes on
  g2-g7 hold at least 0.089, the g4 ghosts at most 0.021. Mix only:
  Demucs bass stems have weak fundamentals (correct notes down to
  0.001), so the stem path is left alone.
- Octave splits on a fading SoundFont bass. The fundamental of a held
  sf2 bass note fades under its 2nd harmonic, so the pitch tracker cut
  each held E2 about 0.42 s in, and the E3 tail became an extra note
  (g6 sf2 at 60 bpm: 16 extras). With `MONO_BASS_OCTAVE_HOLD` a move by
  whole octaves no longer splits a bass-band segment, and a segment
  whose probe readings differ by whole octaves keeps the lowest
  (`_segment_pitch_low`). The lead band's corner is still taken from
  the bass read without the hold: dropping the octave tails moved the
  g3 sf2 median from 45 to 44 and its lead F1 from 0.448 to 0.377.
  Taking the upper median instead cost the g6 rows up to 0.12.

The two fixes, from the 0.870 state: g4 synth mono 0.275 to 0.333
(bass 0.656 to 0.889), with stems 0.279 to 0.337 (bass 0.677 to 0.918),
g4 sf2 mono 0.294 to 0.304 (bass 0.829 to 0.914), g6 sf2 mono at 60 and
85 bpm 0.859 to 0.899, g7 sf2 mono 0.804 to 0.833, g2 sf2 mono 0.877 to
0.909, g3 sf2 mono 0.447 to 0.459; no row of the 48 mono runs drops (mean
F1 0.8510 to 0.8568).

- Chord part over the lead band's corner (g4 lead). The corner (about
  330 Hz) sits under g4's guitar strums (C4-F4), so the one-f0 reader
  followed the chord tones, not the saw lead at E5-E6 (melody F1 0.03).
  `_lead_band` first (round 2, replaced by the adaptive choice below)
  also read the band from a corner `MONO_LEAD_ALT_K` (1.7) times higher and kept that line when its mean step between
  notes is smaller and it holds at least `MONO_LEAD_ALT_KEEP` (0.7) of
  the first band's notes. A chord part makes the line jump between its
  tones; on a lead the first corner reads well, the higher band reads
  the 3rd harmonic or drops notes (g2, g6 and g7 keep the first corner;
  g7 synth: 9 notes against 92). g4 synth mono 0.333 to 0.502 (melody
  0.030 to 0.971), with stems 0.337 to 0.504, g4 sf2 mono 0.304 to 0.381
  (melody 0.091 to 0.444), with stems 0.255 to 0.315, g3 sf2 mono 0.459
  to 0.585 (melody 0.448 to 0.844), g3 synth mono 0.520 to 0.544; g3 sf2
  mono with stems 0.599 to 0.595 is the only loss. Mean F1 over the 48
  mono runs 0.8568 to 0.8697, melody 0.8603 to 0.9213. The factor has
  little room: at 1.5 the g6 sf2 lead at 60 bpm picks the higher band
  (melody 0.85 to 0.14) and g4 synth keeps the chords; at 2.0 g6 synth
  at 60 bpm drops to 0.0 (g4 sf2 melody would reach 0.47). Tried and
  dropped: a fixed 520-600 Hz corner (loses g6 and g7); CQT skyline,
  interval relations, periodicity, band energy, harmonicity and
  polyphony scores as per-song selectors; a third voice from CQT notes
  between the bands, gated on polyphony (g4 +0.04-0.07, g6/g7/g2 down
  to -0.12, and the gate does not separate the songs); a strum detector
  counting mid-band bins that rise together at a note's onset (wrong
  g4 reads score lower than right g6 reads).
- Adaptive lead-band corner (replaces the fixed 1.7). `_lead_band`
  reads the band at the first corner and at `MONO_LEAD_CORNERS` (1.3,
  1.7, 2.2) times it, and scores each reading (3 notes or more):
  (median CQT level of its notes in the input / the loudest reading's)
  squared, times (1 - share of steps over `MONO_LEAD_LEAP`, 5,
  semitones). A band above the lead reads its upper partials, which are
  much quieter than the lead (g6 sf2 at 60 bpm: level 43 at the first
  corner, 6-14 above it); a chord part makes the line leap (g4 synth
  first corner: 12 leaps in 38 notes). The lowest corner whose score is
  within `MONO_LEAD_TOL` (0.2) of the best wins: higher corners also
  drop the lead's lowest notes (g3 synth: lead F1 0.91 at 1.1-1.2, 0.70
  at 1.9), so a near tie goes to the lower band. The corners were
  checked offline on the 40 recorded lead-band calls of the mono eval
  (raw lead F1 per corner, 0.8 to 2.6): mean 0.900 on the default
  corners, 0.897 and 0.898 with the corners moved by -0.2 (1.1, 1.5,
  2.0) and +0.2 (1.5, 1.9, 2.4), against 0.891 for the round-2 rule.
  One row moves under the shift: g4 sf2 mono picks 1.5 on the -0.2 grid
  (lead 0.27, 0.45 on the default corners); its 1.5 and 2.0 reads have
  the same level, leaps and key fit. Eval: g4 sf2 mono with stems
  0.315 to 0.339 (melody 0.388 to 0.455), g3 synth mono 0.544 to 0.603
  (melody 0.730 to 0.886), g3 sf2 mono 0.585 to 0.589, with stems 0.595
  to 0.599; no other row changes. Mean F1 over the 48 mono runs 0.8697
  to 0.8716, melody 0.9213 to 0.9256. Tried and dropped: counting the
  notes a higher band lost against the first one as errors (g4 sf2 with
  stems took 1.3, 0.315 to 0.250); a key-fit factor (fit to the best
  diatonic scale; it moves g4 sf2 mono to 2.2 on the default corners
  but to 1.1 on the -0.2 grid); taking the reading that agrees most with
  the other passing ones (mean 0.879, g7 synth lead 0.74 to 0.15).
- Bass stem pitch skip. With `--stems`, mono reads the bass stem with
  `detect_mono(..., pitch_skip=MONO_STEM_BASS_PITCH_SKIP)` (0.12 s, as
  on the mix's bass band): the stem keeps the kick's attack, and an
  octave-up first frame split re-played notes. g4 sf2 with stems 0.339
  to 0.348 (bass 0.667 to 0.676), g6 synth with stems at 85 bpm 0.963
  to 0.975, at 128 and 150 bpm 0.988 to 1.000; no row drops. Mean F1
  over the 48 mono runs 0.8716 to 0.8725, bass 0.9605 to 0.9630.
  Tried and dropped: holding the previous note's octave on the stem bass
  (g4 sf2 bass 0.68 to 0.88, but g3 lost 0.06: the hold kept octave
  slips on g3's last sf2 note and on a synth note at 4.5 s).
  `detect_mono` keeps two switches for this, both off by default:
  `MONO_STEM_BASS_HOLD_CUTS` (still split a segment where the octave
  changes) and `MONO_STEM_BASS_HOLD_OWN` (skip a lower reading whose
  own octave holds less than that share of the energy). Hold plus
  cuts: g4 sf2 with stems 0.348 to 0.382 (bass 0.676 to 0.704), g3
  sf2 and g2 sf2 unchanged, but g3 synth with stems 0.613 to 0.601
  and g6 synth with stems at 174 bpm 1.000 to 0.988, so it fails the
  no-drop rule. Hold with an energy gate of 0.05 or 0.09 (no cuts):
  g4 sf2 with stems 0.402 (bass 0.812), but g3 sf2 with stems 0.599
  to 0.585.
  The energy gate together with the octave cuts (gate 0.02, 0.05 or
  0.09, all three the same): g4 sf2 with stems 0.348 to 0.361 but bass
  0.676 to 0.667, no other row changes, so it fails the no-drop rule
  too. The hold stays off.
- Tried and dropped: a top-of-mix factor for the lead corner (to make
  g4 sf2 mono take 2.2: lead F1 0.451 at the chosen 1.7, 0.611 at
  2.2). Each reading's score was also multiplied by (0.2 + share of
  its notes on the band's top pitch) ** 0.5, where a note is on top
  when its pitch is within a semitone of the highest CQT bin, above
  the band floor, holding at least 0.3 of the strongest level over the
  note. On g4 sf2 mono 0.3 of the 1.7 reading's notes are on top (it
  follows a chord tone under the lead), 0.5 of the 2.2 reading's. On
  the 40 recorded lead-band calls only g4 sf2 mono moved, on the
  default corners and with the corners moved by +0.2 (0.432 to 0.563)
  or -0.2 (unchanged); eval: g4 sf2 mono 0.381 to 0.429, mean F1 over
  the 48 mono runs 0.8725 to 0.8735, no row lower. But it broke
  `test_lead_band_keeps_a_clean_lead_on_a_shifted_grid`: a clean lead
  alone in the band has strong upper partials, so the reading of a
  partial (MIDI 82 for 64) was on top and won. Counting a note as on
  top also when the top bin is its own partial (0, 12, 19, 24, 28, 31,
  34 or 36 semitones up) fixes the test but removes the gain (mean
  0.8725, no row changes): the g4 lead sits about an octave or a
  twelfth above the chord tone, so the chord-tone reading is on top
  too. A factor for the note count of a reading ((n / most notes) **
  0.5, tolerance 0.1) gave the same picks on the 40 calls on the
  default corners but lost on the -0.2 corners (mean lead F1 0.8966
  to 0.8909).
- Lead-band f0 probes. The lead band reads each segment's f0 at
  `MONO_LEAD_PROBES` (6) evenly spaced frames and drops the first, the
  attack (`detect_mono(probes=...)`, `_segment_pitch(probes=...,
  skip_first=...)`), instead of the median of 3 frames. Cause of the
  g4 sf2 lead errors: the guitar strums (chords G3-F4) put partials
  at C5-G5 as strong as the quiet sf2 lead, and the autocorrelation of
  a lead note plus a near partial peaks between the two (F#5, G#5,
  A#5 reads). With the guitar left out of the render, the 1.7 reading
  scores lead F1 0.93 (0.45 in the full mix). Eval: g4 sf2 mono 0.381
  to 0.429 (melody 0.444 to 0.611), g7 sf2 mono 0.833 to 0.872, g7
  synth mono 0.836 to 0.848, g2 sf2 mono 0.909 to 0.917; no row lower.
  Mean F1 over the 48 mono runs 0.8725 to 0.8747. The "other" stem
  keeps 3 probes (`MONO_STEM_LEAD_PROBES`): 6 there moved g4 sf2 with
  stems 0.348 to 0.275 (melody 0.455 to 0.194). The g4 gain is a corner
  change (1.7 to 2.2: 1.7 now scores 0.66 against 1.0, was 0.91): on
  the 40 recorded lead-band calls with the corners moved by -0.2 or
  +0.2 g4 sf2 stays at 0.26-0.45, while the g7 gain (+0.07 lead F1)
  holds on every grid. Tried and dropped on the same calls: 5 or 7
  probes (no change); the most common semitone of 5 or 7 probes (+0.002
  mean); 4 probes minus the first (g4 0.444); 8 minus the first (g4
  0.423); a fixed `pitch_skip` on the lead band, 0.01-0.18 s (g7 +0.03
  to +0.11 everywhere, but g4 sf2 flips between 0.35 and 0.61 from one
  value to the next); re-pitching each lead note from a
  background-removed CQT argmax (mean -0.2 to -0.44); re-pitching each
  note to the strongest harmonic-sum FFT peak within 0.6-2 semitones of
  its reading, on the band or the raw mix, with energy gates and a
  0.1-0.3 s minimum length (g4 sf2 +0.03 to +0.11, but every g6 sf2
  row -0.08 to -0.17: its sf2 G4 notes move to F#4); a tie rule that
  lets the lower corner win only when its line is as smooth (g3 or g4
  synth lose); taking, per onset, the pitch of the best-scoring corner
  when its f0 is above that corner (g4 +0.056, g3 synth -0.056).
- Tried and dropped: chord-partial notches in the lead band. Per lead
  note, the 3 or 4 loudest CQT semitones between D3 and the band
  corner (level at least 0.3 or 0.5 of the loudest) are taken as the
  chord. Their partials (12, 19, 24, 28 and 31 semitones up) that lie
  0.5-1.5 semitones from the reading (or also on it) are zeroed in the
  note's spectrum (0.3 or 0.6 semitones wide). The f0 is then read
  again and kept when within 2 semitones. On the 40 recorded lead-band
  calls the gate fired on g4 sf2 only, and no other row moved. But the
  change moves the corner choice: on the default corners g4 sf2 lead F1
  went from 0.611 to 0.37-0.42 (mean -0.007 to -0.009). On the corners
  moved by -0.2 it went from 0.263 to 0.289. On the corners moved by
  +0.2 it went to 0.289, or to 0.459 at one setting only. The gain does
  not hold across the corner shifts.
- Tried and dropped: the same chord-partial test applied after the
  corner choice, so the choice cannot move. A chosen lead note within 1
  semitone of a chord partial (3 or 4 chord tones) moves to the louder
  CQT neighbour (+/-1 semitone, not itself a partial) when that
  neighbour is at least 1.0 or 1.5 times as loud. The gate fired on 37
  to 41 g4 sf2 notes, and 1 to 6 moved. On the default corners g4 sf2
  stayed at 0.429 (melody 0.611). On the corners moved by -0.2 or +0.2
  it fell from 0.338 to 0.327 (melody 0.324 to 0.267): the louder
  neighbour is often a chord partial that the partial list misses.
- Tried and dropped: other Demucs models for the stems path (mono, 48
  rows, baseline mean 0.8747, g4 sf2 mono+stems 0.348, melody 0.455,
  bass 0.676).
  - `htdemucs_6s` on g4 sf2: the bass stem is much cleaner (bass F1
    0.909), but the lead is split over other, guitar and piano. Note F1
    was 0.325 from other alone and 0.337 with guitar and piano added
    back (melody 0.256-0.333). The guitar or piano stem alone as the
    lead stem gives 0.256 or 0.294.
  - `htdemucs` with `--shifts 5 --overlap 0.5` on g4 sf2: 0.377.
  - `htdemucs_ft` for all stems: g4 sf2 0.355 in the full run (0.424 on
    a single-file run), mean 0.8742. g1 sf2 falls from 0.712 to 0.568,
    g3 synth from 0.613 to 0.553 and g7 sf2 from 0.793 to 0.751. Adding
    `--shifts 3` changes nothing on g4.
  - `htdemucs_ft` bass with the `htdemucs` other stem: mean 0.8785 and
    g4 sf2 0.424 (melody 0.583, bass 0.914). But g3 synth falls from
    0.613 to 0.545: the ft bass stem misreads its bass (0.857 to 0.579).
  - `htdemucs` bass with the `htdemucs_ft` other stem: mean 0.8715.
  - The two bass stems averaged, with the `htdemucs` other stem: mean
    0.8786, 0.8795 and 0.8797 at an ft weight of 0.35, 0.5 and 0.65.
    g4 sf2 rises to 0.394-0.424 and g2 synth to 0.926-0.943. But g3 sf2
    falls from 0.599 to 0.585 at every weight (bass 1.0 to 0.938).
    It also needs two Demucs runs per file.


| Run | Before | After |
|---|---|---|
| mean note F1 (32 runs) | 0.827 | 0.892 |
| mean melody / bass F1 | 0.839 / 0.912 | 0.924 / 0.970 |
| g4 synth mono, stems | 0.000 | 0.504 |
| g4 synth mono (mix) | 0.113 | 0.502 |
| g4 sf2 mono (mix), note / bass F1 | 0.262 / 0.714 | 0.429 / 0.914 |
| g6 synth mono, 6 tempos | 0.87-0.96 | 0.95-1.00 |
| g6 sf2 mono at 60 / 85 bpm | 0.811 / 0.826 | 0.899 / 0.899 |
| g7 sf2 mono | 0.791 | 0.872 |
| g7 synth mono, stems | 0.893 | 0.905 |
| g7 synth mono | 0.863 | 0.848 |
| g4 drum F1, sf2 / synth | 0.741 / 0.739 | 0.741 / 0.739 |
| g2 / g3 synth mono (mix, no stems) | 0.917 / 0.513 | 1.000 / 0.544 |

g7 synth mono is the one loss. The lead band's high-pass corner is
`MONO_BAND_HARM` times the median bass pitch. The ghost notes pulled
that median from MIDI 45 down to 43, so g7 read its lead through a
lower corner; the median weighted by note length is 45 with or without
the ghosts. Lowering `MONO_BAND_HARM` to win it back (3.1 or 3.3, not
3.5) moves g7 synth mono to 0.879-0.886 but g7 sf2 mono down to
0.699-0.780 and the g4 melody to 0.0; the mean moves by 0.001-0.002, so
the corner stays.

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
| g4 sf2, Demucs drum stem, quantized in the `.tune` | 0.74 | any piece 0.84; stem bleed repeats hits 85-100 ms later, and the duplicate drop removes them (0.72 without it) |
| g4 synth | 0.74 | Demucs leaves the synth drums in "other" (drum stem RMS 0.001); the mix fallback finds them after a percussive mask (any piece 0.77; 0.54 without the mask, 0.00 before the fallback) |

Tempo with stems matched the mix run on every song (g6 at 60 included);
the drum stem's onsets
matter more on real recordings (below).

#### Partial-only chord parts, before and after

Measured 2026-12-14 on cached renders and stems, 96 rows (basic-pitch and
mono, mix and stems, both renderers). A lever stays only if its method's
mean rises and no row falls by more than 0.01 F1 (the runs are
deterministic on cached audio, so 0.01 is about one note in a 100-note
song).

Baseline before this round (basic-pitch, F1 mix / stems):

| Song | synth | sf2 |
|---|---|---|
| g1 | 1.000 / 1.000 | 0.896 / 0.923 |
| g2 | 0.952 / 0.971 | 0.719 / 0.741 |
| g3 | 0.754 / 0.733 | 0.779 / 0.749 |
| g4 | 0.771 / 0.751 | 0.668 / 0.653 |
| g5 | 1.000 / 1.000 | 0.961 / 0.938 |
| g7 | 0.895 / 0.887 | 0.814 / 0.805 |
| g6 @ 60/85/106/128/150/174 mix | 0.941/0.947/0.976/0.970/0.958/0.964 | 0.842/0.889/0.874/0.879/0.874/0.870 |
| g6 @ 60/85/106/128/150/174 stems | 0.975/0.969/0.987/0.987/0.994/0.975 | 0.831/0.920/0.914/0.936/0.894/0.907 |

Means: basic-pitch 0.8830 mix, 0.8933 stems; mono 0.8735 mix, 0.8780
stems (48-row mono mean 0.8757). On the sf2 rows most basic-pitch false
notes were chord-voice notes at a harmonic of a sounding bass or melody
note (g2 sf2: 89 notes for 50, chords at +28, +12 and +19 over the bass;
g7 sf2: 37 chords at +12). Share of chord-voice notes that start while a
bass or melody note sounds 12, 19, 24, 28, 31, 34 or 36 semitones below:
0.87-1.00 on the songs with no chord part (g2, g6, g7 sf2, mix and
stems, 0 true chord notes among them), 0.30-0.65 on the songs with one
(g3, g4). Velocity relative to the partner does not separate them: many
true g3/g4 chord notes are at 0.6 of the partner or less.

- Kept: `drop_ghost_chords` (`GHOST_CHORDS`, share 0.8, at least 4
  notes) runs on the final notes of the mix path (`transcribe_samples`)
  and the stems path (`transcribe_stems`, after the bass stem's notes
  are in). When at least 80 % of the chords voice is partials, those
  notes go. basic-pitch mean 0.8830 to 0.9219 (mix) and 0.8933 to
  0.9213 (stems); no row falls, mono unchanged. A power-chord part
  (roots, fifths and octaves over the bass) would read as partials; since
  2026-12-15 the velocity guard keeps it (see the next section).

| Row (sf2) | mix | stems |
|---|---|---|
| g2 | 0.719 / 0.943 | 0.741 / 0.926 |
| g7 | 0.814 / 0.932 | 0.805 / 0.907 |
| g6 @ 60 | 0.842 / 0.976 | 0.831 / 0.927 |
| g6 @ 85 | 0.889 / 0.970 | 0.920 / 0.982 |
| g6 @ 106 | 0.874 / 0.958 | 0.914 / 0.988 |
| g6 @ 128 | 0.879 / 0.964 | 0.936 / 0.982 |
| g6 @ 150 | 0.874 / 0.975 | 0.894 / 0.969 |
| g6 @ 174 | 0.870 / 0.975 | 0.907 / 0.938 |

- The remaining g3/g4 basic-pitch misses: of the missed piano notes, 18
  (g3 synth) and 16 (g3 sf2) have a detector note at an octave or a
  twelfth of them at the same onset, and 9 (g3 synth) fall inside a
  held detector note of the same pitch. 21 missed g4 synth guitar notes
  are re-strikes inside a held detector note, while 20 chord re-onsets
  are false: the detector splits held guitar notes at the wrong places.
  Not tried further: the onset-posterior features already failed to
  tell re-onsets from re-strikes (above).
- Dropped: `MONO_MERGE_DIP` 0.35 (from 0.5), to join the g7 sf2 stems
  lead re-onsets (42 of the 50 false melody notes): g7 sf2 stems 0.784
  to 0.787 only, g4 sf2 0.429 to 0.371 (mix) and 0.395 to 0.321 (stems).
- Dropped: `MONO_MERGE_MAX` 0.4 s (from 0.28): g2 synth stems +0.035,
  g6 @ 85 synth stems +0.049, g7 synth +0.027, but g6 @ 150 and 174 fall
  0.02-0.046 (repeated eighths merge) and g1 synth 0.016.
- Dropped: a second merge window for long-held notes (a split 0.9 s or
  more after the previous segment start, no level dip), aimed at the
  g7 sf2 stems lead, whose false notes are re-onsets about 1.2 s into
  held notes. g7 sf2 did not move, while g4 sf2 stems fell 0.395 to
  0.318 and g6 @ 60 sf2 mix 0.899 to 0.852.
- Dropped: `htdemucs --shifts 5 --overlap 0.5` for every render (the
  g4 lead test; the earlier g4-only run gave 0.377, no 48-row mean).
  With the current code, mono+stems mean 0.8780 to 0.8811 (g4 sf2 0.395
  to 0.403, g6 @ 85 synth +0.044, g7 sf2 +0.020), but g7 synth falls
  0.936 to 0.904 and g3 synth 0.635 to 0.618. basic-pitch+stems mean
  falls 0.9213 to 0.9135 (g6 @ 60 sf2 0.927 to 0.876, g3 sf2 -0.029, g1
  sf2 -0.027). Separation costs about 5 times as much on the CPU (about
  2 minutes a song).
- Stems path: Demucs now runs on the CPU when `CUDA_VISIBLE_DEVICES`
  hides every GPU (`stems.auto_device`). The Windows Python reached
  through WSL interop does not inherit that variable, so before this it
  chose CUDA even under a CPU-only run.

#### Chord tones on the bass's harmonics, held-note splits (2026-12-15)

Same method as above: cached renders, stems and posteriors, 24 rows per
method, keep rule unchanged. The stems rows of this round's baseline came
from a fresh Demucs pass: basic-pitch+stems 0.9168 and mono+stems 0.8767
(0.9213 and 0.8780 above); basic-pitch 0.9219 and mono 0.8735 match.

| Lever | Status | Result |
|---|---|---|
| Power-chord guard in `drop_ghost_chords` (`GHOST_CHORDS_VEL` 0.8) | Kept | The partials' median velocity is 0.56-0.72 of the note under them on every eval song (90th percentile at most 0.77); a played power chord is as loud as the bass. The filter now keeps the chords voice when that median ratio is 0.8 or more. No row moves; the new test with a root-fifth-octave part over the bass failed before and passes now. |
| Harmonic-ghost filter off (diagnostic) | Not kept | The g3 misses are chord roots and fifths at +12/+19 over the bass that `_drop_harmonic_ghosts` drops (their amplitude ratio, 2.0-2.8, overlaps the true ghosts'). With the filter off basic-pitch falls 0.9219 to 0.9187 and basic-pitch+stems 0.9168 to 0.9070 (9 rows fall). |
| Ghost kept when a non-ghost note 1-4 semitones away starts with it (first version) | Dropped | basic-pitch 0.9219 to 0.9251, stems 0.9168 to 0.9195 (g3 synth +0.068), but g6 @ 150 sf2 falls 0.018 (mix) and 0.024 (stems) and g6 @ 60 sf2 stems 0.016: a partial next to the melody note was kept. |
| Same, with ghost and neighbour both under the highest note struck with them (`HG_CHORD_KEEP`) | Kept | basic-pitch 0.9219 to 0.9260, basic-pitch+stems 0.9168 to 0.9207, no row falls. g3 synth 0.754 to 0.815 (chords 0.535 to 0.700), g3 sf2 0.779 to 0.810, g3 stems +0.032/+0.049, g4 rows +0.002 to +0.007. |
| Same-pitch split joined when the level does not rise at the boundary (`MONO_MERGE_RISE` 1.2, melody register, 0.32 s or more after the note start) | Kept | For the g7 sf2 stems lead (false re-onsets about 0.45 s into held flute notes, past `MONO_MERGE_MAX`). mono 0.8735 to 0.8873, mono+stems 0.8767 to 0.8880, no row falls more than 0.01 (g5 synth -0.008). g7 sf2 stems 0.784 to 0.833 (melody 0.636 to 0.704), g1 sf2 0.712 to 0.800, g2 sf2 0.917 to 0.980, g5 sf2 0.908 to 0.952, g7 synth 0.848 to 0.894. |
| Same at ratio 1.1 | Dropped | mono 0.8830, mono+stems 0.8835 (smaller gains); g1 synth stems still falls 0.016. |
| Same without the register and 0.32 s limits | Dropped | At ratio 100 (forced on) g7 sf2 bass falls 1.0 to 0.667: a SoundFont bass decays and re-attacks with no level rise. Without the 0.32 s minimum g1 synth stems falls 0.016: repeated E4 eighths 0.3 s apart join. |
| Level-dip test added to the late join | Dropped | No row moved (same as without it). |

A first version compared the level around the note onset, which sits one
attack lead (1024 samples) after the segment boundary, so the join never
fired (no row moved even when forced on); it now reads the level around
the boundary.

Not done this round: an octave/twelfth correction for the g4 misses. The
g4 guitar re-strike detector came in the next round (below). The g3
octave/twelfth misses were the harmonic-ghost drops fixed above.

Means with both kept levers on (one full run, every row): basic-pitch
0.9219 to 0.9260, basic-pitch+stems 0.9168 to 0.9207, mono 0.8735 to
0.8873, mono+stems 0.8767 to 0.8880; no row falls by more than 0.01.

Gate: g2 sf2 basic-pitch raised from 0.80 to 0.85 (measured 0.943).

#### Re-strike splits, re-onset joins (2026-12-15)

Same method and keep rule (24 rows per method, no row may fall by more
than 0.005, the mean must rise). The stems rows come from the current
stems cache, a later Demucs pass than the one above: basic-pitch+stems
starts at 0.9245 and mono+stems at 0.8902 (0.9207 and 0.8880 above);
basic-pitch 0.9260 and mono 0.8873 match.

| Method | Start | Re-strike split | Re-onset join (final) |
|---|---|---|---|
| basic-pitch | 0.9260 | 0.9264 | 0.9276 |
| basic-pitch+stems | 0.9245 | 0.9249 | 0.9258 |
| mono | 0.8873 | 0.8873 | 0.8873 |
| mono+stems | 0.8902 | 0.8902 | 0.8902 |

| Lever | Status | Result |
|---|---|---|
| Re-strike split (`_split_restrikes`): cut a held note where the energy at its own frequency rises `RESTRIKE_RISE` 2.0 times and the onset head peaks 0.45 or more there; not in bass notes, only under a note sounding more than 2 semitones higher (not at a harmonic) | Kept | For the g4 strummed guitar: the decoder bridges a re-strike's activation dip, so a chord struck every half beat reads as one long note per string (22 of 25 missed g4 synth guitar notes). Means in the table; mono rows do not move. |
| Re-onset join at rise 1.02, no top-line limit | Dropped | basic-pitch 0.9264 to 0.9231: joining chord notes changed the partial share in `drop_ghost_chords`, which then dropped the g3 sf2 chords voice (0.810 to 0.688, chords 0.673 to 0.241); g4 sf2 0.671 to 0.646. |
| Same at rise 0.8 | Dropped | basic-pitch 0.9269, but g4 synth falls 0.010, g4 sf2 0.009, g3 sf2 0.008. |
| Join for the top line only (`REONSET_TOP`), rise 1.02 | Dropped | basic-pitch 0.9264 to 0.9282, basic-pitch+stems 0.9249 to 0.9264, but g4 synth falls 0.007 (chords 0.731 to 0.718): a guitar note is the top line between lead notes. |
| Same from MIDI 55 | Dropped | Same rows and means as from MIDI 0 (0.9283 / 0.9264, g4 synth -0.007). |
| Same at rise 1.2 | Dropped | basic-pitch 0.9273, stems 0.9265, but g1 synth falls 1.000 to 0.984 (mix and stems) and g4 synth 0.018. |
| Same from MIDI 66 (`REONSET_MIN_MIDI`, above the g4 guitar's F4) | Kept (`REONSET_JOIN` on) | basic-pitch 0.9264 to 0.9276, basic-pitch+stems 0.9249 to 0.9258, no row falls. g3 synth +0.008 (stems +0.009), g6 sf2 at 85, 150 and 174 bpm +0.006, g7 sf2 +0.003 (stems +0.007): melody re-onsets in held notes. |
| Join a chord-register restart (MIDI 52 or higher) whose mean frame activation is under 0.4 | Dropped | g4 sf2 0.671 to 0.693 (precision 0.562 to 0.602), but basic-pitch falls to 0.9239 (g6 @ 128 sf2 0.964 to 0.899) and stems to 0.9226. |
| Same under 0.35 | Dropped | g4 sf2 0.671 to 0.682 (258 to 251 notes), stems 0.660 to 0.667, basic-pitch 0.9270, but basic-pitch+stems 0.9249 to 0.9248 and g3 synth stems falls 0.007 (chords 0.600 to 0.582). |

g4 sf2 precision (0.562, 258 notes for 174) is the largest headroom: of
113 false notes, 42 are chord notes that restart a held note of the same
pitch, mostly the E3/F3 pad (24) on beats and half beats where the
kick and snare sound. Among the 104 raw same-pitch restarts in g4 sf2
(68 true re-strikes, 36 false), no audio feature tried separates them:
the energy rise at the note's frequency is larger at the false ones
(median 3.1 for both, upper quartile 12.1 against 5.6: the drums put
energy at 165-175 Hz), the rise over the neighbouring semitones does not
help (a 1024-sample window spans about two semitones at E3), and the
onset posterior overlaps (medians 0.45 and 0.59). Only the frame
activation splits a few (under 0.4: 16 false, 3 true), and that join
fails on other songs (above). The activation join did not touch
`drop_ghost_chords` (g3 sf2 mix did not move).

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
  (g4 synth drum F1 0.64) is less exact than a drum stem; bass bleeding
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
