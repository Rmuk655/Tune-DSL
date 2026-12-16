# Comparing audio

`tune.py song.tune --compare-to recording.wav` (also `compare_audio.py`
and the GUI's "Compare to reference" button) renders the program and scores it against a
recording with `src/audio_compare.py`. The score is a diagnostic aid,
not a grade.

```
python3 tune.py draft.tune --compare-to my_song.wav
python3 compare_audio.py expected.wav actual.wav --plot diff.png
```

## Metrics

Both files are mixed to mono, resampled to one rate and aligned by
cross-correlation (up to 0.5 s shift). Then:

| Metric | What it measures | Survives a re-recording? |
|---|---|---|
| `waveform_correlation` | Pearson of the aligned samples | No: about 0 once timbre or timing differ |
| `rms_error` | RMS of the sample difference | No |
| `spectral_correlation` | Pearson of the average magnitude spectra | Partly |
| `chroma_similarity` | 12-pitch-class chroma (55 to 5000 Hz) averaged per beat, cosine per beat, best over a lag of up to 8 beats; the actual's beats are also tried merged or split in two. When the two tempos are within 2%, the actual is also cut on the expected's beat grid, shifted by the onset lag: a limiter can move a take's own grid by half a beat, which dropped a mastered Vaseegara render from 0.616 to 0.571 with no change in its harmony. When the tempos differ but the onset envelopes still match (lagged Pearson of the smoothed envelopes at least 0.2), the actual is also cut on the expected's own beat period: a shuffle can read as 3/2 of its tempo in one take only (Local Forecast - Elevator read 164 bpm against its render's 109.4), and beat i of one grid then falls on beat 1.5 i of the other, so the draft scored 0.470 where the expected's grid gives 0.744. Renders of other songs (onset match 0.04 or less) skip this grid: against another song's reference stretched to 1.5 and 2/3 of its length, and with the render's bars shuffled, S stays exactly where the single-grid scorer put it | Yes: same chords and melody score high |
| `onset_correlation` | Pearson of the spectral-flux onset envelopes (smoothed over 60 ms), best over a lag of up to 1 s | Yes, with the tempo correction below |
| `loudness_correlation` | Pearson of the smoothed (200 ms) loudness in dB, floored at 40 dB below the peak, best over a lag of up to 2 s | Yes, with the tempo correction below |
| `tonality_expected`, `tonality_actual` | 1 minus the normalised entropy of the per-frame chroma, averaged over voiced frames: about 0.01 for noise, 0.03 to 0.5 for music and drum kits | |
| `tonality_gate` | 0 to 1, from the lower of the two tonalities (see below) | |
| `tempo_expected_bpm`, `tempo_actual_bpm` | Beat period from the onset autocorrelation (60 to 180 bpm, weighted toward 120), refined below one frame from the autocorrelation peaks 2 to 32 beats out; 0 when no beat is found | |
| `band_onset_correlation` | Onset envelopes in three bands (below 200 Hz, 200 to 2500 Hz, above 2500 Hz; flux of the linear magnitude), each correlated like `onset_correlation`; the weakest band that carries at least 5% of the flux | Yes; used for drum loops |
| `loudness_dip_expected_db`, `loudness_dip_actual_db` | Mean dB below the loudest frame within 0.25 s: 0.1 to 5 dB for music and noise, 15 to 25 dB for drum loops | |
| `percussive_weight` | 0 to 1, from the higher of the two dips (see below) | |

Features use a 20 ms hop. When both tempos are known, the onset and
loudness envelopes are also compared with the actual stretched to the
expected's tempo (ratio folded into 0.75 to 1.5, so a tempo found an
octave off still lines up), and the better value counts. Clips under 4
beats compare the whole clip's chroma.

The beat period is refined below one frame because a whole-frame period
is off by up to 2 percent (110 bpm read as 111, 104 as 103). The
stretched take then drifted about one beat over 17 s: a -6 bpm retake
had onset correlation 0.12 and scored 39.5 (now 0.60 and 63.5).

## Score

`similarity_score` (0 to 100) is a weighted sum: waveform 0.10,
spectral 0.10, chroma 0.35, onset 0.25, loudness 0.20. Each metric is
first chance-corrected: mapped linearly from a "chance" value (about
what unrelated music scores) to 0 and a "match" value (about what the
same tune from another backend scores) to 1, then clamped to 0..1
(`SCORE_CALIBRATION` in `src/audio_compare.py`):

| Metric | Chance | Match | Why the chance level is not 0 |
|---|---|---|---|
| waveform | 0.00 | 1.00 | |
| spectral | 0.60 | 0.95 | every mix has a similar spectral tilt; two different songs reach 0.67 to 0.86 |
| chroma | 0.35 | 0.70 | two songs in a related key share pitch classes; different songs reach 0.00 to 0.33 |
| onset | 0.10 | 0.50 | the best of about 100 lags of two unrelated envelopes is about 0.1 |
| loudness | 0.30 | 0.80 | the best lag of two slow envelopes correlates 0.2 to 0.45 by chance |
| band onset | 0.55 | 0.85 | two patterns on one kit share the hats or the backbeat; different patterns reach 0.32 to 0.54 |

Three adjustments follow, in this order:

1. Drum loops (`percussive_weight`, rising from 0 to 1 as the higher
   loudness dip goes from 8 to 14 dB). Every beat of a drum loop has
   the same colour, so chroma says nothing, and the full-band onset
   envelope is a pulse train that matches any other pattern at the
   same tempo (0.58 to 0.86 for different patterns on one kit). With
   weight r, the chroma weight moves to the onset part, and the onset
   part moves from the full-band onset to the band onset. The band
   flux uses the linear magnitude because the log magnitude lifts a
   hat's faint low end into the kick band, and then every band shows
   every hit.
2. Rhythm needs harmony (`RHYTHM_NEEDS_CHROMA`, for music only, i.e.
   scaled by 1 - r). The onset, loudness and spectral parts are
   multiplied by the chroma part divided by 0.5 (at most 1). Unrelated
   songs stretched to one tempo have beats in the same places: the
   unrelated test tune, which shares the accompaniment rhythm, has
   onset correlation 0.48 once the tempo is exact. Spectral correlation
   is 0.83 to 0.92 for a song against its renders and 0.67 to 0.86 for
   different songs, so on real songs it carried all of the 5 to 8 points
   that different songs used to score.
3. Noise (`tonality_gate`): the chroma, onset and loudness parts are
   multiplied by a gate that rises from 0 to 1 as the lower tonality
   goes from 0.015 to 0.04, or by r if that is higher. Noise has flat
   chroma, and without the gate white noise scored about 16. Drum hits
   made mostly of noise have tonality about 0.035, but they dip between
   hits and noise does not, so r lifts the gate for them.

The values were fitted on the synthetic cases below plus two reference
songs (`kangal_irandal`, `munbe_vaa`) against their own renders and
against each other, and checked on a third song (`vaseegara`) that was
not used for fitting. The older waveform-and-spectral-only score is
still reported as `waveform_spectral_score`.

## Typical scores

Measured on an eight-bar band tune at 110 bpm (melody, chord pad, bass)
rendered by the reference backend. "Before" is the same case scored by
the previous version (no sub-frame tempo, no drum or harmony rules).

| Actual | `similarity_score` | before |
|---|---|---|
| Same file | 100 | 100 |
| Same file, 0.3 s later | 100.0 | 100.0 |
| Same tune, soundfont backend | 73.0 | 73.0 |
| Same tune, other instruments, softer, -10 bpm | 77.1 | 57.8 |
| Same tune, other instruments, softer, -6 bpm | 63.5 | 39.5 |
| Same tune, other instruments, softer, -4 bpm | 70.3 | 70.3 |
| Same tune, other instruments, softer, +4 bpm | 64.6 | 64.8 |
| Same tune, other instruments, softer, +10 bpm | 64.8 | 44.5 |
| Same tune, other instruments, written at 55 bpm (half speed) | 66.2 | 66.2 |
| Melody only | 60.0 | 59.5 |
| Unrelated tune | 0.4 | 2.1 |
| Unrelated tune, 84 bpm | 0.3 | 8.0 |
| Unrelated tune, soundfont backend | 0.3 | 2.4 |
| White noise | 0.0 | 0.0 |
| Pink noise | 0.1 | 0.1 |

Drum loops at 100 bpm, eight bars: the reference kit (`kit program 1`),
the soundfont kit, and synthetic acoustic-like kits built from decaying
noise bursts and resonances (a pitched one with tonality 0.19, and a
noise-only one with tonality 0.035, below the top of the tonality gate):

| Expected | Actual | `similarity_score` | before |
|---|---|---|---|
| reference kit | same pattern, 0.2 s later | 100.0 | 100.0 |
| reference kit | same pattern, 106 bpm | 90.6 | 69.1 |
| reference kit | two other patterns | 27.3, 22.7 | 87.3, 82.7 |
| reference kit, pattern 2 | pattern 3 | 20.7 | 80.7 |
| reference kit | same pattern, soundfont kit | 81.9 | 60.8 |
| reference kit | other pattern, soundfont kit | 5.5 | 61.9 |
| pitched acoustic kit | same pattern, new hits | 96.6 | 96.6 |
| pitched acoustic kit | same pattern, 106 bpm | 90.5 | 79.3 |
| pitched acoustic kit | other pattern | 26.9 | 86.9 |
| noise-only kit | same pattern, new hits | 91.0 | 71.6 |
| noise-only kit | same pattern, 106 bpm | 90.5 | 60.8 |
| noise-only kit | other pattern | 24.7 | 70.7 |
| band tune | pitched acoustic kit | 0.2 | 27.5 |
| band tune | noise-only kit | 0.1 | 17.1 |
| noise-only kit | white noise | 0.0 | 0.0 |

Reference recordings against TuneDSL renders of their transcriptions
(full songs, about five minutes each):

| Expected | Actual | `similarity_score` | before |
|---|---|---|---|
| kangal_irandal original | its sf2 render | 75.3 | 75.3 |
| kangal_irandal original | its synth render | 59.6 | 60.2 |
| munbe_vaa original | its sf2 render | 72.4 | 72.2 |
| munbe_vaa original | its synth render | 71.9 | 73.1 |
| vaseegara original (held out) | its sf2 render | 54.0 | 53.5 |
| vaseegara original (held out) | its synth render | 56.7 | 57.1 |
| kangal_irandal original | munbe_vaa original | 0.1 | 7.7 |
| munbe_vaa original | kangal_irandal sf2 render | 0.1 | 8.0 |
| vaseegara original | kangal_irandal original | 0.1 | 6.0 |
| vaseegara original | munbe_vaa original | 0.1 | 5.0 |
| kangal_irandal original | vaseegara sf2 render | 0.1 | 7.5 |
| munbe_vaa original | vaseegara synth render | 0.0 | 1.9 |

A score above about 50 means the same music in a different take; below
about 10 means different music. `tests/test_audio_compare.py` checks
these gaps.

Limits: the gap between songs now rests on chroma. A song against its
own renders scores chroma 0.53 to 0.73 and different songs 0.00 to
0.33; two different songs in the same key with similar chords (chroma
above 0.35) get partial credit for rhythm and spectrum again. Only
three songs were measured. Two different songs on the same chords and
rhythm are not told apart by melody: a melody check was tried and
dropped, because it scored the real renders 40 to 60 points lower.

A drum loop is judged as drums even against a full mix: the percussive
weight follows the larger of the two loudness dips, so a loop that dips
between hits makes the pair a drum comparison although the mix does
not, and the loop is found in the mix by its band onsets. For drum
loops, 0.10 of the weight moves from loudness to the spectrum, so the
same pattern on a different kit scores lower than on the same kit.
Demucs drum stems of the three songs dip 12.4 to 14.8 dB and are judged
as drums (percussive weight 0.74 to 1.0); a stem against its own song's
mix scores 24 to 71, and against another song's drums under 2.
