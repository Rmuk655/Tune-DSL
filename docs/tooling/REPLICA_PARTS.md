# Replica content fixer

`src/replica_parts.py` compares a replica `.tune` with the reference
recording and adds the parts the replica is missing. It keeps a change only
when a real render shows that the change helps. It knows nothing about any
particular song. Everything it uses comes from the tune itself (bar grid,
kits, instruments) and from the reference and its Demucs stems.

```python
from replica_parts import fit_parts

new_text, report = fit_parts(tune_text, "ref/song_original.wav",
                             "stems/htdemucs/<hash>", render_fn,
                             mode="auto", objective="s", select_bars=True)
```

From the shell (renders through `tune.py`):

```bash
venv/bin/python src/replica_parts.py X.tune ref/song_original.wav \
    --stems-dir stems/htdemucs/<hash> -o X_parts.tune --renderer sf2 \
    --objective s --cache-dir ~/.cache/replica_parts --report X_parts.json
```

`--renderer cpp` (default) renders synth and `sf2` the SoundFont. With
`--cache-dir`, each render is stored under the sha256 of renderer and tune
text, so a rerun or a second objective on the same tune renders only what
is new. Without it, a temp cache lives for the one run.

`render_fn(text) -> wav_path` renders a tune text. Any backend or renderer
works; the caller picks one, for example `tune.py X.tune --backend cpp -o
X.wav` (synth) or `tune.py X.tune --backend python --renderer sf2 -o X.wav`
(the cpp backend does not support `--renderer sf2`). The gate scores what
`render_fn` renders, so pass the renderer the result is meant for: a tune
fitted on synth renders is not checked on sf2 renders, and the other way
round.

| Argument | Values | Effect |
|---|---|---|
| `mode` | `synth`, `sf2`, `auto` (default) | `sf2` skips the waveform step: the SoundFont render plays each instrument's General MIDI program and ignores the oscillator. `auto` runs the waveform step but stops it at the first waveform change that leaves every metric of the render unchanged (`report["waveform_blind"]`), so an sf2 `render_fn` costs one wasted render at most |
| `objective` | `s` (default), `s_onset` | The gate, see below |
| `select_bars` | `True` (default) | After a multi-bar candidate, try the best subset of its bars (see Per-bar selection) | `stems_dir` may be `None`; drum fill, missing parts and waveform
choice then have nothing to read and only the diagnosis runs.

## Reference

If stems exist, the reference is the BGM only: the sum of every stem except
`vocals`. This sum is written as float32 to a temp dir; `report["reference"]`
names it. A replica has no singer, so a full-mix reference would count the
vocal as missing in every bar. If there are no stems, the full reference is
used.

## Steps

| Step | What it reads | What it adds |
|---|---|---|
| 1. Diagnosis | Spectral flux per onset band (low below 200 Hz, mid 200 to 2500 Hz, high above, the bands of `audio_compare`), summed per bar of the tune's own bar grid (tempo map and time signatures). Both signals are normalised by their 75th percentile over bars with flux | `report["diagnosis"]["runs"]`: runs of bars where the reference band is active (0.25 or more) and the render has under 0.25 of it (`missing`), the reverse (`extra`), or render activity after the reference's last audible bar (`after_end`). Each run names the stem with the most flux in that band and those bars |
| 2. Drum gap fill | Onsets of the drums stem per band: local-median peak picking on the flux, and a band keeps an onset only if it is at least half the strongest band's level there (this drops kick bleed into the mid band). Onsets are snapped to 1/16 of the tune's beat | In each bar where the stem has 2 or more hits in a band and the tune's kits have at most a third of that, the empty slots become hits of the piece the tune's busiest kit already uses most in that band (for example kick, snare, hihat; Indian pieces count too). The output is one `pattern rp_drums_b<N>` per bar plus `play <kit> rp_drums_b<N> at <beat>` |
| 3. Missing sustained parts | Per-bar energy and chroma of the `bass` and `other` stems. Each tune instrument gets a role: bass if its median pitch is below MIDI 48, else other | A gap is a run of bars where a stem is active and no instrument of its role sounds. A gap bar is filled from a source bar of the same length: first the last bar the role played in the 4 bars before the gap, repeated while the stem's chroma matches it (up to 8 bars); then, for the bars still empty, the bar anywhere in the song whose stem chroma matches the gap bar best, among bars that a role instrument fills for at least half the bar: as it is if one matches, else moved by up to 6 semitones (the nearest shift that matches; pattern `rp_<inst>_b<src>_tp<n>` or `_tm<n>`). All need stem chroma Pearson 0.85 against the source bar and 0.5 against the source phrase's pitch classes. Chroma here counts spectral peaks only: the window leakage of a low note spills into the next semitones by an amount that depends on the pitch, so whole-spectrum chroma of a bass line and of the same line two semitones up correlated 0.77, peak chroma 0.996. Consecutive gap bars with the same source become one `play <inst> rp_<inst>_b<src> at <beat> repeat k`. Each gap in `report["gaps"]` maps its filled bars to their source bars (`sources`, plus `transpose` in semitones) |
| 3b. Chord fallback | The gap bars that no source bar matches | A separate candidate: each such bar becomes a sustained chord of the gap bar's strongest stem pitch classes (at least 0.6 of the strongest; 1 note for bass, 3 for other; none if the chroma peak is under 1.5 x its mean), played whole-bar by the role instrument that played last before the gap (else the role's busiest instrument), each note in the octave nearest that instrument's median pitch, at its median velocity. `report["gaps"]` lists them under `chords` |
| 4. Waveform choice | Notes of an instrument that no other instrument overlaps, measured in the stem of its role. Harmonics 2 to 8 are measured in dB against the fundamental. A note counts only when harmonics hold at least half of the energy between 0.75 f0 and 8.5 f0. At least 8 such notes are needed | If the median profile is closer (mean absolute dB) to another waveform's profile, by 1.5 dB or more, than to the current one: a `waveform_<inst>` candidate. The candidates are sine, triangle, square, pulse, saw, flute and bowed |
| 5. GM program choice (`sf2` mode, or `auto` mode once a waveform change left the render unchanged, as on a SoundFont render) | The same stem profile as step 4, for an instrument that sets a `program`. Each candidate program plays one 2 s note at the part's median pitch through the default SoundFont, and its harmonic profile is measured the same way (cached per program and pitch) | If another program's profile is closer than the current program's by 1.5 dB or more: `program_<inst>_<n>` candidates for the two closest such programs, in order, until one is kept. Bass role: GM 33, 34, 35, 36, 38, 39, 44. Other parts: pianos (1, 5), vibraphone (12), organs (17, 20), guitars (25, 27, 30), strings (41, 49, 52), brass (57, 62), reeds (66, 69, 72), flute (74), leads (81, 82) and pads (89, 90) |

## Gate

Every change is rendered with `render_fn` and scored against the reference
by `compare_files`. With S = score/100 + chroma + 0.5 x loudness, onset
has one price under both objectives: 0.01 of onset correlation is worth
0.002 of S, so J = S + 0.2 x onset. A candidate is kept only if

- J rises by more than 1e-4,
- onset correlation falls by at most 0.02, and
- S stays at or above the input's S;

and on top of that

- with objective `s` (default): S rises by more than 1e-4 (why `s`). An S
  gain pays for the onset it costs at the J price: the munbe_vaa sf2 drum
  fill (S +0.045, onset -0.017) is kept, a fill with S +0.002 and onset
  -0.015 is not;
- with objective `s_onset`: as `s`, or an onset gain may pay for an S loss
  of at most 0.002 (why `trade`).

So in either mode no kept candidate leaves S below the input's S on the
renderer that `render_fn` uses. The default is `s`; see Results for the
validation.

The candidates run in a fixed order: the drum fill (every band, then the
selected bars; if neither is kept and more than one band was filled, each
band alone), then the missing-part fill (all, then the selected bars; if
neither is kept and several instruments were filled, each instrument),
then the chord fallback (all, then the selected bars), then each waveform (`synth`/`auto`) or each program (`sf2`, or `auto` on a SoundFont render). Every candidate builds on the best text so far. A
candidate that fails to parse or analyse is skipped. All analysis is plain
numpy, so a deterministic `render_fn` gives a deterministic result.

## Per-bar selection

A fix that changes many bars usually helps in some and hurts in others.
After the all-bars candidate is rendered (kept or not), its bars are
ranked by local gain without a new render: per changed bar, the change in
that bar's share of the whole-song correlation with the reference (mean of
z(reference) x z(render) over the bar's frames, with the scorer's own
smoothed onset and loudness envelopes), and the change in the cosine of the
bar's summed chroma with the reference's. Each term is divided by its mean
absolute value over the changed bars and the three are summed with the
weights of S (chroma 1, loudness 0.5) and 0.5 for onset (0.7 with
`s_onset`).

The bars with positive gain, and their best half and quarter, are scored
exactly with `compute_metrics` on a splice: the base render with the
candidate render's audio in those bars (plus 0.3 s into the next bar for
decays, 10 ms cross-fades). No render is needed for this. Only if the best
splice beats both the base and the all-bars candidate is that subset
rendered, once, and passed through the gate. `report["selection"]` lists
the splices.

How good the ranking is, measured on munbe_vaa draft_from_audio (synth,
drum fill, 108 changed bars, one splice scoring 7 s): its Spearman
correlation with the exact gain of each bar spliced alone is 0.18, and 0.42
with the exact loss when each bar is left out of the all-bars splice. Its
top 1 to 8 bars score below the base (J -0.004 to -0.002); all 108 give
+0.024. Ranking by the exact solo gains does not beat all bars either
(+0.0246 at 96 bars against +0.0242). A small subset wins only when the
all-bars candidate is harmful as a whole: munbe_vaa draft sf2 missing
parts, all bars S 1.2718, the 8 best bars S 1.3608 (input 1.2397). So the
ranking stays as a cheap filter with an exact check, not as a predictor.
Exact per-bar ranking would cost one splice per bar (12 minutes for 108
bars) for no measured gain.

Render count per fit: 1 (input) + drums 1 to 2 (+1 per band if neither
is kept) + missing parts 1 to 2 (+1 per instrument if neither is kept) +
1 per waveform candidate (0 in `sf2` mode) + up to 2 per program
candidate (SoundFont renders only). Splices: at most 3 per step.

The tune's grid and the reference are aligned by the lag that best matches
the render's band flux to the reference's (up to 15 frames, nearest lag
first). The lag counts only if it is 1/8 beat or more.

## Report

| Key | Content |
|---|---|
| `reference` | path of the reference used (BGM sum or the original) |
| `before`, `after` | score, chroma, onset, loudness, S of the input and the result |
| `S_before`, `S_after` | S values |
| `diagnosis` | `runs`, per-bar band onset correlation, lag |
| `bars`, `grid_lag_sec` | bar count of the grid, lag applied to it |
| `mode`, `objective` | the arguments used |
| `drum_fill`, `gaps`, `waveforms`, `programs` | what each step found (bars filled per band and `fill_bars`, gaps with reason and source bars, waveform distances per instrument, program distances and ranking per instrument in `sf2` mode) |
| `selection` | per step: changed bars, bars with positive gain, splice scores |
| `waveform_blind` | set in `auto` mode when a waveform change left the render unchanged |
| `candidates` | every candidate tried: name, kept, why (`s` or `trade`), its metrics; `superseded` on an `<step>_all` candidate whose `<step>_bars` subset was kept after it (the subset is built on the text before the all-bars fill, so it replaces it) |
| `kept` | names of the candidates in the result (superseded ones left out) |
| `renders`, `splice_evals` | render count, splice scorings |
| `cache_hits`, `seconds` | CLI only: renders served from the cache, wall time |

## Results

Each fit was run twice: with the cpp synth backend as `render_fn`, and with
the sf2 renderer (python backend, `mode="sf2"`). Both are scored against
the BGM-only reference. The table gives S of the input and of the result
on the same renderer, with the current tool and objective `s`. The synth
rows fit the `*_synth.tune` replicas, the sf2 rows the `.tune` written
for sf2.

| Tune | Renderer | S before | S after | onset before / after | Kept |
|---|---|---|---|---|---|
| munbe_vaa draft_from_audio | synth | 1.1666 | 1.3028 | 0.550 / 0.601 | drums_all, extend_all, chords_all, waveform_bass |
| munbe_vaa munbe_vaa_synth | synth | 1.5541 | 1.5860 | 0.516 / 0.562 | drums_all, extend_all, chords_all |
| vaseegara draft_from_audio | synth | 1.3566 | 1.4755 | 0.667 / 0.697 | drums_bars, extend_all, chords_all, waveform_bass, waveform_chords |
| vaseegara vaseegara_synth | synth | 1.2975 | 1.3299 | 0.608 / 0.657 | drums_all, extend_all, chords_all, waveform_bass |
| munbe_vaa draft_from_audio | sf2 | 1.2397 | 1.3615 | 0.590 / 0.594 | drums_low, drums_high, extend_bars, chords_all |
| munbe_vaa munbe_vaa | sf2 | 1.1795 | 1.2352 | 0.517 / 0.501 | drums_all, extend_all |
| vaseegara draft_from_audio | sf2 | 1.5168 | 1.5455 | 0.679 / 0.690 | drums_bars, extend_bars, chords_all |
| vaseegara vaseegara | sf2 | 1.1567 | 1.1729 | 0.704 / 0.723 | drums_bars, extend_bars |

S rises on all 8 fits (+0.016 to +0.136). On the six inputs it shares
with the previous round, the previous version reached 1.3034, 1.4559,
1.3658, 1.2149, 1.5353 and 1.1601 (rows 1, 3, 5, 6, 7, 8): the current
tool is better on 4 and slightly lower on munbe_vaa draft (synth -0.0006,
sf2 -0.0043). In that round `s` was equal or better than `s_onset` in 7
of 8 cases, so `s` is the default. `s_onset` helps when a drum fill
raises S a lot but costs a little onset (munbe_vaa sf2: S +0.045, onset
-0.017). A run takes 2.5 to 14 minutes on CPU, with 4 to 9 renders.
`validate_songs.py` (docs/tooling/VALIDATE_SONGS.md) runs this step on
fresh transcriptions of every song.

## Limits

- The S gate sees onset gains only through chroma and loudness. This is
  because the onset term of the calibrated score is already at its cap in
  good replicas. A drum fill that raises onset correlation can still be
  rejected when it lowers loudness correlation.
- The waveform step changes the synth oscillator only. An sf2 render uses
  the General MIDI program and ignores it; the program step covers sf2.
- The program step compares the steady harmonics of the first 0.4 s of a
  note only. Envelope differences (a piano's decay against an organ's
  sustain) are left to the S gate.
- Extension repeats the last bar, so it fits held pads and ostinato bass.
  It does not fit through-composed lines; those stay in `gaps`.
- Stems from Demucs bleed into each other. The `other` stem holds every
  pitched part that is not bass. So step 4 measures only notes that sound
  alone, and step 3 compares chroma, not exact notes.

Tests: `tests/test_replica_parts.py` (synthetic audio only).
