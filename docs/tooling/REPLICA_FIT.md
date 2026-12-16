# Replica mix fitter

`fit_replica.py` takes a song recording and a draft `.tune` (from
`transcribe_audio.py` or written by hand) and fits the mix of the tune to the
recording: master EQ, master compressor, lead and tail cut, per-beat master
volume automation and per-instrument gains. Before the mix steps it runs the
content fixer `src/replica_parts.py` (see `REPLICA_PARTS.md`) when that
module imports. Every step is checked with a real render. A step is kept only
if the score rises, so the fitter never makes the tune worse by its own
measure.

Nothing in it knows about a particular song. Tempo, bar grid and
instruments come from the tune; levels, spectrum and dynamics come from the
reference and its Demucs stems.

```sh
python fit_replica.py song_inputs/X/ref/X_original.wav song_inputs/X/draft_from_audio.tune \
    -o song_inputs/X/work/fitted_draft_synth.tune --bgm-only --stems-dir song_inputs/X/stems \
    --renderer cpp --rounds 2 --cross-check --report song_inputs/X/work/fitted_draft_synth.json
```

This is the recommended path: gate on `cpp` (about 1 min per render) and
score `sf2` afterwards with `--cross-check`. On munbe_vaa it beats both the
sf2-gated fit and `--joint` on both renderers at fewer renders (see "Which
gate" below).

| Option | Meaning |
|---|---|
| `--bgm-only` | Score against the sum of the non-vocal stems (default when the stems hold more than 2 % vocal energy). |
| `--full-mix` | Score against the full recording; stems are not read. |
| `--stems-dir DIR` | Demucs output root (default `<song dir>/stems`). Missing stems are made with `src/stems.py`. |
| `--renderer cpp\|sf2` | Renderer the fit is gated on. `cpp` renders with `tune.py --backend cpp` (built-in synth), `sf2` with `tune.py --backend python --renderer sf2` (the cpp backend has no sf2 renderer). |
| `--joint` | Fit on both renderers: every candidate is rendered with `cpp` and `sf2`, and the eq, compressor, automation and gain steps measure on both renders. Twice the renders. The report holds each renderer's S under `by_renderer`. Not recommended: a `cpp` fit with `--cross-check` scored higher on both renderers. |
| `--objective mean\|min` | With `--joint`: gate on the mean (default) or the lower of the two S values. |
| `--max-db-per-bar X` | Limit the master automation to X dB of level change per bar between neighbouring points (cuts exempt). Default: no limit (see "Automation slope limit" below; before round 4 the CLI default was 12 by mistake). 12 is a sensible value when fast volume moves are audible. |
| `--remeasure-gains` | Measure the instrument group shares with mute renders in every round. Default: measure once, predict them in later rounds (no renders). |
| `--eq-probe N` | After the spectral eq fit, search the band gains by real S: at most N renders per eq step (default 12, 0 = off). See the eq step below. |
| `--eq-probe-db X` | Step of that search in dB (default 2). |
| `--no-half-step` | Gains step: do not also render the half step (saves one render per gains step). |
| `--jobs N` | With `--joint`: render both renderers at once (N = 2). Default 1. |
| `--cross-check` | After the fit, render the draft and the fitted tune with the other renderer and report both S values. Not gated: the fit can lower S there. Ignored with `--joint`. |
| `--rounds N` | Repeat the step list N times; a round that gains less than 0.002 S ends the fit. |
| `--steps a,b` | Run only these steps (`parts,eq,comp,cut,auto,gains`). |
| `--no-parts`, `--no-gains` | Skip the content fixer or the gain step. |
| `--res-beats`, `--smooth` | Automation resolution in beats (default 1) and smoothness weight (default 0.02). |
| `--report FILE` | JSON with S before and after every step, the step details, the final metrics, the gate renderer, the render count, the run time and (with `--cross-check`) the other renderer's S. |
| `--work-dir DIR` | Keep candidate renders and the BGM reference there (default: a temp dir, removed). |

The draft is never overwritten (`-o` equal to the draft is refused).

## Python API

```python
import replica_fit as rf
from fit_replica import Renderer

ref, sr, stems = rf.bgm_reference(song_wav, stems_dir, "work/bgm_reference.wav")
render = Renderer("cpp", "work")            # text -> wav path; .count renders made, .hits reused
cfg = rf.FitConfig(rounds=2)                # steps, res_beats, smooth, iters, min_gain, stop_below,
                                            # objective, max_db_per_bar, remeasure_gains, jobs
fitted_text, report = rf.fit_replica(ref, sr, tune_text, render, stems=stems, config=cfg,
                                     others={"sf2": Renderer("sf2", "work", tag="alt")},
                                     gate_name="cpp")   # others: optional, joint fit
```

`fit_replica` takes any `render_fn(text) -> wav_path`, so a test can pass a
stub and another renderer can be plugged in. `render_path` reuses an existing
render of the draft; `parts_fn(text) -> (text, info)` is the content step.
The report holds `S0`, `S`, one entry per step (`S_before`, `S_after`,
`kept`, step details) and `final_metrics`. Lower-level pieces (`fit_eq`,
`fit_compressor`, `fit_cut`, `fit_automation`, `fit_gains`, `apply_mix`,
`split_fitted`, `score`) are public and work on mono arrays.

## Score

The fitter maximises the same number used by hand for the Kangal replica:

    S = similarity_score / 100 + chroma_similarity + 0.5 * loudness_correlation

computed by `audio_compare.compute_metrics` between the reference and the
render (the lower sample rate is resampled up). The reference is the BGM
only: drums + bass + other stems summed and written as float32. A replica
has no singer, so a full-mix reference punishes every bar for the missing
voice.

## Mix block

All fitted mix statements go into one block at the end of the tune:

```
# --- replica-fit master mix (fit_replica.py; a refit replaces this block) ---
eq lowshelf 120 gain 2
compress threshold -18 ratio 3 attack 20 ms release 150 ms
automate volume [0: -80, 1.5: -80, 1.6: -3.2, ...]
# --- end replica-fit ---
```

A master `compress`, `automate volume` or `fade` already in the draft that
the block replaces is commented out with the prefix `# replica-fit
replaced: `, because the language allows only one of each on the master.
Instrument gains are changed in place on the `instrument` lines. Running the
fitter again on its own output reads the block back and refits from it; gains
are applied to the original values, never twice.

## Steps

`parts` calls `replica_parts.fit_parts(text, bgm_reference.wav,
stems/htdemucs/<hash>, render_fn)`. `render_fn(text) -> wav_path` renders a
tune text with the chosen renderer. Its result is kept only if S rises.

`eq` compares the third-octave spectrum (Welch, 40 Hz to 16 kHz) of the
reference and the render. The level difference is clipped to ±12 dB, since
larger gaps are missing content, not EQ. Five bands are fitted to it by
projected Gauss-Newton with a ridge term and a free overall offset (overall
level is normalised away by the mix chain anyway): lowshelf 120 Hz (±6 dB),
peaks at 350, 1200 and 3500 Hz with q 1 (±4 dB), highshelf 8 kHz (±6 dB).
Gains are rounded to 0.5 dB; smaller ones are dropped. A lowpass is added
when the reference is dark above 5 kHz (15 dB below the render after the
median offset and 45 dB under its own loudest band), as with lossy files cut
at 16 kHz; a highpass likewise below 80 Hz. Only existing `eq` statements
are written.

The spectral fit matches the spectrum, not S, and on some renderers the
two disagree (see "Which gate"). So the bands are then searched by real
S. The search starts from the refit when its render beats the current
tune, else from the current bands (`probe_start`, `refit_S` in the report;
no extra render, both are already rendered). Band by band from low to high,
the gain moves by `--eq-probe-db` (2 dB) up while S rises, else down while
S rises; a band stops at its first move that does not raise S, and the
whole search stops after `--eq-probe` renders (12). Gains may go 1.5x past
the fit bounds. Bands the spectral fit dropped can come back. A move whose
tune was already rendered and dropped is not rendered again. The report
lists every tried move under `probe` and the S it added under
`probe_gain`.

In rounds after the first, the eq step first predicts its gain: the weighted
RMS of the clipped spectral difference with the current bands minus that
with the refitted bands (`predicted_gain_db` in the report). Below 0.5 dB
(`FitConfig.eq_skip_below_db`) the step is skipped without a render. The
threshold comes from refitting the eq of four fitted tunes (cpp gate):

| Tune | Predicted gain (dB) | S change of the eq refit |
|---|---|---|
| munbe_vaa main, cpp fit | 0.046 | -0.0342 |
| munbe_vaa draft, cpp fit | 0.356 | -0.0014 |
| vaseegara main, cpp fit | -0.116 | -0.0237 |
| vaseegara draft, cpp fit | 1.368 | +0.0237 |

Round-1 predictions in the validation runs were all 0.75 dB or more, so the
first eq round is never skipped by this rule. A skipped round-2 eq leaves S
unchanged: in every round-3 run the round-2 eq render was dropped by the gate.
Running the probe from the current bands when the refit is skipped, together
with a round-1 probe cap of 16, was tried and dropped: against the promoted
fits it gained +0.0023 on local_forecast_elevator (cpp), lost on vaseegara
main (cpp, 1.9265 vs 1.9697) and stayed below on munbe_vaa main (sf2, round 1
1.6792 vs 1.6802).

`comp` measures the loudness range (p95 minus p10 of 400 ms loudness) and the
crest factor (median per-second peak over RMS) of both files. If the render
is at least 1.5 dB more dynamic on either, it writes a glue compressor:
ratio 1.5 + 0.35 x excess (1.5 to 4), threshold -18 dB lowered by up to 6 dB
for a large range excess, attack 10 ms when the crest excess is over 3 dB,
else 20 ms, release 150 ms. A render that is already flatter gets no
compressor.

`cut` finds the active span of each file (frames within 45 dB of the 95th
percentile loudness), aligns them with the loudness lag the scorer uses, and
drops the render to -80 dB before the reference starts and after it ends,
when the difference is at least 0.5 s. Lead and tail points stay pinned
during the automation step.

`auto` fits one master volume point per `--res-beats` beats (tempo map read
from the tune, tempo changes included) by Adam gradient ascent on the same
lagged loudness correlation the scorer computes, with a smoothness penalty
between neighbours. Master automation runs after the limiter in the mix
chain, so applying the curve to the current render predicts the new render
exactly. The curve is normalised to a 0 dB peak, rounded to 0.1 dB and flat
runs are pruned.

`gains` maps each instrument to a stem: kits to drums, bass by name or GM
program 33 to 40, piano and guitar programs when those stems exist, the rest
to other. One render per group with that group muted gives its share of the
mix; the gain moves the share towards the stem's share of the BGM, at most
±6 dB per round. The half step (every gain moved half the way in dB) is
rendered too and the better of the two is the candidate (`half_step_S`,
`full_step_S`, `chosen` in the report): the mute renders measure shares in
the render's own mix, and a renderer that reacts more strongly to gain than
the share model predicts overshoots with the full step. Fewer than two groups means the mapping is unclear and the
step is skipped.

The share target is broadband energy, while S also weighs onsets and chroma.
On munbe_vaa with the sf2 gate the gains step is dropped in both rounds:
the render has drums at 0.51 of the energy against 0.27 in the stems, so the
step cuts drums by 2.8 dB and raises other by 2.6 dB, and S falls along that
direction (current 1.6792, half step 1.6663, full step 1.6405). The likely cause: the sf2 drum
kit carries much of the onset match, so matching energy shares costs more S
than it gains. The gate drops the step, which is the intended outcome; there
is no per-song fix. On kangal_irandal (cpp) the full step won (2.1042 against
half 2.1035).

## Validation

BGM reference (drums + bass + other stems), `--rounds 2`, all steps. The
gate renderer is the one passed with `--renderer`; every kept step raised S
there. The other renderer was scored afterwards (`--cross-check`) and is not
gated.

| Song | Tune | Gate | S on gate (before -> after) | S on other renderer (draft -> fitted) | Renders | Time |
|---|---|---|---|---|---|---|
| munbe_vaa | draft_from_audio | cpp | 1.1666 -> 1.8367 | sf2 1.2397 -> 1.4908 | n/a | 16 min |
| munbe_vaa | draft_from_audio | sf2 | 1.2397 -> 1.6804 | cpp 1.1666 -> 1.6734 | 25 | 15 min |
| munbe_vaa | munbe_vaa | cpp | 1.3365 -> 1.7930 | sf2 1.1795 -> 1.6433 | 28 | 61 min |
| vaseegara | draft_from_audio | cpp | 1.3566 -> 1.8885 | sf2 1.5168 -> 1.6030 | n/a | 12 min |
| vaseegara | fitted draft, 2 more rounds (round 5) | cpp | 1.8885 -> 1.9697 | sf2 1.6280 -> 1.8106 | 34 | 18 min |
| vaseegara | draft_from_audio | sf2 | 1.5168 -> 1.8058 | cpp 1.3566 -> 1.7682 | n/a | 14 min |
| munbe_vaa | munbe_vaa | sf2 | 1.1795 -> 1.6802 | cpp 1.3365 -> 1.7094 | 43 | 93 min |
| vaseegara | vaseegara | cpp | 1.2074 -> 1.7797 | sf2 1.1567 -> 1.7362 | 15 | 25 min |
| kangal_irandal | kangal_irandal | cpp | 1.9972 -> 2.1074 | sf2 1.9698 -> 2.0807 | 42 | 44 min |
| local_forecast_elevator | draft_from_audio (full mix, `--full-mix`) | cpp | 1.5126 -> 2.0323 | sf2 1.6673 -> 1.9594 | 15 | 4 min |
| munbe_vaa | munbe_vaa | cpp+sf2 (`--joint`, mean) | 1.2580 -> 1.6226 | cpp 1.3365 -> 1.7227, sf2 1.1795 -> 1.5226 (both gated) | 32 | 67 min |

Outputs: `song_inputs/<song>/work/fitted_*.tune` with a `.json` report each
(`fitted_main_*` start from the hand-written tune, `fitted_draft_*` from
`draft_from_audio.tune`). Time is the fit itself, without waiting for the
heavy gate. The fit transfers to the other renderer in every case (S rises
there too), but by less: master automation and gains are fitted to one
renderer's levels and spectrum. Fit for the renderer the replica will be
played with.

The rows of the hand-written tunes (`munbe_vaa`, `vaseegara`) were scored
again with the current `audio_compare.py` (round 4 scorer change); every S
was unchanged to 4 decimals. The joint row and the vaseegara cpp row ran with
`--max-db-per-bar 12` (the old CLI default). The two munbe_vaa `munbe_vaa`
rows are refits with the eq probe and the gains half step (before them:
cpp 1.7695 / sf2 cross 1.6055; sf2 1.4864 / cpp cross 1.6030). The cpp row
is round 5, before the probe bound went to 1.5x and before dropped
candidates were deduplicated. The sf2 row is round 6 (probe from the better
of refit and current bands, up to 12 probe renders, 1.5x bound): 1.6500 in
round 5, 1.6802 now. Its round-1 probe added +0.164 and used all 12 renders
while S still rose; round 2 started from the current bands (the refit
scored 1.4748 against 1.6792) and added +0.001. The kangal_irandal and
local_forecast_elevator rows check that the tools carry over to songs they
were not developed on (default path, cpp gate). The eq probe added +0.013 and
+0.003 on kangal_irandal and +0.064 on local_forecast_elevator; S rose on the
other renderer in both. local_forecast_elevator has no stems (full-mix
reference), so it has no parts or gains step. The second vaseegara row continues the cpp draft fit
for two more rounds with the eq probe and the half step (the eq probe added
+0.041 and +0.059, the round-1 gains step was dropped with either step size, in round 2 the
full step won, 1.9697 against 1.9682);
`fitted_draft_synth.tune` is now that output. Its sf2 start (1.6280) is the
old fitted tune under the current scorer.

### Which gate

On munbe_vaa (round 5, with the eq probe and the gains half step):

| Path | cpp S | sf2 S | Mean | Renders |
|---|---|---|---|---|
| `--renderer cpp --cross-check` | 1.7930 | 1.6433 | 1.7182 | 28 + 2 |
| `--renderer sf2 --cross-check` (round 6) | 1.7094 | 1.6802 | 1.6948 | 43 + 2 (each about 2x slower) |
| `--joint` (mean, round 3, no probe) | 1.7227 | 1.5226 | 1.6226 | 32 |

So `--renderer cpp --cross-check` is the default recommendation: the best
mean at the fewest and cheapest renders. Gate on `sf2` only when the replica
is played with sf2: that fit is now the best on sf2. `--joint` is kept only
as an option.

Before the eq probe (round 4) the sf2-gated fit reached only 1.4864 on sf2,
below the cpp fit's 1.6055 there. Swapping single mix parts between the two
fitted tunes and rendering on sf2 showed where the sf2 fit lost:

| sf2 render of | S on sf2 |
|---|---|
| cpp fit | 1.6055 |
| cpp fit with the sf2-fitted automation | 1.6286 |
| cpp fit without its compressor | 1.5965 |
| cpp fit with the sf2-fitted eq | 1.5304 |
| sf2 base (parts, gains) with the cpp eq, comp, cut, automation | 1.5492 |
| cpp base with the sf2 eq, comp, cut, automation | 1.5619 |
| sf2 fit | 1.4864 |

The eq fitted on sf2 costs 0.075: it matches the spectrum slightly better
(spectral correlation 0.9498 against 0.9473) but lowers the similarity score
(70.6 to 63.8) and chroma (0.527 to 0.507). The eq target is the spectrum,
not S, and on sf2 the two disagree. The sf2 parts and gains base costs about
0.056 more. The sf2-fitted automation is better than the cpp one, so the
automation step itself works on sf2.

Swapping single cpp-fit eq bands into the sf2 fit (sf2 renders) narrows it
down: the full cpp eq gives 1.5752 (+0.089), the cpp lowshelf alone
(+3.5 dB instead of +1 dB) 1.5473 (+0.061), the cpp 1200 Hz peak alone
(-0.5 dB instead of +1 dB) 1.5058 (+0.019), the 14.5 kHz lowpass alone
nothing. No eq at all gives 1.4241. On sf2, S wants more bass than the
spectral fit gives. The eq probe fixes this: on the sf2 refit it moved
the lowshelf up 8 dB to +6 dB (the old bound) and the 350 Hz peak up
2 dB to -2 dB, +0.144 S in round 1 and +0.184 in round 2. Rendering
that fit on sf2 with the lowshelf past the bound gave +8 dB 1.6567, +10 dB
1.6571, +12 dB 1.6503 (against 1.6500 at +6), so the probe may now go 1.5x
past the fit bound (`EQ_PROBE_BOUND_SCALE`). On the cpp refit the probe
added +0.032 (lowshelf up 4 dB, 1200 Hz peak down 4 dB). The gains half step
helped on sf2 (1.6217 against 1.5758 for the full step) but the gains step
still lowered S there and was dropped; on cpp the full step won (1.7930
against 1.7916).

### Automation slope limit

The fitted munbe_vaa cpp tune (`fitted_main_synth.tune`) was refitted with
only the `auto` step at four limits (cpp gate, BGM reference; 5 renders, 3
reused from the cache). The tune entered at S 1.7695.

| `--max-db-per-bar` | S after the auto step | Largest move (dB/bar) | p95 move (dB/bar) |
|---|---|---|---|
| none | 1.7732 | 79.6 | 9.2 |
| 12 | 1.7471 | 12.0 | 10.4 |
| 6 | 1.7199 | 6.0 | 6.0 |
| 3 | 1.6613 | 3.2 | 3.2 |

The default stays at no limit. S falls with every limit (12 dB costs 0.026,
3 dB costs 0.108), and every limited curve scores below the tune it started
from, so the gate would drop the step. Without a limit, 95 % of moves are
already under 9.2 dB per bar; only a few moves are deep plunges, which the
loudness correlation rewards (a reference break or stop is such a plunge) and
a limit smears. Pass `--max-db-per-bar 12`
when such plunges sound wrong on the renderer: it cuts only the top 5 % of
moves for about 1.5 % of S.

The same probe on vaseegara (`fitted_main_synth.tune`, cpp, entering at
1.7797, fitted with a 12 dB limit; 5 renders):

| `--max-db-per-bar` | S after the auto step | Largest move (dB/bar) | p95 move (dB/bar) |
|---|---|---|---|
| none | 1.7938 | 35.6 | 10.8 |
| 12 | 1.7798 | 12.0 | 11.6 |
| 6 | 1.7503 | 6.0 | 6.0 |
| 3 | 1.7118 | 3.2 | 3.2 |

Same order: no limit is best, 12 dB costs 0.014 and 3 dB costs 0.082.

## Limits

- S is the only target. A higher S is not always a better-sounding mix:
  loudness automation can chase the reference's dynamics with fast volume
  moves.
- Mix controls cannot fix missing or wrong notes, wrong instruments or a
  wrong tempo map; chroma and onset scores move mainly through the `parts`
  step (`REPLICA_PARTS.md`).
- Gains need stems and at least two instrument groups; the stem mapping is
  by program and name, so a pad on a piano program counts as piano.
- Every step costs one render (gains one per group), so a fit takes 20 to 30
  renders: about 15 min per song with the cpp backend, longer with sf2 or
  when the heavy gate is shared.
- The fit is renderer-specific; scores on the other renderer are reported,
  not optimised.
