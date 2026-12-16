# Multi-song validation

`validate_songs.py` runs the generic replica tools on every song under
`song_inputs/` and writes one table, so a change to the tools can be
checked on several songs at once instead of on one hand-tuned song.

```bash
python3 validate_songs.py                                  # all songs, cpp renderer
python3 validate_songs.py --renderers cpp,sf2              # both renderers
python3 validate_songs.py --songs munbe_vaa,vaseegara      # some songs
python3 validate_songs.py --wrap ~/oss/bin/heavy.sh        # every stage behind a job gate
```

## Song layout

A song is a folder under `song_inputs/` (or `--songs-dir`):

```
song_inputs/<song>/
  ref/<song>.wav                       exactly one reference recording
  stems/htdemucs/<hash of ref>/*.wav   its Demucs stems (src/stems.py cache)
  song.json                            optional, see Reference
```

`<hash>` is `stems.file_hash(ref)`, the key `src/stems.py` caches under.
Stems of another file in the same folder do not count. A flat
`stems/drums.wav, bass.wav, ...` folder is also accepted. The validator
never runs Demucs. To add a song, separate it once on the CPU:

```bash
CUDA_VISIBLE_DEVICES=-1 WSLENV=CUDA_VISIBLE_DEVICES:$WSLENV venv/bin/python -c \
  "import sys; sys.path.insert(0, 'src'); import stems; \
   stems.separate('song_inputs/<song>/ref/<song>.wav', 'song_inputs/<song>/stems', device='cpu')"
```

Folders without one `ref/*.wav`, or without stems for it, are listed in
the table as `skipped` with the reason. Folders starting with `.` or `_`
are ignored.

## Stages

| Stage | Tool | Output in `--out/<song>/` |
|---|---|---|
| transcribe | `transcribe_audio.py ref --stems --stems-dir <track dir>` | `draft.tune` |
| draft | render `draft.tune` with `fit_replica.Renderer`, score with `replica_fit.score` | `draft_<r>.json` (+ `draft_<r>.wav` until parts ran) |
| parts | `fit_replica.py --steps parts --render draft_<r>.wav` (`src/replica_parts.py`) | `parts_<r>.tune`, `.report.json`, `.json` |
| mix | `fit_replica.py parts_<r>.tune --no-parts --rounds N` (`src/replica_fit.py`) | `mix_<r>.tune`, `.report.json`, `.json` |

`<r>` is the renderer (`cpp` or `sf2`); draft, parts and mix run once per
renderer, transcription once per song. Each stage is its own subprocess
(`validate_songs.py --stage ...`, behind `--wrap` when given) with a
`--timeout` (default 4 h), so a crash, a timeout or a bad song only marks
that stage `FAILED` and the later stages of that song and renderer
`skipped`. Other songs and the other renderer go on. A failed stage
keeps its log (`<stage>_<r>.log`); a successful stage deletes it.

## Resume

A stage whose row JSON exists, is complete and is newer than its input
(the reference for transcribe, `draft.tune` for draft and parts,
`parts_<r>.tune` for mix) is not run again; its row shows `cached`.
Editing or deleting a file makes the stages that read it run again.
`--force` ignores the cache.

## Reference

The scores use the same reference as `fit_replica.py`: the BGM (sum of
the non-vocal stems) when the vocal stem holds more than 2 % of the stem
energy, else the recording itself. A replica has no singer, so a
full-mix reference would count the vocal as missing everywhere. For an
instrumental whose separated vocal stem holds more than 2 % (separation
bleed), `song.json` with `{"reference": "full"}` forces the full
recording; `{"reference": "bgm"}` forces the BGM. The draft row's note
shows which reference was used.

## Output

`--out` (default `build/validate_songs`) holds `results.md` (the table)
and `results.json` (the rows with every metric: S, onset, chroma, score,
loudness, S0, kept steps, renders, seconds).

| Column | Meaning |
|---|---|
| S | `score/100 + chroma + 0.5 * loudness` against the reference (src/replica_fit.py) |
| onset | onset-envelope correlation (rhythm) |
| chroma | chroma similarity (harmony and pitch) |
| time | wall time of the stage (`cached` rows show the time of the run that made them) |
| note | reference used (draft), `dS` = S gain of the stage (parts, mix), cached / skipped / FAILED |

## Results

`validate_songs.py --renderers cpp,sf2 --wrap ~/oss/bin/heavy.sh` on the
four songs (2026-12-16, `--rounds 1`, scorer with the gated chroma regrid).
S of the fresh transcription (draft) and after each stage, on the same
renderer. local_forecast_elevator is an instrumental scored against the
full recording (`song.json`); the others against the BGM. "mix before" is
the mix S of the 2026-12-15 run (same drafts, before the round 4-6 changes
to the parts and mix steps).

| Song | Renderer | draft | parts | mix | mix before | onset draft / mix | chroma draft / mix |
|---|---|---|---|---|---|---|---|
| kangal_irandal | cpp | 1.8064 | 1.8161 | 2.1330 | 2.1269 | 0.808 / 0.815 | 0.868 / 0.896 |
| kangal_irandal | sf2 | 1.7670 | 1.8531 | 2.1924 | 1.9964 | 0.704 / 0.723 | 0.766 / 0.891 |
| local_forecast_elevator | cpp | 1.5126 | 1.5486 | 2.0319 | 2.0256 | 0.475 / 0.474 | 0.772 / 0.761 |
| local_forecast_elevator | sf2 | 1.6673 | 1.8346 | 2.0600 | 1.9619 | 0.455 / 0.451 | 0.744 / 0.795 |
| munbe_vaa | cpp | 1.6382 | 1.6685 | 2.0826 | 2.0536 | 0.556 / 0.582 | 0.704 / 0.784 |
| munbe_vaa | sf2 | 1.7513 | 1.8142 | 2.1011 | 2.0249 | 0.601 / 0.603 | 0.708 / 0.777 |
| vaseegara | cpp | 1.9284 | 1.9979 | 2.1681 | 2.1652 | 0.683 / 0.660 | 0.742 / 0.812 |
| vaseegara | sf2 | 2.0380 | 2.0685 | 2.1632 | 2.1539 | 0.744 / 0.737 | 0.754 / 0.803 |

No stage failed and no stage lowered S. The mix fit gives most of the
gain (+0.09 to +0.48); the parts step adds +0.010 to +0.167. Against the
previous run the final mix S rose on all eight song/renderer pairs:
+0.003 to +0.029 on cpp and +0.009 to +0.196 on sf2, mostly from a larger
parts gain on sf2 (+0.031 to +0.167, against +0.000 to +0.012 before). Stages take 7 s (draft) to
14 minutes (sf2 mix) each on CPU.

## Tests

`tests/test_validate_songs.py` checks discovery (missing ref, several
refs, missing stems, stems of another file), failure isolation (a failed
stage, a runner exception), caching and staleness, and the table, with a
fake stage runner: no render and no transcription.
