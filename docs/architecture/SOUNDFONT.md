# SoundFont rendering and MIDI export

Both paths read the contract-v2 view of a `SemanticResult`
([INTERFACES.md](INTERFACES.md), "NoteEvent v2"): `tracks`,
`instrument_info`, `tempo_map` and `time_sigs`. They share the
instrument-to-channel mapping and the pan formula
(`midi_export.assign_channels`, `cc10_pan`); volume differs, see below.

## 1. Instrument options on these paths

| Option | MIDI file (`midi_export.py`) | SoundFont render (`sf2_render.py`) | Synth backends |
|---|---|---|---|
| waveform | not used | not used | the timbre |
| `program` (1-based GM, 1..128) | program change `program-1` at tick 0 | preset `program-1` (default 0, piano) | ignored |
| `gain` | CC7 = clamp(round(100*gain), 0, 127) | 14-bit channel volume (CC7 + CC39), amplitude linear in `gain` | amplitude |
| `pan` (-1..1) | CC10 = clamp(round(64 + 63.5*pan), 0, 127) | same CC10 | equal-power pan |
| `kit` waveform | channel 10 (index 9), GM drum keys | GM drum kit, `program` selects the kit (1 = Standard); tabla strokes from recordings when installed (4.2) | synthesized drums |
| track effects (`effect ... on inst`) | not representable | applied to that instrument's stem | applied per track |
| master effects | not representable | applied to the stereo mix, per channel | applied to the mix |

In the MIDI file, CC7, CC10 and the program change are sent only when
the option is set (`gain` != 1, `pan` != 0, `program` given), so a
legacy program's MIDI file has no extra messages. A MIDI player applies
its own volume curve to CC7 (GM suggests about 40*log10(cc/127) dB).

The SoundFont renderer does not reuse CC7 = round(100*gain) for
volume: tinysoundfont's channel amplitude is `(volume14/16383)^3`
(measured: CC7 100 gives 0.49 of full level, CC7 50 gives 0.063), so
gain 0.5 would come out at about 1/8 of the level instead of 1/2. It
sets the 14-bit volume to `(gain/max_gain)^(1/3)` through CC7 (MSB)
and CC39 (LSB) instead, so the amplitude is linear in `gain`, matching
the synth backends.

## 2. Channels

One channel per played instrument, in declaration order: 0..15 with
channel 9 skipped. A `kit` instrument uses channel 9 (GM channel 10).
More than 15 melodic instruments raise `MidiExportError` (exit code 1
in `tune.py`, HTTP 400 in the GUI). Instruments that are declared but
never played take no channel.

## 3. MIDI file layout

- Standard MIDI File format 1, PPQ 480, one `MTrk` per entry of
  `result.tracks` (one per scheduled `play`), not one per instrument.
  This keeps the legacy layout (one track per `play`), which the existing
  `len(mid.tracks)` tests rely on; the cost is that an arranged song has
  many tracks per instrument (30 for `kangal_irandal_full.tune`, which has
  6 instruments). All tracks of one instrument share its channel and
  name, so a DAW can merge them. With no plays, one conductor-only track.
- Every kit uses channel 9, which holds one drum kit at a time: two
  played kits with different `program` values raise `MidiExportError`
  (and `Sf2RenderError` in the SoundFont renderer).
- A tempo below about 3.58 bpm (FF51 holds microseconds per quarter in 3
  bytes) or a time-signature numerator above 255 (FF58 holds it in one
  byte) raises `MidiExportError`.
- Track 0 also carries every tempo point (FF51, at `round(beat*480)`)
  and every time signature (FF58 `nn, log2(dd), 24, 8`), including the
  4/4 default.
- Every track starts with its instrument name (FF03).
- Ticks are `round(start_beat*480)`: beats, so they do not depend on
  the tempo map. Note number is `ev.midi_note` (exact, after transpose;
  GM key for drum hits), else the nearest key of `freq_hz`.
- Drum notes end after `min(duration, 1/4 beat)`. A `slide` exports as
  a plain note at its target pitch.

## 4. SoundFont renderer

`render_sf2(result, soundfont=None, sample_rate=44100)` returns a
float32 array of shape (N, 2), peak-normalized to 0.95.

1. Soundfont: the `soundfont` argument (`--soundfont PATH`), else
   `find_default_soundfont()`, which takes the first of:
   1. `$TUNE_SOUNDFONT` (used even when the file is missing, so a typo
      gives `soundfont not found: ...` instead of a silent fallback);
   2. `<repo>/soundfonts/GeneralUser-GS.sf2` (GeneralUser GS, the
      default; downloaded by `setup.sh`, see section 4.1);
   3. `/usr/share/sounds/sf2/FluidR3_GM.sf2` (Debian/Ubuntu package
      `fluid-soundfont-gm`);
   4. `TimGM6mb.sf2` bundled inside the `pretty_midi` package.

   `soundfonts/` is gitignored: no `.sf2` file is committed, and the
   tests never need one (the GeneralUser GS test skips without it).
2. Stems: each instrument with track effects gets its own
   `tinysoundfont.Synth`; all other instruments share one synth (their
   sum is the same either way). The soundfont is read from disk once and
   loaded into each synth.
3. Per synth: `program_select(chan, sfid, bank=0, preset, is_drums)`,
   then the channel volume from `gain` (section 1) and CC10 as in the
   MIDI file.
4. Notes: each event's `start_sec`/`dur_sec` (from the tempo map)
   becomes sample frames; the synth runs `generate(frames)` between
   note-ons and note-offs (note-offs first at the same frame). Drum
   hits get no note-off and ring for their sample's natural length.
   The buffer runs to `total_sec` plus a 2 s release tail.
5. Track effects run on their stem (`reference.apply_effects`, once per
   channel); the stems are summed; master effects run on each channel;
   the mix is normalized to a 0.95 peak.

Verified `tinysoundfont` 0.3.7 API (smoke-tested before use):
`Synth(gain=0, samplerate=44100)`, `sfload(path_or_bytes) -> sfid`,
`program_select(chan, sfid, bank, preset, is_drums=False)` (bank comes
before preset), `noteon(chan, key, vel)`, `noteoff(chan, key)`,
`control_change(chan, cc, value)`, and `generate(frames)` returning a
memoryview of `frames` interleaved stereo float32 samples.

### 4.1 GeneralUser GS (default soundfont)

GeneralUser GS is a free GM/GS soundfont by S. Christian Collins
(https://github.com/mrbumpy409/GeneralUser-GS). `setup.sh` downloads
`GeneralUser-GS.sf2` and `documentation/LICENSE.txt` from that
repository into `soundfonts/` (as `GeneralUser-GS.sf2` and
`GeneralUser-GS-LICENSE.txt`) with Python `urllib`, checks the
`RIFF`/`sfbk` header and a size above 30 MB, and skips the step when
the file is already there or `SOUNDFONT=0` is set. The license allows
use and redistribution of the soundfont and of music made with it; the
license file sits next to the `.sf2`. Credit: GeneralUser GS by
S. Christian Collins.

Checked with tinysoundfont 0.3.7 (32,319,396 bytes, loads in about
0.16 s): all 128 bank-0 melodic programs sound, and bank 128 holds the
GS drum kits 0, 1, 2, 8, 16, 24, 25, 26, 32, 40, 48, 56 and 127. GS bank
quirks need no special code: `program_select(9, sfid, 0, preset, True)`
looks up bank 128, and a kit number the font lacks (for example 7)
falls back to kit 0 (Standard), so `program N` on a `kit` always plays.
Melodic programs use bank 0 only, never the GS variation banks.

### 4.2 Recorded tabla strokes

General MIDI has no tabla, so the kit's tabla strokes would otherwise
play GM hand drums (congas, bongos, timbales; `semantic.KIT_GM_NOTES`).
When the samples are installed, `--renderer sf2` plays `na`, `tin`,
`tun`, `ge`, `ka`, `dha` and `dhin` from recordings instead
(`src/tabla_samples.py`).

Source and credit: "Tabla strokes dataset" by Subodh Deolekar, Zenodo,
2020, DOI [10.5281/zenodo.4327350](https://doi.org/10.5281/zenodo.4327350),
licensed [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/):
13 stroke classes (Da, Dh, Di, Ge, Ka, N, Na, T, Ta, Ti, Tin, Tr, Tu)
of 50 takes each, 0.1-0.5 s, 44.1 kHz 16-bit stereo, tabla tuned to C#.
`setup.sh` downloads takes 01-12 of every class (156 files, about
10 MB) through the Zenodo API with Python `urllib`, checks each file's
md5 against the record, keeps files already present (a stopped download
resumes), and writes `samples/tabla_deolekar/ATTRIBUTION.txt`;
`TABLA_SAMPLES=0` skips the step. `samples/` is gitignored: no
recording is committed. The WAVs are only read as audio (stdlib `wave`
plus numpy, 16-bit PCM only).

Mapping. Chosen from spectra, not by ear: energy below 150 Hz (bayan),
150-450 Hz (dayan ring), above 450 Hz, the decay to -20 dB, and the
spectral peaks of each class (medians over takes 01-12).

| Kit stroke | Dataset class | Evidence | Confidence |
|---|---|---|---|
| `na` | Na | rim stroke: 84 % of the energy above 450 Hz, a 752 Hz mode, -20 dB after 220 ms, no bayan | high |
| `tin` | Tin | the class of the same name; dayan ring at 308 Hz with partials 532/796/1052 Hz, -20 dB after 100 ms (shorter than the synth's `tin`) | medium |
| `tun` | Di | 96 % of the energy in one 285-310 Hz ring, the longest decay (-20 dB after 480 ms): the open centre stroke. The dataset's Tu is a short (90 ms) 774 Hz stroke, spectrally close to Na, so it is not used | medium |
| `ge` | Ge | 95 % of the energy below 150 Hz, bayan at 100-110 Hz, rings 470 ms | high |
| `ka` | Ka | closed slap: broadband, -20 dB after 50 ms | high |
| `dha` | Da | bayan (60 % below 150 Hz, 110 Hz) plus the Na rim mode at 754 Hz: na + ge in one recording | high |
| `dhin` | Dh | bayan (79 % below 150 Hz) plus the open dayan ring at 287-297 Hz: tin/tun + ge | medium-high |

N, T, Ta, Ti and Tr have no kit stroke (N rings like Tin at 306 Hz;
T, Ta, Ti and Tr are short closed dayan strokes, 30-90 ms). No stroke
needs the two-class mix (`STROKE_LAYERS` allows dayan + bayan layers).
The mridangam strokes (`tha`, `thom`, `nam`, `dheem`, `chapu`) are not
in the dataset and keep their GM notes.

Voice. Per stroke, take and tune (cached): mix to mono; trim from 2 ms
before the first sample above -40 dB of the peak to the last sample
above -60 dB, with a 5 ms fade-out; normalize the peak to 1; resample to
the render rate and pitch-shift in one band-limited FFT resample
(numpy only). Shifting by r plays the take r times faster (tape-speed:
the decay also shortens by 1/r).

Pitch. The record says C#, but the dayan's ring (peak 200-400 Hz,
50-350 ms after the onset) measures about 307 Hz (D#4 - 20 cents): N
306 Hz in all 12 takes, Tin 306-309 Hz in 11 of 12. A stroke is shifted
by `tune / 307 Hz`, or by the class's own value where its takes come
from another session (Di 310 Hz, Dh 287 Hz, Tin 308 Hz;
`CLASS_RING_HZ`), so the default `tune` C#4 puts the ring on C#4
(1.8 semitones below the recordings) and `kit tune D4` on D4 (measured
293.4 Hz in `examples/features/tabla.tune`). The bayan strokes move by
the same ratio, as the synth's bass head follows `tune`. Tunes from
about A3 to A4 (ratio 0.7-1.4) sound natural; further out the strokes
render but sound slowed or chipmunked.

Takes. For each class the 12 takes are ordered by distance to the
medoid (log energies in 24 bands from 40 Hz to 12 kHz over the first
250 ms; ties to the lower take number). The three nearest are played in
turn: the n-th hit of a stroke on an instrument (in time order) uses
take n mod 3, so repeated strokes vary slightly and the output is
deterministic.

Mixing. Each hit adds `voice * velocity * (gain / max gain) * 0.25`
into the stem that holds the kit, panned with tinysoundfont's
square-root law over half the field (as its CC10 does), before that
stem's effects, mixing, sends and the master chain. The 0.25
(`TABLA_LEVEL`) matches the RMS of the seven samples to the GM hand
drums they replace (GeneralUser GS, velocity 127). Velocity is linear,
as in the synth backends.

Switches and fallback. `TUNE_TABLA_SAMPLES=0` (or `off`/`false`/`no`)
or `render_sf2(..., tabla_samples_on=False)` keeps the GM notes. If the
samples are not installed and the program has tabla strokes, the render
prints one line (`note: tabla samples not installed ...`) and plays the
GM notes, the output before this feature. Programs without tabla
strokes, the MIDI export and the python/cpp/mlir synth backends are not
affected.

## 5. Limits

- Timbre is "General MIDI-ish". GeneralUser GS (31 MB) is the default;
  FluidR3_GM is the next choice and TimGM6mb (6 MB) the last;
  `--soundfont PATH` takes any other `.sf2`.
- tinysoundfont's CC10 shifts a preset's own pan by at most half the
  stereo field, so `pan -1` is clearly left but not silent on the
  right (the synth backend's equal-power pan is fully one-sided).
- `slide` plays the target pitch (no pitch bend). Velocity maps to
  `round(velocity*127)`, at least 1.
- Each extra stem loads the soundfont again. tinysoundfont keeps the
  samples as float32, so FluidR3_GM (about 140 MB on disk) takes about
  300 MB per stem; a one-stem render of an example peaks at about
  460 MB RSS and takes about 2.5 s (measured in WSL).
- Recorded tabla: one player, one tabla, three takes per stroke; no
  velocity layers (a soft stroke is the loud take, quieter); the pitch
  shift also changes the decay; `tin` takes ring at 308 Hz or 324 Hz
  (two modes trade places), so its pitch varies slightly between hits.
- The C++ and MLIR backends do not use this path: `--renderer sf2` and
  `--stereo` need `--backend python` (exit code 1 otherwise).
