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
| `kit` waveform | channel 10 (index 9), GM drum keys | GM drum kit, `program` selects the kit (1 = Standard); tabla strokes from recordings when installed (4.2), mridangam `tha`/`nam`/`dheem`/`chapu` from the synth voices (4.3) | synthesized drums |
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
- Kits with the program of the first played kit share channel 9. A kit
  with another `program` takes the next free channel and selects the GM2
  rhythm bank there (CC0 120, CC32 0, then the program change); the
  SoundFont renderer sets that channel to drum mode. Files whose kits all
  share one program export and render exactly as before.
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
| `tin` | N | rings like Tin at 306 Hz, and the ring is its strongest 200-1000 Hz mode in 10 of 12 takes. In Tin the 532/797/1052 Hz partials lead in 9 of 12 takes, so a C4 `tin` peaked at 449 or 673 Hz | medium |
| `tun` | Di | 96 % of the energy in one 285-310 Hz ring, the longest decay (-20 dB after 480 ms): the open centre stroke. The dataset's Tu is a short (90 ms) 774 Hz stroke, spectrally close to Na, so it is not used | medium |
| `ge` | Ge | 95 % of the energy below 150 Hz, bayan at 100-110 Hz, rings 470 ms | high |
| `ka` | Ka | closed slap: broadband, -20 dB after 50 ms | high |
| `dha` | Da | bayan (60 % below 150 Hz, 110 Hz) plus the Na rim mode at 754 Hz: na + ge in one recording | high |
| `dhin` | Dh | bayan (79 % below 150 Hz) plus the open dayan ring at 287-297 Hz: tin/tun + ge | medium-high |

Tin, T, Ta, Ti and Tr have no kit stroke (Tin: see `tin` above;
T, Ta, Ti and Tr are short closed dayan strokes, 30-90 ms). No stroke
needs the two-class mix (`STROKE_LAYERS` allows dayan + bayan layers).
The mridangam strokes (`tha`, `thom`, `nam`, `dheem`, `chapu`) are not
in the dataset (4.3).

Voice. Per stroke, take and tune (cached): mix to mono and take out the
rumble below 30 Hz (`highpass`, a zero-phase 4th-order Butterworth
magnitude: the end of some Na and Ka files is a third to a half 15-25 Hz
rumble, which beats at the 10 ms envelope scale and misled the decay
steps below); trim from 2 ms before the first sample above -40 dB of
the peak to the last sample above -60 dB; normalize the peak to 1;
continue the ring past the file's end (`extend_tail`, below); resample
to the render rate and pitch-shift in one band-limited FFT resample
(numpy only); correct the decay (below); cut at -60 dB (Length,
below); 5 ms fade-out; scale by the
take's gain trim. Shifting by r plays the take r times faster
(tape-speed: the decay also shortens by 1/r).

Tail. Every file of the dataset stops mid-ring after 0.2-0.5 s: the
open strokes end 13-27 dB below their peak (Di and Ge at -13 dB, Da -15
to -19, Dh -18 to -27, Na -24 to -31), Tin -33 to -44, Ka -27 to -36.
Played as recorded, the ring is cut off, and the cut moves with the
shift. `extend_tail` continues it: up to 8 spectral peaks of the last
100 ms (within 30 dB of the strongest, 40 Hz-8 kHz) are fitted there as
exponentially decaying sinusoids (each one's rate from its level in the
two halves of the window, within 0.5-3 times the envelope's and no
slower than a 3 s T60), amplitudes and phases by least squares. What
the partials leave over (the residual) is not small on every class:
Ka's is 35-80 % of the window's energy, Na's 25-40 %, the open dayan
strokes' a few percent. Partials alone therefore stepped down at the
junction (Ka 2.6-5.2 dB, mean 3.7; Na 1.5-3.5 dB) and lost whole bands
of the tail's spectrum. The continuation now adds noise shaped like the
residual (its spectrum smoothed over 60 Hz, a fixed-seed white noise
filtered by it, so voices stay deterministic), decaying at the
residual's own rate (from its two halves, within 0.5-3 times the
envelope's); partials plus noise are scaled (0.5-2x) to the power of the
file's last 30 ms, then crossfaded in over 10 ms (linear for the
partials, constant power for the noise). Level step across the
junction (30 ms power after the junction minus the 30 ms ahead of the
crossfade, corrected by the file's own slope over its last 100 ms),
before / after: Ka -5.2..-2.6 (mean -3.7) / -0.9..+2.7 (+0.6) dB, Na
-3.5..-1.5 (-3.0) / -2.0..-0.2 (-0.7), Tin -2.3..-0.1 (-1.0) /
-1.9..+0.9 (-0.5), Da -1.4..-0.2 / -0.9..-0.1, Di, Ge and Dh within
0.6 dB both ways. The measure itself scatters by up to 3.5 dB on Ka's
recorded tails (2.1 Na, about 1 on the others), so what is left is at
its noise. The spectrum of the continuation's first 100 ms is within
2-6 dB of the file's last 100 ms in every band within 30 dB of its
strongest (35-51 dB off with partials only, the noise bands missing).

Length. The continuation runs 10 dB below the -60 dB floor (deeper,
by the shift ratio past 1 semitone, for a shift up), and after the
shift and decay correction the voice is cut where its 10 ms envelope
last stands 60 dB below its maximum (`end_at_floor`). Before, the tail
was built to -60 dB ahead of the shift, so at A4 a voice was cut 33-44
dB down (the 5 ms fade stood in for the end of its ring) and at A3 it
rang on up to 0.85 s past -60 dB (3.95 s for ge). Now every voice ends
at about -60 dB from A3 to A4; the longest are ge and tun at A3, 3.1 s,
na about 2.2 s, ka 1.7 s.

Sessions and takes. Every take is measured once (`take_info`): loudness
(RMS of the first 50 ms), strike transient (RMS of the first 10 ms),
brightness (spectral centroid of the first 100 ms), ring pitch,
full-scale (clipped) samples. In every class but Tin and N the takes come
from two recording sessions: takes 01-05 and 06-12 differ by 7-13 dB in
level (split where the sorted levels jump by more than 6 dB) and by
their dayan tuning. Left out (`ok = False`): takes with more than 4
clipped samples (Na 06-12 and Di 06-12 clip, 12-258 samples each) and,
for the open strokes, takes whose ring is not the strongest 200-1000 Hz
mode by 3 dB (N 01 and 10, where a 545 Hz mode competes; Dh 08 and
10-12, where 531/787 Hz modes compete). A stroke plays one session at every tune (`take_pool`): the
usable session with the most takes, ties to the medoid's (24-band log
spectrum). Before, a ringing class played the session whose ring was
closest to the tune: `dha` and `dhin` switched sessions at a tune of
291-292 Hz, and the spectral centroid of their first 100 ms jumped
+2.5 % (`dha`, 472 to 484 Hz) and +58.9 % (`dhin`, 147 to 233 Hz) between
two tunes 1 Hz apart. With one session the largest step from 289 to
294 Hz in 1 Hz steps is +0.7 % (`dha`) and +0.5 % (`dhin`). The cost is
a larger shift for the other session's tuning (Da/Dh 06-12 ring at
296-297 Hz, so a C4 kit shifts by 2.1 semitones instead of 1.6), which
fix_decay covers.

| Class | Sessions (ring) | Pool (every tune, soft to hard) |
|---|---|---|
| Na | 01-05 (286 Hz), 06-12 (311 Hz, clipped) | 01, 03, 02, 04, 05 |
| N (`tin`) | 01-12 (306 Hz) | 09, 04, 08, 11, 03, 02, 12, 07, 06, 05 |
| Di (`tun`) | 01-05 (284.7 Hz), 06-12 (310 Hz, clipped) | 04, 05, 02, 03, 01 |
| Ge | 01-05, 06-12 | 08, 11, 12, 10, 06, 07, 09 |
| Ka | 01-05, 06-12 | 12, 07, 09, 10, 06, 08, 11 |
| Da (`dha`) | 01-05 (286.7 Hz), 06-12 (296.2 Hz) | 10, 07, 08, 06, 09, 12, 11 |
| Dh (`dhin`) | 01-05 (287 Hz), 06-12 (297 Hz) | 03, 02, 01, 04, 05 |

Velocity layers. Inside the pool the takes are sorted soft to hard by
z(strike transient) + z(loudness): the recording gain is fixed within a
session, so the energy of the first 10 ms and of the first 50 ms
measure how hard the stroke was played. Spectral measures of hardness
(centroid, spectral slope or high-band share of the first 30-100 ms)
were tried and dropped: their rank correlation with loudness ranges
from -1.0 to +0.7 between sessions, as where the stroke lands changes
the spectrum more than its force. The previous order (loudness plus
half the brightness) gave `na` band means of -24.1, -22.1, -22.2 dB and
let `tin`'s hit loudness fall 1 dB at a band boundary; now the bands'
loudness and transient rise in every class, and the hit loudness
(velocity times the voice, RMS of the first 50 ms, mean over the round
robin) rises at each of 20 velocity steps for all seven strokes at A3,
C4, C#4, D4 and A4 (0 non-monotonic steps, 6 before; the smallest step
is 0.45 dB). Three overlapping bands of three takes are evenly spaced
over the sorted pool; velocity below 1/3 plays the soft band, below 2/3
the medium band, else the hard band, and the n-th hit of a stroke on an
instrument (in time order) plays take n mod 3 of its band. So a soft
stroke is a soft recording, not the loud take turned down, and the
output stays deterministic. Gain trim: each peak-normalized take is
scaled toward the pool's median loudness, at most 3 dB, so hits at one
velocity are about equally loud whichever take plays; the amplitude
stays linear in velocity, as in the synth backends. The loudness is
the K-weighted energy (the filter the level match below uses) over the
take's first 0.4 s, the window the ear and the level match judge a
hit by. It was the plain RMS of the first 50 ms before, which ranks
the attack only: `tin`'s soft takes have quick, quiet attacks and long
rings, so after the trim its soft band was 1.5 dB louder and its hard
band 0.7 dB quieter than the pool's median on the 0.4 s measure. Now every band of every stroke sits within 0.2 dB of its
pool's median, except `tun`, whose take 02 wants -5.6 dB and stops at
the cap, which lifts all three bands alike (+0.8 to +0.9 dB).

Pitch. The record says C#, but the dayan's ring (peak 270-320 Hz,
50-350 ms after the onset) measures 284.6-310 Hz depending on the
session. Each take of a ringing class is shifted by `tune / its own
ring`: N, Di and Dh by the fundamental. Na and Da are measured on their
rim mode (2.63 times the fundamental, `RIM_RATIO`: 2.62-2.64 in both
sessions, Da/Dh 754/287 Hz and 779/297 Hz, Na/Di 818/310 Hz). The rim
mode is their strongest partial by 13-38 dB, so it is shifted to the
octave of the tune nearest its recorded pitch (`mode_target`, a shift
of at most +-6 semitones): at C4 to 1046 Hz, at G3 to 784 Hz. Before,
it went to 2.63 times the tune, so a C4 `na` peaked at 688 Hz (F5).
`test_dominant_partial_is_the_written_pitch` holds the strongest
partial of `na`, `tin`, `tun`, `dha` and `dhin` within 1 semitone of
the written pitch class from G3 to A4. Ge and Ka (bayan) use 307 Hz (`DATASET_TUNE_HZ`, the
median ring of N and Tin), as the synth's bass head follows `tune`.
The ring drifts over a hit (Tin: 304 Hz in the first 250 ms, 307-309 Hz
later), and the shift and fix_decay change which part of it a fixed
window holds, so the voice's own ring is then measured (50-350 ms,
within 3 % of the tune) and the shift corrected once. Measured on the
voices (peak within 3 % of the tune, or of tune * 2.63 for the rim
mode, 50-350 ms after the onset, every take of every band):

| Stroke | Tune | Before (cents off) | After (cents off) |
|---|---|---|---|
| `tin` | A3 | -19.8 .. +108 | 0.0 .. +1.1 |
| `tin` | C4 | -9.4 .. +7.6 | 0.0 .. +0.4 |
| `tin` | C#4 | -5.5 .. +4.1 | 0.0 .. +0.3 |
| `tin` | D4 | -1.9 .. +1.4 | 0.0 .. +0.1 |
| `tin` | A4 | | 0.0 .. +0.1 |
| `tun`, `dhin` | A3-A4 | within +-3.4 | 0.0 .. +0.3 |
| `na`, `dha` (rim / 2.63) | A3-A4 | within +-3.4 | -0.1 .. 0.0 |

(The `tin` rows and the `tin` figures below were measured on the Tin
class, before `tin` moved to N.)

Every Tin take also carries a 1.06x mode (326 Hz in the recording)
that is stronger than the ring in its first 250 ms and then fades. At
A3 the shift stretches that part over most of the first 350 ms, so in
one take a wide search (0.8-1.2 times the tune) finds that mode at
+125 cents; the ring itself is on the tune. The mode is the dayan's,
not a recording artifact, so it is kept: a mode 1.06-1.16 times the
ring that decays faster than it shows in every open dayan class in
both sessions (Na 345 / 306 Hz, Di 323 / 285 and 349 / 310, Dh 330 /
287 and 332 / 296, Tin 326 / 307), and in Di it moves with the ring
between sessions (1.13 times both); it also sounds in the closed dayan
strokes (T, Ta, Ti, 10-13 dB above their spectrum around it) and
sympathetically in Ge, but not at one frequency in Ka, so it is not a
room mode. The tape-speed shift keeps its ratio to the ring exactly,
as a retuned head does. What the shift cannot keep is its lifetime:
`fix_decay` maps the full-band envelope, which the ring dominates, so
the mode's own 20 dB lifetime comes out 1.34 times the expected at A3
and 0.71 at A4 (1.01-1.14 from C4 to D4). A per-band mapping was
tried: 13-18 Hz from the ring, the mode needs 80-150 ms of filter
memory to separate, about its whole life, and the split moved the
full-band decay of the other strokes out of +-10 % (single takes
0.82-1.18), so it was dropped.

The second session's tuning. A stroke keeps one session at every tune,
so tunes near the other session's dayan pitch still shift the kept
one: the largest shifts from A3 to A4 are `na` +1.44 and `tun` +1.47
semitones (at 311 and 310 Hz; `dha`, `dhin` within 0.6). At those
tunes the shifted voice's spectral centroid (first 30 ms) and rise
time move by the shift ratio (`na` 1211 Hz and 1.9 ms against 1071 Hz
and 2.4 ms unshifted; the other session's takes, clipped, 893 Hz and
4.2 ms); the takes of one pool already spread wider (`na` 1030-1291
Hz, rise 0.6-6 ms), and the sessions differ more than that, so no
audible artifact is left to fix. Tunes from about A3 to A4 sound
natural; further out the strokes render but sound slowed or
chipmunked.

Decay. A shift by r also scales the decay rate by r. Past 1 semitone
(`DECAY_SHIFT_ST`) `fix_decay` maps the envelope after its peak back:
the 10 ms RMS envelope in dB (made non-increasing, so beats between
modes are not copied) gets a gain that turns it into the same envelope
played at a shift clamped to 1 semitone, so the decay changes by at
most 6 % and is continuous at the threshold. The whole shape is mapped,
not one fitted slope, so a decay that is not one exponential (`tin`: a
fast drop, then the ring) keeps its shape. The attack is untouched; the
gain is capped at +40 dB. The previous version fitted one exponential
and ramped the gain in dB; with the files cut off mid-ring the fit and
the ramp ran out of signal, and `tin` at A3 came out at 192 ms against
the recording's 250 ms (0.77). Measured: fitted 20 dB decay time (the
envelope from its peak down to -40 dB), voice over recording, mean of
the hard band; the recording is measured with its ring continued, as
the voice is, so both fits span the same 40 dB. The fit runs on the
envelope made non-increasing after its peak: the noise-like tails
(Na, Ka) dip and recover by several dB, and a raw fit read those dips
as decay.

| Stroke | Recording | A3 | C4 | C#4 | D4 | A4 |
|---|---|---|---|---|---|---|
| `na` | 662 ms | 1.04 | 1.05 | 1.03 | 0.97 | 0.95 |
| `tin` | 411 ms | 0.99 | 1.05 | 1.06 | 1.05 | 0.96 |
| `tun` | 977 ms | 1.06 | 1.06 | 1.03 | 0.97 | 0.95 |
| `ge` | 973 ms | 1.06 | 1.06 | 1.06 | 1.05 | 0.95 |
| `ka` | 326 ms | 1.05 | 1.03 | 0.99 | 1.03 | 0.92 |
| `dha` | 905 ms | 1.06 | 1.06 | 1.06 | 1.01 | 0.96 |
| `dhin` | 495 ms | 1.07 | 1.07 | 1.06 | 1.01 | 0.95 |

(The recordings' times rose for `na` and `ka` with the noise in the
continued ring and the monotone fit; they were 481 and 209 ms.) The
+-6 % at most tunes is the 1-semitone allowance. Single takes stay
within 0.91-1.09 (before, 0.81-1.11; before `fix_decay` maps the
envelope, 0.68-1.15). Against the expected decay (the recording's at a
shift clamped to 1 semitone), every take of every band at A3, C4, C#4,
D4, F4 and A4 is within 0.91-1.04 (5th-95th percentile 0.96-1.02), and
the hard band's round-robin mean within 0.946-1.017, which
`test_decay_stays_near_the_recording` holds to 0.92-1.04 (it allowed
0.88-1.10 of the recording).

Mixing. Each hit adds `voice * (vel / 127) * (gain / max gain) * 0.32`
into the stem that holds the kit, panned as tinysoundfont pans a
centred preset under the channel's CC10 (below), before that stem's
effects, mixing, sends and the master chain. The 0.32 (`TABLA_LEVEL`)
matches each stroke's loudness to the GM hand drum it replaces
(GeneralUser GS, velocity 127, full channel volume), measured on the
stem `_render_stem` returns as the K-weighted RMS (the ITU-R BS.1770
filter: +4 dB shelf above 1.5 kHz, 38 Hz high-pass) over the first
0.4 s, each stroke's ratio the mean over its three hard-band round-robin
takes, since a song plays all three: `na` 0.368, `tin` 0.621, `tun`
0.222, `ge` 0.270, `ka` 0.283, `dha` 0.311, `dhin` 0.268, geometric
mean 0.317 with the earlier 50 ms gain trim. The K-weighted trim
changes the hard-band takes' gains; scaled by that change the ratios
are `na` 0.361, `tin` 0.605, `tun` 0.232, `ge` 0.284, `ka` 0.281,
`dha` 0.298, `dhin` 0.255, geometric mean 0.315, so 0.32 stays. (With
the 50 ms trim, the first take alone gives `na` 0.373, `tin` 0.574, `tun`
0.187, `ge` 0.277, `ka` 0.283, `dha` 0.298, `dhin` 0.244, geometric mean
0.302, the previous 0.30; plain RMS over 0.5 s gives 0.273. The earlier
0.243 was measured on the previous voices, plain RMS; the documented
0.200 for the voices before those was measured on a synth without the
channel volume that `_render_stem` sets.)

Velocity. `vel` is the MIDI note-on velocity the GM notes get,
`round(velocity * 127)` clamped to 1-127 (`_midi_velocity`), for the
sampled tabla and the synthesized mridangam hits alike. tinysoundfont
applies no SF2 velocity curve: the GM hand-drum notes (41, 43, 60-67)
play at exactly vel / 127 of their full level (measured within 0.05
dB; `test_sf2_gm_drum_level_is_linear_in_midi_velocity`), and notes
41, 43 and 67 also switch velocity layers (timbre; the agogo's soft
layers 4.2 dB lower). So a hit's level is linear in velocity on both
paths, and the sampled tabla's soft-to-hard character comes from its
velocity bands. On top of the linear level, the bands differ from one
another by at most 0.15 dB (K-weighted, first 0.4 s of the played
voice; `na`'s soft band 0.14 dB below the hard band, the other strokes
within 0.1 dB). With the earlier 50 ms trim, `tin`'s soft band was
2.1 dB above vel / 127 and its middle band 0.6 dB; see "Gain trim"
above.

Melodic presets get the SF2 default velocity-to-cutoff modulator
(-2400 cents at velocity 0, linear), which GM soundfonts are voiced for
(FluidSynth applies it) but tinysoundfont does not: a GeneralUser GS
preset without velocity layers or filters had the same spectrum at
every velocity (synth lead 81, strings 41, brass 57, reed 66). Before
loading, `velocity_filter_layers` rewrites the instruments that the
render's melodic presets (bank below 128) play: each zone becomes
`VEL_FILTER_LAYERS` (16) velocity layers, each with its cutoff lowered by
the modulator's amount at the layer's mid velocity
(`TUNE_SF2_VEL_FILTER=0` turns it off; the patched bytes are cached per
soundfont and program set). Energy share above 4 kHz at velocity 32
relative to 127 (middle C, 50-450 ms), before and after: piano 1
-2.8 to -23.1 dB, guitar 25 -6.5 to -25.0 dB, lead 81 -8.8 to
-28.0 dB, reed 66 0 to -3.7 dB, brass 57 0 to -1.9 dB; strings 41 and
vibraphone 105 stay within 1 dB (the lowered cutoff is still above most
of their energy; tinysoundfont's resonant low-pass raises their
spectral centroid 1-3 %). Velocity 127 is unchanged (centroid within
1.4 %). Splitting only the zones that already filter lost the guitar
and lead darkening (their filters are at 13500 cents), so every zone is
split. Instruments a drum preset (bank 128) also plays are left alone,
so the kit notes measured below are unchanged (bit-identical in the
tests), and the sampled hits, which replace drum-channel notes that
measured linear in vel / 127 (above), still match them.

Choke. A closed stroke on a head cuts the open ring of the same head.
The recordings show it on the bayan: the energy of a Ka take below
200 Hz falls 20 dB within 57 ms of its peak (median over the pool,
55-85 ms), while Ge's and Da's do not fall 20 dB before their files
end (Dh 391 ms). So a `ka` hit (`CHOKING_STROKES`) damps the bayan part
of every earlier hit still ringing on the same instrument:
`ge` whole, `dha` and `dhin` only below `choke_cutoff` (0.8 x tune; a
zero-phase mask with a 1/3-octave raised-cosine edge whose top, 0.9 x
tune, stays under the dayan ring, the dayan's lowest mode),
so their dayan ring goes on (`CHOKED_PART`). The damping starts at the
Ka's onset and falls at 20 dB per 57 ms (`CHOKE_DB_PER_SEC`) down to
the -60 dB floor, a gain that starts at 1, so there is no step (no
click). Nothing chokes the dayan: the kit has no closed dayan stroke
(`na`, `tin` and `tun` all let it ring), and a `ka` leaves the dayan
part of a ring alone, as a dayan stroke leaves the bayan. Tests:
`test_choke_damps_only_the_bayan_part`,
`test_choke_of_a_whole_voice_has_no_step`,
`test_sf2_ka_chokes_the_bayan_ring_only`.

Pan. tinysoundfont turns CC10 into a pan offset p = (CC10 << 7) /
16383 - 0.5 added to the preset's own pan, and plays a voice at
sqrt(0.5 - p) left, sqrt(0.5 + p) right: the whole field, so a centred
preset at `pan -1` (CC10 0) is silent on the right, and at `pan 1`
(CC10 127, p = 0.492) keeps 0.09 on the left. The sampled hits use the
same law (`_pan_gains`); it was a square-root law over half the field
before (`pan -1`: 0.87 left, 0.5 right), so a panned kit's GM notes and
its sampled tabla hits sat in different places.

Switches and fallback. `TUNE_TABLA_SAMPLES=0` (or `off`/`false`/`no`)
or `render_sf2(..., tabla_samples_on=False)` keeps the GM notes. If the
samples are not installed and the program has tabla strokes, the render
prints one line (`note: tabla samples not installed ...`) and plays the
GM notes, the output before this feature. Programs without tabla
strokes, the MIDI export and the python/cpp/mlir synth backends are not
affected.

Synth strokes measured on these takes. The python/cpp/mlir tabla strokes
(`indian_kit.INDIAN_KIT`) are built from the same recordings (round 9,
C#4, median over the takes at velocity 0.1/0.5/0.9):

| Stroke | Above 2 kHz, first 10 ms (rec / synth before / after) | Dominant mode, T60 | Attack peaks (x tune) |
|---|---|---|---|
| `na` | 31 % / 0.4 % / 31 % | rim 2 x T, 0.79 s | 4.75-9.22 |
| `tin` | 9.2 % / 0.6 % / 9.2 % | T, 1.83 s; 1.783 T, 1.3 s | 8.88-12.6 |
| `tun` | 7.6 % / 0.6 % / 7.5 % | T, 3.0 s | 4.48-10.65 |
| `ge` | 2.1 % / 0.1 % / 2.1 % | bayan 0.351 to 0.324 T (bends down), 3.1 s | 4.69-9.26 |
| `ka` | 13.4 % / 66 % / 13.4 % | bayan 0.495 T, 0.7 s | 5.62-10.59 |
| `dha` | 9.8 % / 0.3 % / 9.8 % | rim 2 x T, 0.91 s; bayan 0.267 to 0.249 T, 3.1 s | 4.79-8.18 |
| `dhin` | 9.3 % / 0.5 % / 9.3 % | bayan 0.382 to 0.357 T, 1.7 s; T, 2.5 s | 4.5-10.74 |

The attack is a set of partials at the recordings' 0-30 ms spectral peaks
(1.2-3.5 kHz at C#4, nothing strong above 4 kHz), decaying at the
recordings' high-band T60 (0.15-0.4 s), with one gain fitted per stroke
to the share above 2 kHz. A short bass-head partial (`na`, `tun`)
sets the crest (peak to loudness) to the recordings'. Tests:
`tests/test_indian_kit.py` (`RECORDED`).

Round 11 fits `na` and `ka` to three more measures on the same takes:
the time the fitted decay takes to fall 20 dB (`tabla_samples.decay_time`),
the 500-1000 Hz share of the first 250 ms and the crest of the first
0.4 s (peak to RMS):

| Stroke | -20 dB time (rec / before / after) | 500-1000 Hz share | Crest (dB) |
|---|---|---|---|
| `na` | 0.73 s / 0.26 s / 0.73 s | 78 % / 49 % / 78 % | 19.8 / 20.3 / 19.8 |
| `ka` | 0.25 s / 0.21 s / 0.24 s | 24 % / 0.2 % / 24 % | 24.9 / 22.4 / 24.8 |

`na` keeps its rim mode (2 x T, 0.79 s) dominant; the tail is carried by
a quiet 3.4 s bass-head mode at 0.39 T and the 1.345 T and 3.376 T
modes, and the attack partials now decay in 44 ms. The voice is 1.8 s
long (was 1.0 s) so the tail is at least 50 dB down where it is cut.
`ka` gets a 500-1000 Hz body (1.55, 1.76, 2.52 T, 0.12 s) plus a 1.2 s
ring at 2.52 T: the recordings keep 10 %, 9 % and 18 % of the energy in
that band at 30-100, 100-200 and 200-400 ms, the synth 10 %, 8 % and
19 %. Its thump is gone (the crest was 2.5 dB short), its attack
partials decay in 12 ms and its low dayan modes are quieter. The other
five strokes are unchanged. Tests: `RECORDED_BODY` in the same file.

Round 12 measures the share of each window's energy in one band at
30-100, 100-200 and 200-400 ms (same takes, median over 3 takes x 3
velocity bands; `ka` matches its recordings within 4 % this way). A
change was kept only if its gap shrank, the stroke's targets above
held, and the Kangal Irandal cpp render's S (score/100 + chroma + 0.5
x loudness) did not fall: it stayed 2.075 (score 88.2, chroma 0.825,
loudness 0.735) after each stroke. A louder or longer ring on `na`'s
1.345 T or `dha`'s 2.676 T mode would close more of the gap but makes
that mode the whole-voice spectral peak, which fails the dominant-mode
test; the kept values leave the 2 T mode on top by 3.3 dB (`na`) and
2.7 dB (`dha`) at C#4, D4 and A3.

| Stroke | Band | Recordings (30-100 / 100-200 / 200-400 ms) | Before | After | Change |
|---|---|---|---|---|---|
| `na` | below 200 Hz | 0.8 / 1.4 / 4.9 % | 4.5 / 12.6 / 41.0 % | 0.7 / 2.4 / 11.4 % | bass-head mode 0.148 to 0.05, 3.4 to 6.2 s |
| `na` | 200-500 Hz | 3.5 / 3.2 / 11.9 % | 2.3 / 2.2 / 2.4 % | 3.0 / 3.6 / 7.1 % | 1.345 T 0.05 to 0.08 |
| `na` | 500-1000 Hz | 94.4 / 92.3 / 78.9 % | 93.0 / 85.1 / 56.4 % | 96.2 / 93.9 / 81.4 % | |
| `dha` | below 200 Hz | 58.6 / 64.4 / 80.0 % | 38.3 / 60.4 / 85.0 % | 42.2 / 62.8 / 84.8 % | |
| `dha` | 500-1000 Hz | 35.7 / 32.4 / 18.3 % | 56.6 / 36.5 / 13.0 % | 52.2 / 34.0 / 13.3 % | 2.676 T 0.6 to 0.3, 0.82 to 1.25 s |
| `tin` | 500-1000 Hz | 13.2 / 4.9 / 3.8 % | 9.9 / 5.7 / 2.8 % | 11.0 / 5.7 / 3.5 % | 2.643 T 0.4 to 0.5, 0.9 to 0.6 s; 3.575 T 0.056 to 0.15, 0.9 to 2.0 s |
| `dhin` | 200-500 Hz | 5.9 / 6.2 / 15.7 % | 10.9 / 13.1 / 17.4 % | 7.9 / 10.2 / 15.3 % | glide amp 1.0 to 1.25, 1.7 to 1.5 s; attack partials x1.25 |
| `tun` | above 1 kHz | 0.5 / 0.3 / 0.1 % | 14.2 / 1.6 / 0.1 % | 0.3 / 0.1 / 0.0 % | attack partials 0.4 to 0.07 s, x1.3; thump 3.206 to 2.6 |

The other targets (recordings / before / after): `na` -20 dB time
0.729 / 0.727 / 0.731 s, crest 19.8 / 19.8 / 20.0 dB, 500-1000 Hz share
of the first 250 ms 77.6 / 77.5 / 81.2 %, above 2 kHz in the first
10 ms 30.9 / 31.1 / 32.3 %, rim T60 0.79 s unchanged. `dha`: rim T60
0.91 s unchanged (its decay could not be lengthened without moving the
T60), above 2 kHz 9.8 / 9.7 / 10.8 %, crest 13.7 / 13.5 / 13.6 dB.
`tin`: T60 1.83 s unchanged, above 2 kHz 9.2 / 9.2 / 8.9 %, -20 dB time
0.560 / 0.575 / 0.578 s; its 100-200 ms share stays 5.7 %. `dhin`: T60
2.5 s unchanged, above 2 kHz 9.3 / 9.3 / 9.5 %, crest 12.4 / 11.5 /
11.8 dB, -20 dB time 0.697 / 0.644 / 0.595 s (the one measure that
moved away), bayan decay now 1.5 s (the round 9 table says 1.7).
`tun`: T60 3.0 s unchanged, above 2 kHz 7.6 / 7.2 / 7.9 %, crest (peak
to RMS, 0.4 s) 15.8 / 16.8 / 17.1 dB. Tests: `RECORDED_WINDOWS` in
`tests/test_indian_kit.py`.

### 4.3 Mridangam strokes

No mridangam recordings are used. GM has no mridangam either: its
strokes map to a floor tom (`tha` 41, `thom` 43), a timbale (`nam` 65),
an open conga (`dheem` 63) and an agogo bell (`chapu` 67). The synth
backends' voices (`reference.kit_voice`, recipes in
`src/indian_kit.py`) were compared with those notes (GeneralUser GS,
velocity 127; voices at the default tune C#4) against the strokes'
physics: the right head (valanthalai) is a loaded membrane whose modes
are near-harmonic (1:2:3:4, C. V. Raman), tuned to the tonic; `nam`
rings with strong upper harmonics, `dheem` is the open stroke with a
dominant, long-ringing fundamental, `chapu` a sharp ringing stroke with
the upper harmonics strongest; the left head (thoppi) is the bass:
`thom` an open boom, `tha` a closed, short slap.

| Stroke | GM note: peaks, decay to -20 dB, harmonic energy | Synth voice | Choice |
|---|---|---|---|
| `tha` | floor tom 69/209/473 Hz, 376 ms, 0 % | 111 Hz, 39 ms | synth: a closed slap, not a 0.4 s tom ring |
| `thom` | floor tom 76/226/147 Hz, 349 ms | one 112 Hz sine with glide, 191 ms, 88 % | GM: the open bass ring and its inharmonic overtones are closer than a pure sine |
| `nam` | timbale 605/771/419/939 Hz, 138 ms, 7 % | 277/554/834/1114 Hz, 167 ms, 100 % | synth: harmonic, at the tonic |
| `dheem` | conga 273/449/388 Hz, 120 ms, 84 % | 277/557/834 Hz, 284 ms, 100 % | synth: longer open ring, harmonic |
| `chapu` | agogo 1397/3314 Hz, 80 ms, centroid 5.7 kHz | 832/554/277/1109 Hz (3rd strongest), 160 ms | synth: a drum, not a bell |

(Harmonic energy: share of 40 Hz-4 kHz energy within 3 % of a multiple
of the expected pitch, the tune or 0.4 times it.) So `tha`, `nam`,
`dheem` and `chapu` (`MRIDANGAM_SYNTH`) play `kit_voice(stroke, rate,
tune)` on the sf2 path, added like the tabla samples at `(vel / 127) *
(gain / max gain) * 0.37`. 0.37 (`MRIDANGAM_LEVEL`) is the geometric
mean of the four strokes' level ratios to their GM notes, measured as
for `TABLA_LEVEL` (K-weighted, 0.4 s: `tha` 0.751, `nam` 0.309, `dheem`
0.387, `chapu` 0.205; 0.368; plain RMS over 0.5 s gives 0.318, and the
0.354 documented before came from a different RMS window).

`thom` keeps its GM note. A synthesized open bass stroke (inharmonic
membrane modes from about 76 Hz with a downward glide) was considered;
"closer to a real mridangam" cannot be measured here, as the repository
has no mridangam recording (the tabla dataset has none, and nothing is
downloaded at render time), so such a voice would be tuned to the
description it is then checked against. The GM floor tom is a recorded
drum: its 76/147/226 Hz inharmonic modes and 349 ms decay to -20 dB are
those of a real low membrane, which the current one-sine synth voice
(112 Hz, 191 ms) is not.
`TUNE_MRIDANGAM_SYNTH=0` or `render_sf2(..., mridangam_synth_on=False)`
keeps the GM notes for all five. No example uses mridangam strokes.

### 4.4 Melodic timbres fitted to stems

The synth (non-SoundFont) melodic parts of the Kangal Irandal replica
were fitted the way the tabla strokes were (§4.2), but on harmonic
balance. For every note of a part (0.25 s or longer), the level of
harmonics 2-8 relative to the fundamental (peak within +-2.5 % of k f0,
Hann window from 60 ms after the onset), median over all notes. The
reference is the Demucs stem the part sits in (bass: `bass`; the flute,
which carries the sung line: `vocals`; the violin interlude: `other`),
the synth side a render with every other instrument at gain 0. Gap =
mean |dB difference| over harmonics 2-8. A change was kept only if the
gap shrank and the cpp render's S (score/100 + chroma + 0.5 x loudness)
did not fall.

Two new opt-in timbres came out of it (`src/reference.py`
`HARMONIC_TIMBRES`, ids 13 and 14 in both compiled backends, 0 LSB):
`flute` and `bowed`, the fundamental plus harmonics 2-8 at fixed
weights, summed by the Chebyshev recurrence, with the RMS of a sine.
The weights started at the stem levels and were corrected once by the
measured synth-vs-stem difference (the room send and the master move
each partial by 1-2 dB).

| Part | Before | After | Gap h2-h8 |
|---|---|---|---|
| bass | `triangle` | `saw` + `effect lowpass 120` | 24.50 to 0.63 dB |
| flute | `sine` | `flute` | 31.97 to 0.05 dB |
| violin | `triangle` gain 0.4 + `effect lowpass 3500` | `bowed` gain 0.25, no lowpass | 23.87 to 0.03 dB |

| Render (cpp) | score | chroma | onset | loudness | S |
|---|---|---|---|---|---|
| baseline | 88.2 | 0.826 | 0.626 | 0.734 | 2.0750 |
| bass only | 87.6 | 0.825 | 0.625 | 0.748 | 2.0750 |
| flute only | 88.2 | 0.826 | 0.626 | 0.734 | 2.0750 |
| violin only | 88.2 | 0.826 | 0.626 | 0.735 | 2.0755 |
| all three | 87.6 | 0.825 | 0.625 | 0.750 | 2.0760 |

The bass change trades spectral correlation (0.940 to 0.914) for
loudness correlation; S holds. Bass lowpass 200 and 150 gave gaps 2.94
and 1.55 dB (S 2.0740, 2.0750). Rejected: a `reed` stack fitted to the
male sung line for the clarinet (gap 20.65 to under 1 dB, but S 2.0705
to 2.0730 at every level tried, below the triangle's 2.0750; it was
removed from the engine), `bowed` on the string pad (S 2.0710),
`warmpad` as the flute (S 2.0700) and a plain saw violin (S 2.0755, but
onset 0.626 to 0.614 and a 6.6 dB gap). The guitar, string pad and harp
share the `other` stem with chords, so their harmonic levels there are
the mix's, not the instrument's; they were not refitted. The mandolin
(`saw`) was already within 1.3 dB.

## 5. Limits

- Timbre is "General MIDI-ish". GeneralUser GS (31 MB) is the default;
  FluidR3_GM is the next choice and TimGM6mb (6 MB) the last;
  `--soundfont PATH` takes any other `.sf2`.
- tinysoundfont's CC10 adds to a preset's own pan, over the whole
  field: a centred preset at `pan -1` is silent on the right, at
  `pan 1` it keeps 0.09 on the left (CC10 stops at 127). A drum note
  that GeneralUser GS pans off centre keeps that offset on top.
- `slide` plays the target pitch (no pitch bend). Velocity maps to
  `round(velocity*127)`, at least 1.
- Each extra stem loads the soundfont again. tinysoundfont keeps the
  samples as float32, so FluidR3_GM (about 140 MB on disk) takes about
  300 MB per stem; a one-stem render of an example peaks at about
  460 MB RSS and takes about 2.5 s (measured in WSL).
- Recorded tabla: one player, 5-7 usable takes per stroke and session,
  so the three velocity bands overlap (they share takes); the
  soft-to-hard order comes from the level of the strike, not from a
  measured force. The ring past each file's end is a model (decaying
  partials plus shaped noise fitted to the last 100 ms): its level
  joins the file's within the scatter of the measure (Ka up to +2.7 dB
  on one take, 33-43 dB below the peak), but Na's files end with a
  flat envelope, so the decay of Na's continuation comes from the 3 s
  T60 limit, not from the take. No better end region exists: every Na
  file is 500 ms long and the pool's takes (01-05) end 29-32 dB below
  the peak with a last-150 ms slope of +20 to -17 dB/s (median -3,
  beating partials); the other session's takes (06-12, another
  tuning, clipped) end at -12 to -18 dB/s (median -17 dB/s, a T60 of
  3.5 s), within 3 dB/s of the limit's -20 dB/s, so the limit agrees
  with the only take-based figure. A tape-speed shift also stretches
  the early mix of modes in time: `tin`'s short-lived 1.06x mode (a
  real dayan mode) lasts 1.34 times the expected at A3 and 0.71 at A4.
  Scaling that mode's decay alone would need it split off the
  fundamental 6 % below; a two-pole band-pass that keeps the
  fundamental 20 dB down needs Q of about 85, whose own ring (time
  constant 83 ms at 326 Hz) is as long as the mode's (55-90 ms,
  fitted on takes 02-09), so the split part would be mostly the
  filter's memory. An offline split was also tried: a matrix-pencil
  fit (Hankel SVD, 4 poles in 0.8-1.3 x ring, 10-350 ms) of the mode's
  poles, subtracted from the take (the mode band 17-26 dB down) and
  added back at the shifted pitch with the ring's decay scaling. The
  added mode has the expected decay (61 ms at A4 vs 60.4 ms), but the
  voice's mode, fitted the same way, did not move (median life vs
  expected, C4 1.08 to 1.12, D4 1.02 to 1.02, A4 0.74 to 0.75): the
  take holds weaker nearby modes (1.03-1.10 x ring, 85-250 ms) that beat
  with it and stay tape-shifted. Dropped; left as is.
  The choke edge was 0.7 x tune capped at 200 Hz; at 0.8 x tune the
  sub-ring energy of a choked `dha` / `dhin` 57-87 ms after the Ka falls
  a further 0.5-1.5 dB (A3 dha -20.2 to -21.4 dB, A4 dha -19.9 to
  -21.4 dB, A3 dhin -14.2 to -14.7 dB), the ring band within 0.23 dB.
  `dhin` at A3 keeps the least choke (-14.7 dB): part of its sub-ring
  energy is dayan, which the choke rightly keeps.
  Only `ka` chokes (the bayan part of earlier `ge`, `dha`, `dhin`
  rings; "Choke" above); open strokes add up, as on a real tabla.
  The ring's pitch drifts over a hit (Tin 304 Hz early, 307-309 Hz
  later); the voices are tuned on 50-350 ms.
- Mridangam: synthesized voices, not recordings; `thom` stays a GM
  floor tom.
- The C++ and MLIR backends do not use this path: `--renderer sf2` and
  `--stereo` need `--backend python` (exit code 1 otherwise).
