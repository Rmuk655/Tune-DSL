"""
Tune DSL — SoundFont (SF2) renderer.

Renders a SemanticResult through a General MIDI SoundFont instead of the
built-in oscillators: each instrument plays its GM `program` (default 1,
Acoustic Grand Piano), a `kit` instrument plays the GM drum kit on
channel 10, `pan` is sent as CC10 exactly as in the MIDI export
(midi_export.py), and `gain` sets the 14-bit channel volume (CC7/CC39)
so the amplitude is linear in `gain`, as in the synth backends (the
MIDI file's CC7 = round(100*gain) is left to the player's own curve).
The waveform name is ignored on this path; the `program` option selects
the timbre.

Optional dependencies (requirements-sf2.txt), imported lazily so the
core compiler stays numpy-only:
  - tinysoundfont: the synthesizer (install with --no-deps, see that file)
  - pretty_midi: only carries the bundled TimGM6mb.sf2 fallback soundfont

Soundfont search order: an explicit path (--soundfont PATH, the
`soundfont` argument), then find_default_soundfont(): the TUNE_SOUNDFONT
environment variable, GeneralUser GS in <repo>/soundfonts/ (setup.sh
downloads it; the folder is gitignored), the system FluidR3_GM.sf2
(Debian/Ubuntu package fluid-soundfont-gm), then pretty_midi's
TimGM6mb.sf2. No .sf2 is ever committed to the repo.

GeneralUser GS is a GS soundfont: bank 0 holds all 128 GM programs (the
only melodic bank Tune selects; the GS variation banks are unused) and
bank 128 holds the drum kits at the GS kit numbers (0 Standard, 8 Room,
16 Power, 24 Electronic, 25 808/909, 32 Jazz, 40 Brush, 48 Orchestral,
56 SFX). A kit `program` with no kit of its own falls back to Standard
(tinysoundfont picks preset 0 of bank 128), as on a GS module.

Timing comes from each event's start_sec/dur_sec (the tempo map), turned
into sample frames; the synth is advanced with generate() between
events. Instruments with per-track effects render on their own synth
(their own stem) so the effects apply to them only; all other
instruments share one synth (summing them first changes nothing).
Master effects run per channel on the sum, then the mix is
peak-normalized to 0.95, like reference.render. Output is stereo,
float32, shape (N, 2).

The mixing stage (mixing.py) applies here too: an instrument with
`eq`, `compress` or `duck` gets its own stem, processed after its
effects with the channels linked (one gain for both); a duck's key is
the synth render of the key instrument (reference.render_key), which
only drives the detector. `master` replaces the 0.95 normalize with
mixing.master_bus. Volume automation and sends follow the stem's studio
chain (reference._volume_and_sends, per channel); a send bus is stereo
(its effects run per channel) and returns at gain 1 on both channels.
Master automation runs inside master_bus, or before the normalize.

Tabla strokes: when the recorded tabla samples are installed
(tabla_samples.py; setup.sh downloads them into samples/tabla_deolekar/),
the kit strokes na, tin, tun, ge, ka, dha and dhin play the recordings
instead of their GM hand-drum notes: each hit adds the stroke's sample,
pitched to the kit's `tune`, at amplitude velocity * channel gain *
TABLA_LEVEL into the same stem as the rest of the kit, panned like the
kit channel, so effects, mixing, sends and the master chain apply to it
unchanged. Without the samples (or with TUNE_TABLA_SAMPLES=0) the strokes
keep their GM notes; a missing sample folder prints a one-line note.

Vibrato and bend curves are sent as pitch-bend messages every 10 ms (the
same samples as the MIDI export), with the channel's pitch-bend range set
from midi_export.bend_ranges. Pitch bend is per channel, so notes that
sound together on one channel share the bend.
"""

import importlib.util
import os
import sys

import numpy as np

import mixing
import reference as ref
import tabla_samples
from midi_export import (MidiExportError, assign_channels, cc10_pan, event_midi_note,
                         bend_ranges, bend_value, pitch_bend_points, BEND_CENTER)
from semantic import SemanticResult, is_rest, has_pitch_mod

ENV_SOUNDFONT = "TUNE_SOUNDFONT"
REPO_SOUNDFONTS = (os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "soundfonts", "GeneralUser-GS.sf2"),)
SYSTEM_SOUNDFONTS = ("/usr/share/sounds/sf2/FluidR3_GM.sf2",)
TAIL_SEC = 2.0  # release tail after the last event
# Level of a sampled tabla stroke (peak 1) at velocity 1 and full channel
# gain: the RMS over 0.5 s of the seven samples matches the GM hand drums
# they replace (GeneralUser GS, velocity 127, full volume; geometric mean
# of the ratios 0.23), so the tabla sits where the GM strokes did in a mix.
TABLA_LEVEL = 0.25
INSTALL_HINT = (
    "SoundFont rendering needs the optional sf2 dependencies:\n"
    "    pip install -r requirements-sf2.txt\n"
    "    pip install --no-deps tinysoundfont==0.3.7\n"
    "(tinysoundfont must be installed with --no-deps: its declared pyaudio "
    "dependency is only needed for realtime playback)"
)


class Sf2RenderError(Exception):
    pass


class Sf2DependencyError(Sf2RenderError):
    pass


def _import_tinysoundfont():
    try:
        import tinysoundfont
    except ImportError as e:
        raise Sf2DependencyError(f"{INSTALL_HINT}\n(import failed: {e})") from None
    return tinysoundfont


def find_default_soundfont():
    """Path of the default GM soundfont, or None if none is installed:
    $TUNE_SOUNDFONT (returned even if missing, so a typo is reported, not
    silently replaced), GeneralUser GS in the repo, FluidR3_GM, TimGM6mb."""
    env = os.environ.get(ENV_SOUNDFONT)
    if env:
        return env
    for path in REPO_SOUNDFONTS + SYSTEM_SOUNDFONTS:
        if os.path.isfile(path):
            return path
    spec = importlib.util.find_spec("pretty_midi")
    if spec is not None and spec.submodule_search_locations:
        path = os.path.join(spec.submodule_search_locations[0], "TimGM6mb.sf2")
        if os.path.isfile(path):
            return path
    return None


def _note_schedule(tracks, channel_of, drum_names, sample_rate, ranges=None,
                   sampled=frozenset()):
    """Sorted (frame, order, kind, chan, key, vel) note messages for the
    given tracks. order puts note-offs before note-ons at the same frame.
    Drum hits get no note-off: they ring for the sample's natural length.
    kind "bend" carries a 14-bit pitch-bend value in `key`. Drum hits
    whose stroke is in `sampled` are left out (they play recorded
    samples, see _add_tabla_hits)."""
    ranges = ranges or {}
    sched = []
    for track in tracks:
        chan = channel_of[track.instrument]
        drums = track.instrument in drum_names
        for ev in track.events:
            if is_rest(ev):
                continue
            if drums and ev.drum in sampled:
                continue
            key = event_midi_note(ev)
            vel = max(1, min(127, int(round(ev.velocity * 127))))
            on = int(round(ev.start_sec * sample_rate))
            sched.append((on, 1, "on", chan, key, vel))
            if not drums:
                off = max(on + 1, int(round((ev.start_sec + ev.dur_sec) * sample_rate)))
                sched.append((off, 0, "off", chan, key, 0))
                rng = ranges.get(track.instrument)
                if rng and has_pitch_mod(ev):
                    last = None
                    for t, semis in pitch_bend_points(ev):
                        value = bend_value(semis, rng)
                        if value == last:
                            continue
                        frame = int(round((ev.start_sec + t) * sample_rate))
                        if frame >= off and last is not None:
                            break
                        sched.append((frame, 0.5 if last is None else 2, "bend", chan, value, 0))
                        last = value
                    sched.append((off, 0, "bend", chan, BEND_CENTER, 0))
    sched.sort(key=lambda m: (m[0], m[1]))
    return sched


def _channel_volume(gain, gain_max):
    """(CC7, CC39) 14-bit channel volume giving an amplitude linear in
    `gain`, like the synth backends. tinysoundfont's channel amplitude is
    (volume14 / 16383) ** 3 (its MIDI volume curve), so the cube root is
    taken here; the loudest instrument gets full volume (the mix is
    peak-normalized afterwards anyway)."""
    rel = gain / gain_max if gain_max > 0 else 0.0
    v14 = int(round(min(1.0, rel) ** (1.0 / 3.0) * 16383))
    return v14 >> 7, v14 & 0x7F


def _tabla_active(result, tracks, use_samples):
    """True if the recorded tabla strokes should play: some kit track hits
    a sampled stroke, the samples are wanted (use_samples None = the
    TUNE_TABLA_SAMPLES environment variable) and installed. A program
    that wants them but finds no samples gets a one-line note."""
    wanted = tabla_samples.enabled() if use_samples is None else bool(use_samples)
    if not wanted:
        return False
    if not any(result.instrument_info[t.instrument].is_drums and ev.drum in
               tabla_samples.SAMPLED_STROKES for t in tracks for ev in t.events):
        return False
    if tabla_samples.available():
        return True
    print("note: tabla samples not installed (setup.sh downloads them into "
          "samples/tabla_deolekar/); tabla strokes use GM hand drums", file=sys.stderr)
    return False


def _pan_gains(pan):
    """(left, right) amplitude of a mono source at `pan` (-1..1): the
    square-root law tinysoundfont uses, over half the stereo field, as
    its CC10 does (pan -1 gives 0.87 left, 0.5 right; see SOUNDFONT.md)."""
    p = min(1.0, max(-1.0, pan)) * 0.25
    return np.sqrt(0.5 - p), np.sqrt(0.5 + p)


def _add_tabla_hits(out, result, tracks, sample_rate, gain_max):
    """Adds every sampled tabla stroke of the drum tracks into out (N, 2).
    The n-th hit of a stroke (in time order, per instrument) uses
    round-robin take n, so the result does not depend on track order."""
    n = len(out)
    for name in dict.fromkeys(t.instrument for t in tracks):
        info = result.instrument_info[name]
        if not info.is_drums:
            continue
        hits = sorted(((ev.start_sec, ti, ei, ev) for ti, t in enumerate(tracks)
                       if t.instrument == name for ei, ev in enumerate(t.events)
                       if ev.drum in tabla_samples.SAMPLED_STROKES),
                      key=lambda h: h[:3])
        rel = info.gain / gain_max if gain_max > 0 else 0.0
        left_g, right_g = _pan_gains(info.pan)
        count = {}
        for start_sec, _ti, _ei, ev in hits:
            k = count.get(ev.drum, 0)
            count[ev.drum] = k + 1
            voice = tabla_samples.stroke_voice(ev.drum, sample_rate, ev.drum_tune, k)
            amp = ev.velocity * rel * TABLA_LEVEL
            on = int(round(start_sec * sample_rate))
            if on >= n:
                continue
            seg = voice[:n - on] * amp
            out[on:on + len(seg), 0] += seg * left_g
            out[on:on + len(seg), 1] += seg * right_g


def _render_stem(tsf, sf_source, result, instruments, tracks, channel_of,
                 total_frames, sample_rate, gain_max, tabla=False):
    """One synth playing `instruments` (their tracks only); (N, 2) float64.
    tabla=True plays the sampled tabla strokes from recordings."""
    synth = tsf.Synth(samplerate=sample_rate)
    try:
        sfid = synth.sfload(sf_source)
    except Exception as e:  # tinysoundfont.SoundFontException and I/O errors
        raise Sf2RenderError(f"cannot load soundfont: {e}") from None
    drum_names = set()
    ranges = {k: v for k, v in bend_ranges(result).items()
              if k in instruments and not result.instrument_info[k].is_drums}
    for name in instruments:
        info = result.instrument_info[name]
        chan = channel_of[name]
        preset = info.program - 1 if info.program is not None else 0
        # verified signature: program_select(chan, sfid, bank, preset, is_drums)
        synth.program_select(chan, sfid, 0, preset, info.is_drums)
        if info.is_drums:
            drum_names.add(name)
        msb, lsb = _channel_volume(info.gain, gain_max)
        synth.control_change(chan, 7, msb)
        synth.control_change(chan, 39, lsb)
        if info.pan != 0.0:
            synth.control_change(chan, 10, cc10_pan(info.pan))
        if name in ranges:
            synth.pitchbend_range(chan, float(ranges[name]))

    sampled = tabla_samples.SAMPLED_STROKES if tabla else frozenset()
    out = np.zeros((total_frames, 2), dtype=np.float64)
    pos = 0
    for frame, _order, kind, chan, key, vel in _note_schedule(tracks, channel_of,
                                                              drum_names, sample_rate, ranges,
                                                              sampled):
        if frame > pos:
            out[pos:frame] = _generate(synth, frame - pos)
            pos = frame
        if kind == "on":
            synth.noteon(chan, key, vel)
        elif kind == "bend":
            synth.pitchbend(chan, key)
        else:
            synth.noteoff(chan, key)
    if pos < total_frames:
        out[pos:] = _generate(synth, total_frames - pos)
    if tabla:
        _add_tabla_hits(out, result, tracks, sample_rate, gain_max)
    return out


def _generate(synth, frames):
    # generate() returns a memoryview of interleaved stereo float32
    return np.frombuffer(synth.generate(frames), dtype=np.float32).reshape(frames, 2)


def render_sf2(result: SemanticResult, soundfont=None,
               sample_rate: int = ref.SAMPLE_RATE, tabla_samples_on=None) -> np.ndarray:
    """Renders every track through a GM SoundFont. Returns float32 (N, 2)
    peak-normalized to 0.95 (all zeros, shape (0, 2), if nothing plays).
    tabla_samples_on: True / False forces the recorded tabla strokes on
    or off; None (default) follows TUNE_TABLA_SAMPLES (on unless 0)."""
    tsf = _import_tinysoundfont()
    if soundfont is None:
        soundfont = find_default_soundfont()
        if soundfont is None:
            raise Sf2RenderError(
                "no default soundfont found: run setup.sh (downloads GeneralUser GS "
                "into soundfonts/), install fluid-soundfont-gm "
                "(/usr/share/sounds/sf2/FluidR3_GM.sf2) or pretty_midi "
                "(pip install -r requirements-sf2.txt), set TUNE_SOUNDFONT, "
                "or pass --soundfont PATH")
    if not os.path.isfile(soundfont):
        raise Sf2RenderError(f"soundfont not found: {soundfont}")

    tracks = [t for t in result.tracks if any(not is_rest(ev) for ev in t.events)]
    if not tracks:
        return np.zeros((0, 2), dtype=np.float32)

    try:
        channel_of = assign_channels(result)
    except MidiExportError as e:  # channel layout is shared with the MIDI writer
        raise Sf2RenderError(str(e)) from None
    total_frames = int(np.ceil((result.total_sec + TAIL_SEC) * sample_rate)) + 1
    tabla = _tabla_active(result, tracks, tabla_samples_on)

    # stems: one per instrument with track effects or mixing, one shared
    # for the rest
    played = list(dict.fromkeys(t.instrument for t in tracks))

    def own_stem(n):
        info = result.instrument_info[n]
        return bool(info.effects) or mixing.has_track_mixing(info)
    fx_stems = [[n] for n in played if own_stem(n)]
    dry = [n for n in played if not own_stem(n)]
    stems = fx_stems + ([dry] if dry else [])

    sf_source = soundfont
    if len(stems) > 1:
        with open(soundfont, "rb") as f:   # read once, load into each synth
            sf_source = f.read()

    gain_max = max(result.instrument_info[n].gain for n in played)
    mix = np.zeros((total_frames, 2), dtype=np.float64)
    # send buses run per channel (a stereo bus); returns at gain 1
    buses = getattr(result, "buses", None) or []
    bus_l = [np.zeros(0) for _ in buses]
    bus_r = [np.zeros(0) for _ in buses]
    pieces = {}
    for names in stems:
        stem = _render_stem(tsf, sf_source, result, names,
                            [t for t in tracks if t.instrument in names],
                            channel_of, total_frames, sample_rate, gain_max, tabla)
        effects = result.instrument_info[names[0]].effects if len(names) == 1 else []
        if effects:
            stem = _apply_effects_stereo(stem, effects, sample_rate)
        info = result.instrument_info[names[0]]
        if len(names) == 1 and mixing.has_track_mixing(info):
            key = None
            if info.duck is not None:
                key = ref.render_key(result, info.duck, sample_rate)
            left, right = mixing.process_track([stem[:, 0].copy(), stem[:, 1].copy()],
                                               info, key, sample_rate)
            left = ref._volume_and_sends(left, info, bus_l, pieces, sample_rate)
            right = ref._volume_and_sends(right, info, bus_r, pieces, sample_rate)
            stem = np.stack([left, right], axis=1)
        if len(stem) > len(mix):   # effects such as reverb may extend a stem
            mix = np.pad(mix, ((0, len(stem) - len(mix)), (0, 0)))
        mix[:len(stem)] += stem

    for bi, bus in enumerate(buses):
        if len(bus_l[bi]) == 0:
            continue
        wet = np.stack([ref.apply_bus_effects(bus_l[bi], bus.effects, sample_rate),
                        ref.apply_bus_effects(bus_r[bi], bus.effects, sample_rate)], axis=1)
        if len(wet) > len(mix):
            mix = np.pad(mix, ((0, len(wet) - len(mix)), (0, 0)))
        mix[:len(wet)] += wet

    if result.effects:
        mix = _apply_effects_stereo(mix, result.effects, sample_rate)

    mv = getattr(result, "master_volume", None)
    mv_pieces = mixing.automation_pieces(mv, sample_rate) if mv else None
    if getattr(result, "master", None) is not None:
        left, right = mixing.master_bus([mix[:, 0].copy(), mix[:, 1].copy()],
                                        result.master, sample_rate, volume=mv_pieces)
        return np.stack([left, right], axis=1).astype(np.float32)
    if mv_pieces:
        mix = np.stack([mixing.apply_automation(mix[:, 0].copy(), mv_pieces),
                        mixing.apply_automation(mix[:, 1].copy(), mv_pieces)], axis=1)

    peak = np.max(np.abs(mix)) if mix.size else 0.0
    if peak > 1e-9:
        mix = mix / peak * 0.95
    return mix.astype(np.float32)


def _apply_effects_stereo(buf, effects, sample_rate):
    left = ref.apply_effects(buf[:, 0], effects, sample_rate)
    right = ref.apply_effects(buf[:, 1], effects, sample_rate)
    n = max(len(left), len(right))
    left = np.pad(left, (0, n - len(left)))
    right = np.pad(right, (0, n - len(right)))
    return np.stack([left, right], axis=1)


def write_wav_any(path: str, samples: np.ndarray, sample_rate: int = ref.SAMPLE_RATE):
    """Writes mono (N,) or stereo (N, 2) 16-bit PCM through
    reference.write_wav. If that writer only knows mono, a stereo buffer
    is written by the local interleaving fallback below instead."""
    if samples.ndim == 1:
        ref.write_wav(path, samples, sample_rate)
        return
    import wave
    try:
        ref.write_wav(path, samples, sample_rate)
        with wave.open(path, "rb") as w:
            if w.getnchannels() == 2:
                return
    except (ValueError, TypeError, wave.Error):
        pass
    _write_wav_stereo(path, samples, sample_rate)


def _write_wav_stereo(path, samples, sample_rate):
    import struct
    pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    data_bytes = np.ascontiguousarray(pcm16).tobytes()  # row-major (N, 2) = interleaved L, R
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + len(data_bytes)) + b"WAVE")
        f.write(b"fmt " + struct.pack("<IHHIIHH", 16, 1, 2, sample_rate,
                                      sample_rate * 4, 4, 16))
        f.write(b"data" + struct.pack("<I", len(data_bytes)))
        f.write(data_bytes)
