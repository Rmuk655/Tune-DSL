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
pitched to the kit's `tune`, its take chosen by velocity band and round
robin, at amplitude (MIDI velocity / 127) * channel gain * TABLA_LEVEL
into the same stem as the rest of the kit, panned like the kit channel,
so effects,
mixing, sends and the master chain apply to it unchanged. Without the
samples (or with TUNE_TABLA_SAMPLES=0) the strokes keep their GM notes; a
missing sample folder prints a one-line note.

Mridangam strokes: no recordings are used. tha, nam, dheem and chapu
(MRIDANGAM_SYNTH) play the synthesized voices of the synth backends
(reference.kit_voice, pitched to `tune`) at (MIDI velocity / 127) *
channel gain * MRIDANGAM_LEVEL, added like the tabla samples; their GM notes (floor
tom, timbale, conga, agogo) are inharmonic and untuned, the voices are
the harmonic, tuned strokes the mridangam's heads make. thom keeps its
GM floor tom, whose long inharmonic bass ring is closer to the open
left head than the synth's short sine (SOUNDFONT.md 4.3).
TUNE_MRIDANGAM_SYNTH=0 keeps the GM notes for all five.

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
# gain: its loudness matches the GM hand drum it replaces (GeneralUser GS,
# velocity 127, full channel volume), measured on the stem _render_stem
# returns as the K-weighted RMS (ITU-R BS.1770 filter) over the first
# 0.4 s. Each stroke's ratio is the mean over its three hard-band round
# robin takes, since a song plays all of them (the first take alone gave
# 0.302 with the earlier 50 ms trim); geometric mean over the seven
# strokes 0.315 (scaled from the measured 0.317 by the change of the
# takes' gain trim to the K-weighted 0.4 s level). So the tabla sits
# where the GM strokes did in a mix.
TABLA_LEVEL = 0.32
# Level of a synthesized mridangam voice (reference.kit_voice) at
# velocity 1 and full channel gain, matched the same way to the GM notes
# it replaces (geometric mean over tha, nam, dheem and chapu: 0.368;
# plain RMS 0.318).
MRIDANGAM_LEVEL = 0.37
MRIDANGAM_SYNTH = frozenset({"tha", "nam", "dheem", "chapu"})
ENV_MRIDANGAM = "TUNE_MRIDANGAM_SYNTH"
INSTALL_HINT = (
    "SoundFont rendering needs the optional sf2 dependencies:\n"
    "    pip install -r requirements-sf2.txt\n"
    "    pip install --no-deps tinysoundfont==0.3.7\n"
    "(tinysoundfont must be installed with --no-deps: its declared pyaudio "
    "dependency is only needed for realtime playback)"
)


# Velocity darkening. The SF2 standard's default modulator 2 (note-on
# velocity, negative linear, to the initial filter cutoff, -2400 cents)
# makes a soft note darker as well as quieter, and GM soundfonts are
# voiced for synths that apply it (FluidSynth does); tinysoundfont does
# not, so a preset without velocity layers or filters sounds the same at
# every velocity (GeneralUser GS's string, brass, reed and synth-lead
# presets: energy share above 4 kHz the same at velocity 32 and 127).
# So the instruments the melodic presets of a render play are rewritten
# before the soundfont is loaded: each zone becomes VEL_FILTER_LAYERS
# velocity layers, each with its cutoff lowered by -2400 * (127 - v) / 127
# cents at the layer's mid velocity v. Drum presets (bank 128) and the
# instruments they play are left alone, so the GM kit notes the sampled
# tabla matches stay linear. TUNE_SF2_VEL_FILTER=0 turns it off.
ENV_VEL_FILTER = "TUNE_SF2_VEL_FILTER"
VEL_FILTER_CENTS = -2400
VEL_FILTER_LAYERS = 16
_GEN_FC, _GEN_INSTRUMENT, _GEN_KEYRANGE, _GEN_VELRANGE, _GEN_SAMPLE_ID = 8, 41, 43, 44, 53
_vel_filter_cache = {}


class Sf2RenderError(Exception):
    pass


class Sf2DependencyError(Sf2RenderError):
    pass


def _pack_idx(fmt, *idx):
    # SF2 indices are 16-bit: pack a clamped value so the build finishes and
    # the overflow check after it falls back to fewer layers (struct.pack
    # would raise on an index past 0xFFFF before that check runs)
    import struct
    return struct.pack(fmt, *(min(i, 0xFFFF) for i in idx))


def vel_filter_enabled() -> bool:
    return os.environ.get(ENV_VEL_FILTER, "1").strip().lower() not in ("0", "off", "false", "no")


def _riff_chunks(buf, off, end):
    while off + 8 <= end:
        size = int.from_bytes(buf[off + 4:off + 8], "little")
        yield bytes(buf[off:off + 4]), off, size
        off += 8 + size + (size & 1)


def velocity_filter_layers(sf_bytes: bytes, programs, n_layers: int = VEL_FILTER_LAYERS) -> bytes:
    """sf_bytes (an SF2 file) with the instruments that the melodic
    presets (bank 0) of `programs` (0-based) play split into
    n_layers velocity layers, each with its cutoff lowered by the default
    modulator's amount at the layer's mid velocity (ENV_VEL_FILTER
    comment above). Each local instrument zone becomes one zone per layer
    its own velocity range overlaps, the range narrowed to the overlap,
    the cutoff (the zone's own, else the instrument's global zone's)
    lowered by the layer's amount; the zone's modulators are copied.
    Instruments a drum preset (bank 128) also plays are
    left alone, as is the sample data. Returns sf_bytes itself if it is
    not an SF2 file or nothing is split."""
    import struct
    if sf_bytes[:4] != b"RIFF" or sf_bytes[8:12] != b"sfbk":
        return sf_bytes
    pdta = None
    for cid, off, size in _riff_chunks(sf_bytes, 12, len(sf_bytes)):
        if cid == b"LIST" and sf_bytes[off + 8:off + 12] == b"pdta":
            pdta = (off, size)
    if pdta is None:
        return sf_bytes
    sub, order = {}, []
    for cid, off, size in _riff_chunks(sf_bytes, pdta[0] + 12, pdta[0] + 8 + pdta[1]):
        sub[cid] = sf_bytes[off + 8:off + 8 + size]
        order.append(cid)
    if not all(k in sub for k in (b"phdr", b"pbag", b"pgen", b"inst", b"ibag", b"imod", b"igen")):
        return sf_bytes

    def recs(data, n):
        return [data[i:i + n] for i in range(0, len(data) - n + 1, n)]

    def u16(r, o=0):
        return struct.unpack_from("<H", r, o)[0]
    phdr, pbag, pgen = recs(sub[b"phdr"], 38), recs(sub[b"pbag"], 4), recs(sub[b"pgen"], 4)
    inst, ibag = recs(sub[b"inst"], 22), recs(sub[b"ibag"], 4)
    imod, igen = recs(sub[b"imod"], 10), recs(sub[b"igen"], 4)
    # instruments the chosen melodic presets play, and those drum presets play
    melodic, drums = set(), set()
    for i in range(len(phdr) - 1):
        prog, bank = struct.unpack_from("<HH", phdr[i], 20)
        for b in range(u16(phdr[i], 24), u16(phdr[i + 1], 24)):
            for g in range(u16(pbag[b]), u16(pbag[b + 1])):
                if u16(pgen[g]) == _GEN_INSTRUMENT:
                    if bank >= 128:
                        drums.add(u16(pgen[g], 2))
                    elif bank == 0 and prog in programs:  # tinysoundfont plays bank 0
                        melodic.add(u16(pgen[g], 2))
    split = melodic - drums
    if not split:
        return sf_bytes
    width = 128 // n_layers
    layers = [(lo, lo + width - 1,
               int(round(VEL_FILTER_CENTS * (127.0 - (lo + (width - 1) / 2.0)) / 127.0)))
              for lo in range(0, 128, width)]
    new_hdr, new_bag, new_mod, new_gen = [], [], [], []
    for i, h in enumerate(inst):
        new_hdr.append(h[:20] + _pack_idx("<H", len(new_bag)))
        if i == len(inst) - 1:
            break
        bag0, bag1 = u16(h, 20), u16(inst[i + 1], 20)
        global_fc = 13500
        for b in range(bag0, bag1):
            g0, m0 = struct.unpack_from("<HH", ibag[b])
            g1, m1 = struct.unpack_from("<HH", ibag[b + 1])
            gens = [(u16(igen[g]), igen[g]) for g in range(g0, g1)]
            local = any(op == _GEN_SAMPLE_ID for op, _ in gens)
            fc = next((struct.unpack_from("<h", r, 2)[0] for op, r in gens if op == _GEN_FC),
                      global_fc)
            if i not in split or not local:
                if i in split and b == bag0:
                    global_fc = next((struct.unpack_from("<h", r, 2)[0] for op, r in gens
                                      if op == _GEN_FC), global_fc)
                new_bag.append(_pack_idx("<HH", len(new_gen), len(new_mod)))
                new_gen += [r for _, r in gens]
                new_mod += imod[m0:m1]
                continue
            vlo, vhi = next((tuple(r[2:4]) for op, r in gens if op == _GEN_VELRANGE), (0, 127))
            key = [r for op, r in gens if op == _GEN_KEYRANGE][:1]
            rest = [r for op, r in gens if op not in (_GEN_KEYRANGE, _GEN_VELRANGE, _GEN_FC,
                                                      _GEN_SAMPLE_ID)]
            sample = [r for op, r in gens if op == _GEN_SAMPLE_ID][-1:]
            for lo, hi, cents in layers:
                lo, hi = max(lo, vlo), min(hi, vhi)
                if lo > hi:
                    continue
                new_bag.append(_pack_idx("<HH", len(new_gen), len(new_mod)))
                new_gen += key + [struct.pack("<HBB", _GEN_VELRANGE, lo, hi)] + rest
                new_gen += [struct.pack("<Hh", _GEN_FC, max(-32768, fc + cents))]
                new_gen += sample
                new_mod += imod[m0:m1]
    # the terminal records: ibag, igen and imod each end with one
    new_bag.append(_pack_idx("<HH", len(new_gen), len(new_mod)))
    new_gen.append(igen[-1])
    new_mod.append(imod[-1])
    if max(len(new_bag), len(new_gen), len(new_mod)) > 0xFFFF:
        # beyond what SF2's 16-bit indices hold: fewer, wider layers
        return (velocity_filter_layers(sf_bytes, programs, n_layers // 2)
                if n_layers > 4 else sf_bytes)
    sub[b"inst"], sub[b"ibag"] = b"".join(new_hdr), b"".join(new_bag)
    sub[b"imod"], sub[b"igen"] = b"".join(new_mod), b"".join(new_gen)
    body = b"pdta" + b"".join(c + struct.pack("<I", len(sub[c])) + sub[c] + b"\0" * (len(sub[c]) & 1)
                              for c in order)
    out = (sf_bytes[:pdta[0]] + b"LIST" + struct.pack("<I", len(body)) + body
           + sf_bytes[pdta[0] + 8 + pdta[1] + (pdta[1] & 1):])
    return out[:4] + struct.pack("<I", len(out) - 8) + out[8:]


def _soundfont_for(soundfont, programs):
    """What _render_stem loads: the soundfont's bytes with velocity_filter_layers
    applied to `programs` (cached), or the path itself when that is off."""
    if not vel_filter_enabled() or not programs or isinstance(soundfont, bytes):
        return soundfont
    st = os.stat(soundfont)
    key = (os.path.abspath(soundfont), st.st_size, st.st_mtime_ns, frozenset(programs))
    if key not in _vel_filter_cache:
        with open(soundfont, "rb") as f:
            data = f.read()
        _vel_filter_cache.clear()           # one soundfont kept (they are 6-140 MB)
        _vel_filter_cache[key] = velocity_filter_layers(data, frozenset(programs))
    return _vel_filter_cache[key]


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


def _midi_velocity(velocity):
    """The MIDI note-on velocity (1..127) of a 0..1 velocity. tinysoundfont
    plays a note at an amplitude linear in vel / 127 (measured on the GM
    hand-drum notes: within 0.05 dB; it applies no SF2 velocity curve),
    so the sampled and synthesized kit hits use vel / 127 too."""
    return max(1, min(127, int(round(velocity * 127))))


def _note_schedule(tracks, channel_of, drum_names, sample_rate, ranges=None,
                   sampled=frozenset()):
    """Sorted (frame, order, kind, chan, key, vel) note messages for the
    given tracks. order puts note-offs before note-ons at the same frame.
    Drum hits get no note-off: they ring for the sample's natural length.
    kind "bend" carries a 14-bit pitch-bend value in `key`. Drum hits
    whose stroke is in `sampled` are left out (they play recorded
    samples or synthesized mridangam voices, see _add_indian_hits)."""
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
            vel = _midi_velocity(ev.velocity)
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


def _mridangam_active(result, tracks, use_synth):
    """True if some kit track hits a MRIDANGAM_SYNTH stroke and the synth
    voices are wanted (use_synth None = TUNE_MRIDANGAM_SYNTH, on unless 0)."""
    if use_synth is None:
        use_synth = os.environ.get(ENV_MRIDANGAM, "1").strip().lower() not in (
            "0", "off", "false", "no")
    return bool(use_synth) and any(result.instrument_info[t.instrument].is_drums and
                                   ev.drum in MRIDANGAM_SYNTH
                                   for t in tracks for ev in t.events)


def _pan_gains(pan):
    """(left, right) amplitude of a mono source at `pan` (-1..1), as
    tinysoundfont places a centred preset under the CC10 that _render_stem
    sends: offset p = (CC10 << 7) / 16383 - 0.5 (no CC10, p = 0 at pan 0),
    left sqrt(0.5 - p), right sqrt(0.5 + p). The full field: pan -1 is
    left only, pan 1 gives 0.09 left, 1.0 right (CC10 stops at 127)."""
    if pan == 0.0:
        return np.sqrt(0.5), np.sqrt(0.5)
    p = min(0.5, max(-0.5, (cc10_pan(pan) << 7) / 16383.0 - 0.5))
    return np.sqrt(0.5 - p), np.sqrt(0.5 + p)


def _add_indian_hits(out, result, tracks, sample_rate, gain_max, tabla, mridangam):
    """Adds the drum tracks' sampled tabla strokes (tabla=True) and
    synthesized mridangam strokes (mridangam=True) into out (N, 2). The
    n-th hit of a tabla stroke (in time order, per instrument) is round-
    robin step n inside its velocity band, so the result does not depend
    on track order."""
    strokes = ((tabla_samples.SAMPLED_STROKES if tabla else frozenset())
               | (MRIDANGAM_SYNTH if mridangam else frozenset()))
    n = len(out)
    for name in dict.fromkeys(t.instrument for t in tracks):
        info = result.instrument_info[name]
        if not info.is_drums:
            continue
        hits = sorted(((ev.start_sec, ti, ei, ev) for ti, t in enumerate(tracks)
                       if t.instrument == name for ei, ev in enumerate(t.events)
                       if ev.drum in strokes),
                      key=lambda h: h[:3])
        rel = info.gain / gain_max if gain_max > 0 else 0.0
        left_g, right_g = _pan_gains(info.pan)
        count = {}
        ringing = []   # open bayan hits a later closed one may choke: (on, stroke, tune, segment)
        for start_sec, _ti, _ei, ev in hits:
            on = int(round(start_sec * sample_rate))
            # the velocity the GM notes get (_midi_velocity), so a hit
            # responds to it as the notes it replaces do
            vel = _midi_velocity(ev.velocity) / 127.0
            if ev.drum in MRIDANGAM_SYNTH:
                voice = ref.kit_voice(ev.drum, sample_rate, ev.drum_tune)
                amp = vel * rel * MRIDANGAM_LEVEL
            else:
                k = count.get(ev.drum, 0)
                count[ev.drum] = k + 1
                voice = tabla_samples.stroke_voice(ev.drum, sample_rate, ev.drum_tune, k,
                                                   velocity=vel)
                amp = vel * rel * TABLA_LEVEL
            if on >= n:
                continue
            ringing = [h for h in ringing if on < h[0] + len(h[3])]
            if ev.drum in tabla_samples.CHOKING_STROKES:
                # a closed bayan stroke damps the open bayan rings still
                # sounding (tabla_samples.choke): swap each one's mixed
                # tail for its damped tail (a hit at the same frame is
                # not choked: the two strokes land together)
                for start, drum, tune, seg in [h for h in ringing if h[0] < on]:
                    tune = tabla_samples.KIT_DEFAULT_TUNE_HZ if tune is None else tune
                    damped = tabla_samples.choke(seg, on - start, sample_rate,
                                                 tabla_samples.CHOKED_PART[drum], tune)
                    diff = (damped - seg)[on - start:]
                    out[on:on + len(diff), 0] += diff * left_g
                    out[on:on + len(diff), 1] += diff * right_g
                ringing = [h for h in ringing if h[0] == on]
            seg = voice[:n - on] * amp
            out[on:on + len(seg), 0] += seg * left_g
            out[on:on + len(seg), 1] += seg * right_g
            if ev.drum in tabla_samples.CHOKED_PART:
                ringing.append((on, ev.drum, ev.drum_tune, seg))


def _render_stem(tsf, sf_source, result, instruments, tracks, channel_of,
                 total_frames, sample_rate, gain_max, tabla=False, mridangam=False):
    """One synth playing `instruments` (their tracks only); (N, 2) float64.
    tabla=True plays the sampled tabla strokes from recordings,
    mridangam=True the MRIDANGAM_SYNTH strokes from synthesized voices."""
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

    sampled = ((tabla_samples.SAMPLED_STROKES if tabla else frozenset())
               | (MRIDANGAM_SYNTH if mridangam else frozenset()))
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
    if tabla or mridangam:
        _add_indian_hits(out, result, tracks, sample_rate, gain_max, tabla, mridangam)
    return out


def _generate(synth, frames):
    # generate() returns a memoryview of interleaved stereo float32
    return np.frombuffer(synth.generate(frames), dtype=np.float32).reshape(frames, 2)


def render_sf2(result: SemanticResult, soundfont=None,
               sample_rate: int = ref.SAMPLE_RATE, tabla_samples_on=None,
               mridangam_synth_on=None) -> np.ndarray:
    """Renders every track through a GM SoundFont. Returns float32 (N, 2)
    peak-normalized to 0.95 (all zeros, shape (0, 2), if nothing plays).
    tabla_samples_on: True / False forces the recorded tabla strokes on
    or off; None (default) follows TUNE_TABLA_SAMPLES (on unless 0).
    mridangam_synth_on: the same for the synthesized mridangam strokes
    (TUNE_MRIDANGAM_SYNTH)."""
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

    # SemanticResult.__post_init__ fills these
    assert result.tracks is not None and result.instrument_info is not None
    assert result.total_sec is not None
    tracks = [t for t in result.tracks if any(not is_rest(ev) for ev in t.events)]
    if not tracks:
        return np.zeros((0, 2), dtype=np.float32)

    try:
        channel_of = assign_channels(result)
    except MidiExportError as e:  # channel layout is shared with the MIDI writer
        raise Sf2RenderError(str(e)) from None
    total_frames = int(np.ceil((result.total_sec + TAIL_SEC) * sample_rate)) + 1
    tabla = _tabla_active(result, tracks, tabla_samples_on)
    mridangam = _mridangam_active(result, tracks, mridangam_synth_on)

    # stems: one per instrument with track effects or mixing, one shared
    # for the rest
    played = list(dict.fromkeys(t.instrument for t in tracks))

    def own_stem(n):
        assert result.instrument_info is not None  # asserted above; closures lose narrowing
        info = result.instrument_info[n]
        return bool(info.effects) or mixing.has_track_mixing(info)
    # a track with scoped (`with`) effects is a stem of its own
    plain = [t for t in tracks if not getattr(t, "effects", None)]
    plain_played = list(dict.fromkeys(t.instrument for t in plain))
    fx_stems = [([n], [t for t in plain if t.instrument == n],
                 result.instrument_info[n].effects) for n in plain_played if own_stem(n)]
    dry = [n for n in plain_played if not own_stem(n)]
    stems = fx_stems + ([(dry, [t for t in plain if t.instrument in dry], [])] if dry else [])
    stems += [([t.instrument], [t], ref.track_effects(result, t))
              for t in tracks if getattr(t, "effects", None)]

    programs = {(result.instrument_info[n].program or 1) - 1 for n in played
                if not result.instrument_info[n].is_drums}
    sf_source = _soundfont_for(soundfont, programs)
    if len(stems) > 1 and not isinstance(sf_source, bytes):
        with open(soundfont, "rb") as f:   # read once, load into each synth
            sf_source = f.read()

    gain_max = max(result.instrument_info[n].gain for n in played)
    mix = np.zeros((total_frames, 2), dtype=np.float64)
    # send buses run per channel (a stereo bus); returns at gain 1
    buses = getattr(result, "buses", None) or []
    bus_l = [np.zeros(0) for _ in buses]
    bus_r = [np.zeros(0) for _ in buses]
    pieces = {}
    for names, stem_tracks, effects in stems:
        stem = _render_stem(tsf, sf_source, result, names, stem_tracks,
                            channel_of, total_frames, sample_rate, gain_max, tabla,
                            mridangam)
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
    master = getattr(result, "master", None)
    if master is not None:
        left, right = mixing.master_bus([mix[:, 0].copy(), mix[:, 1].copy()],
                                        master, sample_rate, volume=mv_pieces)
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
