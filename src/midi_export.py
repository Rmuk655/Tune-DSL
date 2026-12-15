"""
Tune DSL — Standard MIDI File (SMF) exporter.

Exports a SemanticResult to a Format 1 (multi-track) .mid file: one MIDI
track per entry of `result.tracks` (one per `play`, at its scheduled
start), so each part lands on its own track in a DAW. Hand-rolled at the
byte level (same approach as reference.py's WAV writer) -- no MIDI
library dependency for the writer itself; `mido` is used only in the
test suite as an independent reader to validate correctness (same role
`wave` plays for validating WAV output).

Layout:
  - track 0 also carries the conductor data: every tempo point (FF51)
    and every time signature (FF58, always including the 4/4 default);
  - every track carries its instrument name (FF03);
  - one MIDI channel per instrument, in declaration order, 0..15 with
    channel 9 skipped; a `kit` instrument uses channel 9 (GM channel 10),
    except a kit whose program differs from the first kit's: it takes a
    free channel and selects the GM2 rhythm bank (CC0 120, CC32 0) there;
  - at tick 0 a track sends program change / CC7 (volume) / CC10 (pan)
    only for the instrument options the source actually sets
    (`program`, `gain` != 1, `pan` != 0), so legacy files stay minimal.

Scope note: MIDI represents NOTES (pitch, timing, velocity), not audio
signal processing -- `effect` statements (lowpass, delay, reverb, ...),
master or per-track, have no MIDI equivalent and are simply not present
in the exported file. The mixing stage (`eq`, `compress`, `duck`, `master`)
is ignored for the same reason. This is an inherent property of the MIDI format,
not a bug: a MIDI file is a performance/score representation, not a
rendered audio signal. `slide` exports as a plain note at its target
pitch.

Scoped effects (`play ... with`, `pattern ... with`, `Track.effects`) are
left out too, so a scoped play exports exactly as the same play without
`with`. Mapping one of them to a controller (e.g. lowpass to CC74) would
not stay scoped: a channel belongs to an instrument, and its controllers
would also change the other plays of that instrument sounding at the
same time.

Vibrato and bend curves export as pitch-bend messages, sampled every
10 ms over the note and reset to center at its note-off. A channel that
plays such notes first sets its pitch-bend range (RPN 0) at tick 0, wide
enough for the largest bend plus vibrato depth (at least 2 semitones).
Pitch bend is per channel, so notes sounding together on that channel
(a chord, overlapping notes) share the bend.

PPQ (ticks per quarter note) = 480, and 1 beat = 1 quarter note, matching
the rest of Tune's convention (see reference.py's beats_to_seconds).
Ticks are beats * PPQ, so they do not depend on the tempo map.

Tempo ramps (`accel`, `rit`, `tempo A to B`) export as a staircase of
tempo events, one every 1/16 note, each holding that step's average
tempo so that step boundaries fall on the exact ramp times (ARCH-016).
"""

import math
import struct

from semantic import (SemanticResult, is_rest, has_pitch_mod, pitch_offset_semis, max_pitch_offset,
                      _beat_to_sec, _sec_to_beat)

PPQ = 480  # ticks per quarter note (= ticks per beat, by Tune's convention)
RAMP_STEPS_PER_BEAT = 4  # tempo ramp staircase: one tempo event per 1/16 note
DRUM_CHANNEL = 9  # GM channel 10, 0-based
# Bank-select MSB of the GM2 rhythm bank: a kit on a channel other than 9
# (a second kit program) selects it before its program change.
DRUM_BANK_MSB = 120
DRUM_NOTE_BEATS = 0.25  # drum note-off after min(duration, 1/4 beat)
BEND_STEP_SEC = 0.01    # pitch-bend sampling step for vibrato / bend curves
BEND_CENTER = 8192


def bend_ranges(result: SemanticResult) -> dict:
    """instrument -> pitch-bend range in whole semitones (at least 2), for
    instruments with any vibrato / bend note."""
    assert result.tracks is not None  # SemanticResult.__post_init__ fills it
    out = {}
    for track in result.tracks:
        for ev in track.events:
            if not is_rest(ev) and ev.drum is None and has_pitch_mod(ev):
                need = max(2, int(math.ceil(max_pitch_offset(ev) - 1e-9)))
                out[track.instrument] = max(out.get(track.instrument, 2), need)
    return out


def pitch_bend_points(ev, step_sec: float = BEND_STEP_SEC):
    """[(seconds after onset, semitone offset)] sampled over a modulated
    note, from 0 up to (not including) its end."""
    dur = ev.dur_sec or 0.0
    k = max(1, int(math.ceil(dur / step_sec)))
    return [(i * step_sec, pitch_offset_semis(ev, i * step_sec)) for i in range(k)
            if i * step_sec < dur or i == 0]


def bend_value(semis: float, rng: int) -> int:
    """14-bit pitch-bend value (8192 = center) for an offset in semitones."""
    return max(0, min(16383, BEND_CENTER + int(round(semis / rng * 8192))))


def _bend_message(channel: int, value: int) -> bytes:
    return bytes([0xE0 | channel, value & 0x7F, (value >> 7) & 0x7F])


class MidiExportError(Exception):
    pass


def freq_to_midi_note(freq_hz: float) -> int:
    """Inverse of pitch.pitch_to_freq: nearest MIDI note number for a
    frequency. Exact (up to rounding) for any frequency pitch_to_freq
    produced, since both sides use the same A4=440, 12-TET assumptions."""
    return int(round(69 + 12.0 * math.log2(freq_hz / 440.0)))


def _clamp7(value) -> int:
    return max(0, min(127, int(round(value))))


def cc7_volume(gain: float) -> int:
    """CC7 value for an instrument `gain` (1.0 -> 100, the GM default)."""
    return _clamp7(100 * gain)


def cc10_pan(pan: float) -> int:
    """CC10 value for an instrument `pan` (-1 -> 0, 0 -> 64, 1 -> 127)."""
    return _clamp7(64 + 63.5 * pan)


def assign_channels(result: SemanticResult) -> dict:
    """{instrument: 0-based MIDI channel}. Melodic instruments get 0..15
    in declaration order, skipping 9; a kit gets 9. Only instruments that
    are actually played take a channel. Kits with the program of the first
    played kit share channel 9; a kit with another program takes the next
    free channel (shared by every kit with that program) and plays from the
    rhythm bank there (DRUM_BANK_MSB, set in _setup_messages). Shared with
    sf2_render."""
    assert result.tracks is not None and result.instrument_info is not None  # SemanticResult.__post_init__ fills it
    played = {t.instrument for t in result.tracks}
    channels = {}
    free = [c for c in range(16) if c != DRUM_CHANNEL]
    # instrument_info is in declaration order; plays of an undeclared
    # name cannot reach here (semantic rejects them), but stay total
    names = list(result.instrument_info) + sorted(played - set(result.instrument_info))
    kit_channel = {}  # kit program -> channel; the first played kit gets 9
    for name in names:
        if name not in played:
            continue
        info = result.instrument_info.get(name)
        if info is not None and info.is_drums:
            if not kit_channel:
                kit_channel[info.program] = DRUM_CHANNEL
            elif info.program not in kit_channel:
                if not free:
                    raise MidiExportError(
                        f"too many channels for MIDI: kit {name!r} has its own program "
                        f"and needs a free channel, but all 16 are taken")
                kit_channel[info.program] = free.pop(0)
            channels[name] = kit_channel[info.program]
        elif free:
            channels[name] = free.pop(0)
        else:
            raise MidiExportError(
                f"too many melodic instruments for MIDI: at most 15 (channel 10 is "
                f"reserved for drums), and {name!r} is one more")
    return channels


def event_midi_note(ev) -> int:
    """MIDI key of a pitched event or drum hit, clamped to 0..127."""
    note = ev.midi_note if ev.midi_note is not None else freq_to_midi_note(ev.freq_hz)
    return max(0, min(127, note))


def _write_var_len(value: int) -> bytes:
    """MIDI variable-length quantity encoding for delta-times."""
    if value < 0:
        raise ValueError("delta time cannot be negative")
    buf = [value & 0x7F]
    value >>= 7
    while value > 0:
        buf.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(buf))


def _note_messages(events, channel: int, drums: bool, ppq: int, bend_range=None,
                   tempo_map=None):
    """Converts a track's NoteEvents (absolute beats) into
    (tick, order, bytes) messages. Rests and DCE'd (already-absent)
    events contribute nothing. With bend_range set, vibrato / bend notes
    also get pitch-bend messages (order 1.5 at the onset, so they follow
    a previous note's reset and precede the note-on)."""
    msgs = []
    for ev in events:
        if is_rest(ev):
            continue
        note = event_midi_note(ev)
        vel = max(1, min(127, int(round(ev.velocity * 127))))
        dur = min(ev.duration_beats, DRUM_NOTE_BEATS) if drums else ev.duration_beats
        start_tick = int(round(ev.start_beat * ppq))
        end_tick = int(round((ev.start_beat + dur) * ppq))
        if end_tick <= start_tick:
            end_tick = start_tick + 1
        # order: meta events (0) first, then note-offs (1) before note-ons
        # (2) at the same tick, so a note doesn't appear to overlap itself
        # if one ends exactly when another (same pitch) begins
        msgs.append((start_tick, 2, bytes([0x90 | channel, note, vel])))
        msgs.append((end_tick, 1, bytes([0x80 | channel, note, 0])))
        if bend_range and not drums and has_pitch_mod(ev) and ev.dur_sec:
            beats_per_sec = ev.duration_beats / ev.dur_sec
            ramped = tempo_map is not None and any(tp.ramp_to is not None for tp in tempo_map)
            last = None
            for t, semis in pitch_bend_points(ev):
                value = bend_value(semis, bend_range)
                if value == last:
                    continue
                if ramped:              # tempo ramp: map seconds back through the ramp
                    tick = int(round(_sec_to_beat(tempo_map, ev.start_sec + t) * ppq))
                else:
                    tick = int(round((ev.start_beat + t * beats_per_sec) * ppq))
                if tick >= end_tick and last is not None:
                    break
                msgs.append((tick, 1.5 if last is None else 3, _bend_message(channel, value)))
                last = value
            msgs.append((end_tick, 1, _bend_message(channel, BEND_CENTER)))
    return msgs


def _tempo_message(bpm: float) -> bytes:
    micros_per_quarter = int(round(60_000_000 / bpm))
    # FF51 holds microseconds per quarter in 3 bytes: about 3.58..60M bpm
    if not 1 <= micros_per_quarter <= 0xFFFFFF:
        raise MidiExportError(
            f"tempo {bpm:g} bpm cannot be written to MIDI (the tempo meta "
            f"event allows about 3.58 to 60000000 bpm)")
    return bytes([0xFF, 0x51, 0x03]) + micros_per_quarter.to_bytes(3, "big")


def _ramp_staircase(tempo_map, tp, ppq: int):
    """(tick, bpm) steps for a tempo ramp: one FF51 every 1/16 note
    (ppq / 4 ticks) from the ramp start up to its end. Each step holds the
    step's AVERAGE tempo (its beats over its exact duration from the ramp
    integral), so every step boundary lands on the exact ramp time and
    the file's total length matches the audio render; only the FF51
    microsecond rounding is left (under 0.2 us per step)."""
    t0, t1 = int(round(tp.beat * ppq)), int(round(tp.ramp_end * ppq))
    step = max(1, ppq // RAMP_STEPS_PER_BEAT)
    out = []
    for tick in range(t0, t1, step):
        a, b = tick / ppq, min(tick + step, t1) / ppq
        out.append((tick, (b - a) * 60.0 / (_beat_to_sec(tempo_map, b)
                                            - _beat_to_sec(tempo_map, a))))
    return out


def _conductor_messages(result: SemanticResult, ppq: int):
    assert result.tempo_map is not None and result.time_sigs is not None  # SemanticResult.__post_init__ fills it
    msgs = []
    for tp in result.tempo_map:
        if tp.ramp_to is not None:
            last = None
            for tick, bpm in _ramp_staircase(result.tempo_map, tp, ppq):
                data = _tempo_message(bpm)
                if data != last:              # equal steps: one event is enough
                    msgs.append((tick, 0, data))
                last = data
            continue
        msgs.append((int(round(tp.beat * ppq)), 0, _tempo_message(tp.bpm)))
    for ts in result.time_sigs:
        dd = int(round(math.log2(ts.den)))
        # FF58 stores the numerator and log2(denominator) in one byte each
        if not (1 <= ts.num <= 255 and 0 <= dd <= 255):
            raise MidiExportError(
                f"time signature {ts.num}/{ts.den} cannot be written to MIDI "
                f"(numerator must be 1..255, denominator at most 2**255)")
        msgs.append((int(round(ts.beat * ppq)), 0, bytes([0xFF, 0x58, 0x04, ts.num, dd, 24, 8])))
    return msgs


def _setup_messages(info, channel: int, bend_range=None):
    """Tick-0 program change / CC7 / CC10, only for options that are set,
    plus the pitch-bend range (RPN 0) for channels with vibrato / bends."""
    msgs = []
    if bend_range:
        for cc, val in ((101, 0), (100, 0), (6, bend_range), (38, 0), (101, 127), (100, 127)):
            msgs.append((0, 0, bytes([0xB0 | channel, cc, val])))
    if info is None:
        return msgs
    if info.is_drums and channel != DRUM_CHANNEL:
        msgs.append((0, 0, bytes([0xB0 | channel, 0, DRUM_BANK_MSB])))
        msgs.append((0, 0, bytes([0xB0 | channel, 32, 0])))
    if info.program is not None:
        msgs.append((0, 0, bytes([0xC0 | channel, max(0, min(127, info.program - 1))])))
    if info.gain != 1.0:
        msgs.append((0, 0, bytes([0xB0 | channel, 7, cc7_volume(info.gain)])))
    if info.pan != 0.0:
        msgs.append((0, 0, bytes([0xB0 | channel, 10, cc10_pan(info.pan)])))
    return msgs


def _track_chunk(msgs, name=None, end_tick=0) -> bytes:
    body = bytearray()
    if name is not None:
        raw = name.encode("utf-8")
        body += _write_var_len(0) + bytes([0xFF, 0x03]) + _write_var_len(len(raw)) + raw

    # stable sort: messages with the same (tick, order) keep insertion order
    msgs = sorted(msgs, key=lambda m: (m[0], m[1]))
    prev_tick = 0
    for tick, _order, data in msgs:
        body += _write_var_len(tick - prev_tick)
        prev_tick = tick
        body += data

    # end of track no earlier than end_tick, so trailing rests keep the
    # file as long as the audio
    body += _write_var_len(max(0, end_tick - prev_tick))
    body += bytes([0xFF, 0x2F, 0x00])

    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def export_midi(result: SemanticResult, path: str, ppq: int = PPQ):
    """Writes a Format 1 SMF: one MIDI track per entry of result.tracks,
    with the tempo map and time signatures on the first track."""
    channels = assign_channels(result)
    ranges = bend_ranges(result)
    assert result.tracks is not None and result.instrument_info is not None  # SemanticResult.__post_init__ fills it
    chunks = []
    for i, track in enumerate(result.tracks):
        info = result.instrument_info.get(track.instrument)
        channel = channels[track.instrument]
        drums = info is not None and info.is_drums
        msgs = _conductor_messages(result, ppq) if i == 0 else []
        rng = None if drums else ranges.get(track.instrument)
        msgs += _setup_messages(info, channel, rng)
        msgs += _note_messages(track.events, channel, drums, ppq, rng, result.tempo_map)
        end = max((ev.start_beat + ev.duration_beats for ev in track.events), default=0.0)
        chunks.append(_track_chunk(msgs, track.instrument, int(round(end * ppq))))

    if not chunks:
        # no play statements: still produce a minimal valid file with a
        # conductor-only track, rather than an unreadable empty file
        chunks.append(_track_chunk(_conductor_messages(result, ppq)))

    header = (
        b"MThd" + struct.pack(">I", 6)
        + struct.pack(">H", 1)          # format 1
        + struct.pack(">H", len(chunks))
        + struct.pack(">H", ppq)
    )

    with open(path, "wb") as f:
        f.write(header)
        for chunk in chunks:
            f.write(chunk)
