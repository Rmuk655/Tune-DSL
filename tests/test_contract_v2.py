"""Shared interface contract v2 (docs/architecture/INTERFACES.md, "NoteEvent
v2"): new NoteEvent/SemanticResult fields, always-filled `tracks`, and the
helpers the MIDI/SoundFont and transcription code builds on. Legacy fields
must keep their exact contents."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from parser import parse
from semantic import (
    analyze, NoteEvent, SemanticResult, InstrumentInfo, Track, TempoPoint, TimeSig,
    beat_to_sec, bar_to_beat, is_rest, KIT_GM_NOTES,
)
from pitch import pitch_to_freq, pitch_to_midi, midi_to_freq

LEGACY_FIELDS = ("freq_hz", "start_beat", "duration_beats", "waveform", "velocity",
                 "slide_from_freq", "attack_sec", "release_sec")


def _legacy(ev):
    return tuple(getattr(ev, f) for f in LEGACY_FIELDS)


def test_noteevent_positional_construction_unchanged():
    ev = NoteEvent(440.0, 0.0, 1.0, "sine")
    assert ev.velocity == 1.0
    assert (ev.start_sec, ev.dur_sec, ev.midi_note, ev.drum, ev.instrument, ev.track) == (None,) * 6
    assert is_rest(NoteEvent(None, 0.0, 1.0, "sine"))
    assert not is_rest(ev)
    assert not is_rest(NoteEvent(None, 0.0, 1.0, "kit", drum="kick", midi_note=36))


def test_legacy_program_gets_one_track_per_play_at_beat_0():
    src = ("tempo 90\ninstrument lead = sine\ninstrument bass = square\n"
           "pattern m {\nnote C4 : 1/2\nrest : 1/4\nnote Eb4 : 1 @ 0.5\nrest : 2\n}\n"
           "pattern b { chord [C2, G2] : 3 }\n"
           "play lead m\nplay bass b\n")
    r = analyze(parse(src))
    assert r.plays == [("lead", "m"), ("bass", "b")]
    assert r.tracks is not None
    assert [(t.index, t.instrument, t.pattern, t.start_beat, t.transpose) for t in r.tracks] == \
        [(0, "lead", "m", 0.0, 0), (1, "bass", "b", 0.0, 0)]
    # same events as the legacy view, plus the v2 fields
    for t in r.tracks:
        assert [_legacy(e) for e in t.events] == [_legacy(e) for e in r.note_events[t.pattern]]
        for e in t.events:
            assert e.instrument == t.instrument and e.track == t.index
            # bit-identical to the backends' beats * (60.0 / tempo_bpm)
            assert e.start_sec == e.start_beat * (60.0 / 90.0)
            assert e.dur_sec == e.duration_beats * (60.0 / 90.0)
    assert [e.midi_note for e in r.tracks[0].events] == [60, None, 63, None]
    assert [e.midi_note for e in r.tracks[1].events] == [36, 43]
    assert r.tempo_map == [TempoPoint(0.0, 90.0, 0.0)]
    assert r.time_sigs == [TimeSig(0.0, 1, 4, 4)]
    assert r.total_beats == 3.75          # trailing rest counts
    assert r.total_sec == 3.75 * (60.0 / 90.0)
    assert r.features == frozenset()
    assert r.stereo is False
    assert r.instrument_info is not None
    assert set(r.instrument_info) == {"lead", "bass"}
    info = r.instrument_info["bass"]
    assert (info.waveform, info.gain, info.pan, info.program, info.effects, info.is_drums) == \
        ("square", 1.0, 0.0, None, [], False)


def test_legacy_note_events_keep_v2_fields_unset():
    r = analyze(parse("instrument lead = sine\npattern m { note C4 : 1 }\nplay lead m\n"))
    ev = r.note_events["m"][0]
    assert (ev.start_sec, ev.dur_sec, ev.midi_note, ev.instrument, ev.track) == (None,) * 5


def test_tracks_use_each_players_own_waveform_and_envelope():
    # ARCH-005: note_events reuses the first player's waveform; tracks do not
    src = ("instrument a = sine\ninstrument b = square envelope 0.1 0.2\n"
           "pattern m { note A4 : 1 }\nplay a m\nplay b m\n")
    r = analyze(parse(src))
    assert r.note_events["m"][0].waveform == "sine"
    assert r.note_events["m"][0].attack_sec is None
    assert r.tracks is not None
    ea, eb = r.tracks[0].events[0], r.tracks[1].events[0]
    assert (ea.waveform, ea.attack_sec, ea.release_sec) == ("sine", None, None)
    assert (eb.waveform, eb.attack_sec, eb.release_sec) == ("square", 0.1, 0.2)
    assert r.instrument_info is not None
    assert r.instrument_info["b"].attack_sec == 0.1
    assert r.features == frozenset({"envelope"})


def test_dce_counter_keeps_legacy_per_pattern_meaning():
    src = ("instrument a = sine\ninstrument b = saw\n"
           "pattern m {\nnote C4 : 1 @ 0\nnote D4 : 1\n}\nplay a m\nplay b m\n")
    r = analyze(parse(src))
    assert r.dce_eliminated == 1
    # the vel-0 note is not synthesized; it stays only as a rest (timeline)
    assert r.tracks is not None
    sounding = [[ev for ev in t.events if ev.freq_hz is not None] for t in r.tracks]
    assert [len(evs) for evs in sounding] == [1, 1]
    assert sounding[0][0].start_beat == 1.0


def test_slide_and_strum_track_fields():
    src = ("tempo 60\ninstrument g = pulse\n"
           "pattern m {\nnote C4 : 1\nslide G4 : 1\nstrum [C3, E3, G3] : 1 delay 0.5\n}\nplay g m\n")
    r = analyze(parse(src))
    assert r.tracks is not None
    evs = r.tracks[0].events
    assert [e.midi_note for e in evs] == [60, 67, 48, 52, 55]
    assert evs[1].slide_from_freq == pitch_to_freq("C4")
    assert [e.start_beat for e in evs] == [0.0, 1.0, 2.0, 2.5, 3.0]   # sorted, 0.5 s = 0.5 beat at 60
    assert r.total_beats == 4.0          # last strum note rings past the cursor
    assert r.features == frozenset({"slide"})


def test_hand_built_result_derives_v2_view():
    ev = NoteEvent(440.0, 2.0, 1.0, "sine")
    r = SemanticResult(120.0, {"lead": "square"}, {"m": [ev]}, [("lead", "m")])
    assert r.effects == [] and r.tempo_map == [TempoPoint(0.0, 120.0, 0.0)]
    assert r.instrument_info == {"lead": InstrumentInfo("lead", "square")}
    assert r.tracks is not None
    (t,) = r.tracks
    assert (t.index, t.instrument, t.pattern, t.start_beat) == (0, "lead", "m", 0.0)
    e = t.events[0]
    assert (e.waveform, e.midi_note, e.start_sec, e.dur_sec, e.track) == ("square", 69, 1.0, 0.5, 0)
    assert ev.waveform == "sine" and ev.track is None     # source event not mutated
    assert (r.total_beats, r.total_sec) == (3.0, 1.5)


def test_beat_to_sec_through_tempo_map():
    r = SemanticResult(120.0, {}, {}, [],
                       tempo_map=[TempoPoint(0.0, 120.0, 0.0), TempoPoint(4.0, 60.0, 2.0)])
    assert beat_to_sec(r, 2.0) == 1.0
    assert beat_to_sec(r, 4.0) == 2.0
    assert beat_to_sec(r, 8.0) == 6.0


def test_dur_sec_across_a_tempo_change():
    ev = NoteEvent(440.0, 3.0, 2.0, "sine")              # beats 3..5 span the change at 4
    r = SemanticResult(120.0, {"a": "sine"}, {"m": [ev]}, [("a", "m")],
                       tempo_map=[TempoPoint(0.0, 120.0, 0.0), TempoPoint(4.0, 60.0, 2.0)])
    assert r.tracks is not None
    e = r.tracks[0].events[0]
    assert e.start_sec == 1.5 and e.dur_sec == 1.5
    assert r.total_sec == 3.0


def test_bar_to_beat_through_time_sigs():
    r = SemanticResult(120.0, {}, {}, [])
    assert bar_to_beat(r, 1) == 0.0 and bar_to_beat(r, 3) == 8.0
    r = SemanticResult(120.0, {}, {}, [], time_sigs=[TimeSig(0.0, 1, 3, 4)])
    assert bar_to_beat(r, 3) == 6.0
    r = SemanticResult(120.0, {}, {}, [],
                       time_sigs=[TimeSig(0.0, 1, 4, 4), TimeSig(8.0, 3, 6, 8)])
    assert bar_to_beat(r, 2) == 4.0
    assert bar_to_beat(r, 4) == 11.0
    assert bar_to_beat(r, 3.5) == 9.5
    with pytest.raises(ValueError):
        bar_to_beat(r, 0)


def test_kit_table_and_drum_instrument_info():
    assert KIT_GM_NOTES["kick"] == 36 and KIT_GM_NOTES["snare"] == 38
    assert KIT_GM_NOTES["hihat"] == 42 and KIT_GM_NOTES["shaker"] == 82
    assert len(KIT_GM_NOTES) == 27          # 15 drum-kit + 12 tabla/mridangam pieces
    assert InstrumentInfo("drums", "kit", program=1).is_drums
    assert Track(0, "a", "m", 0.0).events == []


def test_midi_helpers_bit_identical_to_pitch_to_freq():
    for octave in range(0, 10):
        for pc in ("C", "Cs", "Db", "D", "Eb", "E", "F", "Fs", "G", "Ab", "A", "Bb", "B"):
            name = f"{pc}{octave}"
            assert midi_to_freq(pitch_to_midi(name)) == pitch_to_freq(name)
    assert pitch_to_midi("C4") == 60 and pitch_to_midi("A4") == 69
    assert midi_to_freq(pitch_to_midi("C4") + 2) == pitch_to_freq("D4")
