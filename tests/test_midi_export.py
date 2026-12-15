import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import shutil
from typing import TYPE_CHECKING

import pytest

from parser import parse
from semantic import analyze
from midi_export import export_midi, freq_to_midi_note
from pitch import pitch_to_freq

if TYPE_CHECKING:
    import mido

try:
    import mido
    HAVE_MIDO = True
except ImportError:
    HAVE_MIDO = False

requires_mido = pytest.mark.skipif(not HAVE_MIDO, reason="mido not installed")


def test_freq_to_midi_note_middle_c():
    assert freq_to_midi_note(pitch_to_freq("C4")) == 60


def test_freq_to_midi_note_a4_is_69():
    assert freq_to_midi_note(440.0) == 69


def test_freq_to_midi_note_roundtrips_all_pitches():
    # every pitch our own pitch.py can produce should map back to the
    # exact expected MIDI note number (60 = C4 convention)
    names_and_midi = [
        ("C4", 60), ("Cs4", 61), ("D4", 62), ("E4", 64), ("G4", 67),
        ("A4", 69), ("B4", 71), ("C5", 72), ("C3", 48), ("A0", 21),
    ]
    for name, expected_midi in names_and_midi:
        assert freq_to_midi_note(pitch_to_freq(name)) == expected_midi, name


@requires_mido
def test_export_produces_valid_midi_file(tmp_path):
    src = "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    result = analyze(parse(src))
    path = str(tmp_path / "out.mid")
    export_midi(result, path)
    mid = mido.MidiFile(path)  # raises if malformed
    assert mid.type == 1
    assert len(mid.tracks) == 1


@requires_mido
def test_tempo_meta_event_matches_source(tmp_path):
    src = "tempo 140\ninstrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    result = analyze(parse(src))
    path = str(tmp_path / "out.mid")
    export_midi(result, path)
    mid = mido.MidiFile(path)
    tempo_msgs = [m for m in mid.tracks[0] if m.type == "set_tempo"]
    assert len(tempo_msgs) == 1
    bpm = mido.tempo2bpm(tempo_msgs[0].tempo)
    assert abs(bpm - 140) < 0.01


@requires_mido
def test_note_pitch_and_timing(tmp_path):
    src = (
        "tempo 120\ninstrument lead = sine\n"
        "pattern m {\n  note C4 : 1/4\n  note E4 : 1/4\n}\nplay lead m\n"
    )
    result = analyze(parse(src))
    path = str(tmp_path / "out.mid")
    export_midi(result, path)
    mid = mido.MidiFile(path)

    notes = []
    abs_tick = 0
    for msg in mid.tracks[0]:
        abs_tick += msg.time
        if msg.type == "note_on":
            notes.append((msg.note, abs_tick))
    assert notes == [(60, 0), (64, 120)]  # C4 at tick 0, E4 at tick 120 (1/4 beat @ 480 ppq)


@requires_mido
def test_velocity_maps_to_midi_range(tmp_path):
    src = (
        "instrument lead = sine\n"
        "pattern m {\n  note C4 : 1/4 @ 1.0\n  note E4 : 1/4 @ 0.5\n}\nplay lead m\n"
    )
    result = analyze(parse(src))
    path = str(tmp_path / "out.mid")
    export_midi(result, path)
    mid = mido.MidiFile(path)
    velocities = [msg.velocity for msg in mid.tracks[0] if msg.type == "note_on"]
    assert velocities == [127, 64]  # round(1.0*127)=127, round(0.5*127)=round(63.5)=64 (half-to-even)


@requires_mido
def test_chord_produces_simultaneous_note_ons(tmp_path):
    src = "instrument lead = sine\npattern m { chord [C4, E4, G4] : 1/2 }\nplay lead m\n"
    result = analyze(parse(src))
    path = str(tmp_path / "out.mid")
    export_midi(result, path)
    mid = mido.MidiFile(path)

    note_ons = [msg for msg in mid.tracks[0] if msg.type == "note_on"]
    assert len(note_ons) == 3
    assert note_ons[0].time == 0
    assert note_ons[1].time == 0  # simultaneous: same tick as first
    assert note_ons[2].time == 0
    assert sorted(m.note for m in note_ons) == [60, 64, 67]


@requires_mido
def test_rest_produces_no_note_events(tmp_path):
    src = (
        "instrument lead = sine\n"
        "pattern m {\n  note C4 : 1/4\n  rest : 1/4\n  note E4 : 1/4\n}\nplay lead m\n"
    )
    result = analyze(parse(src))
    path = str(tmp_path / "out.mid")
    export_midi(result, path)
    mid = mido.MidiFile(path)
    note_ons = [msg for msg in mid.tracks[0] if msg.type == "note_on"]
    assert len(note_ons) == 2  # rest contributes no event, just a timing gap


@requires_mido
def test_multiple_plays_produce_separate_tracks(tmp_path):
    src = (
        "instrument lead = sine\ninstrument bass = square\n"
        "pattern hi { note C5 : 1/4 }\npattern lo { note C3 : 1/4 }\n"
        "play lead hi\nplay bass lo\n"
    )
    result = analyze(parse(src))
    path = str(tmp_path / "out.mid")
    export_midi(result, path)
    mid = mido.MidiFile(path)
    assert len(mid.tracks) == 2
    track0_notes = [m.note for m in mid.tracks[0] if m.type == "note_on"]
    track1_notes = [m.note for m in mid.tracks[1] if m.type == "note_on"]
    assert track0_notes == [72]  # C5
    assert track1_notes == [48]  # C3


@requires_mido
def test_dce_eliminated_notes_absent_from_midi(tmp_path):
    # zero-velocity notes are dropped during semantic analysis (DCE) --
    # confirm that propagates all the way through to the exported file
    src = (
        "instrument lead = sine\n"
        "pattern m {\n  note C4 : 1/4 @ 0\n  note E4 : 1/4\n}\nplay lead m\n"
    )
    result = analyze(parse(src))
    path = str(tmp_path / "out.mid")
    export_midi(result, path)
    mid = mido.MidiFile(path)
    note_ons = [msg.note for msg in mid.tracks[0] if msg.type == "note_on"]
    assert note_ons == [64]  # only E4, C4 was eliminated


@requires_mido
def test_no_play_statements_still_produces_valid_file(tmp_path):
    src = "instrument lead = sine\npattern m { note C4 : 1/4 }\n"  # no play
    result = analyze(parse(src))
    path = str(tmp_path / "out.mid")
    export_midi(result, path)
    mid = mido.MidiFile(path)  # must not raise
    assert len(mid.tracks) == 1


@requires_mido
def test_repeat_unrolled_notes_all_present(tmp_path):
    src = (
        "instrument lead = sine\n"
        "pattern m {\n  repeat 3 {\n    note C4 : 1/4\n  }\n}\nplay lead m\n"
    )
    result = analyze(parse(src))
    path = str(tmp_path / "out.mid")
    export_midi(result, path)
    mid = mido.MidiFile(path)
    note_ons = [msg for msg in mid.tracks[0] if msg.type == "note_on"]
    assert len(note_ons) == 3


# -- v2 writer: channels, program/CC7/CC10, drums, tempo map, time sig --
# These build SemanticResult objects directly (contract v2 fields), so
# they do not depend on the new surface syntax.

from semantic import (SemanticResult, NoteEvent, InstrumentInfo, Track,
                      TempoPoint, TimeSig)
from midi_export import MidiExportError, cc7_volume, cc10_pan


def _mix_result():
    """bass (program 34, gain 0.8, pan -0.2), gtr (program 26, pan 0.3),
    drums (kit, gain 0.9, program 1): a hand-built mix_pan_fx/drums song."""
    info = {
        "bass": InstrumentInfo("bass", "square", gain=0.8, pan=-0.2, program=34),
        "gtr": InstrumentInfo("gtr", "pulse", pan=0.3, program=26),
        "drums": InstrumentInfo("drums", "kit", gain=0.9, program=1),
    }
    hit = lambda name, gm, beat: NoteEvent(None, beat, 0.5, "kit", drum=name, midi_note=gm)
    notes = {
        "lo": [NoteEvent(pitch_to_freq("C2"), 0.0, 1.0, "square")],
        "hi": [NoteEvent(pitch_to_freq("E4"), 0.0, 1.0, "pulse")],
        "beat": [hit("kick", 36, 0.0), hit("hihat", 42, 0.0), hit("snare", 38, 1.0)],
    }
    return SemanticResult(
        tempo_bpm=120.0, instruments={k: v.waveform for k, v in info.items()},
        note_events=notes, plays=[("bass", "lo"), ("gtr", "hi"), ("drums", "beat")],
        instrument_info=info)


def _channel_msgs(track, kind):
    return [m for m in track if m.type == kind]


@requires_mido
def test_v2_program_change_is_program_minus_one(tmp_path):
    path = str(tmp_path / "out.mid")
    export_midi(_mix_result(), path)
    mid = mido.MidiFile(path)
    progs = [[(m.channel, m.program) for m in _channel_msgs(t, "program_change")]
             for t in mid.tracks]
    assert progs == [[(0, 33)], [(1, 25)], [(9, 0)]]


@requires_mido
def test_v2_channels_and_drums_on_channel_9(tmp_path):
    path = str(tmp_path / "out.mid")
    export_midi(_mix_result(), path)
    mid = mido.MidiFile(path)
    on = lambda t: [(m.channel, m.note) for m in _channel_msgs(t, "note_on")]
    assert on(mid.tracks[0]) == [(0, 36)]   # C2
    assert on(mid.tracks[1]) == [(1, 64)]   # E4
    assert sorted(on(mid.tracks[2])) == [(9, 36), (9, 38), (9, 42)]
    # drum note-offs after min(duration, 1/4 beat) = 120 ticks
    tick, offs = 0, []
    for m in mid.tracks[2]:
        tick += m.time
        if m.type == "note_off":
            offs.append((m.note, tick))
    assert sorted(offs) == [(36, 120), (38, 600), (42, 120)]


@requires_mido
def test_v2_cc7_cc10_match_formulas(tmp_path):
    path = str(tmp_path / "out.mid")
    export_midi(_mix_result(), path)
    mid = mido.MidiFile(path)
    cc = [{m.control: m.value for m in _channel_msgs(t, "control_change")} for t in mid.tracks]
    assert cc[0] == {7: round(100 * 0.8), 10: round(64 + 63.5 * -0.2)}   # 80, 51
    assert cc[1] == {10: round(64 + 63.5 * 0.3)}                         # 83; gain unset: no CC7
    assert cc[2] == {7: 90}
    assert cc7_volume(2.0) == 127 and cc7_volume(0.0) == 0
    assert cc10_pan(-1.0) == 0 and cc10_pan(1.0) == 127 and cc10_pan(0.0) == 64


@requires_mido
def test_v2_track_names_present(tmp_path):
    path = str(tmp_path / "out.mid")
    export_midi(_mix_result(), path)
    mid = mido.MidiFile(path)
    assert [t.name for t in mid.tracks] == ["bass", "gtr", "drums"]


@requires_mido
def test_v2_legacy_program_has_no_program_or_cc(tmp_path):
    src = "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    path = str(tmp_path / "out.mid")
    export_midi(analyze(parse(src)), path)
    mid = mido.MidiFile(path)
    kinds = {m.type for m in mid.tracks[0]}
    assert "program_change" not in kinds and "control_change" not in kinds
    ts = [m for m in mid.tracks[0] if m.type == "time_signature"]
    assert [(m.numerator, m.denominator) for m in ts] == [(4, 4)]   # the 4/4 default


@requires_mido
def test_v2_tempo_map_and_time_signatures(tmp_path):
    lead = InstrumentInfo("lead", "sine")
    result = SemanticResult(
        tempo_bpm=120.0, instruments={"lead": "sine"},
        note_events={"m": [NoteEvent(pitch_to_freq("C4"), 0.0, 1.0, "sine")]},
        plays=[("lead", "m")], instrument_info={"lead": lead},
        tempo_map=[TempoPoint(0.0, 120.0, 0.0), TempoPoint(4.0, 60.0, 2.0)],
        time_sigs=[TimeSig(0.0, 1, 3, 4), TimeSig(6.0, 3, 6, 8)])
    path = str(tmp_path / "out.mid")
    export_midi(result, path)
    mid = mido.MidiFile(path)
    tick, tempos, sigs = 0, [], []
    for m in mid.tracks[0]:
        tick += m.time
        if m.type == "set_tempo":
            tempos.append((tick, round(mido.tempo2bpm(m.tempo), 6)))
        elif m.type == "time_signature":
            sigs.append((tick, m.numerator, m.denominator))
    assert tempos == [(0, 120.0), (1920, 60.0)]
    assert sigs == [(0, 3, 4), (2880, 6, 8)]


@requires_mido
def test_v2_scheduled_track_uses_absolute_beats(tmp_path):
    ev = NoteEvent(pitch_to_freq("G4"), 4.0, 1.0, "sine", midi_note=67, start_sec=2.0,
                   dur_sec=0.5, instrument="lead", track=0)
    result = SemanticResult(
        tempo_bpm=120.0, instruments={"lead": "sine"}, note_events={}, plays=[],
        tracks=[Track(0, "lead", "m", 4.0, 0, [ev])])
    path = str(tmp_path / "out.mid")
    export_midi(result, path)
    mid = mido.MidiFile(path)
    tick, ons = 0, []
    for m in mid.tracks[0]:
        tick += m.time
        if m.type == "note_on":
            ons.append((m.note, tick))
    assert ons == [(67, 1920)]


@requires_mido
def test_v2_unplayed_instrument_takes_no_channel(tmp_path):
    src = ("instrument unused = sine\ninstrument lead = sine\n"
           "pattern m { note C4 : 1/4 }\nplay lead m\n")
    path = str(tmp_path / "out.mid")
    export_midi(analyze(parse(src)), path)
    mid = mido.MidiFile(path)
    assert {m.channel for m in mid.tracks[0] if m.type == "note_on"} == {0}


def test_v2_more_than_15_melodic_instruments_errors(tmp_path):
    src = "".join(f"instrument i{k} = sine\n" for k in range(16))
    src += "pattern m { note C4 : 1/4 }\n" + "".join(f"play i{k} m\n" for k in range(16))
    with pytest.raises(MidiExportError, match="at most 15"):
        export_midi(analyze(parse(src)), str(tmp_path / "out.mid"))

# -- review regressions: values the MIDI meta events cannot hold --

def test_export_rejects_time_numerator_over_255(tmp_path):
    result = analyze(parse("time 300/4\ninstrument a = sine\npattern p { note C4 : 1 }\nplay a p\n"))
    with pytest.raises(MidiExportError, match="numerator"):
        export_midi(result, str(tmp_path / "x.mid"))


def test_export_rejects_tempo_below_midi_range(tmp_path):
    result = analyze(parse("tempo 120\ntempo 3 at 4\ninstrument a = sine\n"
                           "pattern p { note C4 : 8 }\nplay a p\n"))
    with pytest.raises(MidiExportError, match="tempo 3 bpm"):
        export_midi(result, str(tmp_path / "x.mid"))
    assert not (tmp_path / "x.mid").exists()   # nothing half-written


def test_kits_with_different_programs_get_separate_channels():
    from midi_export import assign_channels, DRUM_CHANNEL
    src = ("instrument d = kit program 1\ninstrument e = kit program 26\n"
           "instrument f = kit program 1\ninstrument m = sine\n"
           "pattern h { hit kick : 1 }\npattern n { note C4 : 1 }\n"
           "play d h\nplay e h\nplay f h\nplay m n\n")
    ch = assign_channels(analyze(parse(src)))
    assert ch["d"] == ch["f"] == DRUM_CHANNEL
    assert ch["e"] not in (DRUM_CHANNEL, ch["m"])


def test_kits_with_same_program_share_channel_9():
    from midi_export import assign_channels, DRUM_CHANNEL
    src = ("instrument d = kit program 26\ninstrument e = kit program 26\n"
           "pattern h { hit kick : 1 }\nplay d h\nplay e h\n")
    assert set(assign_channels(analyze(parse(src))).values()) == {DRUM_CHANNEL}


@requires_mido
def test_export_second_kit_selects_rhythm_bank(tmp_path):
    src = ("instrument d = kit program 1\ninstrument e = kit program 26\n"
           "pattern h { hit kick : 1 }\nplay d h\nplay e h\n")
    path = str(tmp_path / "x.mid")
    export_midi(analyze(parse(src)), path)
    mid = mido.MidiFile(path)
    d, e = mid.tracks[0], mid.tracks[1]
    assert not any(m.type == "control_change" and m.control == 0 for m in d)
    ce = [m for m in e if m.type in ("control_change", "program_change", "note_on")]
    chan = ce[0].channel
    assert chan != 9 and all(m.channel == chan for m in ce)
    assert [(m.control, m.value) for m in ce if m.type == "control_change"][:2] == [(0, 120), (32, 0)]
    assert [m.program for m in ce if m.type == "program_change"] == [25]
    assert [m.note for m in ce if m.type == "note_on"] == [36]   # GM kick key


@requires_mido
def test_export_allows_kits_with_same_program(tmp_path):
    src = ("instrument d = kit program 26\ninstrument e = kit program 26\n"
           "pattern h { hit kick : 1 }\nplay d h\nplay e h\n")
    export_midi(analyze(parse(src)), str(tmp_path / "x.mid"))
    mid = mido.MidiFile(str(tmp_path / "x.mid"))
    assert {(m.channel, m.program) for t in mid.tracks for m in t
            if m.type == "program_change"} == {(9, 25)}


@requires_mido
def test_trailing_rest_keeps_midi_as_long_as_the_audio(tmp_path):
    r = analyze(parse("tempo 120\ninstrument s = sine\n"
                      "pattern p { note C4 : 1  rest : 3 }\nplay s p\n"))
    path = str(tmp_path / "rest.mid")
    export_midi(r, path)
    assert mido.MidiFile(path).length == pytest.approx(2.0)   # 4 beats at 120 bpm


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
