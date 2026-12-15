"""Track L language features: tempo map, time signatures, ties, tuplets,
pattern reuse/transpose, play placement, sections/song, instrument mix
options, drum kit, per-track effects and reverb, and the multi-track
renderer (reference.render_tracks)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import dataclasses
import time

import numpy as np
import pytest

from parser import parse
from semantic import analyze, SemanticError, is_rest
from pitch import midi_to_freq
import reference as ref


def run(src):
    return analyze(parse(src))


def pitched(result, track=None):
    tracks = result.tracks if track is None else [result.tracks[track]]
    evs = [ev for t in tracks for ev in t.events if not is_rest(ev)]
    return sorted(evs, key=lambda e: (e.start_beat, e.midi_note or 0))


def c4_freq():
    return midi_to_freq(60)


# -- tempo map --

def test_tempo_at_beat_gives_start_sec():
    r = run("tempo 120\ntempo 60 at 4\ninstrument a = sine\n"
            "pattern m { rest : 8\n note C4 : 1 }\nplay a m\n")
    ev = pitched(r)[0]
    assert ev.start_beat == 8.0
    assert ev.start_sec == 6.0            # 4 beats at 120 (2 s) + 4 beats at 60 (4 s)
    assert ev.dur_sec == 1.0
    assert r.tempo_map is not None
    assert [(p.beat, p.bpm) for p in r.tempo_map] == [(0.0, 120.0), (4.0, 60.0)]
    assert r.features is not None
    assert "tempo_map" in r.features


def test_tempo_at_bar_uses_time_signature():
    r = run("time 3/4\ntempo 120\ntempo 60 at bar 2\ninstrument a = sine\n"
            "pattern m { note C4 : 1 }\nplay a m at bar 3\n")
    assert r.tempo_map is not None
    assert [(p.beat, p.bpm) for p in r.tempo_map] == [(0.0, 120.0), (3.0, 60.0)]
    ev = pitched(r)[0]
    assert ev.start_beat == 6.0
    assert ev.start_sec == 1.5 + 3.0


def test_plain_tempos_last_wins():
    r = run("tempo 90\ntempo 100\ninstrument a = sine\npattern m { note C4 : 1 }\nplay a m\n")
    assert r.tempo_bpm == 100
    assert pitched(r)[0].dur_sec == 0.6


def test_strum_uses_local_tempo():
    # strum delay is in seconds: 0.1 s is 0.1 beat at 60 bpm (0.2 beat at 120)
    r = run("tempo 120\ntempo 60 at 4\ninstrument g = pulse\n"
            "pattern m { rest : 4\n strum [C4, E4, G4] : 1 delay 0.1 }\nplay g m\n")
    starts = [ev.start_beat for ev in pitched(r)]
    assert starts == pytest.approx([4.0, 4.1, 4.2])
    assert pitched(r)[1].start_sec == pytest.approx(2.1)


# -- time signatures --

def test_play_at_bar_in_three_four():
    r = run("time 3/4\ninstrument a = sine\npattern m { note C4 : 1 }\nplay a m at bar 3\n")
    assert pitched(r)[0].start_beat == 6.0


def test_time_change_at_bar_and_sig_list():
    r = run("time 4/4\ntime 6/8 at bar 3\ninstrument a = sine\n"
            "pattern m { note C4 : 1 }\nplay a m at bar 4\n")
    assert r.time_sigs is not None
    assert [(s.beat, s.bar, s.num, s.den) for s in r.time_sigs] == [(0.0, 1, 4, 4), (8.0, 3, 6, 8)]
    # bar 3 is 6/8 = 3 quarter beats long, so bar 4 starts at 8 + 3
    assert pitched(r)[0].start_beat == 11.0


def test_time_change_off_bar_boundary_is_error():
    with pytest.raises(SemanticError):
        run("time 4/4\ntime 3/4 at 6\ninstrument a = sine\npattern m { note C4 : 1 }\nplay a m\n")


def test_time_denominator_must_be_power_of_two():
    with pytest.raises(SemanticError):
        run("time 4/3\ninstrument a = sine\npattern m { note C4 : 1 }\nplay a m\n")


# -- ties and tuplets --

def test_tie_merges_into_one_event():
    r = run("instrument a = sine\npattern m { note C4 : 2 ~\n note C4 : 1/2\n note D4 : 1 }\nplay a m\n")
    evs = pitched(r)
    assert [(e.start_beat, e.duration_beats) for e in evs] == [(0.0, 2.5), (2.5, 1.0)]


def test_chord_tie_continues_each_pitch():
    r = run("instrument a = sine\npattern m { chord [C4, E4] : 1 ~\n chord [C4, E4] : 1 }\nplay a m\n")
    assert [(e.midi_note, e.duration_beats) for e in pitched(r)] == [(60, 2.0), (64, 2.0)]


def test_tie_across_repeat():
    r = run("instrument a = sine\npattern m { repeat 2 { note C4 : 1 ~ }\n note C4 : 1 }\nplay a m\n")
    assert [(e.start_beat, e.duration_beats) for e in pitched(r)] == [(0.0, 3.0)]


def test_dangling_tie_is_error():
    with pytest.raises(SemanticError, match="tie"):
        run("instrument a = sine\npattern m { note C4 : 1 ~ }\nplay a m\n")


def test_triplet_starts_exact():
    r = run("instrument a = sine\npattern m { triplet { note C4 : 1  note D4 : 1  note E4 : 1 }\n"
            " note F4 : 1 }\nplay a m\n")
    evs = pitched(r)
    assert [e.start_beat for e in evs] == [0.0, 2 / 3, 4 / 3, 2.0]
    assert evs[0].duration_beats == 2 / 3


def test_tuplet_n_m():
    r = run("instrument a = sine\npattern m { tuplet 3:2 { note C4 : 1/2  note D4 : 1/2  note E4 : 1/2 }\n"
            " note F4 : 1 }\nplay a m\n")
    assert [e.start_beat for e in pitched(r)] == [0.0, 1 / 3, 2 / 3, 1.0]


# -- reuse and transposition --

def test_use_inlines_with_transpose_and_velocity():
    r = run("instrument a = sine\npattern riff { note C4 : 1 }\n"
            "pattern m { use riff\n use riff transpose -2 @ 0.5 }\nplay a m\n")
    evs = pitched(r)
    assert [(e.start_beat, e.midi_note, e.velocity) for e in evs] == [(0.0, 60, 1.0), (1.0, 58, 0.5)]
    assert evs[1].freq_hz == midi_to_freq(58)


def test_pattern_statements_share_a_line():
    r = run("instrument a = sine\npattern riff { note C4 : 1 }\n"
            "pattern m { use riff  use riff transpose 2  note E4 : 1 @ 0.5  rest : 1  note G4 : 1 }\n"
            "play a m\n")
    assert [(e.start_beat, e.midi_note) for e in pitched(r)] == [(0.0, 60), (1.0, 62), (2.0, 64), (4.0, 67)]


def test_top_level_statements_still_need_newlines():
    from parser import ParseError
    with pytest.raises(ParseError):
        run("instrument a = sine instrument b = sine\n")


def test_pattern_cycle_is_error():
    with pytest.raises(SemanticError, match="cycle"):
        run("instrument x = sine\npattern a { use b }\npattern b { use a }\nplay x a\n")


def test_play_transpose_matches_written_pitch():
    r = run("instrument a = sine\npattern m { note C4 : 1 }\nplay a m transpose 2\n")
    d4 = run("instrument a = sine\npattern m { note D4 : 1 }\nplay a m\n")
    assert pitched(r)[0].freq_hz == pitched(d4)[0].freq_hz


def test_play_repeat_and_velocity():
    r = run("instrument a = sine\npattern m { note C4 : 1 @ 0.8 }\nplay a m repeat 3 @ 0.5\n")
    evs = pitched(r)
    assert [e.start_beat for e in evs] == [0.0, 1.0, 2.0]
    assert all(e.velocity == pytest.approx(0.4) for e in evs)


def test_transpose_out_of_range_is_error():
    with pytest.raises(SemanticError):
        run("instrument a = sine\npattern m { note G9 : 1 }\nplay a m transpose 12\n")


# -- sections and song --

SONG = """
instrument lead = sine
pattern m { note C4 : 1 }
section verse { play lead m }
section chorus bars 2 { play lead m at bar 2 }
song {
  verse
  verse transpose 2
  tempo 60
  chorus repeat 2
}
"""


def test_song_layout():
    r = run(SONG)
    evs = pitched(r)
    # verse = 1 bar (4 beats, rounded up), chorus = 2 bars with its play at bar 2
    assert [(e.start_beat, e.midi_note) for e in evs] == [
        (0.0, 60), (4.0, 62), (12.0, 60), (20.0, 60)]
    assert r.tempo_map is not None
    assert [(p.beat, p.bpm) for p in r.tempo_map] == [(0.0, 120.0), (8.0, 60.0)]
    assert evs[2].start_sec == 4.0 + 4.0
    assert r.total_beats == 24.0
    assert r.features is not None
    assert "arrangement" in r.features


def test_unknown_section_in_song_is_error():
    with pytest.raises(SemanticError):
        run("instrument a = sine\npattern m { note C4 : 1 }\nsection v { play a m }\nsong { nope }\n")


# -- instrument options and kit --

def test_instrument_options():
    r = run("instrument bass = square envelope 0.005 0.05 gain 0.8 pan -0.2 program 34\n"
            "pattern m { note C2 : 1 }\nplay bass m\n")
    assert r.instrument_info is not None
    info = r.instrument_info["bass"]
    assert (info.gain, info.pan, info.program) == (0.8, -0.2, 34)
    assert (info.attack_sec, info.release_sec) == (0.005, 0.05)
    assert r.stereo
    assert r.features is not None
    assert {"gain", "pan", "program"} <= r.features


@pytest.mark.parametrize("opt", ["pan 1.5", "gain -1", "program 0", "program 129"])
def test_instrument_option_ranges(opt):
    with pytest.raises(SemanticError):
        run(f"instrument a = sine {opt}\npattern m {{ note C4 : 1 }}\nplay a m\n")


def test_kit_hits():
    r = run("instrument drums = kit\n"
            "pattern beat { repeat 2 { hit [kick, hihat] : 1/2\n hit snare : 1/2 @ 0.9 } }\n"
            "play drums beat\n")
    evs = pitched(r)
    assert [(e.start_beat, e.drum, e.midi_note) for e in evs] == [
        (0.0, "kick", 36), (0.0, "hihat", 42), (0.5, "snare", 38),
        (1.0, "kick", 36), (1.0, "hihat", 42), (1.5, "snare", 38)]
    assert evs[2].velocity == 0.9
    assert all(e.freq_hz is None and e.waveform == "kit" for e in evs)
    assert r.features is not None
    assert "kit" in r.features


def test_hit_on_non_kit_is_error():
    with pytest.raises(SemanticError, match="kit"):
        run("instrument a = sine\npattern b { hit kick : 1 }\nplay a b\n")


def test_note_on_kit_is_error():
    with pytest.raises(SemanticError, match="kit"):
        run("instrument d = kit\npattern m { note C4 : 1 }\nplay d m\n")


def test_unknown_drum_lists_valid_names():
    with pytest.raises(SemanticError, match="kick"):
        run("instrument d = kit\npattern b { hit bongo : 1 }\nplay d b\n")


def test_transpose_on_kit_is_error():
    with pytest.raises(SemanticError):
        run("instrument d = kit\npattern b { hit kick : 1 }\nplay d b transpose 2\n")


# -- effects --

def test_track_effect_and_reverb_parse():
    r = run("effect reverb 1.8 0.25 on pad\neffect delay 0.2 0.3\n"
            "instrument pad = triangle\npattern m { note C4 : 1 }\nplay pad m\n")
    assert r.instrument_info is not None
    assert r.instrument_info["pad"].effects == [("reverb", [1.8, 0.25])]
    assert r.effects == [("delay", [0.2, 0.3])]
    assert r.features is not None
    assert {"reverb", "track_effects"} <= r.features


@pytest.mark.parametrize("fx", ["effect reverb 0 0.2", "effect reverb 1 1.5",
                                "effect lowpass 500 on nobody"])
def test_bad_effects_are_errors(fx):
    with pytest.raises(SemanticError):
        run(f"{fx}\ninstrument pad = sine\npattern m {{ note C4 : 1 }}\nplay pad m\n")


# -- render_tracks --

def _old_render_program(result):
    # the pre-tracks render_program: legacy events, beats * 60 / tempo
    evs = [dataclasses.replace(ev, start_sec=None, dur_sec=None)
           for _inst, pattern in result.plays for ev in result.note_events[pattern]]
    return ref.render(evs, result.tempo_bpm, effects=result.effects)


def test_mono_legacy_output_identical():
    src = ("tempo 100\neffect lowpass 3000\neffect delay 0.18 0.3\n"
           "instrument lead = square envelope 0.01 0.1\ninstrument pad = triangle\n"
           "pattern riff { note C3 : 1/4 @ 0.9\n slide E3 : 1/4\n chord [C4, E4] : 1/2 }\n"
           "pattern p { strum [C3, E3, G3] : 1 delay 0.03 @ 0.7 }\n"
           "play lead riff\nplay pad p\n")
    r = run(src)
    new = ref.render_program(r)
    assert new.ndim == 1
    assert np.array_equal(new, _old_render_program(r))


def test_pan_left_silences_right_channel():
    r = run("instrument a = sine pan -1\npattern m { note A4 : 1 }\nplay a m\n")
    out = ref.render_tracks(r)
    assert out.ndim == 2 and out.shape[1] == 2
    rms = np.sqrt(np.mean(out.astype(np.float64) ** 2, axis=0))
    assert rms[1] < 1e-6 * rms[0]


def test_stereo_flag_on_mono_program_duplicates_channels():
    r = run("instrument a = sine\npattern m { note A4 : 1 }\nplay a m\n")
    out = ref.render_tracks(r, stereo=True)
    assert out.shape[1] == 2
    assert np.allclose(out[:, 0], out[:, 1])


def _spectrum(x, sr=ref.SAMPLE_RATE):
    mag = np.abs(np.fft.rfft(x))
    return np.fft.rfftfreq(len(x), 1 / sr), mag


def test_kick_and_hihat_spectra():
    f, mag = _spectrum(ref.kit_voice("kick"))
    assert f[np.argmax(mag)] < 200
    f, mag = _spectrum(ref.kit_voice("hihat"))
    assert np.sum(f * mag) / np.sum(mag) > 5000


def test_every_kit_voice_renders():
    from semantic import KIT_GM_NOTES
    for name in KIT_GM_NOTES:
        v = ref.kit_voice(name)
        assert len(v) > 0 and np.all(np.isfinite(v)) and np.max(np.abs(v)) <= 1.0 + 1e-9


def test_reverb_lengthens_buffer():
    base = "instrument a = sine\npattern m { note A4 : 1 }\nplay a m\n"
    dry = ref.render_program(run(base))
    wet = ref.render_program(run("effect reverb 0.5 0.3\n" + base))
    assert len(wet) - len(dry) == round(0.5 * ref.SAMPLE_RATE)


def test_track_effect_leaves_other_stems_untouched():
    body = ("instrument lead = square\ninstrument pad = triangle\n"
            "pattern a { note C4 : 1\n note E4 : 1 }\npattern b { chord [C3, G3] : 2 }\n"
            "play lead a\nplay pad b\n")
    plain = run(body)
    fx = run("effect lowpass 400 on pad\neffect reverb 0.3 0.4 on pad\n" + body)
    lead_plain = ref.render_track_stem(plain, 0)
    lead_fx = ref.render_track_stem(fx, 0)
    assert np.array_equal(lead_plain, lead_fx)
    pad_plain = ref.render_track_stem(plain, 1)
    pad_fx = ref.render_track_stem(fx, 1)
    assert len(pad_fx) > len(pad_plain)       # reverb tail
    assert not np.array_equal(pad_fx[:len(pad_plain)], pad_plain)
    mix = ref.render_program(fx)
    assert np.max(np.abs(mix)) == pytest.approx(0.95, abs=1e-6)


def test_write_wav_stereo(tmp_path):
    import wave
    r = run("instrument a = sine pan 0.5\npattern m { note A4 : 1 }\nplay a m\n")
    out = ref.render_program(r)
    path = str(tmp_path / "s.wav")
    ref.write_wav(path, out)
    with wave.open(path) as w:
        assert w.getnchannels() == 2 and w.getnframes() == len(out)


def test_three_minute_five_track_song_renders_fast():
    # 180 s at 120 bpm = 360 beats = 90 bars of 4/4
    src = """
tempo 120
effect delay 0.25 0.2
effect reverb 1.2 0.2 on pad
instrument drums = kit gain 0.9
instrument bass = square envelope 0.005 0.05 gain 0.8 pan -0.2
instrument gtr = pulse gain 0.6 pan 0.3
instrument pad = triangle gain 0.5
instrument lead = sine envelope 0.02 0.15
pattern beat { repeat 2 { hit [kick, hihat] : 1/2
  hit hihat : 1/2
  hit [snare, hihat] : 1/2
  hit hihat : 1/2 } }
pattern bassline { note C2 : 1  note G2 : 1  note Bb2 : 1  note F2 : 1 }
pattern strums { strum [C3, E3, G3] : 2 delay 0.02  strum [F3, A3, C4] : 2 delay 0.02 }
pattern chords { chord [C4, E4, G4] : 4 }
pattern tune { note C5 : 1/2  note D5 : 1/2  triplet { note G5 : 1  note E5 : 1  note D5 : 1 }  note C5 : 1 }
play drums beat repeat 90
play bass bassline repeat 90
play gtr strums repeat 90
play pad chords repeat 90
play lead tune repeat 90
"""
    r = run(src)
    assert r.total_sec == pytest.approx(180.0, abs=0.05)   # last strum string ends 0.04 s late
    t0 = time.perf_counter()
    out = ref.render_program(r)
    elapsed = time.perf_counter() - t0
    assert out.shape[1] == 2 and len(out) >= 180 * ref.SAMPLE_RATE
    assert elapsed < 60, f"render took {elapsed:.1f}s"


# -- review regressions: one-line section/song bodies, time-signature messages --

def test_section_body_several_plays_on_one_line():
    src = ("instrument d = sine\ninstrument a = saw\npattern h { note C4 : 1 }\n"
           "pattern m { note E4 : 1 }\nsection s { play d h  play a m at 1 repeat 2 }\n"
           "song { s }\n")
    r = run(src)
    assert r.tracks is not None
    assert [(t.instrument, t.pattern, t.start_beat) for t in r.tracks] == \
        [("d", "h", 0.0), ("a", "m", 1.0)]


def test_song_body_several_items_on_one_line():
    multi = ("instrument a = sine\npattern p { note C4 : 1 }\nsection s { play a p }\n"
             "song {\n  tempo 60\n  s\n  s transpose 2\n  time 3/4\n  s repeat 2\n}\n")
    one = ("instrument a = sine\npattern p { note C4 : 1 }\nsection s { play a p }\n"
           "song { tempo 60  s  s transpose 2  time 3/4  s repeat 2 }\n")
    a, b = run(multi), run(one)
    key = lambda r: [(t.start_beat, t.transpose, [(e.start_sec, e.midi_note) for e in t.events])
                     for t in r.tracks]
    assert b.tracks is not None
    assert key(a) == key(b) and len(b.tracks) == 4
    assert b.tempo_map == a.tempo_map and b.time_sigs == a.time_sigs


def test_top_level_play_still_one_per_line():
    from parser import ParseError
    with pytest.raises(ParseError, match="play options"):
        parse("instrument a = sine\npattern p { note C4 : 1 }\nplay a p play a p\n")


def test_time_signature_numerator_message():
    base = "instrument a = sine\npattern p { note C4 : 1 }\nplay a p\n"
    with pytest.raises(SemanticError, match="numerator must be >= 1"):
        run("time 0/4\n" + base)
    with pytest.raises(SemanticError, match="denominator must be a power of 2"):
        run("time 3/6\n" + base)
