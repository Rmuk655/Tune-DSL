import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from parser import parse
from semantic import analyze, SemanticError
from pitch import pitch_to_freq


def approx(a, b, tol=0.01):
    return abs(a - b) < tol


def test_tempo_resolved():
    result = analyze(parse("tempo 140\ninstrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"))
    assert result.tempo_bpm == 140.0


def test_default_tempo_if_unspecified():
    result = analyze(parse("instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"))
    assert result.tempo_bpm == 120.0


def test_instrument_registered():
    result = analyze(parse("instrument lead = square\npattern m { note C4 : 1/4 }\nplay lead m\n"))
    assert result.instruments == {"lead": "square"}


def test_invalid_waveform_raises():
    with pytest.raises(SemanticError):
        analyze(parse("instrument lead = triangleee\npattern m { note C4 : 1/4 }\nplay lead m\n"))


def test_play_undeclared_instrument_raises():
    with pytest.raises(SemanticError):
        analyze(parse("pattern m { note C4 : 1/4 }\nplay ghost m\n"))


def test_play_undeclared_pattern_raises():
    with pytest.raises(SemanticError):
        analyze(parse("instrument lead = sine\nplay lead ghost\n"))


def test_note_event_freq_and_duration():
    result = analyze(parse("instrument lead = sine\npattern m { note A4 : 1/4 }\nplay lead m\n"))
    events = result.note_events["m"]
    assert len(events) == 1
    ev = events[0]
    assert approx(ev.freq_hz, 440.0)
    assert approx(ev.duration_beats, 0.25)
    assert approx(ev.start_beat, 0.0)
    assert ev.waveform == "sine"


def test_note_sequence_start_beats_accumulate():
    src = "instrument lead = sine\npattern m {\n  note C4 : 1/4\n  note E4 : 1/4\n  note G4 : 1/2\n}\nplay lead m\n"
    result = analyze(parse(src))
    events = result.note_events["m"]
    assert len(events) == 3
    assert approx(events[0].start_beat, 0.0)
    assert approx(events[1].start_beat, 0.25)
    assert approx(events[2].start_beat, 0.5)
    assert approx(events[2].start_beat + events[2].duration_beats, 1.0)


def test_rest_advances_time_but_has_no_freq():
    src = "instrument lead = sine\npattern m {\n  note C4 : 1/4\n  rest : 1/4\n  note E4 : 1/4\n}\nplay lead m\n"
    result = analyze(parse(src))
    events = result.note_events["m"]
    assert events[1].freq_hz is None
    assert approx(events[1].start_beat, 0.25)
    assert approx(events[2].start_beat, 0.5)


def test_chord_events_share_start_beat():
    src = "instrument lead = sine\npattern m {\n  chord [C4, E4, G4] : 1/2\n}\nplay lead m\n"
    result = analyze(parse(src))
    events = result.note_events["m"]
    assert len(events) == 3
    for ev in events:
        assert approx(ev.start_beat, 0.0)
        assert approx(ev.duration_beats, 0.5)
    freqs = sorted(ev.freq_hz for ev in events if ev.freq_hz is not None)
    expected = sorted([pitch_to_freq("C4"), pitch_to_freq("E4"), pitch_to_freq("G4")])
    for a, b in zip(freqs, expected):
        assert approx(a, b)


def test_repeat_unrolls_correct_count_and_timing():
    src = "instrument lead = sine\npattern m {\n  repeat 3 {\n    note C4 : 1/4\n  }\n}\nplay lead m\n"
    result = analyze(parse(src))
    events = result.note_events["m"]
    assert len(events) == 3
    starts = [ev.start_beat for ev in events]
    assert approx(starts[0], 0.0)
    assert approx(starts[1], 0.25)
    assert approx(starts[2], 0.5)


def test_nested_repeat():
    src = (
        "instrument lead = sine\n"
        "pattern m {\n"
        "  repeat 2 {\n"
        "    repeat 2 {\n"
        "      note C4 : 1/4\n"
        "    }\n"
        "    rest : 1/4\n"
        "  }\n"
        "}\n"
        "play lead m\n"
    )
    result = analyze(parse(src))
    events = result.note_events["m"]
    # each outer iter: 2 notes + 1 rest = 3 events, x2 outer = 6
    assert len(events) == 6
    kinds = [ev.freq_hz is not None for ev in events]
    assert kinds == [True, True, False, True, True, False]


def test_let_variable_used_in_duration():
    src = (
        "let q = 1/4\n"
        "instrument lead = sine\n"
        "pattern m {\n  note C4 : q\n}\nplay lead m\n"
    )
    result = analyze(parse(src))
    ev = result.note_events["m"][0]
    assert approx(ev.duration_beats, 0.25)


def test_undefined_let_variable_raises():
    src = "instrument lead = sine\npattern m {\n  note C4 : q\n}\nplay lead m\n"
    with pytest.raises(SemanticError):
        analyze(parse(src))


def test_division_by_zero_duration_raises():
    src = "instrument lead = sine\npattern m {\n  note C4 : 1/0\n}\nplay lead m\n"
    with pytest.raises(SemanticError):
        analyze(parse(src))


def test_zero_duration_raises():
    src = "instrument lead = sine\npattern m {\n  note C4 : 0\n}\nplay lead m\n"
    with pytest.raises(SemanticError):
        analyze(parse(src))


def test_negative_repeat_count_raises():
    src = "instrument lead = sine\npattern m {\n  repeat -1 {\n    note C4 : 1/4\n  }\n}\nplay lead m\n"
    with pytest.raises(SemanticError):
        analyze(parse(src))


def test_redeclared_instrument_raises():
    src = "instrument lead = sine\ninstrument lead = square\npattern m { note C4 : 1/4 }\nplay lead m\n"
    with pytest.raises(SemanticError):
        analyze(parse(src))


def test_redeclared_pattern_raises():
    src = (
        "instrument lead = sine\n"
        "pattern m { note C4 : 1/4 }\n"
        "pattern m { note D4 : 1/4 }\n"
        "play lead m\n"
    )
    with pytest.raises(SemanticError):
        analyze(parse(src))


def test_multiple_plays_of_same_pattern_same_instrument():
    src = (
        "instrument lead = sine\n"
        "pattern m { note C4 : 1/4 }\n"
        "play lead m\n"
        "play lead m\n"
    )
    result = analyze(parse(src))
    assert result.plays == [("lead", "m"), ("lead", "m")]
    assert "m" in result.note_events


def test_note_velocity_default_is_one():
    src = "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    result = analyze(parse(src))
    assert result.note_events["m"][0].velocity == 1.0


def test_note_velocity_resolved():
    src = "instrument lead = sine\npattern m { note C4 : 1/4 @ 0.6 }\nplay lead m\n"
    result = analyze(parse(src))
    assert approx(result.note_events["m"][0].velocity, 0.6)


def test_chord_velocity_applies_to_all_notes():
    src = "instrument lead = sine\npattern m { chord [C4, E4] : 1/2 @ 0.3 }\nplay lead m\n"
    result = analyze(parse(src))
    for ev in result.note_events["m"]:
        assert approx(ev.velocity, 0.3)


def test_negative_velocity_raises():
    src = "instrument lead = sine\npattern m { note C4 : 1/4 @ -0.5 }\nplay lead m\n"
    with pytest.raises(SemanticError):
        analyze(parse(src))


def test_pulse_and_noise_are_valid_waveforms():
    src = "instrument a = pulse\ninstrument b = noise\npattern m { note C4 : 1/4 }\nplay a m\n"
    result = analyze(parse(src))
    assert result.instruments == {"a": "pulse", "b": "noise"}


def test_effect_lowpass_resolved():
    src = "effect lowpass 800\ninstrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    result = analyze(parse(src))
    assert result.effects == [("lowpass", [800.0])]


def test_effect_delay_resolved():
    src = "effect delay 0.25 0.4\ninstrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    result = analyze(parse(src))
    assert result.effects == [("delay", [0.25, 0.4])]


def test_effect_highpass_resolved():
    src = "effect highpass 200\ninstrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    result = analyze(parse(src))
    assert result.effects == [("highpass", [200.0])]


def test_effect_distortion_resolved():
    src = "effect distortion 3\ninstrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    result = analyze(parse(src))
    assert result.effects == [("distortion", [3.0])]


def test_effect_tremolo_resolved():
    src = "effect tremolo 5 0.6\ninstrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    result = analyze(parse(src))
    assert result.effects == [("tremolo", [5.0, 0.6])]


def test_unknown_effect_raises():
    src = "effect reverb 0.5\ninstrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    with pytest.raises(SemanticError):
        analyze(parse(src))


def test_effect_wrong_arity_raises():
    src = "effect lowpass 800 900\ninstrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    with pytest.raises(SemanticError):
        analyze(parse(src))


def test_no_effects_defaults_to_empty_list():
    src = "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    result = analyze(parse(src))
    assert result.effects == []


def test_full_program_end_to_end():
    src = (
        "tempo 100\n"
        "instrument lead = sine\n"
        "let q = 1/4\n"
        "pattern melody {\n"
        "  note C4 : q\n"
        "  note E4 : q\n"
        "  chord [C4, E4, G4] : 1/2\n"
        "  rest : 1/4\n"
        "  repeat 2 {\n"
        "    note G4 : 1/8\n"
        "  }\n"
        "}\n"
        "play lead melody\n"
    )
    result = analyze(parse(src))
    assert result.tempo_bpm == 100.0
    events = result.note_events["melody"]
    # 1 + 1 + 3 (chord) + 1 (rest) + 2 (repeat) = 8
    assert len(events) == 8
    assert approx(events[-1].start_beat + events[-1].duration_beats, 0.25+0.25+0.5+0.25+0.125+0.125)


def test_zero_velocity_note_is_dead_code_eliminated():
    # a velocity-0 note contributes nothing (multiplied by 0 everywhere
    # downstream), so it should be dropped from the event list entirely --
    # but timing must still advance correctly for the notes after it
    src = (
        "instrument lead = sine\n"
        "pattern m {\n"
        "  note C4 : 1/4 @ 0\n"
        "  note E4 : 1/4\n"
        "}\nplay lead m\n"
    )
    result = analyze(parse(src))
    events = result.note_events["m"]
    assert len(events) == 1  # only E4 survives
    assert events[0].freq_hz is not None
    assert approx(events[0].start_beat, 0.25)  # timing still advanced past the dead note
    assert result.dce_eliminated == 1


def test_zero_velocity_chord_note_is_dead_code_eliminated():
    src = (
        "instrument lead = sine\n"
        "pattern m { chord [C4, E4, G4] : 1/2 @ 0 }\nplay lead m\n"
    )
    result = analyze(parse(src))
    events = result.note_events["m"]
    assert len(events) == 0
    assert result.dce_eliminated == 3


def test_nonzero_velocity_not_eliminated():
    src = "instrument lead = sine\npattern m { note C4 : 1/4 @ 0.01 }\nplay lead m\n"
    result = analyze(parse(src))
    assert len(result.note_events["m"]) == 1
    assert result.dce_eliminated == 0


_TEMPO_HEAD = "instrument lead = sine\npattern m { note C4 : 1 }\n"
_SECTION = "instrument lead = sine\npattern m { note C4 : 1 }\nsection s { play lead m }\n"


@pytest.mark.parametrize("src,msg", [
    ("tempo 2401\n" + _TEMPO_HEAD + "play lead m\n", "at most 2400 bpm"),
    ("tempo 0.5\n" + _TEMPO_HEAD + "play lead m\n", "at least 1 bpm"),
    ("tempo 0\n" + _TEMPO_HEAD + "play lead m\n", "tempo must be positive"),
    ("tempo 120 to 3000 over 2 bars\n" + _TEMPO_HEAD + "play lead m\n", "at most 2400 bpm"),
    ("tempo 0.25 to 120 over 2 bars\n" + _TEMPO_HEAD + "play lead m\n", "at least 1 bpm"),
    (_SECTION + "song { tempo 5000  s }\n", "at most 2400 bpm"),
])
def test_tempo_out_of_range_is_rejected(src, msg):
    with pytest.raises(SemanticError, match=msg):
        analyze(parse(src))


def test_tempo_limits_are_accepted():
    for bpm in ("1", "2400"):
        r = analyze(parse(f"tempo {bpm}\n" + _TEMPO_HEAD + "play lead m\n"))
        assert r.tempo_bpm == float(bpm)
    analyze(parse("tempo 1 to 2400 over 4 beats\n" + _TEMPO_HEAD + "play lead m\n"))


@pytest.mark.parametrize("src", [
    "instrument a = sine\npattern m { note C4 : 1 @ 10.5 }\nplay a m\n",
    "instrument a = sine\npattern m { chord [C4, E4] : 1 @ 11 }\nplay a m\n",
    "instrument a = sine\npattern r { note C4 : 1 }\npattern m { use r @ 20 }\nplay a m\n",
    "instrument a = sine\npattern m { note C4 : 1 }\nplay a m @ 1000\n",
])
def test_velocity_above_the_limit_is_rejected(src):
    with pytest.raises(SemanticError, match="velocity must be at most 10"):
        analyze(parse(src))


def test_velocity_limit_is_accepted():
    src = "instrument a = sine\npattern m { note C4 : 1 @ 10 }\nplay a m @ 1\n"
    assert analyze(parse(src)).note_events["m"][0].velocity == 10.0


def test_nested_velocity_product_is_capped():
    # nested @ values multiply; the product has the one-@ limit too
    src = "instrument a = sine\npattern m { note C4 : 1 @ 10 }\nplay a m @ 10\n"
    with pytest.raises(SemanticError, match="combined velocity 100 is over 10"):
        analyze(parse(src))
    ok = "instrument a = sine\npattern m { note C4 : 1 @ 2 }\nplay a m @ 3\n"
    analyze(parse(ok))

def test_trailing_velocity_zero_note_keeps_the_timeline():
    # a vel-0 note is never synthesized but still advances time, exactly
    # like a rest: the song lasts 2 beats, not 1
    r = analyze(parse("instrument s = sine\npattern p { note C4 : 1  note D4 : 1 @ 0 }\n"
                      "play s p\n"))
    assert r.tracks is not None
    ends = [ev.start_beat + ev.duration_beats for ev in r.tracks[0].events]
    assert max(ends) == 2.0
    assert [ev.freq_hz is None for ev in r.tracks[0].events] == [False, True]


@pytest.mark.parametrize("body, play", [
    ("repeat 100000000000 { note C4 : 1/64 }", "play s p"),
    ("repeat 100000000000 { }", "play s p"),
    ("note C4 : 1/64", "play s p repeat 100000000000"),
])
def test_huge_unroll_is_rejected_quickly(body, play):
    with pytest.raises(SemanticError, match="unroll into more than"):
        analyze(parse(f"instrument s = sine\npattern p {{ {body} }}\n{play}\n"))


def test_exponential_use_chain_is_rejected():
    src = "instrument s = sine\n" + "".join(
        f"pattern p{i} {{ use p{i + 1}  use p{i + 1} }}\n" for i in range(30))
    src += "pattern p30 { note C4 : 1/64 }\nplay s p0\n"
    with pytest.raises(SemanticError, match="unroll into more than"):
        analyze(parse(src))


def test_huge_song_section_repeat_is_rejected():
    src = ("instrument s = sine\npattern p { note C4 : 1 }\nsection a { play s p }\n"
           "song { a repeat 100000000000 }\n")
    with pytest.raises(SemanticError, match="unroll into more than"):
        analyze(parse(src))


@pytest.mark.parametrize("tail", [
    "play s p at 100000000000",
    "play s p repeat 900000",
    "section a bars 100000000 { play s p }\nsong { a }",
])
def test_song_longer_than_an_hour_is_rejected(tail):
    src = f"instrument s = sine\npattern p {{ note C4 : 1 }}\n{tail}\n"
    with pytest.raises(SemanticError, match="more than 60 minutes"):
        analyze(parse(src))


def test_huge_note_duration_is_rejected_without_overflow():
    src = "instrument s = sine\npattern p { note C4 : " + "9" * 200 + " }\nplay s p\n"
    with pytest.raises(SemanticError, match="more than 60 minutes"):
        analyze(parse(src))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


# -- "did you mean" hints on unknown names --

_DYM_BASE = "instrument lead = sine\ninstrument drums = kit\npattern beat { hit kick : 1/4 }\n"


@pytest.mark.parametrize("src, prefix, hint", [
    # kit pieces: the GM kit and the Indian kit
    (_DYM_BASE + "pattern p { hit kik : 1/4 }\nplay drums p\n",
     "unknown kit piece 'kik'", "did you mean 'kick'?"),
    (_DYM_BASE + "pattern p { hit snar : 1/4 }\nplay drums p\n",
     "unknown kit piece 'snar'", "did you mean 'snare'?"),
    (_DYM_BASE + "pattern p { hit dhaa : 1/4 }\nplay drums p\n",
     "unknown kit piece 'dhaa'", "did you mean 'dha'?"),
    (_DYM_BASE + "play drums beat\nduck from drums kik on lead\n",
     "unknown kit piece 'kik' in duck", "did you mean 'kick'?"),
    # instruments
    (_DYM_BASE + "play laed beat\n",
     "play references undeclared instrument 'laed'", "did you mean 'lead'?"),
    (_DYM_BASE + "section a { play drumz beat }\nsong { a }\n",
     "play references undeclared instrument 'drumz'", "did you mean 'drums'?"),
    (_DYM_BASE + "play drums beat\neq highpass 35 on laed\n",
     "eq targets undeclared instrument 'laed'", "did you mean 'lead'?"),
    (_DYM_BASE + "play drums beat\nhumanize timing 8 ms on drum\n",
     "humanize targets undeclared instrument 'drum'", "did you mean 'drums'?"),
    (_DYM_BASE + "play drums beat\nduck from drumz kick on lead\n",
     "duck keys from undeclared instrument 'drumz'", "did you mean 'drums'?"),
    (_DYM_BASE + "play drums beat\nfade in 4 beats on laed\n",
     "fade targets undeclared instrument 'laed'", "did you mean 'lead'?"),
    (_DYM_BASE + "play drums beat\nbus room = reverb 1.8 1.0\nsend drumz to room -8 dB\n",
     "send from undeclared instrument 'drumz'", "did you mean 'drums'?"),
    (_DYM_BASE + "play drums beat\nbus room = reverb 1.8 1.0\nsend drums to rom -8 dB\n",
     "send to undeclared bus 'rom'", "did you mean 'room'?"),
    # patterns, incl. parameterized templates
    (_DYM_BASE + "play drums beet\n",
     "play references undeclared pattern 'beet'", "did you mean 'beat'?"),
    (_DYM_BASE + "pattern p { use beet }\nplay drums p\n",
     "use references undeclared pattern 'beet'", "did you mean 'beat'?"),
    (_DYM_BASE + "section a { play drums beet }\nsong { a }\n",
     "play references undeclared pattern 'beet'", "did you mean 'beat'?"),
    (_DYM_BASE + "pattern riff(x) { note x : 1/4 }\nplay lead rif\n",
     "play references undeclared pattern 'rif'", "did you mean 'riff'?"),
    (_DYM_BASE + "pattern riff(x) { note x : 1/4 }\nplay lead rif(C4)\n",
     "pattern 'rif' takes no parameters, got 1", "did you mean 'riff'?"),
    (_DYM_BASE + "pattern riff(x) { note x : 1/4 }\nplay lead riff(C4)\nplay lead rif\n",
     "play references undeclared pattern 'rif'", "did you mean 'riff'?"),
    # sections
    (_DYM_BASE + "section verse { play drums beat }\nsong { vrese }\n",
     "song references undeclared section 'vrese'", "did you mean 'verse'?"),
    # variables
    (_DYM_BASE + "let speed = 1\ntempo sped\nplay drums beat\n",
     "undefined variable 'sped'", "did you mean 'speed'?"),
    (_DYM_BASE + "pattern riff(note1) { note noet1 : 1/4 }\nplay lead riff(C4)\n",
     "unknown pitch or variable 'noet1'", "did you mean 'note1'?"),
    # mixing names
    (_DYM_BASE + "play drums beat\nmaster popp\n",
     "unknown master preset 'popp'", "did you mean 'pop'?"),
])
def test_unknown_name_did_you_mean(src, prefix, hint):
    with pytest.raises(SemanticError) as e:
        analyze(parse(src))
    msg = str(e.value)
    assert prefix in msg and hint in msg, msg
    assert msg.index(prefix) < msg.index(hint)


@pytest.mark.parametrize("src", [
    _DYM_BASE + "pattern p { hit zzzzzz : 1/4 }\nplay drums p\n",
    _DYM_BASE + "play qqqqq beat\n",
    _DYM_BASE + "play drums qqqqq\n",
    _DYM_BASE + "section verse { play drums beat }\nsong { qqqqq }\n",
    _DYM_BASE + "tempo qqqqq\nplay drums beat\n",
])
def test_unknown_name_without_close_match_has_no_hint(src):
    with pytest.raises(SemanticError) as e:
        analyze(parse(src))
    assert "did you mean" not in str(e.value)


@pytest.mark.parametrize("src, hint", [
    ("instrument lead = sine gian 0.5\n", "did you mean 'gain'?"),
    ("instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m tranpose 2\n",
     "did you mean 'transpose'?"),
    ("instrument lead = sine\nhumanize timing 8 ms sead 3\n", "did you mean 'seed'?"),
    ("instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
     "compress treshold -20 on lead\n", "did you mean 'threshold'?"),
])
def test_unknown_option_did_you_mean(src, hint):
    from parser import ParseError
    with pytest.raises(ParseError) as e:
        parse(src)
    assert "unexpected IDENT" in str(e.value) and hint in str(e.value)
