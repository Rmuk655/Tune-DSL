"""Effects scoped to one play or one pattern (`play ... with`, `pattern ... with`):
parser, semantic checks, the audible effect on that segment only, and
parity of the C++ (0 LSB) and MLIR (0 LSB) backends with the Python one."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from typing import Any, List

import numpy as np
import pytest

from parser import parse, ParseError
from semantic import analyze, SemanticError
from ast_nodes import EffectStmt, Num
import reference as ref
import sf2_render
from test_cpp_v2_parity import assert_parity, requires_gxx
from test_mlir_v2_parity import mlir_vs_python, requires_mlir

BASE = """tempo 120
instrument lead = saw
instrument pad = triangle
pattern a { note C4 : 1  note E4 : 1 }
pattern b { note G4 : 2 }
"""


def stmts(src) -> List[Any]:
    return list(parse(src).statements)


# -- parser --

def test_parse_play_with_effects():
    play = stmts(BASE + "play lead a at 2 transpose 1 @ 0.5 with reverb 0.5 0.3, lowpass 900\n")[-1]
    assert play.at is not None and play.transpose is not None and play.vel is not None
    assert [(e.name, len(e.args)) for e in play.effects] == [("reverb", 2), ("lowpass", 1)]
    assert isinstance(play.effects[0], EffectStmt) and isinstance(play.effects[1].args[0], Num)


def test_parse_pattern_with_effects():
    pat = stmts("pattern p with delay 0.1 0.2 { note C4 : 1 }\n")[0]
    assert pat.name == "p" and len(pat.body) == 1
    assert [(e.name, len(e.args)) for e in pat.effects] == [("delay", 2)]


def test_parse_with_in_one_line_section():
    sec = stmts(BASE + "section s { play lead a with lowpass 500  play pad b }\n")[-1]
    assert [len(p.effects) for p in sec.plays] == [1, 0]


def test_plain_play_and_pattern_have_no_effects():
    prog = stmts(BASE + "play lead a\n")
    assert prog[-1].effects == []
    assert prog[-2].effects == []


@pytest.mark.parametrize("src", [
    "play lead a with\n",
    "play lead a with 3\n",
    "play lead a with lowpass 500,\n",
    "pattern q with { note C4 : 1 }\n",
])
def test_parse_errors(src):
    with pytest.raises(ParseError):
        parse(BASE + src)


@pytest.mark.parametrize("src, msg", [
    ("play lead a with reverb 0.5 -0.3\n",
     r"bare '-' between effect arguments; parenthesize: \(0.5 - 0.3\) for one "
     r"argument, or \(-0.3\) for a negative argument"),
    ("play lead a with lowpass 500 + 100\n", r"parenthesize: \(500 \+ 100\)"),
    ("play lead a with delay 0.1 -2 at 2\n", r"\(-2\) for a negative argument"),
    ("pattern q with tremolo 5 0.5 - 0.1 { note C4 : 1 }\n", r"\(0.5 - 0.1\)"),
    ("effect delay 0.3 -0.5\n", r"\(-0.5\) for a negative argument"),
    ("effect lowpass 500 + 100 on lead\n", r"\(500 \+ 100\)"),
    ("bus fx = reverb 1 0.5 -0.1\n", r"\(-0.1\) for a negative argument"),
])
def test_bare_plus_minus_between_effect_arguments_is_an_error(src, msg):
    with pytest.raises(ParseError, match=msg):
        parse(BASE + src)


@pytest.mark.parametrize("src, effect", [
    ("play lead a with reverb 0.5 (0.6 - 0.3)\n", ("reverb", [0.5, 0.3])),
    ("play lead a with delay 0.3 (-0.5) at 2\n", ("delay", [0.3, -0.5])),
    ("play lead a with lowpass 2 * 300 / 2\n", ("lowpass", [300.0])),
    ("play lead a with tremolo 4 (0.5 + 0.25), lowpass 900\n", ("tremolo", [4.0, 0.75])),
])
def test_parenthesized_effect_arguments_are_one_argument(src, effect):
    r = analyze(parse(BASE + src))
    assert r.tracks is not None
    name, vals = r.tracks[0].effects[0]
    assert name == effect[0] and vals == pytest.approx(effect[1])


def test_leading_minus_starts_an_argument():
    play = stmts(BASE + "play lead a with delay -0.25 0.3\n")[-1]
    assert len(play.effects[0].args) == 2


@pytest.mark.parametrize("tail, got", [
    ("with at 2", "play option 'at'"), ("with transpose 1", "play option 'transpose'"),
    ("with repeat 2", "play option 'repeat'"), ("with @ 0.5", "play option '@'"),
    ("with lowpass 900, at 2", "play option 'at'"),
])
def test_option_word_after_with_names_the_effects(tail, got):
    with pytest.raises(ParseError, match=r"expected an effect name after 'with' \(one of "
                       r"delay, distortion, highpass, lowpass, reverb, tremolo\), got " + got):
        parse(BASE + "play lead a " + tail + "\n")


# -- semantic --

def test_track_effects_resolved_in_order():
    r = analyze(parse(BASE.replace("pattern b {", "pattern b with highpass 300 {")
                      + "let m = 0.25\n"
                      + "play lead a\nplay pad b with reverb 0.4 m, distortion 2\n"))
    assert r.tracks is not None and r.features is not None and r.instrument_info is not None
    assert r.tracks[0].effects == []
    assert r.tracks[1].effects == [("highpass", [300.0]), ("reverb", [0.4, 0.25]),
                                   ("distortion", [2.0])]
    assert {"track_effects", "reverb"} <= r.features
    assert r.instrument_info["pad"].effects == [] and r.effects == []


@pytest.mark.parametrize("src, msg", [
    ("play lead a with chorus 1\n", "unknown effect 'chorus'"),
    ("play lead a with lowpass 1 2\n", r"expects 1 argument\(s\), got 2"),
    ("play lead a with reverb 0.5 2\n", "reverb mix must be between 0 and 1"),
    ("play lead a with lowpass 5\n", "lowpass cutoff must be between"),
    ("play lead a with delay 0.1\n", r"expects 2 argument\(s\), got 1"),
    ("pattern q with tremolo 0 0.5 { note C4 : 1 }\n", "tremolo rate"),
    ("section s { play lead a with distortion 0 }\n", "distortion drive"),
])
def test_semantic_errors(src, msg):
    with pytest.raises(SemanticError, match=msg):
        analyze(parse(BASE + src))


# -- audible effect: only the scoped segment changes --

def test_scoped_effect_changes_only_its_segment():
    tail = "play lead a\nplay lead b at 2{}\n"
    plain = analyze(parse(BASE + tail.format("")))
    fx = analyze(parse(BASE + tail.format(" with lowpass 400")))
    # the unscoped play renders bit for bit the same
    assert np.array_equal(ref.render_track_stem(plain, 0), ref.render_track_stem(fx, 0))
    dry, wet = ref.render_track_stem(plain, 1), ref.render_track_stem(fx, 1)
    assert np.array_equal(wet, ref.apply_lowpass(dry.copy(), 400.0))
    start = int(round(1.0 * ref.SAMPLE_RATE))       # beat 2 at 120 bpm
    assert not np.any(wet[:start]) and not np.allclose(wet[start:], dry[start:])
    # the low-pass takes energy out of the saw's harmonics
    assert np.sum(wet ** 2) < np.sum(dry ** 2)
    # in the mix, the first segment is unchanged up to the final normalize gain
    mp, mf = ref.render_program(plain), ref.render_program(fx)
    seg_p, seg_f = mp[:start].astype(np.float64), mf[:start].astype(np.float64)
    k = np.max(np.abs(seg_f)) / np.max(np.abs(seg_p))
    assert np.allclose(seg_f, seg_p * k, atol=1e-6)
    assert not np.allclose(mf[start:], mp[start:] * k, atol=1e-3)


def test_scoped_effect_runs_after_instrument_effects():
    r = analyze(parse(BASE + "effect distortion 4 on lead\nplay lead a with lowpass 700\n"))
    plain = analyze(parse(BASE + "effect distortion 4 on lead\nplay lead a\n"))
    expect = ref.apply_lowpass(ref.render_track_stem(plain, 0).copy(), 700.0)
    assert np.array_equal(ref.render_track_stem(r, 0), expect)


def test_play_scope_equals_instrument_scope_when_alone():
    on = analyze(parse(BASE + "effect reverb 0.3 0.4 on lead\nplay lead a\n"))
    scoped = analyze(parse(BASE + "play lead a with reverb 0.3 0.4\n"))
    assert np.array_equal(ref.render_program(on), ref.render_program(scoped))


try:
    import tinysoundfont  # noqa: F401
    HAVE_TSF = True
except ImportError:
    HAVE_TSF = False


@pytest.mark.skipif(not HAVE_TSF or sf2_render.find_default_soundfont() is None,
                    reason="tinysoundfont or a default soundfont not installed")
def test_sf2_renderer_gives_a_scoped_play_its_own_stem():
    render_sf2 = sf2_render.render_sf2
    on = analyze(parse(BASE + "effect lowpass 600 on lead\nplay lead a\nplay pad b\n"))
    scoped = analyze(parse(BASE + "play lead a with lowpass 600\nplay pad b\n"))
    plain = analyze(parse(BASE + "play lead a\nplay pad b\n"))
    assert np.array_equal(render_sf2(on), render_sf2(scoped))
    assert not np.array_equal(render_sf2(plain), render_sf2(scoped))


# -- backend parity --

PROGRAMS = {
    "play_mono": BASE + "play lead a with reverb 0.4 0.3, lowpass 1200\nplay pad b at 2\n",
    "pattern_scope": BASE.replace("pattern b {", "pattern b with delay 0.12 0.4 {")
    + "play lead a\nplay pad b at 1\nplay pad b at 3 with tremolo 6 0.5\n",
    "stereo_mixed": BASE.replace("instrument pad = triangle",
                                 "instrument pad = triangle pan 0.4")
    + "effect highpass 120 on pad\neffect distortion 2\n"
    + "play lead a with distortion 3\nplay pad b with reverb 0.3 0.5\nplay pad a at 2\n",
    "section_song": BASE + "section v { play lead a with highpass 500  play pad b }\n"
    + "song { v  v }\n",
    # compile-time features (expand.py) feeding scoped effects
    "param_with": BASE + "pattern riff(root, cut) with lowpass cut { note root : 1/2 }\n"
    + "play lead riff(C4, 700)\nplay lead riff(E4, 1500) at 1 with delay 0.1 0.3\n"
    + "play pad riff(G3, 900) at 2 transpose 2 with reverb 0.3 0.4\n",
    "loop_if_with": BASE + "let wet = 1\n"
    + "for c in [600, 1200, 2400] { play lead a at (c / 600) with lowpass c }\n"
    + "if wet > 0 { play pad b with reverb 0.4 0.3 } else { play pad b }\n",
    "with_first": BASE + "play lead a with lowpass 900 at 1 @ 0.6 repeat 2\n",
    # `use` of a `with` pattern: its notes get a track of their own
    "use_nested": BASE + "pattern z with delay 0.1 0.3 { note G4 : 1/2  rest : 1/2 }\n"
    + "pattern q with lowpass 700 { note C4 : 1  use z  note D4 : 1/2 }\n"
    + "pattern r { note E4 : 1  use q  use z  note F4 : 1 }\n"
    + "humanize timing 6 ms velocity 0.1 seed 3\n"
    + "play lead r with reverb 0.3 0.4\nplay pad b at 1\nplay pad r at 2 repeat 2\n",
    "use_loop_if": BASE + "let wet = 1\n"
    + "pattern q with lowpass 800 { note C4 : 1/2  note E4 : 1/2 }\n"
    + "pattern r { for i in 0..2 { use q transpose i } "
    + "if wet > 0 { use q } else { note E4 : 1 } note G4 : 1 }\n"
    + "play lead r\nplay pad b at 1 with tremolo 5 0.4\n",
    "use_param": BASE + "pattern riff(root, cut) with lowpass cut { note root : 1/2 }\n"
    + "pattern r { use riff(C4, 700)  note E4 : 1  use riff(G4, 1500)  use riff(C4, 700) }\n"
    + "play lead r repeat 2 @ 0.8\nplay pad r at 1 transpose -12\n",
}


@requires_gxx
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_cpp_parity(tmp_path, name):
    assert_parity(analyze(parse(PROGRAMS[name])), tmp_path)


@requires_mlir
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_mlir_parity(tmp_path, name):
    _, diff = mlir_vs_python(tmp_path, PROGRAMS[name])
    assert diff == 0


# -- `with` among the other play options --

@pytest.mark.parametrize("tail", [
    "at 2 transpose 1 @ 0.5 repeat 2 with lowpass 900",
    "with lowpass 900 at 2 transpose 1 @ 0.5 repeat 2",
    "at 2 with lowpass 900 repeat 2 transpose 1 @ 0.5",
    "@ 0.5 with lowpass 900 transpose 1 at 2 repeat 2",
])
def test_with_may_come_before_other_options(tail):
    r = analyze(parse(BASE + "play lead a " + tail + "\n"))
    assert r.tracks is not None
    t = r.tracks[0]
    assert t.effects == [("lowpass", [900.0])]
    assert (t.start_beat, t.transpose) == (2.0, 1)
    assert len([e for e in t.events if e.freq_hz is not None]) == 4   # repeat 2


def test_with_before_options_in_one_line_section():
    sec = stmts(BASE + "section s { play lead a with lowpass 500 at 1  play pad b }\n")[-1]
    assert [len(p.effects) for p in sec.plays] == [1, 0]
    assert sec.plays[0].at is not None


def test_with_given_twice_is_an_error():
    with pytest.raises(ParseError, match="'with' given more than once"):
        parse(BASE + "play lead a with lowpass 500 at 1 with reverb 0.4 0.3\n")


# -- `use` of a pattern with scoped effects: a track of its own --

def _shape(r):
    assert r.tracks is not None
    return [(t.index, t.pattern, t.effects,
             [(e.start_beat, e.midi_note) for e in t.events if e.freq_hz is not None])
            for t in r.tracks]


def test_use_of_scoped_pattern_gets_its_own_track():
    r = analyze(parse(PROGRAMS["use_nested"]))
    assert r.tracks is not None
    lp, dl, rv = ("lowpass", [700.0]), ("delay", [0.1, 0.3]), ("reverb", [0.3, 0.4])
    # play tracks keep indices 0..2; parts follow, per play, in first-use order
    assert [(t.index, t.pattern, t.effects) for t in r.tracks] == [
        (0, "r", [rv]), (1, "b", []), (2, "r", []),
        (3, "q", [lp, rv]), (4, "z", [dl, lp, rv]), (5, "z", [dl, rv]),
        (6, "q", [lp]), (7, "z", [dl, lp]), (8, "z", [dl]),
    ]
    # the legacy per-pattern view still lists every note of r in order
    assert [e.start_beat for e in r.note_events["r"] if e.freq_hz is not None] == \
        [0.0, 1.0, 2.0, 3.0, 3.5, 4.5]


@pytest.mark.parametrize("src", [
    "pattern q with lowpass 500 { note C4 : 1 }\npattern r { use q }\nplay lead r\n",
    "pattern q(c) with lowpass c { note C4 : 1 }\npattern r { use q(500) }\nplay lead r\n",
    "pattern q with lowpass 500 { note C4 : 1 }\n"
    "pattern r { for i in 0..2 { use q } }\nplay lead r\n",
])
def test_use_of_scoped_pattern_renders_like_playing_it(src):
    """A pattern that only uses a `with` pattern renders bit for bit like
    plays of it: the outer track is silent and adds exact zeros."""
    r = analyze(parse(BASE + src))
    assert r.tracks is not None and len(r.tracks) == 2
    assert r.tracks[0].events == [] and r.tracks[0].effects == []
    uses = len(r.tracks[1].events)         # one part, all uses of q in time order
    q = "q(500)" if "q(c)" in src else "q"
    direct = BASE + src.split("pattern r")[0] + f"play lead {q} repeat {uses}\n"
    assert np.array_equal(ref.render_program(r), ref.render_program(analyze(parse(direct))))


def test_use_split_equals_hand_split():
    used = analyze(parse(BASE + "pattern q with lowpass 600 { note G4 : 1 }\n"
                         "pattern r { note C4 : 1  use q  note E4 : 1 }\nplay lead r\n"))
    hand = analyze(parse(BASE + "pattern q with lowpass 600 { note G4 : 1 }\n"
                         "pattern r { note C4 : 1  rest : 1  note E4 : 1 }\n"
                         "play lead r\nplay lead q at 1\n"))
    assert _shape(used) == _shape(hand)
    assert np.array_equal(ref.render_program(used), ref.render_program(hand))


def test_programs_without_scoped_use_keep_their_tracks():
    r = analyze(parse(BASE + "pattern r { use a  use b }\nplay lead r\nplay pad a\n"))
    assert r.tracks is not None
    assert [(t.index, t.pattern) for t in r.tracks] == [(0, "r"), (1, "a")]


@pytest.mark.parametrize("body, msg", [
    ("note C4 : 1 ~  use q", "cannot continue into pattern 'q'"),
    ("use t  note C4 : 1", "cannot continue out of it"),
])
def test_tie_cannot_cross_into_or_out_of_a_scoped_use(body, msg):
    src = (BASE + "pattern q with lowpass 500 { note C4 : 1 }\n"
           "pattern t with lowpass 500 { note C4 : 1 ~ }\n"
           f"pattern r {{ {body} }}\nplay lead r\n")
    with pytest.raises(SemanticError, match=msg):
        analyze(parse(src))


# -- compile-time features (parameters, for, if) and scoped effects --

def test_parameter_as_effect_argument():
    r = analyze(parse(PROGRAMS["param_with"]))
    assert r.tracks is not None
    assert [(t.pattern, t.effects) for t in r.tracks] == [
        ("riff(C4, 700)", [("lowpass", [700.0])]),
        ("riff(E4, 1500)", [("lowpass", [1500.0]), ("delay", [0.1, 0.3])]),
        ("riff(G3, 900)", [("lowpass", [900.0]), ("reverb", [0.3, 0.4])]),
    ]


def test_loop_variable_and_if_branch_effects():
    r = analyze(parse(PROGRAMS["loop_if_with"]))
    assert r.tracks is not None
    assert [(t.start_beat, t.effects) for t in r.tracks] == [
        (1.0, [("lowpass", [600.0])]), (2.0, [("lowpass", [1200.0])]),
        (4.0, [("lowpass", [2400.0])]), (0.0, [("reverb", [0.4, 0.3])]),
    ]


def test_loop_variable_effects_in_a_section():
    r = analyze(parse(BASE + "section s { for c in [500, 1000] { play lead a with lowpass c } }\n"
                      + "song { s }\n"))
    assert r.tracks is not None
    assert [t.effects for t in r.tracks] == [[("lowpass", [500.0])], [("lowpass", [1000.0])]]


def test_effect_argument_from_a_variable_is_checked():
    # a loop variable in an effect argument is range-checked like a literal
    with pytest.raises(SemanticError, match="lowpass cutoff must be between"):
        analyze(parse(BASE + "for c in [5] { play lead a with lowpass c }\n"))
    with pytest.raises(SemanticError, match="is a pitch"):
        analyze(parse(BASE + "pattern q(c) with lowpass c { note C4 : 1 }\nplay lead q(C4)\n"))


def test_param_effects_equal_hand_written_effects():
    hand = BASE + ("pattern r1 with lowpass 700 { note C4 : 1/2 }\n"
                   "pattern r2 with lowpass 1500 { note E4 : 1/2 }\n"
                   "pattern r3 with lowpass 900 { note G3 : 1/2 }\n"
                   "play lead r1\nplay lead r2 at 1 with delay 0.1 0.3\n"
                   "play pad r3 at 2 transpose 2 with reverb 0.3 0.4\n")
    a = ref.render_program(analyze(parse(PROGRAMS["param_with"])))
    b = ref.render_program(analyze(parse(hand)))
    assert np.array_equal(a, b)


# -- MIDI export: scoped effects are not exported --

def test_midi_export_ignores_scoped_effects(tmp_path):
    from midi_export import export_midi
    plain = BASE + "pattern p { note G4 : 1 }\nplay lead a at 1 @ 0.5\nplay pad p\n"
    scoped = (BASE + "pattern p with delay 0.1 0.3 { note G4 : 1 }\n"
              "play lead a with lowpass 800, reverb 0.4 0.3 at 1 @ 0.5\nplay pad p\n")
    paths = []
    for name, src in (("plain", plain), ("scoped", scoped)):
        path = str(tmp_path / f"{name}.mid")
        export_midi(analyze(parse(src)), path)
        paths.append(path)
    with open(paths[0], "rb") as f0, open(paths[1], "rb") as f1:
        assert f0.read() == f1.read()


# -- `use` of a `with` pattern (split track) in the MIDI and SoundFont paths --

SPLIT_USED = BASE + ("pattern q with lowpass 600 { note G4 : 1  note A4 : 1 }\n"
                     "pattern r { note C4 : 1  use q  note E4 : 1 }\n"
                     "play lead r\nplay pad b at 1\n")
# the same notes written by hand: q played on its own track where r used it
SPLIT_HAND = BASE + ("pattern q with lowpass 600 { note G4 : 1  note A4 : 1 }\n"
                     "pattern r { note C4 : 1  rest : 2  note E4 : 1 }\n"
                     "play lead r\nplay pad b at 1\nplay lead q at 1\n")


def _midi_note_ons(path):
    """Note-on (velocity > 0) keys of each MTrk chunk of a Format 1 SMF."""
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"MThd"
    n_tracks = int.from_bytes(data[10:12], "big")
    pos, tracks = 14, []
    for _ in range(n_tracks):
        assert data[pos:pos + 4] == b"MTrk"
        end = pos + 8 + int.from_bytes(data[pos + 4:pos + 8], "big")
        i, keys, status = pos + 8, [], 0
        while i < end:
            while data[i] & 0x80:            # delta time (variable length)
                i += 1
            i += 1
            if data[i] == 0xFF:              # meta event
                i += 2
                length = 0
                while data[i] & 0x80:
                    length = (length << 7) | (data[i] & 0x7F)
                    i += 1
                length = (length << 7) | data[i]
                i += 1 + length
                continue
            if data[i] & 0x80:
                status = data[i]
                i += 1
            kind = status & 0xF0
            if kind == 0x90 and data[i + 1] > 0:
                keys.append(data[i])
            i += 1 if kind in (0xC0, 0xD0) else 2
        tracks.append(keys)
        pos = end
    return tracks


def test_midi_export_of_scoped_use(tmp_path):
    from midi_export import export_midi
    r = analyze(parse(SPLIT_USED))
    assert r.tracks is not None
    assert [(t.instrument, t.pattern) for t in r.tracks] == [
        ("lead", "r"), ("pad", "b"), ("lead", "q")]
    used, hand = str(tmp_path / "used.mid"), str(tmp_path / "hand.mid")
    export_midi(r, used)
    export_midi(analyze(parse(SPLIT_HAND)), hand)
    # three MTrk chunks: r keeps C4 and E4, b its G4, the part q G4 and A4
    assert _midi_note_ons(used) == [[60, 64], [67], [67, 69]]
    with open(used, "rb") as f0, open(hand, "rb") as f1:
        assert f0.read() == f1.read()


@pytest.mark.skipif(not HAVE_TSF or sf2_render.find_default_soundfont() is None,
                    reason="tinysoundfont or a default soundfont not installed")
def test_sf2_render_of_scoped_use():
    used = sf2_render.render_sf2(analyze(parse(SPLIT_USED)))
    hand = sf2_render.render_sf2(analyze(parse(SPLIT_HAND)))
    assert used.ndim == 2 and used.shape[1] == 2 and np.any(used)
    assert np.array_equal(used, hand)
    # the part's low-pass is applied: without it the render differs
    dry = sf2_render.render_sf2(analyze(parse(SPLIT_HAND.replace(" with lowpass 600", ""))))
    assert not np.array_equal(used, dry)
