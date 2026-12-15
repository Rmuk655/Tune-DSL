"""Compile-time language features (ARCH-016b/c/d): parameterized patterns,
`if` / `else` and `for` loops. All three are expanded in the front end
(expand.py), so each test file here checks the parser, the semantic errors,
that a file using the feature renders byte-identical to its hand-expanded
version, and C++ / MLIR parity with the python reference."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from typing import Any

import pytest

from ast_nodes import (PatternDecl, PlayStmt, UseStmt, NoteStmt, ChordStmt, IfStmt, Pitch,
                       ForStmt, ListLit, RangeLit, Ident)
from parser import parse, ParseError
from semantic import analyze, SemanticError
from codegen import generate_cpp
from expand import expand
import reference as ref
from test_arrangement_backends import (compile_and_run_cpp, diff_max, requires_gxx,
                                       requires_mlir)
from codegen_mlir import compile_and_run_mlir


def stmts(src) -> list[Any]:
    """Top-level statements, untyped so tests can reach into bodies."""
    return list(parse(src).statements)


def wav_bytes(src, tmp_path, name):
    path = tmp_path / f"{name}.wav"
    ref.write_wav(str(path), ref.render_program(analyze(parse(src))))
    return path.read_bytes()


def assert_same_render(src, expanded, tmp_path):
    assert wav_bytes(src, tmp_path, "feature") == wav_bytes(expanded, tmp_path, "expanded")


def semantic_error(src):
    with pytest.raises(SemanticError) as e:
        analyze(parse(src))
    return str(e.value)


def check_parity(src, tmp_path):
    r = analyze(parse(src))
    py_path = str(tmp_path / "py.wav")
    ref.write_wav(py_path, ref.render_program(r))
    return py_path, r


# ---------------------------------------------------------------- (b)

PARAM = """tempo 100
instrument lead = triangle
instrument bass = saw
pattern riff(root, vel) {
  note root : 1/4 @ vel
  chord [root, G4] : 1/4
  rest : 1/4
}
pattern twice(r, n) { repeat n { use riff(r, 0.5) } }
play lead riff(C4, 0.8)
play bass twice(E3, 2) at bar 2 transpose -2
play lead riff(C4, 0.8) at bar 4
"""

PARAM_EXPANDED = """tempo 100
instrument lead = triangle
instrument bass = saw
pattern riff_c { note C4 : 1/4 @ 0.8  chord [C4, G4] : 1/4  rest : 1/4 }
pattern riff_e { note E3 : 1/4 @ 0.5  chord [E3, G4] : 1/4  rest : 1/4 }
pattern twice { repeat 2 { use riff_e } }
play lead riff_c
play bass twice at bar 2 transpose -2
play lead riff_c at bar 4
"""


def test_parse_parameterized_pattern():
    prog = parse(PARAM)
    pat = prog.statements[3]
    assert isinstance(pat, PatternDecl) and pat.params == ["root", "vel"]
    note = pat.body[0]
    assert isinstance(note, NoteStmt) and note.pitch.is_var and note.pitch.name == "root"
    chord = pat.body[1]
    assert isinstance(chord, ChordStmt) and [p.is_var for p in chord.pitches] == [True, False]
    play = prog.statements[5]
    assert isinstance(play, PlayStmt) and play.pattern == "riff" and len(play.args or []) == 2
    use = stmts(PARAM)[4].body[0].body[0]
    assert isinstance(use, UseStmt) and use.pattern == "riff" and len(use.args or []) == 2


def test_parse_param_errors():
    with pytest.raises(ParseError, match="given more than once"):
        parse("pattern p(a, a) { rest : 1 }\n")
    with pytest.raises(ParseError):
        parse("pattern p(a b) { rest : 1 }\n")


def test_param_instances_are_shared():
    names = [s.name for s in expand(parse(PARAM)).statements if isinstance(s, PatternDecl)]
    assert names == ["riff(C4, 0.8)", "riff(E3, 0.5)", "twice(E3, 2)"]


@pytest.mark.parametrize("src, msg", [
    ("pattern p(x) { note x : 1 }\ninstrument l = sine\nplay l p\n",
     "takes 1 parameter (x), got 0"),
    ("pattern p(x, y) { note x : y }\ninstrument l = sine\nplay l p(C4)\n",
     "takes 2 parameters (x, y), got 1"),
    ("pattern p { note C4 : 1 }\ninstrument l = sine\nplay l p(1)\n",
     "takes no parameters"),
    ("pattern p(x) { note x : 1 }\ninstrument l = sine\nplay l p(1)\n", "'x' is not a pitch"),
    ("pattern p(x) { note C4 : x }\ninstrument l = sine\nplay l p(C4)\n", "'x' is a pitch"),
    ("pattern p { note y : 1 }\ninstrument l = sine\nplay l p\n", "unknown pitch or variable 'y'"),
    ("pattern p(x) { use p(x + 1) }\ninstrument l = sine\nplay l p(1)\n",
     "nested more than 32 deep"),
    ("pattern p(x) { use p(x) }\ninstrument l = sine\nplay l p(1)\n", "cycle"),
    ("pattern p(x) { rest : x }\npattern p { rest : 1 }\ninstrument l = sine\nplay l p\n",
     "redeclared"),
])
def test_param_semantic_errors(src, msg):
    assert msg in semantic_error(src)


def test_param_equivalent_to_hand_expanded(tmp_path):
    assert_same_render(PARAM, PARAM_EXPANDED, tmp_path)


@requires_gxx
def test_param_cpp_parity(tmp_path):
    py_path, r = check_parity(PARAM, tmp_path)
    assert diff_max(py_path, compile_and_run_cpp(generate_cpp(r), tmp_path)) == 0


@requires_mlir
def test_param_mlir_parity(tmp_path):
    py_path, r = check_parity(PARAM, tmp_path)
    mlir_path = str(tmp_path / "mlir.wav")
    compile_and_run_mlir(r, mlir_path)
    assert diff_max(py_path, mlir_path) == 0


# ---------------------------------------------------------------- (c)

COND = """let fills = 1
let key = 2
tempo 110
instrument lead = sine
instrument bass = saw
pattern groove(root, bar) {
  note root : 1/2
  if bar == 4 or bar >= 8 { note G4 : 1/4  note A4 : 1/4 }
  else if root == E3 { rest : 1/2 }
  else { note root : 1/2 @ 0.5 }
}
section v {
  play lead groove(C4, 4)
  if fills { play bass groove(E3, 1) } else { play bass groove(C3, 1) }
}
if key > 1 {
  play lead groove(C4, 2) at bar 3
}
else {
  play lead groove(C4, 8) at bar 3
}
song {
  v
  if not fills { v } else { v transpose 2 }
}
"""

COND_EXPANDED = """let fills = 1
let key = 2
tempo 110
instrument lead = sine
instrument bass = saw
pattern g1 { note C4 : 1/2  note G4 : 1/4  note A4 : 1/4 }
pattern g2 { note E3 : 1/2  rest : 1/2 }
pattern g3 { note C4 : 1/2  note C4 : 1/2 @ 0.5 }
section v {
  play lead g1
  play bass g2
}
play lead g3 at bar 3
song {
  v
  v transpose 2
}
"""


def test_parse_if_else():
    st = stmts(COND)
    pat = st[5]
    cond_if = pat.body[1]
    assert isinstance(cond_if, IfStmt) and getattr(cond_if.cond, "op") == "or"
    assert len(cond_if.then_body) == 2
    else_if = cond_if.else_body[0]
    assert isinstance(else_if, IfStmt) and getattr(else_if.cond, "op") == "=="
    assert isinstance(getattr(else_if.cond, "right"), Pitch) and len(else_if.else_body) == 1
    top = st[7]           # `else` on the line after `}`
    assert isinstance(top, IfStmt) and len(top.else_body) == 1
    section = st[6]
    assert isinstance(section.plays[1], IfStmt)
    song = st[8]
    assert isinstance(song.items[1], IfStmt) and song.items[1].cond.op == "not"


def test_parse_if_keeps_old_names():
    # `if` as a section name in a song, and `or` / `not` as let names, still parse
    st = stmts("let not = 1\nsection if { }\nsong {\n  if\n  if repeat 2\n}\n")
    assert [i.name for i in st[2].items] == ["if", "if"]
    with pytest.raises(ParseError):
        parse("if 1 { tempo 90 } else\n")


@pytest.mark.parametrize("src, msg", [
    ("if x > 1 { tempo 90 }\n", "'x' is not a compile-time constant"),
    ("if C4 { tempo 90 }\n", "not a pitch"),
    ("if C4 > 1 { tempo 90 }\n", "cannot compare a pitch with a number"),
    ("if 1/0 { tempo 90 }\n", "division by zero"),
    ("if 1 { pattern p(x) { rest : x } }\n", "must be declared at top level"),
    ("pattern p(x) { if x { rest : 1 } }\ninstrument l = sine\nplay l p(C4)\n", "not a pitch"),
])
def test_if_semantic_errors(src, msg):
    assert msg in semantic_error(src)


def test_if_equivalent_to_hand_expanded(tmp_path):
    assert_same_render(COND, COND_EXPANDED, tmp_path)


@requires_gxx
def test_if_cpp_parity(tmp_path):
    py_path, r = check_parity(COND, tmp_path)
    assert diff_max(py_path, compile_and_run_cpp(generate_cpp(r), tmp_path)) == 0


@requires_mlir
def test_if_mlir_parity(tmp_path):
    py_path, r = check_parity(COND, tmp_path)
    mlir_path = str(tmp_path / "mlir.wav")
    compile_and_run_mlir(r, mlir_path)
    assert diff_max(py_path, mlir_path) == 0


# ---------------------------------------------------------------- (d)

LOOP = """tempo 120
instrument lead = triangle
instrument bass = saw
pattern arp(notes, steps) {
  for i in 0..steps {
    for n in notes { note n : 1/8 @ 0.5 + i / 8 }
  }
}
pattern walk { for p in [C3, E3, G3, A3] { note p : 1/4 } }
for k in 0..3 {
  play lead arp([C4, E4, G4], 2) at bar 1 + k * 2 transpose k * 2
}
section s { for b in 1..3 { play bass walk at bar b } }
song { for t in [0, 5] { s transpose t } }
"""

LOOP_EXPANDED = """tempo 120
instrument lead = triangle
instrument bass = saw
pattern arp {
  note C4 : 1/8 @ 0.5  note E4 : 1/8 @ 0.5  note G4 : 1/8 @ 0.5
  note C4 : 1/8 @ 0.5 + 1/8  note E4 : 1/8 @ 0.5 + 1/8  note G4 : 1/8 @ 0.5 + 1/8
}
pattern walk { note C3 : 1/4  note E3 : 1/4  note G3 : 1/4  note A3 : 1/4 }
play lead arp at bar 1 transpose 0
play lead arp at bar 3 transpose 2
play lead arp at bar 5 transpose 4
section s { play bass walk at bar 1  play bass walk at bar 2 }
song { s transpose 0  s transpose 5 }
"""


def test_parse_for():
    st = stmts(LOOP)
    outer = st[3].body[0]
    assert isinstance(outer, ForStmt) and outer.var == "i"
    assert isinstance(outer.iterable, RangeLit)
    inner = outer.body[0]
    assert isinstance(inner, ForStmt) and isinstance(inner.iterable, Ident)
    walk = st[4].body[0]
    assert isinstance(walk.iterable, ListLit) and len(walk.iterable.items) == 4
    top = st[5]
    assert isinstance(top, ForStmt) and isinstance(top.body[0], PlayStmt)
    assert isinstance((top.body[0].args or [None])[0], ListLit)
    assert isinstance(st[6].plays[0], ForStmt)
    assert isinstance(st[7].items[0], ForStmt)


def test_parse_for_errors_and_old_names():
    with pytest.raises(ParseError, match="after `in`"):
        parse("for i in 3 { tempo 90 }\n")
    # a section named `for` in a song still parses
    st = stmts("section for { }\nsong { for  for repeat 2 }\n")
    assert [i.name for i in st[1].items] == ["for", "for"]


@pytest.mark.parametrize("src, msg", [
    ("for i in 0..20000 { tempo 90 }\n", "at most 10000"),
    ("for i in 0..1.5 { tempo 90 }\n", "range bounds must be integers"),
    ("for i in x { tempo 90 }\n", "not a list parameter"),
    ("for i in 0..x { tempo 90 }\n", "'x' is not a compile-time constant"),
    ("pattern p { for i in 0..1000 { for j in 0..1000 { rest : 1 } } }\n",
     "more than 200000 statements"),
    ("pattern p { for n in [1, 2] { note n : 1 } }\ninstrument l = sine\nplay l p\n",
     "'n' is not a pitch"),
    ("pattern p { for n in [C4] { rest : n } }\ninstrument l = sine\nplay l p\n",
     "'n' is a pitch"),
])
def test_for_semantic_errors(src, msg):
    assert msg in semantic_error(src)


def test_for_equivalent_to_hand_expanded(tmp_path):
    assert_same_render(LOOP, LOOP_EXPANDED, tmp_path)


@requires_gxx
def test_for_cpp_parity(tmp_path):
    py_path, r = check_parity(LOOP, tmp_path)
    assert diff_max(py_path, compile_and_run_cpp(generate_cpp(r), tmp_path)) == 0


@requires_mlir
def test_for_mlir_parity(tmp_path):
    py_path, r = check_parity(LOOP, tmp_path)
    mlir_path = str(tmp_path / "mlir.wav")
    compile_and_run_mlir(r, mlir_path)
    assert diff_max(py_path, mlir_path) == 0


def test_plain_program_is_not_rewritten():
    prog = parse("instrument l = sine\npattern p { note C4 : 1 }\nplay l p\n")
    assert expand(prog) is prog


# ------------------------------------------------- features combined

def test_hit_takes_a_loop_variable_or_parameter(tmp_path):
    kit = "tempo 100\ninstrument t = kit tune D4\n"
    looped = kit + ("pattern bol(s) { for x in s { hit x : 1/4 } }\n"
                    "pattern p { for s in [dha, tin] { hit [s, ge] : 1/2 } }\n"
                    "play t bol([dha, na, tin])\nplay t p at 1\n")
    plain = kit + ("pattern bol { hit dha : 1/4  hit na : 1/4  hit tin : 1/4 }\n"
                   "pattern p { hit [dha, ge] : 1/2  hit [tin, ge] : 1/2 }\n"
                   "play t bol\nplay t p at 1\n")
    assert_same_render(looped, plain, tmp_path)


@pytest.mark.parametrize("src, msg", [
    ("pattern p(x) { hit x : 1 }\ninstrument t = kit\nplay t p(0.5)\n",
     "'x' is not a kit piece name: it holds 0.5"),
    ("pattern p(x) { hit x : 1 }\ninstrument t = kit\nplay t p(dhaa)\n",
     "unknown kit piece 'dhaa'"),
])
def test_hit_variable_errors(src, msg):
    assert msg in semantic_error(src)


@pytest.mark.parametrize("src, msg", [
    ("else { tempo 90 }\n", "'else' without a matching 'if'"),
    ("pattern p { note C4 : 1\n else { rest : 1 } }\n", "'else' without a matching 'if'"),
    ("section s { play l p }\nsong { s\n else { s } }\n", "'else' without a matching 'if'"),
    ("for i 0..4 { tempo 90 }\n", "expected 'in' after 'for i'"),
    ("section s { for b 1..3 { play l p at bar b } }\n", "expected 'in' after 'for b'"),
    ("let k = 1\nif k = 1 { tempo 90 }\n", "use '==' to compare"),
    ("instrument l = sine\npattern p { rest : 1 }\nplay l p with lowpass 800 with reverb 1 0.3\n",
     "list every effect after one `with`"),
])
def test_new_syntax_parse_errors_name_the_fix(src, msg):
    with pytest.raises(ParseError, match=msg):
        parse(src)


def test_section_named_else_still_works():
    st = stmts("section else { }\nsong { else  else repeat 2 }\n")
    assert [i.name for i in st[1].items] == ["else", "else"]


@pytest.mark.parametrize("src, msg", [
    ("for n in [C4, E4] { pattern z { note n : 1 } }\n",
     "a pattern inside a for loop would be declared once per value"),
    ("for i in 0..2 { let k = 1 }\n", "a let inside a for loop"),
    ("pattern p(x) { use p(x) }\ninstrument l = sine\nplay l p\n",
     "got 0: write p(x) with a value for each"),
    ("pattern r(root, v) { note root : 1 @ v }\ninstrument l = sine\nplay l r(0.5, C4)\n",
     "'root' is not a pitch: it holds 0.5 (in r(0.5, C4), called at line 3)"),
    ("pattern b(n) { for i in 0..n { rest : 1 } }\ninstrument l = sine\nplay l b(C4)\n",
     "a range needs a number (in b(C4), called at line 3)"),
    ("for i in 0..2.5 { tempo 90 }\n", "range bounds must be integers, got 0..2.5"),
    # a declaration in an if/else branch of a loop body is still per value
    ("for i in 0..2 { if i == 0 { pattern z { rest : 1 } } }\n",
     "a pattern inside a for loop would be declared once per value"),
    ("for i in 0..2 { if i == 9 { tempo 90 } else { if i > 0 { section s { } } } }\n",
     "a section inside a for loop"),
    ("for i in 0..2 { if i == 9 { } else { let k = 1 } }\n", "a let inside a for loop"),
    # a semantic error inside a template body also names the call
    ("pattern p(x) { hit x : 1 }\ninstrument t = kit\nplay t p(dhaa)\n",
     "unknown kit piece 'dhaa'"),
    ("pattern p(x) { hit x : 1 }\ninstrument t = kit\nplay t p(dhaa)\n",
     "(in p(dhaa), called at line 3)"),
    ("pattern r(d) {\n  note C4 : d\n}\ninstrument l = sine\nplay l r(1)\nplay l r(0)\n",
     "line 2: note duration must be positive (in r(0), called at line 6)"),
    ("pattern q(c) with lowpass c { note C4 : 1 }\ninstrument l = sine\nplay l q(5)\n",
     "lowpass cutoff must be between"),
    ("pattern q(c) with lowpass c { note C4 : 1 }\ninstrument l = sine\nplay l q(5)\n",
     "(in q(5), called at line 3)"),
    # the innermost call is named
    ("pattern i(x) { hit x : 1 }\npattern o(y) { use i(y) }\ninstrument t = kit\n"
     "play t o(dhaa)\n", "(in i(dhaa), called at line 2)"),
])
def test_compile_time_errors_name_the_fix(src, msg):
    assert msg in semantic_error(src)


def test_template_error_names_the_call_once():
    src = ("pattern i(x) { hit x : 1 }\npattern o(y) { use i(y) }\ninstrument t = kit\n"
           "play t o(dhaa)\n")
    assert semantic_error(src).count("called at line") == 1


def test_plain_pattern_error_names_no_call():
    src = "pattern p { hit dhaa : 1 }\ninstrument t = kit\nplay t p\n"
    assert "called at" not in semantic_error(src)


@pytest.mark.parametrize("src, msg", [
    ("instrument l = sine\npattern p { rest : 1 }\nplay l p with lowpas 800\n",
     "did you mean 'lowpass'?"),
    ("instrument l = sine\neffect revreb 0.3 0.4 on l\n", "did you mean 'reverb'?"),
])
def test_unknown_effect_suggests_a_name(src, msg):
    assert msg in semantic_error(src)


# The features together: parameters in `with` effects inside sections,
# deep nesting, timbre envelopes under scoped effects, tabla in loops and
# blocks that expand to nothing. Each must match the python render exactly.
COMBINED = {
    "for_param_with_section": """tempo 120
instrument lead = supersaw envelope 0.05 0.3
instrument pad = warmpad
pattern arp(notes, cut) with lowpass cut { for n in notes { note n : 1/4 @ 0.6 } }
section s {
  for c in [500, 1500] { play lead arp([C4, E4, G4], c) at (c / 500 - 1) with delay 0.1 0.3 }
  play pad arp([C3, G3], 800) repeat 2 with reverb 0.5 0.3
}
song { s  s transpose 3 }
""",
    "deep_nest": """tempo 132
instrument k = epiano envelope 0.002 0.6
pattern leaf(p, v) { note p : 1/8 @ v }
pattern mid(p, n) {
  for i in 0..n { if i < 2 { use leaf(p, 0.4 + i / 10) }
                  else { repeat 2 { triplet { use leaf(p, 0.3) use leaf(p, 0.35) use leaf(p, 0.4) } } } }
}
pattern top(root) {
  for a in [0, 1] { for b in 0..2 {
    if a == 1 and b == 0 { use mid(root, 3) transpose 7 } else { use mid(root, 2) } } }
}
play k top(C4) with lowpass 2000
play k top(E4) at 6 with highpass 300, distortion 2
""",
    "timbre_envelopes_scoped": """tempo 90
instrument sw = supersaw envelope 0.3 1.2 gain 0.4
instrument wp = warmpad envelope 0.0 0.0
instrument sb = subbass envelope 0.5 0.01
instrument ep = epiano envelope 2.0 2.0
pattern p with tremolo 5 0.5 { note A3 : 1/4  rest : 1/4  note C4 : 2 }
play sw p with lowpass 600
play wp p at 1 with reverb 1.5 0.5
play sb p at 2 transpose -24 with distortion 4, lowpass 200
play ep p at 3 with delay 0.25 0.6
""",
    "tabla_loops": """tempo 100
instrument t = kit tune C4 gain 0.9
pattern b(n, v) { for i in 0..n { if i == 0 { hit dha : 1/4 @ v } else { hit [tin, ge] : 1/4 @ v * 0.8 } } }
pattern tihai { for r in 0..3 { for s in [dha, tin, na] { hit s : 1/4 } } }
play t b(4, 0.9) repeat 2 with reverb 0.6 0.3
play t tihai at 2 with lowpass 1500
for k in 1..3 { play t b(k, 0.3 * k) at 4 + k }
""",
    "empty_blocks": """tempo 120
let on = 0
instrument a = sine
pattern maybe(x) { if x > 0 { note C4 : 1 } }
pattern none { for i in 0..0 { note C4 : 1 } }
pattern real { note E4 : 1 }
play a maybe(0) with reverb 0.5 0.3
play a none at 1 with lowpass 500
play a real at 2
if on { play a real }
section e { if on { play a real } }
section f { play a maybe(1) with delay 0.2 0.3 }
song { e  f  e  f }
""",
}


@requires_gxx
@pytest.mark.parametrize("name", sorted(COMBINED))
def test_combined_cpp_parity(tmp_path, name):
    py_path, r = check_parity(COMBINED[name], tmp_path)
    assert diff_max(py_path, compile_and_run_cpp(generate_cpp(r), tmp_path)) == 0


@requires_mlir
@pytest.mark.parametrize("name", sorted(COMBINED))
def test_combined_mlir_parity(tmp_path, name):
    py_path, r = check_parity(COMBINED[name], tmp_path)
    mlir_path = str(tmp_path / "mlir.wav")
    compile_and_run_mlir(r, mlir_path)
    assert diff_max(py_path, mlir_path) == 0
