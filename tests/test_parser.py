import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from typing import Type, TypeVar

import pytest
from parser import parse, ParseError
from ast_nodes import (
    Program, TempoStmt, InstrumentDecl, LetStmt, PatternDecl, PlayStmt,
    NoteStmt, ChordStmt, RestStmt, RepeatStmt, EffectStmt,
    Num, Ident, Pitch, BinOp, UnaryOp,
)

T = TypeVar("T")


def _is(node, cls: Type[T]) -> T:
    """node, checked to be a cls (the AST types child nodes as object)."""
    assert isinstance(node, cls)
    return node


def test_tempo_stmt():
    prog = parse("tempo 120\n")
    assert len(prog.statements) == 1
    stmt = prog.statements[0]
    assert isinstance(stmt, TempoStmt)
    assert isinstance(stmt.bpm, Num)
    assert stmt.bpm.value == 120


def test_instrument_decl():
    prog = parse("instrument lead = sine\n")
    stmt = prog.statements[0]
    assert isinstance(stmt, InstrumentDecl)
    assert stmt.name == "lead"
    assert stmt.waveform == "sine"


def test_let_with_fraction_expr():
    prog = parse("let x = 1/4 + 1/8\n")
    stmt = prog.statements[0]
    assert isinstance(stmt, LetStmt)
    assert stmt.name == "x"
    # top level should be a '+' BinOp of two '/' BinOps
    assert isinstance(stmt.expr, BinOp)
    assert stmt.expr.op == "+"
    assert isinstance(stmt.expr.left, BinOp) and stmt.expr.left.op == "/"
    assert isinstance(stmt.expr.right, BinOp) and stmt.expr.right.op == "/"
    assert _is(stmt.expr.left.left, Num).value == 1
    assert _is(stmt.expr.left.right, Num).value == 4
    assert _is(stmt.expr.right.left, Num).value == 1
    assert _is(stmt.expr.right.right, Num).value == 8


def test_operator_precedence_mul_over_add():
    # 2 + 3 * 4  ->  2 + (3*4), not (2+3)*4
    prog = parse("let x = 2 + 3 * 4\n")
    expr = _is(prog.statements[0], LetStmt).expr
    assert isinstance(expr, BinOp) and expr.op == "+"
    assert _is(expr.left, Num).value == 2
    assert isinstance(expr.right, BinOp) and expr.right.op == "*"
    assert _is(expr.right.left, Num).value == 3
    assert _is(expr.right.right, Num).value == 4


def test_unary_minus():
    prog = parse("let x = -3\n")
    expr = _is(prog.statements[0], LetStmt).expr
    assert isinstance(expr, UnaryOp)
    assert expr.op == "-"
    assert _is(expr.operand, Num).value == 3


def test_ident_in_expr():
    prog = parse("let x = freq * 2\n")
    expr = _is(prog.statements[0], LetStmt).expr
    assert isinstance(expr, BinOp) and expr.op == "*"
    assert isinstance(expr.left, Ident) and expr.left.name == "freq"
    assert _is(expr.right, Num).value == 2


def test_note_stmt():
    prog = parse("pattern m {\n  note C4 : 1/4\n}\n")
    pat = prog.statements[0]
    assert isinstance(pat, PatternDecl)
    assert pat.name == "m"
    assert len(pat.body) == 1
    note = pat.body[0]
    assert isinstance(note, NoteStmt)
    assert note.pitch.name == "C4"
    assert _is(note.duration, BinOp).op == "/"


def test_chord_stmt():
    prog = parse("pattern m {\n  chord [C4, E4, G4] : 1/2\n}\n")
    chord = _is(prog.statements[0], PatternDecl).body[0]
    assert isinstance(chord, ChordStmt)
    assert [p.name for p in chord.pitches] == ["C4", "E4", "G4"]
    assert isinstance(chord.duration, BinOp)
    assert _is(chord.duration.left, Num).value == 1
    assert _is(chord.duration.right, Num).value == 2


def test_rest_stmt():
    prog = parse("pattern m {\n  rest : 1/8\n}\n")
    rest = _is(prog.statements[0], PatternDecl).body[0]
    assert isinstance(rest, RestStmt)
    assert _is(_is(rest.duration, BinOp).right, Num).value == 8


def test_repeat_nested_body():
    src = "pattern m {\n  repeat 4 {\n    note C4 : 1/4\n    rest : 1/8\n  }\n}\n"
    prog = parse(src)
    pat = _is(prog.statements[0], PatternDecl)
    rep = pat.body[0]
    assert isinstance(rep, RepeatStmt)
    assert _is(rep.count, Num).value == 4
    assert len(rep.body) == 2
    assert isinstance(rep.body[0], NoteStmt)
    assert isinstance(rep.body[1], RestStmt)


def test_play_stmt():
    prog = parse("play lead melody\n")
    stmt = prog.statements[0]
    assert isinstance(stmt, PlayStmt)
    assert stmt.instrument == "lead"
    assert stmt.pattern == "melody"


def test_full_program_end_to_end():
    src = (
        "tempo 120\n"
        "instrument lead = sine\n"
        "pattern melody {\n"
        "  note C4 : 1/4\n"
        "  note E4 : 1/4\n"
        "  chord [C4, E4, G4] : 1/2\n"
        "  rest : 1/4\n"
        "  repeat 2 {\n"
        "    note G4 : 1/8\n"
        "  }\n"
        "}\n"
        "play lead melody\n"
    )
    prog = parse(src)
    kinds = [type(s).__name__ for s in prog.statements]
    assert kinds == ["TempoStmt", "InstrumentDecl", "PatternDecl", "PlayStmt"]
    pat = _is(prog.statements[2], PatternDecl)
    assert len(pat.body) == 5  # note, note, chord, rest, repeat
    assert isinstance(pat.body[4], RepeatStmt)


def test_blank_lines_between_statements_ignored():
    src = "tempo 120\n\n\ninstrument lead = sine\n\n"
    prog = parse(src)
    assert len(prog.statements) == 2


def test_comments_ignored_by_parser():
    src = "tempo 120 # bpm\nplay lead melody # go\n"
    prog = parse(src)
    assert len(prog.statements) == 2


def test_missing_newline_between_stmts_raises():
    with pytest.raises(ParseError):
        parse("tempo 120 instrument lead = sine\n")


def test_unclosed_brace_raises():
    with pytest.raises(ParseError):
        parse("pattern m {\n  note C4 : 1/4\n")


def test_unknown_top_level_token_raises():
    with pytest.raises(ParseError):
        parse("note C4 : 1/4\n")  # 'note' only valid inside a pattern


def test_parens_override_precedence():
    # (2 + 3) * 4  ->  (2+3)*4, not 2 + (3*4)
    prog = parse("let x = (2 + 3) * 4\n")
    expr = _is(prog.statements[0], LetStmt).expr
    assert isinstance(expr, BinOp) and expr.op == "*"
    assert isinstance(expr.left, BinOp) and expr.left.op == "+"
    assert _is(expr.left.left, Num).value == 2
    assert _is(expr.left.right, Num).value == 3
    assert _is(expr.right, Num).value == 4


def test_parens_in_duration_expr():
    prog = parse("pattern m {\n  note C4 : (1 + 1) / 8\n}\n")
    note = _is(_is(prog.statements[0], PatternDecl).body[0], NoteStmt)
    assert isinstance(note.duration, BinOp)
    assert note.duration.op == "/"
    assert _is(note.duration.left, BinOp).op == "+"
    assert _is(note.duration.right, Num).value == 8


def test_nested_parens():
    prog = parse("let x = ((1 + 2) * (3 + 4))\n")
    expr = _is(prog.statements[0], LetStmt).expr
    assert isinstance(expr, BinOp) and expr.op == "*"
    assert isinstance(expr.left, BinOp) and isinstance(expr.right, BinOp)
    assert expr.left.op == "+" and _is(expr.left.left, Num).value == 1 \
        and _is(expr.left.right, Num).value == 2
    assert expr.right.op == "+" and _is(expr.right.left, Num).value == 3 \
        and _is(expr.right.right, Num).value == 4


def test_unclosed_paren_raises():
    with pytest.raises(ParseError):
        parse("let x = (1 + 2\n")


def test_empty_parens_raises():
    with pytest.raises(ParseError):
        parse("let x = ()\n")


def test_single_line_pattern_body():
    prog = parse("pattern m { note C4 : 1/4 }\n")
    pat = _is(prog.statements[0], PatternDecl)
    assert len(pat.body) == 1
    assert isinstance(pat.body[0], NoteStmt)


def test_note_with_velocity():
    prog = parse("pattern m {\n  note C4 : 1/4 @ 0.7\n}\n")
    note = _is(_is(prog.statements[0], PatternDecl).body[0], NoteStmt)
    assert note.velocity is not None
    assert _is(note.velocity, Num).value == 0.7


def test_note_without_velocity_defaults_to_none():
    prog = parse("pattern m {\n  note C4 : 1/4\n}\n")
    note = _is(_is(prog.statements[0], PatternDecl).body[0], NoteStmt)
    assert note.velocity is None


def test_chord_with_velocity():
    prog = parse("pattern m {\n  chord [C4, E4] : 1/2 @ 0.5\n}\n")
    chord = _is(_is(prog.statements[0], PatternDecl).body[0], ChordStmt)
    assert _is(chord.velocity, Num).value == 0.5


def test_effect_stmt_one_arg():
    prog = parse("effect lowpass 800\n")
    stmt = prog.statements[0]
    assert isinstance(stmt, EffectStmt)
    assert stmt.name == "lowpass"
    assert len(stmt.args) == 1
    assert _is(stmt.args[0], Num).value == 800


def test_effect_stmt_two_args():
    prog = parse("effect delay 0.25 0.4\n")
    stmt = _is(prog.statements[0], EffectStmt)
    assert stmt.name == "delay"
    assert len(stmt.args) == 2


def test_trailing_stmt_without_final_newline():
    # file with no trailing newline should still parse (EOF ends stmt)
    prog = parse("tempo 120")
    assert len(prog.statements) == 1

@pytest.mark.parametrize("src", [
    "tempo " + "(" * 2000 + "1" + ")" * 2000 + "\n",
    "tempo " + "-" * 3000 + "1\n",
    "pattern p {" + " repeat 1 {" * 600 + " note C4 : 1 " + "}" * 600 + " }\n",
])
def test_deep_nesting_is_a_parse_error_not_a_crash(src):
    with pytest.raises(ParseError, match="nested too deeply"):
        parse(src)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
