"""
Tune DSL — Parser

Recursive-descent parser: Tokens -> AST (see ast_nodes.py).

Grammar (informal, NEWLINE-terminated statements):

    program      := stmt*
    stmt         := tempo_stmt | time_stmt | instrument_decl | let_stmt
                  | pattern_decl | play_stmt | effect_stmt
                  | section_decl | song_decl | humanize_stmt
                  | eq_stmt | compress_stmt | duck_stmt | master_stmt
                  | automate_stmt | fade_stmt | bus_stmt | send_stmt
                  | ctrl_stmt<stmt> | NEWLINE
    tempo_stmt   := TEMPO expr [pos] NEWLINE | ramp_stmt
    ramp_stmt    := (TEMPO expr | ("accel" | "rit")) "to" expr ramp_tail NEWLINE
    ramp_tail    := "over" expr ("bars" | "beats") [pos] | "from" pos_body "to" pos_body
    time_stmt    := "time" INT SLASH INT [pos] NEWLINE
    pos          := "at" pos_body
    pos_body     := ["bar"] expr
    instrument_decl := INSTRUMENT IDENT ASSIGN IDENT inst_opt* NEWLINE
    inst_opt     := ENVELOPE expr expr | "gain" expr | "pan" expr | "program" expr
                  | ("vibrato" | "vib") vib_args | "tune" PITCH
    vib_args     := expr expr ["delay" expr]
    humanize_stmt:= "humanize" hum_opt+ ["on" IDENT] NEWLINE
    hum_opt      := "timing" expr ["ms" | "s"] | "velocity" expr | "seed" expr
    let_stmt     := LET IDENT ASSIGN expr NEWLINE
    effect_stmt  := EFFECT IDENT expr* ["on" IDENT] NEWLINE
    eq_stmt      := "eq" IDENT expr ["gain" expr] ["q" expr] ["on" IDENT] NEWLINE
    compress_stmt:= "compress" comp_opt* ["on" IDENT] NEWLINE
    comp_opt     := ("threshold" | "ratio" | "makeup" | "knee") expr
                  | ("attack" | "release") expr ["ms" | "s"]
    duck_stmt    := "duck" "from" IDENT [IDENT | LBRACKET IDENT (COMMA IDENT)* RBRACKET]
                    duck_opt* "on" IDENT NEWLINE
    duck_opt     := ("depth" | "threshold" | "ratio" | "knee") expr
                  | ("attack" | "release") expr ["ms" | "s"]
    master_stmt  := "master" [IDENT] master_opt* NEWLINE
    master_opt   := ("loudness" | "ceiling" | "width") expr
                  | ("lookahead" | "release") expr ["ms" | "s"]
    automate_stmt:= "automate" "volume" LBRACKET auto_point (COMMA auto_point)* RBRACKET
                    ["on" IDENT] NEWLINE          (newlines allowed inside the brackets)
    auto_point   := auto_pos COLON level
    auto_pos     := "bar" expr | expr ["s" | "ms"]          (no unit: beats)
    level        := MINUS "inf" | expr ["dB"]
    fade_stmt    := "fade" ("in" | "out") expr ("bars" | "bar" | "beats" | "beat" | "s" | "ms")
                    ["at" auto_pos] ["on" IDENT] NEWLINE
    bus_stmt     := "bus" IDENT ASSIGN IDENT expr* NEWLINE
    send_stmt    := "send" IDENT "to" IDENT [expr ["dB"]] ["pre"] NEWLINE
    pattern_decl := PATTERN IDENT [params] [with_fx] LBRACE NEWLINE* pattern_body
                    RBRACE NEWLINE
    params       := LPAREN [IDENT (COMMA IDENT)*] RPAREN     (distinct names)
    pattern_body := pattern_stmt*
    pattern_stmt := note_stmt | chord_stmt | rest_stmt | repeat_stmt
                  | slide_stmt | strum_stmt | hit_stmt | use_stmt | tuplet_stmt
                  | ctrl_stmt<pattern_stmt>
    pitch        := PITCH | IDENT        (IDENT: a parameter or loop variable)
    note_stmt    := NOTE pitch COLON expr note_opt* [TILDE] NEWLINE
    note_opt     := AT expr | ("vib" | "vibrato") vib_args | "bend" bend_spec
    bend_spec    := LBRACKET expr COLON expr (COMMA expr COLON expr)* RBRACKET
                  | [PLUS] expr
    chord_stmt   := CHORD LBRACKET pitch (COMMA pitch)* RBRACKET COLON expr
                    [AT expr] [TILDE] NEWLINE
    rest_stmt    := REST COLON expr NEWLINE
    repeat_stmt  := REPEAT expr LBRACE NEWLINE* pattern_body RBRACE NEWLINE
    slide_stmt   := SLIDE pitch COLON expr [AT expr] NEWLINE
    strum_stmt   := STRUM LBRACKET pitch (COMMA pitch)* RBRACKET COLON expr
                    ["delay" expr] [AT expr] NEWLINE
    hit_stmt     := "hit" (IDENT | LBRACKET IDENT (COMMA IDENT)* RBRACKET)
                    COLON expr [AT expr] NEWLINE
    use_stmt     := "use" IDENT [args] ("transpose" expr | AT expr)* NEWLINE
    tuplet_stmt  := ("tuplet" expr COLON expr | "triplet") LBRACE pattern_body RBRACE
    play_stmt    := PLAY IDENT IDENT [args] play_opt* NEWLINE
    play_opt     := pos | "transpose" expr | REPEAT expr | AT expr | with_fx
    args         := LPAREN [value (COMMA value)*] RPAREN   (one per parameter)
    value        := PITCH | list | expr
    list         := LBRACKET value (COMMA value)* RBRACKET
    with_fx      := "with" IDENT expr* (COMMA IDENT expr*)*    (scoped effects)
                    On a play, effect args stop at the next play_opt word
                    (at, transpose, repeat, @, with), so `with` may stand
                    anywhere among the options; on a pattern, at LBRACE.
    section_decl := "section" IDENT ["bars" expr] LBRACE section_item* RBRACE
    section_item := play_stmt | ctrl_stmt<section_item>
    song_decl    := "song" LBRACE song_item* RBRACE
    song_item    := IDENT ("transpose" expr | REPEAT expr)* | tempo_stmt | time_stmt
                  | ctrl_stmt<song_item>

    Compile-time blocks (expanded away by expand.py before semantic
    analysis). ctrl_stmt<X> is allowed wherever an X is, and its body
    holds X items (top-level stmts, pattern_stmts, section or song items):
    ctrl_stmt<X> := if_stmt<X> | for_stmt<X>
    if_stmt<X>   := "if" cond block<X> [NEWLINE* "else" (if_stmt<X> | block<X>)]
    for_stmt<X>  := "for" IDENT "in" (list | expr DOTDOT expr | IDENT) block<X>
                    (IDENT: a list parameter; a..b counts a, a+1, ..., b-1)
    block<X>     := LBRACE NEWLINE* (X NEWLINE*)* RBRACE
    cond         := and_c ("or" and_c)*
    and_c        := not_c ("and" not_c)*
    not_c        := "not" not_c | value [(EQ | NE | LT | LE | GT | GE) value]

    expr  := term ((PLUS|MINUS) term)*
    term  := factor ((STAR|SLASH) factor)*
    factor:= MINUS factor | INT | FLOAT | IDENT | LPAREN expr RPAREN

Inside a pattern body the NEWLINE ending a pattern_stmt may be left out
when the next pattern_stmt starts on the same line, or a RBRACE follows.

Words in quotes are CONTEXTUAL: the lexer emits them as plain IDENTs and
the parser compares the text only where the grammar expects one, so they
are not reserved (`let swing = ...`, `let bar = ...` keep working). Each
option may appear at most once per statement, in any order. To use a
variable named like an option word as an expression, parenthesize it,
e.g. `at (bar)`.

`/` is just another binary operator here; whether an expr means a
"duration fraction" or a "division of frequencies" is a semantic-analysis
concern, not a parser concern.
"""

import difflib

from lexer import Token, TokType, tokenize
from ast_nodes import (
    Program, TempoStmt, InstrumentDecl, LetStmt, PatternDecl, PlayStmt,
    NoteStmt, ChordStmt, RestStmt, RepeatStmt, EffectStmt, SlideStmt, StrumStmt,
    TimeSigStmt, TupletStmt, UseStmt, HitStmt, SectionDecl, SongDecl, SongSection,
    VibratoSpec, BendSpec, HumanizeStmt, EqStmt, CompressStmt, DuckStmt, MasterStmt,
    AutomateStmt, FadeStmt, BusStmt, SendStmt, TempoRampStmt,
    ListLit, RangeLit, IfStmt, ForStmt,
    Num, Ident, Pitch, BinOp, UnaryOp,
)

def _tok_desc(tok) -> str:
    if tok.type in (TokType.NEWLINE, TokType.EOF):
        return "end of line"
    return repr(tok.value)


# `accel to ...` / `rit to ...` (and the long names) -> TempoRampStmt.kind
RAMP_WORDS = {"accel": "accel", "accelerando": "accel", "rit": "rit", "ritardando": "rit"}

_STMT_END = (TokType.NEWLINE, TokType.EOF, TokType.RBRACE)
# play option words: never an effect name after `with`
_PLAY_OPTION_WORDS = frozenset({"at", "transpose", "repeat", "with"})
_COMPARE = (TokType.EQ, TokType.NE, TokType.LT, TokType.LE, TokType.GT, TokType.GE)
_PATTERN_STMT_TOKENS = (TokType.NOTE, TokType.CHORD, TokType.REST,
                        TokType.REPEAT, TokType.SLIDE, TokType.STRUM)


class ParseError(Exception):
    def __init__(self, msg, line, col):
        super().__init__(f"ParseError at {line}:{col}: {msg}")
        self.line = line
        self.col = col


def _did_you_mean(name, candidates) -> str:
    """"; did you mean 'x'?" naming the closest candidate, or "" when none is close."""
    close = difflib.get_close_matches(str(name), sorted(candidates), n=1)
    return f"; did you mean {close[0]!r}?" if close else ""


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.pos = 0
        self._body_depth = 0   # > 0 while parsing a pattern body
        self._block = None     # 'section' / 'song' while parsing that body

    # -- token helpers --

    def _cur(self) -> Token:
        return self.tokens[self.pos]

    def _at(self, type_) -> bool:
        return self._cur().type == type_

    def _peek(self, offset) -> Token:
        return self.tokens[min(self.pos + offset, len(self.tokens) - 1)]

    def _at_word(self, text) -> bool:
        # contextual keyword: an IDENT whose text matters only here
        tok = self._cur()
        return tok.type == TokType.IDENT and tok.value == text

    def _once(self, seen, word, tok):
        if word in seen:
            hint = ("; list every effect after one `with`, separated by commas: "
                    "`with lowpass 800, reverb 1 0.3`" if word == "with" else "")
            raise ParseError(f"option {word!r} given more than once{hint}", tok.line, tok.col)
        seen.add(word)

    def _advance(self) -> Token:
        tok = self.tokens[self.pos]
        if tok.type != TokType.EOF:
            self.pos += 1
        return tok

    def _expect(self, type_) -> Token:
        tok = self._cur()
        if tok.type != type_:
            raise ParseError(
                f"expected {type_.name}, got {tok.type.name} ({tok.value!r})",
                tok.line, tok.col,
            )
        return self._advance()

    def _skip_newlines(self):
        while self._at(TokType.NEWLINE):
            self._advance()

    def _end_stmt(self):
        # a statement ends at NEWLINE, EOF, or (for single-line blocks like
        # `pattern m { note C4 : 1/4 }`) right before a closing brace.
        if self._at(TokType.EOF) or self._at(TokType.RBRACE):
            return
        # inside a pattern body the next statement may follow on the same
        # line: `triplet { note C4 : 1  note D4 : 1  note E4 : 1 }`
        if self._body_depth > 0 and self._at_pattern_stmt_start():
            return
        # section and song bodies too: `play d h  play a m`, `tempo 60  intro`
        if self._at_block_item_start():
            return
        self._expect(TokType.NEWLINE)

    def _at_block_item_start(self) -> bool:
        if self._block == "section":
            return self._at(TokType.PLAY) or self._at_ctrl()
        if self._block == "song":   # a section name, `tempo` or `time`
            return self._at(TokType.TEMPO) or self._at(TokType.IDENT)
        return False

    # -- entry point --

    def parse_program(self) -> Program:
        stmts = []
        self._skip_newlines()
        while not self._at(TokType.EOF):
            stmts.append(self._parse_stmt())
            self._skip_newlines()
        return Program(statements=stmts)

    # -- top level statements --

    def _parse_stmt(self):
        tok = self._cur()
        if tok.type == TokType.TEMPO or self._at_ramp_word():
            return self._parse_tempo()
        if tok.type == TokType.INSTRUMENT:
            return self._parse_instrument()
        if tok.type == TokType.LET:
            return self._parse_let()
        if tok.type == TokType.PATTERN:
            return self._parse_pattern()
        if tok.type == TokType.PLAY:
            return self._parse_play()
        if tok.type == TokType.EFFECT:
            return self._parse_effect()
        if self._at_word("time"):
            return self._parse_time()
        if self._at_word("section"):
            return self._parse_section()
        if self._at_word("song"):
            return self._parse_song()
        if self._at_word("humanize"):
            return self._parse_humanize()
        if self._at_word("eq"):
            return self._parse_eq()
        if self._at_word("compress"):
            return self._parse_compress()
        if self._at_word("duck"):
            return self._parse_duck()
        if self._at_word("master"):
            return self._parse_master()
        if self._at_word("automate"):
            return self._parse_automate()
        if self._at_word("fade"):
            return self._parse_fade()
        if self._at_word("bus"):
            return self._parse_bus()
        if self._at_word("send"):
            return self._parse_send()
        if self._at_ctrl():
            return self._parse_ctrl(self._parse_stmt)
        self._ctrl_misuse()
        raise ParseError(
            f"unexpected token {tok.type.name} at top level", tok.line, tok.col
        )

    def _parse_pos(self):
        """After `at`: `bar <expr>` (1-based bars) or `<expr>` (beats)."""
        self._advance()  # 'at'
        return self._parse_pos_body()

    def _parse_pos_body(self):
        if self._at_word("bar"):
            self._advance()
            return ("bar", self._parse_expr())
        return ("beat", self._parse_expr())

    def _at_ramp_word(self) -> bool:
        # `accel to ...` / `rit to ...`; the `to` keeps a section that is
        # named `accel` or `rit` usable in a song
        return (any(self._at_word(w) for w in RAMP_WORDS)
                and self._peek(1).type == TokType.IDENT and self._peek(1).value == "to")

    def _parse_tempo(self):
        if self._at_ramp_word():
            tok = self._advance()
            self._advance()  # 'to'
            return self._parse_ramp_tail(tok, RAMP_WORDS[tok.value], None,
                                         self._parse_expr())
        tok = self._expect(TokType.TEMPO)
        bpm = self._parse_expr()
        if self._at_word("to"):
            self._advance()
            return self._parse_ramp_tail(tok, "tempo", bpm, self._parse_expr())
        at = self._parse_pos() if self._at_word("at") else None
        self._end_stmt()
        return TempoStmt(bpm=bpm, line=tok.line, at=at)

    def _parse_ramp_tail(self, tok, kind, start, target):
        """`over N bars|beats [at <pos>]` or `from <pos> to <pos>`."""
        over = at = until = None
        if self._at_word("over"):
            self._advance()
            n = self._parse_expr()
            unit = self._cur()
            if not (unit.type == TokType.IDENT and unit.value in ("bars", "bar", "beats", "beat")):
                raise ParseError(f"expected `bars` or `beats` after the ramp length, got "
                                 f"{_tok_desc(unit)}", unit.line, unit.col)
            self._advance()
            over = ("bars" if unit.value.startswith("bar") else "beats", n)
            if self._at_word("at"):
                at = self._parse_pos()
        elif self._at_word("from"):
            self._advance()
            at = self._parse_pos_body()
            if not self._at_word("to"):
                bad = self._cur()
                raise ParseError(f"expected `to <position>` after `from <position>`, got "
                                 f"{_tok_desc(bad)}", bad.line, bad.col)
            self._advance()
            until = self._parse_pos_body()
        else:
            bad = self._cur()
            raise ParseError(f"a tempo ramp needs `over <n> bars|beats` or "
                             f"`from <pos> to <pos>`, got {_tok_desc(bad)}", bad.line, bad.col)
        self._end_stmt()
        return TempoRampStmt(target=target, line=tok.line, start=start, kind=kind,
                             over=over, at=at, until=until)

    def _parse_time(self):
        tok = self._advance()  # 'time'
        num = self._expect(TokType.INT).value
        self._expect(TokType.SLASH)
        den = self._expect(TokType.INT).value
        at = self._parse_pos() if self._at_word("at") else None
        self._end_stmt()
        return TimeSigStmt(num=num, den=den, at=at, line=tok.line)

    def _parse_instrument(self):
        tok = self._expect(TokType.INSTRUMENT)
        name = self._expect(TokType.IDENT).value
        self._expect(TokType.ASSIGN)
        waveform = self._expect(TokType.IDENT).value
        attack = None
        release = None
        opts = {}
        seen = set()
        while self._cur().type not in _STMT_END:
            opt = self._cur()
            if opt.type == TokType.ENVELOPE:
                self._once(seen, "envelope", opt)
                self._advance()
                attack = self._parse_expr()
                release = self._parse_expr()
            elif opt.type == TokType.IDENT and opt.value in ("gain", "pan", "program"):
                self._once(seen, opt.value, opt)
                self._advance()
                opts[opt.value] = self._parse_expr()
            elif opt.type == TokType.IDENT and opt.value in ("vibrato", "vib"):
                self._once(seen, "vibrato", opt)
                opts["vibrato"] = self._parse_vibrato()
            elif opt.type == TokType.IDENT and opt.value == "tune":
                self._once(seen, "tune", opt)
                self._advance()
                opts["tune"] = self._expect(TokType.PITCH).value
            else:
                raise ParseError(
                    f"unexpected {opt.type.name} ({opt.value!r}) in instrument "
                    f"options (expected envelope, gain, pan, program, tune or vibrato)"
                    f"{_did_you_mean(opt.value, ("envelope", "gain", "pan", "program", "tune", "vibrato")) if opt.type == TokType.IDENT else ""}",
                    opt.line, opt.col,
                )
        self._end_stmt()
        return InstrumentDecl(name=name, waveform=waveform, attack=attack, release=release,
                              line=tok.line, gain=opts.get("gain"), pan=opts.get("pan"),
                              program=opts.get("program"), vibrato=opts.get("vibrato"),
                              tune=opts.get("tune"))

    def _parse_vibrato(self):
        """After `vib`/`vibrato`: <rate Hz> <depth semitones> [delay <sec>]."""
        tok = self._advance()
        rate = self._parse_expr()
        depth = self._parse_expr()
        delay = None
        if self._at_word("delay"):
            self._advance()
            delay = self._parse_expr()
        return VibratoSpec(rate=rate, depth=depth, delay=delay, line=tok.line)

    def _parse_bend(self):
        """After `bend`: `[t:s, ...]` breakpoints, or `[+]s` (glide 0 -> s)."""
        tok = self._advance()
        if self._at(TokType.LBRACKET):
            self._advance()
            points = []
            while True:
                t = self._parse_expr()
                self._expect(TokType.COLON)
                points.append((t, self._parse_expr()))
                if not self._at(TokType.COMMA):
                    break
                self._advance()
            self._expect(TokType.RBRACKET)
            return BendSpec(points=points, line=tok.line)
        if self._at(TokType.PLUS):
            self._advance()
        semis = self._parse_expr()
        return BendSpec(points=[(Num(0, tok.line, tok.col), Num(0, tok.line, tok.col)),
                                (Num(1, tok.line, tok.col), semis)], line=tok.line)

    def _parse_humanize(self):
        tok = self._advance()  # 'humanize'
        opts = {}
        seen = set()
        target = None
        while self._cur().type not in _STMT_END:
            opt = self._cur()
            if (self._at_word("on") and self._peek(1).type == TokType.IDENT
                    and self._peek(2).type in _STMT_END):
                self._advance()
                target = self._advance().value
                break
            if opt.type == TokType.IDENT and opt.value in ("timing", "velocity", "seed"):
                self._once(seen, opt.value, opt)
                self._advance()
                opts[opt.value] = self._parse_expr()
                if opt.value == "timing" and (self._at_word("ms") or self._at_word("s")):
                    opts["timing_ms"] = self._advance().value == "ms"
            else:
                raise ParseError(
                    f"unexpected {opt.type.name} ({opt.value!r}) in humanize "
                    f"(expected timing, velocity, seed or on <instrument>)"
                    f"{_did_you_mean(opt.value, ("timing", "velocity", "seed")) if opt.type == TokType.IDENT else ""}", opt.line, opt.col,
                )
        if not ({"timing", "velocity"} & seen):
            raise ParseError("humanize needs a timing or a velocity amount", tok.line, tok.col)
        self._end_stmt()
        return HumanizeStmt(timing=opts.get("timing"), timing_ms=opts.get("timing_ms", False),
                            velocity=opts.get("velocity"), seed=opts.get("seed"),
                            target=target, line=tok.line)

    def _parse_let(self):
        tok = self._expect(TokType.LET)
        name = self._expect(TokType.IDENT).value
        self._expect(TokType.ASSIGN)
        expr = self._parse_expr()
        self._end_stmt()
        return LetStmt(name=name, expr=expr, line=tok.line)

    def _parse_pattern(self):
        tok = self._expect(TokType.PATTERN)
        name = self._expect(TokType.IDENT).value
        params = []
        if self._at(TokType.LPAREN):   # `pattern riff(root, vel) { ... }`
            self._advance()
            while not self._at(TokType.RPAREN):
                if params:
                    self._expect(TokType.COMMA)
                p = self._expect(TokType.IDENT)
                if p.value in params:
                    raise ParseError(f"parameter {p.value!r} given more than once", p.line, p.col)
                params.append(p.value)
            self._advance()
        effects = []
        if self._at_word("with"):
            effects = self._parse_with(lambda: self._cur().type in _STMT_END
                                       or self._at(TokType.LBRACE))
        self._expect(TokType.LBRACE)
        self._skip_newlines()
        body = self._parse_pattern_body()
        self._expect(TokType.RBRACE)
        self._end_stmt()
        return PatternDecl(name=name, body=body, line=tok.line, effects=effects,
                           params=params)

    def _parse_with(self, at_end):
        """`with <effect> <args...> ("," <effect> <args...>)*`: effects scoped
        to one play or one pattern. Arguments run to a comma or `at_end()`."""
        self._advance()   # 'with'
        effects = []
        while True:
            tok = self._cur()
            is_option = tok.value in _PLAY_OPTION_WORDS or tok.type == TokType.AT
            if tok.type != TokType.IDENT or is_option:
                from semantic import EFFECT_ARITY   # lazy: only to name them
                what = (f"play option {tok.value!r}" if is_option
                        else f"{tok.type.name} ({tok.value!r})")
                raise ParseError(
                    f"expected an effect name after 'with' (one of "
                    f"{', '.join(sorted(EFFECT_ARITY))}), got {what}", tok.line, tok.col)
            self._advance()
            args = []
            while not at_end() and not self._at(TokType.COMMA):
                args.append(self._parse_effect_arg())
            effects.append(EffectStmt(name=tok.value, args=args, line=tok.line))
            if not self._at(TokType.COMMA):
                return effects
            self._advance()

    def _parse_effect_arg(self):
        """One effect argument (`effect`, `bus`, `with`). Arguments are
        separated by spaces, so a bare `+` or `-` between two terms is
        ambiguous (`reverb 0.5 -0.3` would silently be the one argument
        0.2) and is an error: a sum or difference must be parenthesized.
        A leading unary minus (`delay -0.25 0.3`), `*` and `/` are fine."""
        node = self._parse_term()
        op = self._cur()
        if op.type in (TokType.PLUS, TokType.MINUS):
            left = (repr(node.value) if isinstance(node, Num)
                    else node.name if isinstance(node, Ident) else "a")
            nxt = self._peek(1)
            right = (str(nxt.value) if nxt.type in (TokType.INT, TokType.FLOAT, TokType.IDENT)
                     else "b")
            hint = f"parenthesize: ({left} {op.value} {right})"
            if op.type == TokType.MINUS:
                hint += f" for one argument, or ({op.value}{right}) for a negative argument"
            raise ParseError(f"bare '{op.value}' between effect arguments; {hint}",
                             op.line, op.col)
        return node

    def _parse_args(self):
        """`(<arg>, ...)` after a pattern name in `play` / `use`, or None."""
        if not self._at(TokType.LPAREN):
            return None
        self._advance()
        args = []
        while not self._at(TokType.RPAREN):
            if args:
                self._expect(TokType.COMMA)
            args.append(self._parse_value())
        self._advance()
        return args

    def _parse_value(self):
        """A pitch, a `[...]` list, or an expression (arguments, list items)."""
        tok = self._cur()
        if tok.type == TokType.PITCH:
            self._advance()
            return Pitch(tok.value, tok.line, tok.col)
        if tok.type == TokType.LBRACKET:
            self._advance()
            items = [self._parse_value()]
            while self._at(TokType.COMMA):
                self._advance()
                items.append(self._parse_value())
            self._expect(TokType.RBRACKET)
            return ListLit(items=items, line=tok.line)
        return self._parse_expr()

    def _parse_pitch(self):
        """A pitch literal, or a parameter / loop variable name (bound to a
        pitch when the pattern is expanded)."""
        tok = self._cur()
        if tok.type == TokType.IDENT:
            self._advance()
            return Pitch(tok.value, tok.line, tok.col, is_var=True)
        tok = self._expect(TokType.PITCH)
        return Pitch(tok.value, tok.line, tok.col)

    def _parse_play(self):
        tok = self._expect(TokType.PLAY)
        instrument = self._expect(TokType.IDENT).value
        pattern = self._expect(TokType.IDENT).value
        opts: dict = {"args": self._parse_args()}
        seen = set()

        def at_end():
            return self._cur().type in _STMT_END or (
                self._block == "section" and self._at(TokType.PLAY))

        def at_option():
            # effect arguments stop at the next play option, so `with` may
            # come anywhere among them (`at`/`transpose` as a variable in an
            # effect argument must be parenthesized, as everywhere else)
            return (at_end() or self._cur().type in (TokType.REPEAT, TokType.AT)
                    or self._at_word("at") or self._at_word("transpose")
                    or self._at_word("with"))
        while not at_end():
            opt = self._cur()
            if self._at_word("with"):
                self._once(seen, "with", opt)
                opts["effects"] = self._parse_with(at_option)
            elif self._at_word("at"):
                self._once(seen, "at", opt)
                opts["at"] = self._parse_pos()
            elif self._at_word("transpose"):
                self._once(seen, "transpose", opt)
                self._advance()
                opts["transpose"] = self._parse_expr()
            elif opt.type == TokType.REPEAT:
                self._once(seen, "repeat", opt)
                self._advance()
                opts["repeat"] = self._parse_expr()
            elif opt.type == TokType.AT:
                self._once(seen, "@", opt)
                self._advance()
                opts["vel"] = self._parse_expr()
            else:
                raise ParseError(
                    f"unexpected {opt.type.name} ({opt.value!r}) in play options "
                    f"(expected at, transpose, repeat, @ or with)"
                    f"{_did_you_mean(opt.value, ("at", "transpose", "repeat", "with")) if opt.type == TokType.IDENT else ""}", opt.line, opt.col,
                )
        self._end_stmt()
        return PlayStmt(instrument=instrument, pattern=pattern, line=tok.line, **opts)

    def _parse_section(self):
        tok = self._advance()  # 'section'
        name = self._expect(TokType.IDENT).value
        bars = None
        if self._at_word("bars"):
            self._advance()
            bars = self._parse_expr()
        self._expect(TokType.LBRACE)
        self._skip_newlines()
        plays = []
        self._block = "section"
        while not self._at(TokType.RBRACE):
            plays.append(self._parse_section_item())
            self._skip_newlines()
        self._block = None
        self._expect(TokType.RBRACE)
        self._end_stmt()
        return SectionDecl(name=name, bars=bars, plays=plays, line=tok.line)

    def _parse_section_item(self):
        if self._at_ctrl():
            return self._parse_ctrl(self._parse_section_item)
        if not self._at(TokType.PLAY):
            self._ctrl_misuse()
            bad = self._cur()
            raise ParseError(
                f"a section may only contain play lines, got {bad.type.name}",
                bad.line, bad.col,
            )
        return self._parse_play()

    def _parse_song(self):
        tok = self._advance()  # 'song'
        self._expect(TokType.LBRACE)
        self._skip_newlines()
        items = []
        self._block = "song"
        while not self._at(TokType.RBRACE):
            items.append(self._parse_song_item())
            self._skip_newlines()
        self._block = None
        self._expect(TokType.RBRACE)
        self._end_stmt()
        return SongDecl(items=items, line=tok.line)

    def _parse_song_item(self):
        nxt = self._peek(1)
        if self._at_ctrl() and nxt.type not in _STMT_END + (TokType.REPEAT,) \
                and not (nxt.type == TokType.IDENT and nxt.value == "transpose"):
            # `if` / `for` blocks; a section named `if` or `for` still works
            return self._parse_ctrl(self._parse_song_item)
        if self._at(TokType.TEMPO) or self._at_ramp_word():
            item = self._parse_tempo()
            if item.at is not None:
                what = "tempo ramp" if isinstance(item, TempoRampStmt) else "`tempo`"
                raise ParseError(f"a song {what} applies at the song cursor; "
                                 "`at` / `from` is not allowed here", item.line, 0)
        elif self._at_word("time") and self._peek(1).type == TokType.INT:
            item = self._parse_time()
            if item.at is not None:
                raise ParseError("a song `time` applies at the song cursor; "
                                 "`at` is not allowed here", item.line, 0)
        elif self._at(TokType.IDENT):
            if self._at_word("else") and (nxt.type == TokType.LBRACE
                                          or (nxt.type == TokType.IDENT and nxt.value == "if")):
                self._ctrl_misuse()          # a section named `else` still works
            item = self._parse_song_section()
        else:
            bad = self._cur()
            raise ParseError(
                f"unexpected {bad.type.name} in song (expected a section name, "
                f"tempo or time)", bad.line, bad.col,
            )
        return item

    def _parse_song_section(self):
        name_tok = self._advance()
        opts = {}
        seen = set()
        while self._cur().type not in _STMT_END:
            opt = self._cur()
            if self._at_word("transpose"):
                self._once(seen, "transpose", opt)
                self._advance()
                opts["transpose"] = self._parse_expr()
            elif self._at_block_item_start():
                break   # next song item on the same line
            elif opt.type == TokType.REPEAT:
                self._once(seen, "repeat", opt)
                self._advance()
                opts["repeat"] = self._parse_expr()
            else:
                raise ParseError(
                    f"unexpected {opt.type.name} ({opt.value!r}) after song section "
                    f"(expected transpose or repeat)"
                    f"{_did_you_mean(opt.value, ("transpose", "repeat")) if opt.type == TokType.IDENT else ""}", opt.line, opt.col,
                )
        self._end_stmt()
        return SongSection(name=name_tok.value, line=name_tok.line, **opts)

    def _parse_effect(self):
        tok = self._expect(TokType.EFFECT)
        name = self._expect(TokType.IDENT).value
        args = []
        target = None
        while self._cur().type not in _STMT_END:
            # `on <instrument>` closing the statement targets one instrument;
            # anywhere else `on` is just an identifier in an expression
            if (self._at_word("on") and self._peek(1).type == TokType.IDENT
                    and self._peek(2).type in _STMT_END):
                self._advance()
                target = self._advance().value
                break
            args.append(self._parse_effect_arg())
        self._end_stmt()
        return EffectStmt(name=name, args=args, line=tok.line, target=target)

    # -- mixing and mastering (`eq`, `compress`, `duck`, `master`) --

    def _at_on_target(self) -> bool:
        return (self._at_word("on") and self._peek(1).type == TokType.IDENT
                and self._peek(2).type in _STMT_END)

    def _parse_mix_opts(self, stmt, words, time_words, allow_target=True):
        """Option words (each once, any order) until the end of the
        statement or a closing `on <instrument>`. A time option may be
        followed by `ms` or `s`. Returns (opts, units_ms, target)."""
        opts, units_ms, seen, target = {}, {}, set(), None
        while self._cur().type not in _STMT_END:
            opt = self._cur()
            if allow_target and self._at_on_target():
                self._advance()
                target = self._advance().value
                break
            if opt.type == TokType.IDENT and (opt.value in words or opt.value in time_words):
                self._once(seen, opt.value, opt)
                self._advance()
                opts[opt.value] = self._parse_expr()
                if opt.value in time_words and (self._at_word("ms") or self._at_word("s")):
                    units_ms[opt.value] = self._advance().value == "ms"
            else:
                allowed = sorted(words) + sorted(time_words)
                tail = " or on <instrument>" if allow_target else ""
                raise ParseError(
                    f"unexpected {opt.type.name} ({opt.value!r}) in {stmt} "
                    f"(expected {', '.join(allowed)}{tail})"
                    f"{_did_you_mean(opt.value, allowed) if opt.type == TokType.IDENT else ""}", opt.line, opt.col,
                )
        return opts, units_ms, target

    def _parse_eq(self):
        tok = self._advance()  # 'eq'
        band = self._expect(TokType.IDENT).value
        if self._cur().type in _STMT_END or self._at_on_target():
            raise ParseError(f"eq {band} needs a frequency (Hz)", tok.line, tok.col)
        freq = self._parse_expr()
        opts, _, target = self._parse_mix_opts("eq", ("gain", "q"), ())
        self._end_stmt()
        return EqStmt(band=band, freq=freq, gain=opts.get("gain"), q=opts.get("q"),
                      target=target, line=tok.line)

    def _parse_compress(self):
        tok = self._advance()  # 'compress'
        opts, units_ms, target = self._parse_mix_opts(
            "compress", ("threshold", "ratio", "makeup", "knee"), ("attack", "release"))
        self._end_stmt()
        return CompressStmt(opts=opts, units_ms=units_ms, target=target, line=tok.line)

    def _parse_duck(self):
        tok = self._advance()  # 'duck'
        if not self._at_word("from"):
            t = self._cur()
            raise ParseError("expected 'from <instrument>' after duck", t.line, t.col)
        self._advance()
        key = self._expect(TokType.IDENT).value
        words, time_words = ("depth", "threshold", "ratio", "knee"), ("attack", "release")
        pieces = []
        if self._at(TokType.LBRACKET):
            self._advance()
            pieces.append(self._expect(TokType.IDENT).value)
            while self._at(TokType.COMMA):
                self._advance()
                pieces.append(self._expect(TokType.IDENT).value)
            self._expect(TokType.RBRACKET)
        elif (self._at(TokType.IDENT) and not self._at_on_target()
              and self._cur().value not in words + time_words):
            pieces.append(self._advance().value)
        opts, units_ms, target = self._parse_mix_opts("duck", words, time_words)
        if target is None:
            raise ParseError("duck needs 'on <instrument>' (the track that is ducked)",
                             tok.line, tok.col)
        self._end_stmt()
        return DuckStmt(key=key, pieces=pieces, opts=opts, units_ms=units_ms,
                        target=target, line=tok.line)

    def _parse_master(self):
        tok = self._advance()  # 'master'
        words = ("loudness", "ceiling", "width", "drive", "multiband")
        time_words = ("lookahead", "release")
        preset = None
        if self._at(TokType.IDENT) and self._cur().value not in words + time_words:
            preset = self._advance().value
        opts, units_ms, _ = self._parse_mix_opts("master", words, time_words,
                                                 allow_target=False)
        self._end_stmt()
        return MasterStmt(preset=preset, opts=opts, units_ms=units_ms, line=tok.line)

    # -- automation and send buses (`automate`, `fade`, `bus`, `send`) --

    def _parse_auto_pos(self):
        """`bar <expr>` (1-based bars), `<expr> s`, `<expr> ms`, or
        `<expr>` (beats from the song start)."""
        if self._at_word("bar"):
            self._advance()
            return ("bar", self._parse_expr())
        expr = self._parse_expr()
        if self._at_word("s") or self._at_word("ms"):
            return ("sec" if self._advance().value == "s" else "ms", expr)
        return ("beat", expr)

    def _parse_level(self):
        """A level in dB (`dB` optional) or `-inf`; None means -inf."""
        if self._at(TokType.MINUS) and self._peek(1).type == TokType.IDENT \
                and self._peek(1).value == "inf":
            self._advance()
            self._advance()
            return None
        expr = self._parse_expr()
        if self._at_word("dB") or self._at_word("db"):
            self._advance()
        return expr

    def _parse_automate(self):
        tok = self._advance()  # 'automate'
        param = self._expect(TokType.IDENT)
        if param.value != "volume":
            raise ParseError(f"cannot automate {param.value!r} (only volume)",
                             param.line, param.col)
        if not self._at(TokType.LBRACKET):
            t = self._cur()
            raise ParseError("expected [<position>: <level>, ...] after automate volume",
                             t.line, t.col)
        self._advance()
        self._skip_newlines()
        points = []
        while True:
            start = self._cur()
            pos = self._parse_auto_pos()
            self._expect(TokType.COLON)
            points.append((pos, self._parse_level(), start.line))
            self._skip_newlines()
            if not self._at(TokType.COMMA):
                break
            self._advance()
            self._skip_newlines()
        self._expect(TokType.RBRACKET)
        target = None
        if self._at_on_target():
            self._advance()
            target = self._advance().value
        self._end_stmt()
        return AutomateStmt(param=param.value, points=points, target=target, line=tok.line)

    _FADE_UNITS = {"bar": "bars", "bars": "bars", "beat": "beats", "beats": "beats",
                   "s": "s", "ms": "ms"}

    def _parse_fade(self):
        tok = self._advance()  # 'fade'
        if not (self._at_word("in") or self._at_word("out")):
            t = self._cur()
            raise ParseError("expected 'in' or 'out' after fade", t.line, t.col)
        direction = self._advance().value
        length = self._parse_expr()
        unit_tok = self._cur()
        if unit_tok.type != TokType.IDENT or unit_tok.value not in self._FADE_UNITS:
            raise ParseError("fade length needs a unit (bars, beats, s or ms)",
                             unit_tok.line, unit_tok.col)
        self._advance()
        at = None
        if self._at_word("at"):
            self._advance()
            at = self._parse_auto_pos()
        target = None
        if self._at_on_target():
            self._advance()
            target = self._advance().value
        self._end_stmt()
        return FadeStmt(direction=direction, length=length,
                        unit=self._FADE_UNITS[unit_tok.value], at=at, target=target,
                        line=tok.line)

    def _parse_bus(self):
        tok = self._advance()  # 'bus'
        name = self._expect(TokType.IDENT).value
        self._expect(TokType.ASSIGN)
        effect = self._expect(TokType.IDENT).value
        args = []
        while self._cur().type not in _STMT_END:
            args.append(self._parse_effect_arg())
        self._end_stmt()
        return BusStmt(name=name, effect=effect, args=args, line=tok.line)

    def _parse_send(self):
        tok = self._advance()  # 'send'
        source = self._expect(TokType.IDENT).value
        if not self._at_word("to"):
            t = self._cur()
            raise ParseError("expected 'to <bus>' after send <instrument>", t.line, t.col)
        self._advance()
        bus = self._expect(TokType.IDENT).value
        level, pre = None, False
        if self._cur().type not in _STMT_END and not self._at_word("pre"):
            level = self._parse_level()
            if level is None:
                t = self._cur()
                raise ParseError("a send level cannot be -inf (leave the send out)",
                                 t.line, t.col)
        if self._at_word("pre"):
            self._advance()
            pre = True
        self._end_stmt()
        return SendStmt(source=source, bus=bus, level=level, pre=pre, line=tok.line)

    def _parse_optional_velocity(self):
        if self._at(TokType.AT):
            self._advance()
            return self._parse_expr()
        return None

    # -- compile-time blocks (expanded by expand.py) --

    def _at_ctrl(self) -> bool:
        if self._at_word("for"):   # `for x in ...`
            nxt, after = self._peek(1), self._peek(2)
            return (nxt.type == TokType.IDENT and after.type == TokType.IDENT
                    and after.value == "in")
        return self._at_word("if")

    def _ctrl_misuse(self):
        """Raises a ParseError that names the fix for a stray `else` or a
        `for` without `in`; returns when the token is neither."""
        tok = self._cur()
        if self._at_word("else"):
            raise ParseError("'else' without a matching 'if': put `else { ... }` right "
                             "after the '}' of an `if` block", tok.line, tok.col)
        if self._at_word("for") and self._peek(1).type == TokType.IDENT:
            var = self._peek(1).value
            raise ParseError(f"expected 'in' after 'for {var}': write `for {var} in [..] "
                             f"{{ ... }}` or `for {var} in a..b {{ ... }}`", tok.line, tok.col)

    def _parse_ctrl(self, item_fn):
        if self._at_word("for"):
            return self._parse_for(item_fn)
        return self._parse_if(item_fn)

    def _parse_for(self, item_fn):
        tok = self._advance()  # 'for'
        var = self._expect(TokType.IDENT).value
        self._advance()        # 'in'
        if self._at(TokType.LBRACKET):
            iterable = self._parse_value()
        else:
            start = self._parse_expr()
            if self._at(TokType.DOTDOT):
                self._advance()
                iterable = RangeLit(start, self._parse_expr(), tok.line)
            elif isinstance(start, Ident):
                iterable = start   # a list parameter
            else:
                bad = self._cur()
                raise ParseError("expected [list], a range a..b or a list parameter "
                                 "after `in`", bad.line, bad.col)
        body = self._parse_block(item_fn)
        self._end_stmt()
        return ForStmt(var, iterable, body, tok.line)

    def _parse_block(self, item_fn):
        """`{ item* }`, each item parsed by item_fn (the enclosing context's)."""
        self._expect(TokType.LBRACE)
        self._skip_newlines()
        items = []
        while not self._at(TokType.RBRACE):
            items.append(item_fn())
            self._skip_newlines()
        self._advance()
        return items

    def _parse_if(self, item_fn):
        tok = self._advance()  # 'if'
        cond = self._parse_cond()
        then_body = self._parse_block(item_fn)
        else_body = []
        save = self.pos
        self._skip_newlines()          # `else` may start the next line
        if self._at_word("else"):
            self._advance()
            if self._at_word("if"):     # `else if`: ends its own statement
                return IfStmt(cond, then_body, [self._parse_if(item_fn)], tok.line)
            else_body = self._parse_block(item_fn)
        else:
            self.pos = save
        self._end_stmt()
        return IfStmt(cond, then_body, else_body, tok.line)

    def _parse_cond(self):
        node = self._parse_and()
        while self._at_word("or"):
            op = self._advance()
            node = BinOp("or", node, self._parse_and(), op.line, op.col)
        return node

    def _parse_and(self):
        node = self._parse_not()
        while self._at_word("and"):
            op = self._advance()
            node = BinOp("and", node, self._parse_not(), op.line, op.col)
        return node

    def _parse_not(self):
        if self._at_word("not"):
            op = self._advance()
            return UnaryOp("not", self._parse_not(), op.line, op.col)
        left = self._parse_value()
        if self._at(TokType.ASSIGN):
            bad = self._cur()
            raise ParseError("'=' in a condition: use '==' to compare", bad.line, bad.col)
        if self._cur().type in _COMPARE:
            op = self._advance()
            return BinOp(op.value, left, self._parse_value(), op.line, op.col)
        return left

    # -- pattern-body statements --

    def _parse_pattern_body(self):
        stmts = []
        self._body_depth += 1
        self._skip_newlines()
        while not self._at(TokType.RBRACE):
            stmts.append(self._parse_pattern_stmt())
            self._skip_newlines()
        self._body_depth -= 1
        return stmts

    def _at_pattern_stmt_start(self):
        tok = self._cur()
        return (tok.type in _PATTERN_STMT_TOKENS
                or any(self._at_word(w) for w in ("hit", "use", "tuplet", "triplet"))
                or self._at_ctrl())

    def _parse_pattern_stmt(self):
        tok = self._cur()
        if tok.type == TokType.NOTE:
            return self._parse_note()
        if tok.type == TokType.CHORD:
            return self._parse_chord()
        if tok.type == TokType.REST:
            return self._parse_rest()
        if tok.type == TokType.REPEAT:
            return self._parse_repeat()
        if tok.type == TokType.SLIDE:
            return self._parse_slide()
        if tok.type == TokType.STRUM:
            return self._parse_strum()
        if self._at_word("hit"):
            return self._parse_hit()
        if self._at_word("use"):
            return self._parse_use()
        if self._at_word("tuplet") or self._at_word("triplet"):
            return self._parse_tuplet()
        if self._at_ctrl():
            return self._parse_ctrl(self._parse_pattern_stmt)
        self._ctrl_misuse()
        raise ParseError(
            f"unexpected token {tok.type.name} inside pattern body",
            tok.line, tok.col,
        )

    def _parse_optional_tie(self):
        if self._at(TokType.TILDE):
            self._advance()
            return True
        return False

    def _parse_note(self):
        tok = self._expect(TokType.NOTE)
        pitch = self._parse_pitch()
        self._expect(TokType.COLON)
        duration = self._parse_expr()
        velocity = vibrato = bend = None
        seen = set()
        while True:   # `@`, `vib` and `bend` in any order, each at most once
            opt = self._cur()
            if opt.type == TokType.AT:
                self._once(seen, "@", opt)
                velocity = self._parse_optional_velocity()
            elif self._at_word("vib") or self._at_word("vibrato"):
                self._once(seen, "vib", opt)
                vibrato = self._parse_vibrato()
            elif self._at_word("bend"):
                self._once(seen, "bend", opt)
                bend = self._parse_bend()
            else:
                break
        tie = self._parse_optional_tie()
        self._end_stmt()
        return NoteStmt(
            pitch=pitch, duration=duration, velocity=velocity, line=tok.line, tie=tie,
            vibrato=vibrato, bend=bend,
        )

    def _parse_hit(self):
        tok = self._advance()  # 'hit'
        names = []
        if self._at(TokType.LBRACKET):
            self._advance()
            names.append(self._expect(TokType.IDENT).value)
            while self._at(TokType.COMMA):
                self._advance()
                names.append(self._expect(TokType.IDENT).value)
            self._expect(TokType.RBRACKET)
        else:
            names.append(self._expect(TokType.IDENT).value)
        self._expect(TokType.COLON)
        duration = self._parse_expr()
        velocity = self._parse_optional_velocity()
        self._end_stmt()
        return HitStmt(names=names, duration=duration, velocity=velocity, line=tok.line)

    def _parse_use(self):
        tok = self._advance()  # 'use'
        pattern = self._expect(TokType.IDENT).value
        args = self._parse_args()
        transpose = None
        velocity = None
        seen = set()
        while self._cur().type not in _STMT_END and not self._at_pattern_stmt_start():
            opt = self._cur()
            if self._at_word("transpose"):
                self._once(seen, "transpose", opt)
                self._advance()
                transpose = self._parse_expr()
            elif opt.type == TokType.AT:
                self._once(seen, "@", opt)
                self._advance()
                velocity = self._parse_expr()
            else:
                raise ParseError(
                    f"unexpected {opt.type.name} ({opt.value!r}) in use options "
                    f"(expected transpose or @)"
                    f"{_did_you_mean(opt.value, ("transpose",)) if opt.type == TokType.IDENT else ""}", opt.line, opt.col,
                )
        self._end_stmt()
        return UseStmt(pattern=pattern, transpose=transpose, velocity=velocity, line=tok.line,
                       args=args)

    def _parse_tuplet(self):
        tok = self._advance()  # 'tuplet' | 'triplet'
        if tok.value == "triplet":
            n, m = Num(3, tok.line, tok.col), Num(2, tok.line, tok.col)
        else:
            n = self._parse_expr()
            self._expect(TokType.COLON)
            m = self._parse_expr()
        self._expect(TokType.LBRACE)
        self._skip_newlines()
        body = self._parse_pattern_body()
        self._expect(TokType.RBRACE)
        self._end_stmt()
        return TupletStmt(n=n, m=m, body=body, line=tok.line)

    def _parse_chord(self):
        tok = self._expect(TokType.CHORD)
        self._expect(TokType.LBRACKET)
        pitches = [self._parse_pitch()]
        while self._at(TokType.COMMA):
            self._advance()
            pitches.append(self._parse_pitch())
        self._expect(TokType.RBRACKET)
        self._expect(TokType.COLON)
        duration = self._parse_expr()
        velocity = self._parse_optional_velocity()
        tie = self._parse_optional_tie()
        self._end_stmt()
        return ChordStmt(pitches=pitches, duration=duration, velocity=velocity,
                         line=tok.line, tie=tie)

    def _parse_rest(self):
        tok = self._expect(TokType.REST)
        self._expect(TokType.COLON)
        duration = self._parse_expr()
        self._end_stmt()
        return RestStmt(duration=duration, line=tok.line)

    def _parse_slide(self):
        tok = self._expect(TokType.SLIDE)
        pitch = self._parse_pitch()
        self._expect(TokType.COLON)
        duration = self._parse_expr()
        velocity = self._parse_optional_velocity()
        self._end_stmt()
        return SlideStmt(
            pitch=pitch, duration=duration, velocity=velocity, line=tok.line,
        )

    def _parse_strum(self):
        tok = self._expect(TokType.STRUM)
        self._expect(TokType.LBRACKET)
        pitches = [self._parse_pitch()]
        while self._at(TokType.COMMA):
            self._advance()
            pitches.append(self._parse_pitch())
        self._expect(TokType.RBRACKET)
        self._expect(TokType.COLON)
        duration = self._parse_expr()
        delay = None
        if self._at(TokType.IDENT) and self._cur().value == "delay":
            self._advance()
            delay = self._parse_expr()
        velocity = self._parse_optional_velocity()
        self._end_stmt()
        return StrumStmt(pitches=pitches, duration=duration, delay=delay,
                          velocity=velocity, line=tok.line)

    def _parse_repeat(self):
        tok = self._expect(TokType.REPEAT)
        count = self._parse_expr()
        self._expect(TokType.LBRACE)
        self._skip_newlines()
        body = self._parse_pattern_body()
        self._expect(TokType.RBRACE)
        self._end_stmt()
        return RepeatStmt(count=count, body=body, line=tok.line)

    # -- expressions (standard precedence climbing) --

    def _parse_expr(self):
        node = self._parse_term()
        while self._cur().type in (TokType.PLUS, TokType.MINUS):
            op_tok = self._advance()
            right = self._parse_term()
            node = BinOp(op=op_tok.value, left=node, right=right,
                         line=op_tok.line, col=op_tok.col)
        return node

    def _parse_term(self):
        node = self._parse_factor()
        while self._cur().type in (TokType.STAR, TokType.SLASH):
            op_tok = self._advance()
            right = self._parse_factor()
            node = BinOp(op=op_tok.value, left=node, right=right,
                         line=op_tok.line, col=op_tok.col)
        return node

    def _parse_factor(self):
        tok = self._cur()
        if tok.type == TokType.MINUS:
            self._advance()
            operand = self._parse_factor()
            return UnaryOp(op="-", operand=operand, line=tok.line, col=tok.col)
        if tok.type == TokType.INT or tok.type == TokType.FLOAT:
            self._advance()
            return Num(value=tok.value, line=tok.line, col=tok.col)
        if tok.type == TokType.IDENT:
            self._advance()
            return Ident(name=tok.value, line=tok.line, col=tok.col)
        if tok.type == TokType.LPAREN:
            self._advance()
            node = self._parse_expr()
            self._expect(TokType.RPAREN)
            return node
        raise ParseError(
            f"unexpected token {tok.type.name} in expression", tok.line, tok.col
        )


def parse(src: str) -> Program:
    parser = Parser(tokenize(src))
    try:
        return parser.parse_program()
    except RecursionError:
        tok = parser.tokens[min(parser.pos, len(parser.tokens) - 1)]
        raise ParseError("expression or block nested too deeply", tok.line, tok.col) from None