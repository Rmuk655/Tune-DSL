"""
Tune DSL — compile-time expansion (ARCH-016b/c/d)

Rewrites the compile-time constructs of a parsed Program into the plain AST
the semantic analyzer and the three backends already consume:

  - parameterized patterns: `pattern riff(root, vel) { ... }` is a template;
    each distinct call `play lead riff(C4, 0.8)` / `use riff(C4, 0.8)`
    becomes an ordinary PatternDecl named `riff(C4, 0.8)` whose body has
    every parameter replaced by its argument.
  - `if <cond> { ... } else { ... }`: the condition is evaluated now (from
    numbers, pitches, top-level `let` constants, parameters and loop
    variables) and the chosen branch's statements take the block's place.
  - `for x in [a, b] { ... }` / `for i in 0..n { ... }`: the body is copied
    once per value, with the loop variable replaced by that value.

A program without these constructs is returned unchanged (same object), so
existing files analyze, and render, exactly as before.
"""

import copy
import dataclasses
import difflib
from fractions import Fraction
from typing import Dict, List, Optional

from ast_nodes import (
    Program, PatternDecl, PlayStmt, UseStmt, NoteStmt, ChordStmt, SlideStmt, StrumStmt,
    RepeatStmt, TupletStmt, SectionDecl, SongDecl, ListLit, RangeLit, IfStmt, ForStmt,
    LetStmt, HitStmt,
    Num, Ident, Pitch, BinOp, UnaryOp,
)
from pitch import pitch_to_midi, PitchError

MAX_INSTANCE_DEPTH = 32       # nested pattern instantiation (recursion guard)
MAX_LOOP_VALUES = 10_000      # values one `for` may take
MAX_EXPANDED = 200_000        # statements all `for` loops together may produce


def _did_you_mean(name, candidates) -> str:
    """"; did you mean 'x'?" naming the closest candidate, or "" when none is close."""
    close = difflib.get_close_matches(str(name), sorted(candidates), n=1)
    return f"; did you mean {close[0]!r}?" if close else ""


class ExpandError(Exception):
    def __init__(self, msg, line: Optional[int] = 0):
        super().__init__(msg)
        self.msg = msg
        self.line = line
        self.called = False      # the pattern call it came from is named in msg


# -- detection: does the program use any compile-time construct? --

def _body_uses(stmts) -> bool:
    for s in stmts:
        if isinstance(s, (IfStmt, ForStmt)):
            return True
        if isinstance(s, PatternDecl):
            if s.params or _body_uses(s.body):
                return True
        elif isinstance(s, (PlayStmt, UseStmt)):
            if s.args is not None:
                return True
        elif isinstance(s, (NoteStmt, SlideStmt)):
            if s.pitch.is_var:
                return True
        elif isinstance(s, (ChordStmt, StrumStmt)):
            if any(p.is_var for p in s.pitches):
                return True
        elif isinstance(s, (RepeatStmt, TupletStmt)):
            if _body_uses(s.body):
                return True
        elif isinstance(s, SectionDecl):
            if _body_uses(s.plays):
                return True
        elif isinstance(s, SongDecl):
            if _body_uses(s.items):
                return True
    return False


# -- source text of an argument (names an instance: `riff(C4, 0.8)`) --

def _text(node) -> str:
    if isinstance(node, Num):
        return repr(node.value)
    if isinstance(node, (Ident, Pitch)):
        return node.name
    if isinstance(node, UnaryOp):
        return f"{node.op}{_text(node.operand)}"
    if isinstance(node, BinOp):
        return f"({_text(node.left)} {node.op} {_text(node.right)})"
    if isinstance(node, ListLit):
        return "[" + ", ".join(_text(i) for i in node.items) + "]"
    raise ExpandError(f"cannot use {type(node).__name__} as a value", getattr(node, "line", 0))


_ARITH = {"+": lambda a, b: a + b, "-": lambda a, b: a - b,
          "*": lambda a, b: a * b, "/": lambda a, b: a / b}
_COMPARE = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b,
            "<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
            ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}


class _PitchValue:
    """A pitch in a condition: compares with another pitch by MIDI number."""
    def __init__(self, midi: int):
        self.midi = midi


class Expander:
    def __init__(self, program: Program):
        self.program = program
        self.templates: Dict[str, PatternDecl] = {}
        self.instances: Dict[str, List[PatternDecl]] = {}   # template name -> instances
        self.made: Dict[str, bool] = {}                     # instance name -> body done
        self.depth = 0
        self.expanded = 0                                  # statements made by loops
        self.lets: Dict[str, Fraction] = {}                # top-level `let` constants
        for s in program.statements:
            if isinstance(s, LetStmt) and s.name not in self.lets:
                try:
                    self.lets[s.name] = self._number(s.expr, {}, "a let")
                except ExpandError:
                    pass                                   # the analyzer reports it

    # -- compile-time evaluation (conditions) --

    def _const(self, node, env):
        """Fraction, bool or _PitchValue of a condition expression."""
        line = getattr(node, "line", 0)
        if isinstance(node, Num):
            v = node.value
            return Fraction(v) if isinstance(v, int) else Fraction(repr(v))
        if isinstance(node, Pitch):
            try:
                return _PitchValue(pitch_to_midi(node.name))
            except PitchError as e:
                raise ExpandError(str(e), line)
        if isinstance(node, Ident):
            if node.name in env:
                value = env[node.name]
                if isinstance(value, ListLit):
                    raise ExpandError(f"{node.name!r} is a list; a condition needs a "
                                      "number or a pitch", line)
                return self._const(value, {})
            if node.name in self.lets:
                return self.lets[node.name]
            raise ExpandError(f"{node.name!r} is not a compile-time constant: use numbers, "
                              "pitches, top-level lets, parameters or loop variables", line)
        if isinstance(node, UnaryOp):
            if node.op == "not":
                return not self._truth(node.operand, env)
            return -self._number(node.operand, env, "'-'")
        if isinstance(node, BinOp):
            if node.op in ("and", "or"):
                left = self._truth(node.left, env)
                if node.op == "and":
                    return left and self._truth(node.right, env)
                return left or self._truth(node.right, env)
            if node.op in _COMPARE:
                a, b = self._const(node.left, env), self._const(node.right, env)
                if isinstance(a, _PitchValue) and isinstance(b, _PitchValue):
                    a, b = a.midi, b.midi
                elif isinstance(a, _PitchValue) or isinstance(b, _PitchValue):
                    raise ExpandError("cannot compare a pitch with a number", line)
                return _COMPARE[node.op](a, b)
            a = self._number(node.left, env, f"'{node.op}'")
            b = self._number(node.right, env, f"'{node.op}'")
            if node.op == "/" and b == 0:
                raise ExpandError("division by zero", line)
            return _ARITH[node.op](a, b)
        raise ExpandError(f"cannot evaluate {type(node).__name__} at compile time", line)

    def _number(self, node, env, what) -> Fraction:
        v = self._const(node, env)
        if isinstance(v, (_PitchValue, bool)):
            raise ExpandError(f"{what} needs a number", getattr(node, "line", 0))
        return v

    def _truth(self, node, env) -> bool:
        v = self._const(node, env)
        if isinstance(v, _PitchValue):
            raise ExpandError("a condition must be a comparison or a number, not a pitch",
                              getattr(node, "line", 0))
        return bool(v)

    # -- substitution of bound names --

    def _subst(self, node, env):
        """Copy of node with every bound Ident / pitch variable replaced."""
        if isinstance(node, Ident):
            if node.name in env:
                value = env[node.name]
                if isinstance(value, Pitch):
                    raise ExpandError(f"{node.name!r} is a pitch; it cannot be used as a number",
                                      node.line)
                if isinstance(value, ListLit):
                    raise ExpandError(f"{node.name!r} is a list; it cannot be used as a number",
                                      node.line)
                return copy.deepcopy(value)
            return node
        if isinstance(node, Pitch):
            if not node.is_var:
                return node
            value = env.get(node.name)
            if value is None:
                raise ExpandError(f"unknown pitch or variable {node.name!r}"
                                  f"{_did_you_mean(node.name, env)}", node.line)
            if not isinstance(value, Pitch):
                raise ExpandError(f"{node.name!r} is not a pitch: it holds {_text(value)}", node.line)
            return Pitch(value.name, node.line, node.col)
        if isinstance(node, list):
            return self._subst_list(node, env)
        if isinstance(node, tuple):
            return tuple(self._subst(x, env) for x in node)
        if isinstance(node, dict):
            return {k: self._subst(v, env) for k, v in node.items()}
        if isinstance(node, PatternDecl) and node.params:
            if self.templates.get(node.name) is not node:
                raise ExpandError("a pattern with parameters must be declared at top level, "
                                  "outside if and for blocks", node.line)
            return node            # a template: expanded per call
        if isinstance(node, ListLit):
            return ListLit([self._value(i, env) for i in node.items], node.line)
        if dataclasses.is_dataclass(node) and not isinstance(node, type):
            call = isinstance(node, (PlayStmt, UseStmt))
            # a call's `args` may hold pitches and lists (_value); any other
            # node's `args` (an effect's) are plain expressions
            changes = {f.name: self._subst(getattr(node, f.name), env)
                       for f in dataclasses.fields(node) if not (call and f.name == "args")}
            if call and node.args is not None:
                changes["args"] = [self._value(a, env) for a in node.args]
            if isinstance(node, HitStmt):
                changes["names"] = [self._piece(n, env, node.line) for n in node.names]
            node = dataclasses.replace(node, **changes)
            if isinstance(node, (PlayStmt, UseStmt)):
                node = self._call(node)
            return node
        return node

    @staticmethod
    def _piece(name, env, line):
        """A `hit` piece name; a bound name (`for s in [dha, na] { hit s : 1 }`)
        stands for the kit piece it holds."""
        if name not in env:
            return name
        value = env[name]
        if isinstance(value, Ident):
            return value.name
        raise ExpandError(f"{name!r} is not a kit piece name: it holds {_text(value)}; "
                          "a hit takes a name such as dha or kick", line)

    def _value(self, node, env):
        """An argument or list item: a bound name may stand for a pitch or list."""
        if isinstance(node, Ident) and node.name in env:
            return copy.deepcopy(env[node.name])
        return self._subst(node, env)

    def _subst_list(self, items, env):
        out = []
        for item in items:
            if isinstance(item, IfStmt):
                chosen = item.then_body if self._truth(item.cond, env) else item.else_body
                out.extend(self._subst_list(chosen, env))
            elif isinstance(item, ForStmt):
                self._no_loop_decls(item.body, item.line)
                for value in self._loop_values(item, env):
                    body = self._subst_list(item.body, {**env, item.var: value})
                    self.expanded += len(body)
                    if self.expanded > MAX_EXPANDED:
                        raise ExpandError(f"for loops expand to more than {MAX_EXPANDED} "
                                          "statements", item.line)
                    out.extend(body)
            else:
                out.append(self._subst(item, env))
        return out

    @staticmethod
    def _no_loop_decls(body, line):
        """A declaration in a loop body, also inside its if/else branches,
        would be made once per value: report it before expanding."""
        for s in body:
            if isinstance(s, (PatternDecl, SectionDecl, LetStmt)):
                kind = type(s).__name__.replace("Decl", "").replace("Stmt", "").lower()
                raise ExpandError(f"a {kind} inside a for loop would be declared once "
                                  f"per value: declare it before the loop",
                                  getattr(s, "line", line))
            if isinstance(s, IfStmt):
                Expander._no_loop_decls(s.then_body, line)
                Expander._no_loop_decls(s.else_body, line)

    def _loop_values(self, loop, env):
        it = loop.iterable
        if isinstance(it, Ident):
            value = env.get(it.name)
            if not isinstance(value, ListLit):
                raise ExpandError(f"for loop over {it.name!r}, which is not a list "
                                  "parameter or loop variable", loop.line)
            return value.items
        if isinstance(it, ListLit):
            return [self._value(i, env) for i in it.items]
        assert isinstance(it, RangeLit)
        a = self._number(it.start, env, "a range")
        b = self._number(it.end, env, "a range")
        if a.denominator != 1 or b.denominator != 1:
            raise ExpandError(f"range bounds must be integers, got {float(a):g}..{float(b):g}",
                              loop.line)
        if b - a > MAX_LOOP_VALUES:
            raise ExpandError(f"for loop over {b - a} values (at most {MAX_LOOP_VALUES})",
                              loop.line)
        return [Num(int(i), loop.line) for i in range(int(a), int(b))]

    # -- parameterized patterns --

    def _call(self, stmt):
        """A play / use: point it at the instance its arguments select."""
        template = self.templates.get(stmt.pattern)
        args = stmt.args
        if template is None:
            if args:
                raise ExpandError(f"pattern {stmt.pattern!r} takes no parameters, "
                                  f"got {len(args)}"
                                  f"{_did_you_mean(stmt.pattern, self.templates)}", stmt.line)
            return dataclasses.replace(stmt, args=None)
        params = template.params
        if args is None or len(args) != len(params):
            got = 0 if args is None else len(args)
            raise ExpandError(f"pattern {stmt.pattern!r} takes {len(params)} parameter"
                              f"{'s' if len(params) != 1 else ''} ({', '.join(params)}), "
                              f"got {got}: write {stmt.pattern}({', '.join(params)}) with "
                              "a value for each", stmt.line)
        name = f"{template.name}({', '.join(_text(a) for a in args)})"
        if name not in self.made:
            self.made[name] = False
            if self.depth >= MAX_INSTANCE_DEPTH:
                raise ExpandError(f"pattern {template.name!r} instances nested more than "
                                  f"{MAX_INSTANCE_DEPTH} deep (recursive pattern?)", stmt.line)
            self.depth += 1
            env = dict(zip(params, args))
            try:
                body = self._subst_list(template.body, env)
                effects = self._subst_list(template.effects, env)   # `with lowpass cutoff`
            except ExpandError as e:
                if not e.called:         # name the innermost call: its arguments
                    e.called = True      # are what usually needs fixing
                    e.msg = f"{e.msg} (in {name}, called at line {stmt.line})"
                    e.args = (e.msg,)
                raise
            self.depth -= 1
            self.instances[template.name].append(
                PatternDecl(name=name, body=body, line=template.line, effects=effects,
                            call_line=stmt.line))
            self.made[name] = True
        return dataclasses.replace(stmt, pattern=name, args=None)

    def expand(self) -> Program:
        for s in self.program.statements:
            if isinstance(s, PatternDecl) and s.params:
                if s.name in self.templates:
                    raise ExpandError(f"pattern {s.name!r} redeclared", s.line)
                self.templates[s.name] = s
                self.instances[s.name] = []
        for s in self.program.statements:
            if isinstance(s, PatternDecl) and not s.params and s.name in self.templates:
                raise ExpandError(f"pattern {s.name!r} redeclared", s.line)
        body = self._subst_list(self.program.statements, {})
        out = []
        for s in body:
            if isinstance(s, PatternDecl) and s.params:
                out.extend(self.instances[s.name])   # unused templates vanish
            else:
                out.append(s)
        return Program(statements=out)


def expand(program: Program) -> Program:
    """The program with compile-time constructs expanded (ExpandError on misuse)."""
    if not _body_uses(program.statements):
        return program
    return Expander(program).expand()
