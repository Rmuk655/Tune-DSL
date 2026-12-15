"""Tempo ramps (accelerando / ritardando, ARCH-016): parsing, semantic
errors, exact onset times against the analytic integral, the interaction
rules (time signatures, song cursor, strum, humanize, automation), the
MIDI tempo staircase and C++ / MLIR parity."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import math
import shutil
import subprocess
import wave

import numpy as np
import pytest

from ast_nodes import SongDecl, TempoRampStmt, TempoStmt
from parser import parse, ParseError
from semantic import (analyze, SemanticError, beat_to_sec, tempo_at, humanize_unit,
                      _sec_to_beat)
from codegen import generate_cpp
from codegen_mlir import compile_and_run_mlir
from midi_export import export_midi
import reference as ref

REPO = os.path.join(os.path.dirname(__file__), "..")
GXX = shutil.which("g++")
requires_gxx = pytest.mark.skipif(GXX is None, reason="g++ not available on this machine")
MLIR_TOOLS = ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")
requires_mlir = pytest.mark.skipif(
    any(shutil.which(t) is None for t in MLIR_TOOLS),
    reason="mlir-opt-21/mlir-translate-21/llc-21/gcc not all available on this machine",
)

HEAD = "instrument lead = sine\npattern q { note A4 : 1 }\n"


def compile_src(src):
    return analyze(parse(src))


def analytic_sec(b, b0, b1, p0, p1, t0):
    """Seconds at beat b inside a ramp from (b0, p0) to (b1, p1) that starts
    at t0 seconds: bpm(b) is linear in b and dt/db = 60 / bpm(b)."""
    L = b1 - b0
    bpm = p0 + (p1 - p0) * (b - b0) / L
    return t0 + 60.0 * L / (p1 - p0) * math.log(bpm / p0)


# -- parser --

def test_parse_tempo_ramp_over_bars_at():
    stmt = parse("tempo 96 to 120 over 4 bars at bar 9\n").statements[0]
    assert isinstance(stmt, TempoRampStmt)
    assert stmt.over is not None and stmt.at is not None
    assert stmt.kind == "tempo" and stmt.over[0] == "bars" and stmt.at[0] == "bar"
    assert stmt.until is None and stmt.start is not None


def test_parse_tempo_ramp_from_to():
    stmt = parse("tempo 96 to 120 from bar 9 to bar 13\n").statements[0]
    assert isinstance(stmt, TempoRampStmt) and stmt.at is not None and stmt.until is not None
    assert stmt.at[0] == "bar" and stmt.until[0] == "bar" and stmt.over is None


@pytest.mark.parametrize("word, kind", [("accel", "accel"), ("accelerando", "accel"),
                                        ("rit", "rit"), ("ritardando", "rit")])
def test_parse_accel_rit(word, kind):
    stmt = parse(f"{word} to 100 over 8 beats at 16\n").statements[0]
    assert isinstance(stmt, TempoRampStmt)
    assert stmt.over is not None and stmt.at is not None
    assert stmt.kind == kind and stmt.start is None and stmt.over[0] == "beats"
    assert stmt.at == ("beat", stmt.at[1])


def test_plain_tempo_still_a_step():
    stmt = parse("tempo 96 at bar 3\n").statements[0]
    assert isinstance(stmt, TempoStmt)


def test_parse_song_ramp():
    prog = parse(HEAD + "section a bars 1 { play lead q }\n"
                 "song {\n  a\n  rit to 60 over 1 bar\n  a\n}\n")
    song = prog.statements[-1]
    assert isinstance(song, SongDecl)
    assert any(isinstance(i, TempoRampStmt) and i.kind == "rit" for i in song.items)


@pytest.mark.parametrize("src, msg", [
    ("tempo 96 to 120\n", "needs `over"),
    ("tempo 96 to 120 over 4 bananas\n", "bars"),
    ("accel 120 over 2 bars\n", "unexpected"),
    ("rit to 80 from bar 3\n", "expected `to"),
    ("tempo 96 to 120 over 4 bars at bar 2 at bar 3\n", "NEWLINE"),
])
def test_parse_errors(src, msg):
    with pytest.raises(ParseError, match=msg):
        parse(src)


def test_song_ramp_rejects_position():
    src = (HEAD + "section a bars 1 { play lead q }\n"
           "song {\n  a\n  accel to 160 over 1 bar at bar 2\n}\n")
    with pytest.raises(ParseError, match="song cursor") as err:
        parse(src)
    assert "6:" in str(err.value)


def test_section_named_accel_still_works():
    prog = (HEAD + "section accel bars 1 { play lead q }\n"
            "song {\n  accel\n  accel repeat 2\n}\n")
    res = compile_src(prog)
    assert res.total_beats == 12


# -- semantic errors, with line numbers --

@pytest.mark.parametrize("body, line, msg", [
    ("tempo 100 to 140 over 2 bars at bar 3\ntempo 90 to 120 over 2 bars at bar 4\n",
     4, "overlaps the tempo ramp at line 3"),
    ("tempo 100 to 140 over 4 bars at bar 3\ntempo 90 at bar 5\n",
     4, r"tempo change at bar 5 falls inside the tempo ramp from bar 3 to bar 7 \(line 3\)"),
    ("tempo 100\naccel to 90 over 2 bars at bar 2\n", 4, "accel must raise the tempo"),
    ("tempo 100\nrit to 120 over 2 bars at bar 2\n", 4, "rit must lower the tempo"),
    ("tempo 100 to 120 over 0 bars at bar 2\n", 3, "ramp length must be positive"),
    ("tempo 100 to 120 from bar 5 to bar 3\n", 3, "must end after it starts"),
    ("tempo 0 to 120 over 2 bars\n", 3, "tempo must be positive"),
    ("tempo 100 to -5 over 2 bars\n", 3, "tempo must be positive"),
    ("tempo 90 at bar 3\ntempo 100 to 120 over 2 bars at bar 3\n",
     4, "two tempos at bar 3"),
])
def test_semantic_errors(body, line, msg):
    src = HEAD + body + "play lead q repeat 40\n"
    with pytest.raises(SemanticError, match=msg) as err:
        compile_src(src)
    assert err.value.line == line


def test_step_at_ramp_edges_is_allowed():
    res = compile_src(HEAD + "tempo 100 at bar 3\naccel to 140 over 2 bars at bar 3\n"
                      "tempo 90 at bar 5\nplay lead q repeat 24\n")
    assert res.tempo_map is not None
    pts = [(p.beat, p.bpm, p.ramp_to) for p in res.tempo_map]
    assert pts == [(0.0, 120.0, None), (8.0, 100.0, 140.0), (16.0, 90.0, None)]


def test_adjacent_ramps():
    res = compile_src(HEAD + "tempo 100\naccel to 140 over 1 bar at bar 2\n"
                      "rit to 80 over 1 bar at bar 3\nplay lead q repeat 16\n")
    assert res.tempo_map is not None
    pts = [(p.beat, p.bpm, p.ramp_to) for p in res.tempo_map]
    assert pts == [(0.0, 100.0, None), (4.0, 100.0, 140.0), (8.0, 140.0, 80.0),
                   (12.0, 80.0, None)]


# -- exact timing --

RAMP = HEAD + "tempo 100\ntempo 100 to 140 over 2 bars at bar 3\nplay lead q repeat 24\n"


def test_onsets_match_analytic_integral():
    res = compile_src(RAMP)
    t8 = 8 * 0.6
    t16 = analytic_sec(16, 8, 16, 100.0, 140.0, t8)
    assert res.tracks is not None
    for ev in res.tracks[0].events:
        b = ev.start_beat
        if b <= 8:
            want = b * 0.6
        elif b <= 16:
            want = analytic_sec(b, 8, 16, 100.0, 140.0, t8)
        else:
            want = t16 + (b - 16) * 60.0 / 140.0
        assert ev.start_sec == pytest.approx(want, rel=1e-13, abs=1e-13)
        end = beat_to_sec(res, b + 1)
        assert ev.dur_sec == pytest.approx(end - ev.start_sec, rel=1e-12, abs=1e-13)
    # whole ramp: 60 L ln(p1/p0) / (p1 - p0) seconds
    assert t16 - t8 == pytest.approx(60 * 8 * math.log(1.4) / 40, rel=1e-14)
    assert res.total_sec == pytest.approx(t16 + 8 * 60.0 / 140.0, rel=1e-14)
    assert res.features is not None
    assert "tempo_ramp" in res.features


def test_rit_and_from_to_form_agree():
    a = compile_src(HEAD + "tempo 120\nrit to 80 over 2 bars at bar 2\nplay lead q repeat 16\n")
    b = compile_src(HEAD + "tempo 120\ntempo 120 to 80 from bar 2 to bar 4\n"
                    "play lead q repeat 16\n")
    assert a.tracks is not None and b.tracks is not None
    assert [e.start_sec for e in a.tracks[0].events] == [e.start_sec for e in b.tracks[0].events]
    t4 = 2.0
    assert a.tracks[0].events[9].start_sec == pytest.approx(
        analytic_sec(9, 4, 12, 120.0, 80.0, t4), rel=1e-14)


def test_instantaneous_tempo_and_inverse():
    res = compile_src(RAMP)
    assert tempo_at(res, 0) == 100.0
    assert tempo_at(res, 12) == pytest.approx(120.0)
    assert tempo_at(res, 16) == 140.0
    for b in (0.5, 8.0, 9.25, 12.0, 15.9, 20.0):
        assert _sec_to_beat(res.tempo_map, beat_to_sec(res, b)) == pytest.approx(b, abs=1e-12)


def test_equal_start_and_end_is_a_constant_segment():
    a = compile_src(HEAD + "tempo 100\ntempo 90 to 90 over 2 bars at bar 3\n"
                    "play lead q repeat 24\n")
    b = compile_src(HEAD + "tempo 100\ntempo 90 at bar 3\nplay lead q repeat 24\n")
    assert a.tempo_map is not None
    assert all(p.ramp_to is None for p in a.tempo_map)
    assert a.tracks is not None and b.tracks is not None
    assert [e.start_sec for e in a.tracks[0].events] == [e.start_sec for e in b.tracks[0].events]


def test_programs_without_ramps_have_no_ramp_points():
    res = compile_src(HEAD + "tempo 100\ntempo 80 at bar 2\nplay lead q repeat 8\n")
    assert res.tempo_map is not None
    assert all(p.ramp_to is None and p.ramp_end is None for p in res.tempo_map)
    assert res.features is not None
    assert "tempo_ramp" not in res.features
    # step map times stay the exact legacy formula
    assert res.tracks is not None
    assert res.tracks[0].events[3].start_sec == 3 * (60.0 / 100)


def test_over_bars_follows_time_signatures():
    # bar 2 starts at beat 4 (4/4); from bar 3 on bars are 3 beats (3/4)
    res = compile_src(HEAD + "time 3/4 at bar 3\ntempo 100\naccel to 130 over 2 bars at bar 2\n"
                      "play lead q repeat 16\n")
    assert res.tempo_map is not None
    ramp = [p for p in res.tempo_map if p.ramp_to is not None][0]
    assert (ramp.beat, ramp.ramp_end) == (4.0, 11.0)


def test_song_ramp_at_cursor():
    res = compile_src(HEAD + "tempo 120\nsection a bars 1 { play lead q repeat 4 }\n"
                      "song {\n  a\n  rit to 60 over 1 bar\n  a\n  a\n}\n")
    assert res.tempo_map is not None
    pts = [(p.beat, p.bpm, p.ramp_to, p.ramp_end) for p in res.tempo_map]
    assert pts == [(0.0, 120.0, None, None), (4.0, 120.0, 60.0, 8.0), (8.0, 60.0, None, None)]
    assert res.tracks is not None
    starts = [e.start_sec for e in res.tracks[1].events]
    assert starts[2] == pytest.approx(analytic_sec(6, 4, 8, 120.0, 60.0, 2.0), rel=1e-14)


def test_tie_across_ramp_is_timed_by_the_integral():
    res = compile_src("instrument lead = sine\npattern m { rest : 6  note C4 : 2 ~  note C4 : 2 }\n"
                      "tempo 100\naccel to 150 over 1 bar at bar 2\nplay lead m\n")
    assert res.tracks is not None
    ev = [e for e in res.tracks[0].events if e.freq_hz is not None][0]
    assert ev.duration_beats == 4
    want = analytic_sec(8, 4, 8, 100.0, 150.0, 2.4) + 2 * 0.4 - analytic_sec(6, 4, 8, 100.0,
                                                                              150.0, 2.4)
    assert ev.dur_sec == pytest.approx(want, rel=1e-13)


def test_strum_inside_ramp_keeps_seconds_spacing():
    res = compile_src("instrument g = triangle\npattern s { rest : 5  strum [C4, E4, G4] : 2 "
                      "delay 0.03 }\ntempo 100\naccel to 160 over 2 bars at bar 2\nplay g s\n")
    assert res.tracks is not None
    starts = [e.start_sec for e in res.tracks[0].events if e.freq_hz is not None]
    assert starts[0] == pytest.approx(analytic_sec(5, 4, 12, 100.0, 160.0, 2.4), rel=1e-14)
    assert starts[1] - starts[0] == pytest.approx(0.03, abs=1e-12)
    assert starts[2] - starts[0] == pytest.approx(0.06, abs=1e-12)


def test_humanize_inside_ramp_shifts_by_seconds():
    src = (HEAD + "tempo 100\naccel to 160 over 2 bars at bar 2\n"
           "humanize timing 10 ms seed 7\nplay lead q repeat 12\n")
    res = compile_src(src)
    assert res.tracks is not None
    events = res.tracks[0].events
    for ordinal, ev in enumerate(events):
        written = float(ordinal)
        shift = 0.010 * humanize_unit(7, 0, ordinal, 0)
        if 4 <= written < 12 and written > 0:
            assert ev.start_sec == pytest.approx(beat_to_sec(res, written) + shift, abs=1e-12)
    again = compile_src(src).tracks
    assert again is not None
    assert again[0].events[5].start_sec == events[5].start_sec


def test_automation_and_fade_follow_the_ramp():
    res = compile_src(HEAD + "tempo 100\naccel to 140 over 2 bars at bar 3\n"
                      "automate volume [bar 3: 0 dB, bar 4: -6 dB] on lead\n"
                      "fade out 1 bars at bar 4\nplay lead q repeat 24\n")
    t3, t4 = beat_to_sec(res, 8), beat_to_sec(res, 12)
    t5 = beat_to_sec(res, 16)
    assert res.instrument_info is not None
    assert res.instrument_info["lead"].volume == [(t3, t4, 0.0, -6.0)]
    assert res.master_volume is not None
    (s0, s1, l0, l1), = res.master_volume
    assert (l0, l1) == (0.0, None)
    assert s0 == pytest.approx(t4, abs=1e-12) and s1 == pytest.approx(t5, abs=1e-12)
    assert t4 == pytest.approx(analytic_sec(12, 8, 16, 100.0, 140.0, 4.8), rel=1e-14)


# -- MIDI tempo staircase --

def test_midi_tempo_staircase(tmp_path):
    mido = pytest.importorskip("mido")
    res = compile_src(RAMP)
    path = str(tmp_path / "ramp.mid")
    export_midi(res, path)
    mf = mido.MidiFile(path)
    tick, tempos = 0, []
    for msg in mf.tracks[0]:
        tick += msg.time
        if msg.type == "set_tempo":
            tempos.append((tick, msg.tempo))
    ppq = mf.ticks_per_beat
    ticks = [t for t, _ in tempos]
    # step every 1/16 note (ppq / 4 ticks) from bar 3 (beat 8) to bar 5 (beat 16)
    assert ticks == [0] + list(range(8 * ppq, 16 * ppq, ppq // 4)) + [16 * ppq]
    assert tempos[0][1] == 600000 and tempos[-1][1] == round(60_000_000 / 140)
    # each step's tempo is the step's average, so every step boundary lands
    # on the exact ramp time (to the microsecond rounding of FF51)
    sec, last_tick, last_tempo = 0.0, 0, None
    for t, us in tempos:
        if last_tempo is not None:
            sec += (t - last_tick) / ppq * last_tempo / 1e6
        if t >= 8 * ppq:
            assert sec == pytest.approx(beat_to_sec(res, t / ppq), abs=2e-6)
        last_tick, last_tempo = t, us
    # the parsed file plays as long as the program (mido sums the tempo map)
    assert mf.length == pytest.approx(beat_to_sec(res, 24), abs=1e-4)


def test_midi_without_ramps_unchanged(tmp_path):
    mido = pytest.importorskip("mido")
    res = compile_src(HEAD + "tempo 100\ntempo 80 at bar 2\nplay lead q repeat 8\n")
    path = str(tmp_path / "step.mid")
    export_midi(res, path)
    tempos = [m.tempo for m in mido.MidiFile(path).tracks[0] if m.type == "set_tempo"]
    assert tempos == [600000, 750000]


# -- backend parity --

PARITY_SRC = """
tempo 96
time 3/4 at bar 4
instrument lead = triangle
instrument bass = saw gain 0.5
pattern m { note A4 : 1  note C5 : 1/2  note E5 : 1/2  triplet { note D5 : 1/2  note E5 : 1/2  note F5 : 1/2 } }
pattern b { note A2 : 3 ~  note A2 : 1 }
accel to 132 over 3 bars at bar 2
rit to 72 from bar 6 to bar 8
play lead m repeat 8
play bass b repeat 3 at bar 2
"""


def read_wav_pcm(path):
    with wave.open(path, "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def diff_max(path_a, path_b):
    a, b = read_wav_pcm(path_a), read_wav_pcm(path_b)
    assert len(a) == len(b), f"length mismatch: {len(a)} vs {len(b)}"
    return int(np.abs(a.astype(np.int32) - b.astype(np.int32)).max())


def test_parity_program_uses_ramps():
    res = compile_src(PARITY_SRC)
    assert res.tempo_map is not None
    assert sum(p.ramp_to is not None for p in res.tempo_map) == 2
    assert not res.stereo


@requires_gxx
def test_cpp_matches_reference_bit_for_bit(tmp_path):
    res = compile_src(PARITY_SRC)
    py_path = str(tmp_path / "py.wav")
    ref.write_wav(py_path, ref.render_program(res))
    cpp_path = tmp_path / "prog.cpp"
    cpp_path.write_text(generate_cpp(res))
    exe = tmp_path / "prog"
    proc = subprocess.run(["g++", "-O3", "-march=native", "-ffast-math", "-flto",
                           "-funroll-loops", "-o", str(exe), str(cpp_path)],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    out = str(tmp_path / "cpp.wav")
    run = subprocess.run([str(exe), out], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert diff_max(py_path, out) == 0


@requires_mlir
def test_mlir_matches_reference(tmp_path):
    res = compile_src(PARITY_SRC)
    py_path = str(tmp_path / "py.wav")
    mlir_path = str(tmp_path / "mlir.wav")
    ref.write_wav(py_path, ref.render_program(res))
    compile_and_run_mlir(res, mlir_path)
    assert diff_max(py_path, mlir_path) == 0


def test_feature_example_compiles():
    with open(os.path.join(REPO, "examples", "features", "tempo_ramp.tune")) as f:
        res = compile_src(f.read())
    assert res.features is not None
    assert "tempo_ramp" in res.features
    assert res.tempo_map is not None
    assert any(p.ramp_to is not None and p.ramp_to > p.bpm for p in res.tempo_map)
    assert any(p.ramp_to is not None and p.ramp_to < p.bpm for p in res.tempo_map)
