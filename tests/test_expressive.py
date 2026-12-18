"""Expressive pitch and timing: per-note and per-instrument vibrato, bend
(gamaka) curves, and seeded humanize.

Covers parsing and semantic errors (with line numbers), the measured
instantaneous frequency of the reference renderer, humanize determinism
and bounds, C++ and MLIR parity (both 0 LSB) per feature, MIDI
pitch-bend export, the SoundFont schedule, and that programs without the
new syntax are unchanged."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import glob
import shutil
import subprocess
import wave

import numpy as np
import pytest

from ast_nodes import HumanizeStmt
from parser import parse, ParseError
from semantic import analyze, SemanticError, humanize_unit, is_rest, pitch_offset_semis
from codegen import generate_cpp
import reference as ref
import midi_export
import sf2_render

REPO = os.path.join(os.path.dirname(__file__), "..")
SR = ref.SAMPLE_RATE


def an(src):
    return analyze(parse(src))


def notes(r, track=0):
    return [e for e in r.tracks[track].events if not is_rest(e)]


# -- parsing --

def test_note_options_any_order():
    a = notes(an("instrument a = sine\npattern m { note E4 : 1 vib 5.5 0.3 delay 0.1 @ 0.7 bend 2 }\n"
                 "play a m\n"))[0]
    b = notes(an("instrument a = sine\npattern m { note E4 : 1 bend [0:0, 1:2] @ 0.7 vibrato 5.5 0.3 "
                 "delay 0.1 }\nplay a m\n"))[0]
    assert a.vibrato == b.vibrato == (5.5, 0.3, 0.1)
    assert a.bend == b.bend == ((0.0, 0.0), (1.0, 2.0))
    assert a.velocity == b.velocity == 0.7


def test_bend_forms():
    r = an("instrument a = sine\npattern m { note C4 : 1 bend +2  note C4 : 1 bend -1.5 "
           "note C4 : 1 bend [0:0, 0.3:-1, 1:0.5]  note C4 : 1 bend [0:1] }\nplay a m\n")
    assert [e.bend for e in notes(r)] == [((0.0, 0.0), (1.0, 2.0)), ((0.0, 0.0), (1.0, -1.5)),
                                         ((0.0, 0.0), (0.3, -1.0), (1.0, 0.5)), ((0.0, 1.0),)]


def test_humanize_statement_parses():
    prog = parse("humanize timing 8 ms velocity 0.08 seed 3\nhumanize timing 0.01 on a\n"
                 "instrument a = sine\n")
    h1, h2 = prog.statements[:2]
    assert isinstance(h1, HumanizeStmt) and isinstance(h2, HumanizeStmt)
    assert h1.timing_ms and h1.target is None and h2.target == "a" and not h2.timing_ms


@pytest.mark.parametrize("src,msg", [
    ("pattern m { note C4 : 1 vib 5 0.2 vib 5 0.2 }", "more than once"),
    ("pattern m { note C4 : 1 bend 1 bend 2 }", "more than once"),
    ("pattern m { note C4 : 1 bend [0 1] }", "COLON"),
    ("humanize seed 3\n", "timing or a velocity"),
    ("humanize timing 1 wobble 2\n", "humanize"),
    ("instrument a = sine vibrato 5 0.2 vibrato 5 0.2\n", "more than once"),
])
def test_parse_errors(src, msg):
    with pytest.raises(ParseError) as e:
        parse(src)
    assert msg in str(e.value)


# -- semantic errors --

SEM_ERRORS = [
    ("pattern m { note C4 : 1 vib -1 0.2 }", "vibrato rate"),
    ("pattern m { note C4 : 1 vib 5 13 }", "vibrato depth"),
    ("pattern m { note C4 : 1 vib 5 0.2 delay -1 }", "vibrato delay"),
    ("pattern m { note C4 : 1 bend [0:0, 0:1] }", "strictly increasing"),
    ("pattern m { note C4 : 1 bend [0:0, 1.5:1] }", "between 0 and 1"),
    ("pattern m { note C4 : 1 bend 25 }", "-24..24"),
    ("pattern m { note C4 : 1 bend 2 ~  note C4 : 1 }", "tied note"),
    ("pattern m { note C4 : 1 ~  note C4 : 1 vib 5 0.2 }", "tied note"),
]


@pytest.mark.parametrize("body,msg", SEM_ERRORS)
def test_semantic_errors_have_lines(body, msg):
    with pytest.raises(SemanticError) as e:
        an(f"instrument a = sine\n{body}\nplay a m\n")
    assert msg in str(e.value) and "line 2" in str(e.value)


@pytest.mark.parametrize("src,msg,line", [
    ("instrument d = kit vibrato 5 0.2\n", "kit instrument has no pitch", 1),
    ("humanize timing 5 ms on nope\ninstrument a = sine\n", "undeclared instrument", 1),
    ("humanize timing 5 ms\nhumanize velocity 0.1\n", "more than once", 2),
    ("humanize velocity 1\n", "below 1", 1),
    ("humanize timing 2\n", "between 0 and 1 second", 1),
    ("humanize timing 1 ms seed 0.5\n", "seed", 1),
])
def test_declaration_errors(src, msg, line):
    with pytest.raises(SemanticError) as e:
        an(src)
    assert msg in str(e.value) and f"line {line}" in str(e.value)


def test_features_and_lines():
    r = an("instrument a = sine vibrato 5 0.2\nhumanize timing 4 ms\n"
           "pattern m { note C4 : 1  note D4 : 1 bend 1 }\nplay a m\n")
    assert r.features is not None
    assert {"vibrato", "bend", "humanize"} <= r.features
    assert r.feature_lines is not None
    assert r.feature_lines["vibrato"] == 1 and r.feature_lines["humanize"] == 2
    assert r.feature_lines["bend"] == 3


def test_instrument_vibrato_defaults_and_overrides():
    r = an("instrument a = saw vibrato 6 0.25 delay 0.1\n"
           "pattern m { note C4 : 1  note D4 : 1 vib 4 0.5  note E4 : 1 vib 0 0  chord [C4, E4] : 1 "
           " slide G4 : 1  strum [C4, G4] : 1 }\nplay a m\n")
    vib = [e.vibrato for e in notes(r)]
    assert vib == [(6.0, 0.25, 0.1), (4.0, 0.5, 0.0), None] + [(6.0, 0.25, 0.1)] * 5


# -- measured frequency (reference renderer) --

def render_mono(src):
    out = ref.render_program(an(src))
    return out if out.ndim == 1 else out[:, 0]


def inst_freq(x, sr=SR):
    """Instantaneous frequency from upward zero crossings (interpolated):
    (crossing times, frequency of each period)."""
    s = np.signbit(x)
    idx = np.nonzero(s[:-1] & ~s[1:])[0]
    tc = (idx + x[idx] / (x[idx] - x[idx + 1])) / sr
    return tc[1:], 1.0 / np.diff(tc)


def test_constant_bend_frequency():
    # tempo 60: one beat = 1 s
    t, f = inst_freq(render_mono("tempo 60\ninstrument a = sine\npattern m { note A4 : 1 bend [0:2] }\n"
                                 "play a m\n"))
    mid = (t > 0.1) & (t < 0.9)
    assert np.allclose(f[mid], 440 * 2 ** (2 / 12), rtol=1e-4)


def test_linear_bend_frequency():
    t, f = inst_freq(render_mono("tempo 60\ninstrument a = sine\npattern m { note A4 : 2 bend +12 }\n"
                                 "play a m\n"))
    for at in (0.5, 1.0, 1.5):
        k = np.argmin(np.abs(t - at))
        assert f[k] == pytest.approx(440 * 2 ** ((12 * at / 2) / 12), rel=2e-3)


def test_vibrato_rate_depth_and_delay():
    rate, depth, delay = 5.0, 0.5, 0.4
    t, f = inst_freq(render_mono(f"tempo 60\ninstrument a = sine\n"
                                 f"pattern m {{ note A4 : 3 vib {rate} {depth} delay {delay} }}\nplay a m\n"))
    before = (t > 0.02) & (t < delay - 0.01)
    assert np.allclose(f[before], 440.0, rtol=1e-4)
    after = (t > delay + 0.1) & (t < 2.9)
    semis = 12 * np.log2(f[after] / 440.0)
    assert semis.max() == pytest.approx(depth, abs=0.03)
    assert semis.min() == pytest.approx(-depth, abs=0.03)
    # modulation rate from the sign changes of the semitone curve
    c = np.nonzero(np.diff(np.signbit(semis)))[0]
    period = 2 * np.mean(np.diff(t[after][c]))
    assert 1.0 / period == pytest.approx(rate, rel=0.03)


def test_pitch_offset_matches_render_model():
    ev = notes(an("tempo 60\ninstrument a = sine\npattern m { note A4 : 1 vib 5 0.3 bend "
                  "[0:0, 0.5:2, 1:2] }\nplay a m\n"))[0]
    assert pitch_offset_semis(ev, 0.0) == 0.0
    assert pitch_offset_semis(ev, 0.25) == pytest.approx(1.0 + 0.3 * np.sin(2 * np.pi * 5 * 0.25))
    assert pitch_offset_semis(ev, 0.75) == pytest.approx(2.0 + 0.3 * np.sin(2 * np.pi * 5 * 0.75))


def test_phase_is_continuous():
    # a phase that integrates frequency has no jumps: sample-to-sample
    # change of a sine stays below 2*pi*f_max/sr
    x = render_mono("tempo 60\ninstrument a = sine envelope 0 0\n"
                    "pattern m { note A4 : 1 vib 7 1 bend [0:0, 0.2:3, 0.6:-2, 1:0] }\nplay a m\n")
    fmax = 440 * 2 ** (4 / 12)
    x = x[:SR - 2]                       # the note's last sample is a hard stop
    assert np.abs(np.diff(x)).max() <= 2 * np.pi * fmax / SR * np.abs(x).max() * 1.01


# -- humanize --

HUM_SRC = ("tempo 100\nhumanize timing 8 ms velocity 0.08 seed {seed}\n"
           "instrument a = sine\ninstrument d = kit\n"
           "pattern m {{ note C4 : 1/4  note D4 : 1/4  chord [C4, E4, G4] : 1/2  note E4 : 1 }}\n"
           "pattern b {{ hit kick : 1/4  hit [snare, hihat] : 1/4  hit kick : 1/2 }}\n"
           "play a m repeat 4\nplay d b repeat 4\n")
PLAIN = an(HUM_SRC.format(seed=0).replace("humanize timing 8 ms velocity 0.08 seed 0\n", ""))


def test_humanize_hash_is_fixed():
    assert humanize_unit(1, 0, 0, 0) == 0.7695796330698264
    assert humanize_unit(7, 2, 5, 1) == 0.9351681628223012


def test_humanize_deterministic_and_seeded():
    a, b, c = an(HUM_SRC.format(seed=5)), an(HUM_SRC.format(seed=5)), an(HUM_SRC.format(seed=6))
    key = lambda r: [(e.start_beat, e.velocity) for t in r.tracks for e in t.events]
    assert key(a) == key(b) and key(a) != key(c)


def test_humanize_bounds_and_order():
    r = an(HUM_SRC.format(seed=9))
    beat_sec = 60.0 / 100
    assert r.tracks is not None and PLAIN.tracks is not None
    for t, t0 in zip(r.tracks, PLAIN.tracks):
        new = [e for e in t.events if not is_rest(e)]
        old = sorted((e for e in t0.events if not is_rest(e)), key=lambda e: e.start_beat)
        assert len(new) == len(old)
        moved = 0
        for e in new:
            # every event stays within 8 ms of some written start with the same note
            cands = [o for o in old if o.midi_note == e.midi_note
                     and abs(o.start_beat - e.start_beat) * beat_sec <= 0.008 + 1e-12]
            assert cands, e
            assert e.start_beat >= 0.0
            o = min(cands, key=lambda o: abs(o.start_beat - e.start_beat))
            assert o.velocity * 0.92 - 1e-12 <= e.velocity <= o.velocity * 1.08 + 1e-12
            moved += e.start_beat != o.start_beat
        assert moved > len(new) // 2      # drum hits included
        starts = [e.start_beat for e in t.events]
        assert starts == sorted(starts)
        assert all(e.start_sec == pytest.approx(e.start_beat * beat_sec) for e in t.events)


def test_humanize_never_before_zero_or_earlier_note():
    r = an("humanize timing 0.2\ninstrument a = sine\n"
           "pattern m { note C4 : 1/16  note D4 : 1/16  note E4 : 1/16  note F4 : 1/16 }\n"
           "play a m repeat 8\n")
    ev = notes(r)
    assert min(e.start_beat for e in ev) >= 0.0
    written = sorted(set(round(i / 16, 9) for i in range(32)))
    by_written = {}
    for i, e in enumerate(ev):
        by_written[written[i]] = e.start_beat
    vals = [by_written[w] for w in written]
    assert vals == sorted(vals)


def test_humanize_per_instrument_overrides_global():
    r = an("humanize timing 10 ms\nhumanize velocity 0.2 on b\ninstrument a = sine\ninstrument b = saw\n"
           "pattern m { note C4 : 1  note D4 : 1 }\nplay a m\nplay b m\n")
    a, b = notes(r, 0), notes(r, 1)
    assert any(e.start_beat not in (0.0, 1.0) for e in a) and all(e.velocity == 1.0 for e in a)
    assert [e.start_beat for e in b] == [0.0, 1.0] and any(e.velocity != 1.0 for e in b)


# -- C++ and MLIR parity per feature --

FEATURES = {
    "vib_note": "instrument a = sine\npattern m { note E4 : 1/2 vib 5.5 0.3  note G4 : 1 vib 6 1 delay 0.2 }\n"
                "play a m\n",
    "vib_instrument": "instrument a = triangle vibrato 5.5 0.2 delay 0.15 envelope 0.02 0.2\n"
                      "pattern m { note C4 : 1  chord [E4, G4] : 1  strum [C4, E4] : 1 }\nplay a m\n",
    "bend_curve": "instrument a = saw\npattern m { note D4 : 1 bend [0:-1, 0.3:0, 0.7:0, 1:2]  "
                  "note A4 : 1/2 bend +2  note G4 : 1 bend -1.5 }\nplay a m\n",
    "bend_square_pulse": "instrument a = square\ninstrument b = pulse pan 0.3\n"
                         "pattern m { note C4 : 1 bend [0:0, 0.5:1, 1:0]  note E3 : 1/2 vib 7 0.5 }\n"
                         "play a m\nplay b m\n",
    "vib_bend_slide": "instrument a = sine vibrato 5 0.2\n"
                      "pattern m { note C4 : 1 bend 2  slide G4 : 1  note E4 : 1 vib 0 0 }\nplay a m\n",
    "humanize": HUM_SRC.format(seed=3),
    "mixed_stereo_fx": "humanize timing 6 ms velocity 0.1 on a\neffect reverb 0.5 0.2\neffect delay 0.1 0.3 on a\n"
                       "instrument a = sine vibrato 5.5 0.25 pan -0.5\ninstrument b = noise gain 0.3 pan 0.5\n"
                       "pattern m { note A4 : 1 bend [0:0, 0.5:-2, 1:0]  note C5 : 1 }\n"
                       "play a m\nplay b m\n",
}

GXX = shutil.which("g++")
requires_gxx = pytest.mark.skipif(GXX is None, reason="g++ not available on this machine")
CXXFLAGS = ["-O3", "-march=native", "-ffast-math", "-flto", "-funroll-loops"]
MLIR_TOOLS = ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")
requires_mlir = pytest.mark.skipif(any(shutil.which(t) is None for t in MLIR_TOOLS),
                                   reason="MLIR toolchain not available on this machine")


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        return w.getnchannels(), np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)


def py_wav(r, tmp_path):
    path = tmp_path / "py.wav"
    ref.write_wav(str(path), ref.render_program(r))
    return read_wav(path)


def max_diff(a, b):
    assert a[0] == b[0] and len(a[1]) == len(b[1])
    return int(np.abs(a[1].astype(np.int32) - b[1].astype(np.int32)).max()) if len(a[1]) else 0


@requires_gxx
@pytest.mark.parametrize("name", sorted(FEATURES))
def test_cpp_parity(tmp_path, name):
    r = an(FEATURES[name])
    cpp = tmp_path / "p.cpp"
    cpp.write_text(generate_cpp(r))
    exe = tmp_path / "p"
    proc = subprocess.run(["g++", *CXXFLAGS, "-Wall", "-Wextra", "-o", str(exe), str(cpp)],
                          capture_output=True, text=True)
    assert proc.returncode == 0 and "\n".join(l for l in proc.stderr.splitlines() if "is aliased to 512 bit" not in l).strip() == "", proc.stderr
    subprocess.run([str(exe), str(tmp_path / "c.wav")], check=True, capture_output=True)
    py = py_wav(r, tmp_path)
    assert np.abs(py[1]).max() > 1000
    assert max_diff(py, read_wav(tmp_path / "c.wav")) == 0


@requires_mlir
@pytest.mark.parametrize("name", sorted(FEATURES))
def test_mlir_parity(tmp_path, name):
    from codegen_mlir import compile_and_run_mlir
    r = an(FEATURES[name])
    compile_and_run_mlir(r, str(tmp_path / "m.wav"))
    assert max_diff(py_wav(r, tmp_path), read_wav(tmp_path / "m.wav")) == 0


def test_mlir_adds_mod_functions_only_when_used():
    from codegen_mlir import generate_mlir
    plain, _, _ = generate_mlir(an("instrument a = sine\npattern m { note C4 : 1 }\nplay a m\n"))
    modded, _, _ = generate_mlir(an(FEATURES["vib_note"]))
    assert "@mod_phase" not in plain and "@synth_event_phased" not in plain
    assert "func.func @mod_phase" in modded and "func.func @synth_event_phased" in modded


# -- MIDI and SoundFont --

def test_midi_pitch_bend_events(tmp_path):
    mido = pytest.importorskip("mido")
    r = an("tempo 60\ninstrument a = sine\ninstrument b = sine\n"
           "pattern m { note C4 : 1 bend [0:0, 1:3]  note D4 : 1 vib 5 0.5 }\n"
           "pattern p { note C4 : 1 }\nplay a m\nplay b p\n")
    path = tmp_path / "x.mid"
    midi_export.export_midi(r, str(path))
    f = mido.MidiFile(str(path))
    ta, tb = f.tracks[0], f.tracks[1]
    cc = [(m.control, m.value) for m in ta if m.type == "control_change"]
    assert cc[:6] == [(101, 0), (100, 0), (6, 3), (38, 0), (101, 127), (100, 127)]
    pw = [m.pitch for m in ta if m.type == "pitchwheel"]
    # first note: rising to just under +3 semitones (range 3 = full scale)
    first = pw[:pw.index(0, 1)]
    assert first == sorted(first) and first[0] == 0 and first[-1] > 7800
    assert pw.count(0) >= 2                                   # reset after each note
    assert not any(m.type == "pitchwheel" for m in tb)        # plain instrument: no bends
    assert not any(m.type == "control_change" for m in tb)


def test_midi_unchanged_without_new_syntax(tmp_path):
    src = "instrument a = sine\npattern m { note C4 : 1  slide G4 : 1 }\nplay a m\n"
    path = tmp_path / "x.mid"
    midi_export.export_midi(an(src), str(path))
    mido = pytest.importorskip("mido")
    assert not any(m.type in ("pitchwheel", "control_change")
                   for t in mido.MidiFile(str(path)).tracks for m in t)


def test_sf2_schedule_has_pitch_bends():
    r = an("tempo 60\ninstrument a = sine vibrato 5 0.3\npattern m { note C4 : 1 bend 2 }\nplay a m\n")
    ranges = midi_export.bend_ranges(r)
    assert ranges == {"a": 3}
    sched = sf2_render._note_schedule(r.tracks, {"a": 0}, set(), SR, ranges)
    bends = [m for m in sched if m[2] == "bend"]
    assert len(bends) > 50 and bends[-1][4] == midi_export.BEND_CENTER
    on = next(m for m in sched if m[2] == "on")
    assert sched.index(bends[0]) < sched.index(on)


def test_sf2_render_with_bends():
    pytest.importorskip("tinysoundfont")
    if sf2_render.find_default_soundfont() is None:
        pytest.skip("no soundfont")
    out = sf2_render.render_sf2(an("instrument a = sine program 74 vibrato 5.5 0.3\n"
                                   "pattern m { note E4 : 1 bend 2 }\nplay a m\n"))
    assert out.shape[1] == 2 and np.abs(out).max() > 0.1


# -- programs without the new syntax are unchanged --

LEGACY = sorted(p for p in glob.glob(os.path.join(REPO, "examples", "**", "*.tune"), recursive=True)
                if not any(w in open(p).read() for w in ("vib", "bend", "humanize")))


@pytest.mark.parametrize("path", LEGACY, ids=[os.path.relpath(p, REPO) for p in LEGACY])
def test_legacy_examples_have_no_expressive_events(path):
    r = an(open(path).read())
    assert r.features is not None
    assert not ({"vibrato", "bend", "humanize"} & r.features)
    assert r.tracks is not None
    assert all(e.vibrato is None and e.bend is None for t in r.tracks for e in t.events)
    assert "static const int NUM_MODS = 0;" in generate_cpp(r)
