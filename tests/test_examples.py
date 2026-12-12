"""Every bundled example compiles: examples/**/*.tune and draft.tune on the
Python backend (in process), and on the C++ backend through tune.py when
g++ is present. Files that use a feature the C++ backend lacks (ARCH-004 /
ARCH-011) must fail with a message naming it. Also checks the full
Kangal Irandal arrangement (examples/songs/kangal_irandal_full.tune)."""
import glob
import os
import shutil
import subprocess
import sys
import wave

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

import mido
import numpy as np
import pytest

import mixing
import reference
from parser import parse
from semantic import analyze
from pitch import pitch_to_freq

try:
    import tinysoundfont  # noqa: F401
    import sf2_render
    HAVE_SF2 = sf2_render.find_default_soundfont() is not None
except ImportError:
    HAVE_SF2 = False

EXAMPLES = sorted(glob.glob(os.path.join(ROOT, "examples", "**", "*.tune"), recursive=True)
                  + [os.path.join(ROOT, "draft.tune")])
IDS = [os.path.relpath(p, ROOT).replace(os.sep, "/") for p in EXAMPLES]

FULL = os.path.join(ROOT, "examples", "songs", "kangal_irandal_full.tune")
SHEET = os.path.join(ROOT, "examples", "chordsheets", "kangal_irandal.tune")


def compile_file(path):
    with open(path) as f:
        return analyze(parse(f.read()))


def run(*args):
    return subprocess.run([sys.executable, os.path.join(ROOT, "tune.py"), *args],
                          capture_output=True, text=True, cwd=ROOT)


def read_wav(path):
    with wave.open(str(path)) as w:
        ch, n, sr = w.getnchannels(), w.getnframes(), w.getframerate()
        a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch) / 32768.0
    return a, sr


def test_examples_found():
    names = set(IDS)
    assert "examples/songs/kangal_irandal_full.tune" in names
    for demo in ("tempo_map", "time_sig", "ties_tuplets", "drums", "mix_pan_fx",
                 "arrangement", "reuse_transpose", "mixing"):
        assert f"examples/features/{demo}.tune" in names


@pytest.mark.parametrize("path", EXAMPLES, ids=IDS)
def test_example_compiles_python(path, reference_render):
    res = compile_file(path)
    assert res.tracks
    with open(path) as f:
        buf = reference_render(f.read())
    assert np.all(np.isfinite(buf))
    assert 0.1 < np.abs(buf).max() <= 0.95 + 1e-9


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not on PATH")
@pytest.mark.parametrize("path", EXAMPLES, ids=IDS)
def test_example_cpp_backend(path, tmp_path):
    # the C++ backend renders every feature (slide, envelope, kit, pan,
    # track effects, reverb); parity is checked in test_codegen.py and test_cpp_v2_parity.py
    out = tmp_path / "c.wav"
    r = run(path, "--backend", "cpp", "-o", str(out))
    assert r.returncode == 0, r.stderr
    assert out.exists()


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not on PATH")
@pytest.mark.parametrize("demo,channels", [("drums", 1), ("mix_pan_fx", 2)])
def test_feature_demo_cpp_renders(demo, channels, tmp_path):
    out = tmp_path / "c.wav"
    r = run(os.path.join(ROOT, "examples", "features", demo + ".tune"),
            "--backend", "cpp", "-o", str(out))
    assert r.returncode == 0, r.stderr
    a, sr = read_wav(out)
    assert a.shape[1] == channels and sr == 44100


def test_feature_demos_use_their_feature():
    want = {"tempo_map": "tempo_map", "time_sig": "time", "ties_tuplets": "tuplet",
            "drums": "kit", "mix_pan_fx": "track_effects", "arrangement": "arrangement",
            "reuse_transpose": "use", "mixing": "duck"}
    for demo, feature in want.items():
        res = compile_file(os.path.join(ROOT, "examples", "features", demo + ".tune"))
        assert feature in res.features, demo
    assert "tie" in compile_file(os.path.join(ROOT, "examples", "features", "ties_tuplets.tune")).features


# -- Kangal Irandal full arrangement --

def test_kangal_full_melody_slot_disclaimer():
    src = open(FULL).read()
    body = src[src.index("pattern melody_slot"):]
    for phrase in ("MELODY SLOT. Copied verbatim from kangal_irandal.tune lead_3;",
                   "origin unverified; NOT claimed to be the song's melody;",
                   "Replace with a verified transcription."):
        assert phrase in body[:600]
    assert "OUR ARRANGEMENT" in src


def test_kangal_full_melody_slot_equals_lead_3():
    def notes(events):
        return [(e.freq_hz, e.start_beat, e.duration_beats, e.velocity) for e in events]
    slot = compile_file(FULL).note_events["melody_slot"]
    lead = compile_file(SHEET).note_events["lead_3_pattern"]
    assert len(slot) == 33 and notes(slot) == notes(lead)


def test_kangal_full_structure():
    res = compile_file(FULL)
    # 106 bpm, then `rit to 88 over 2 bars at bar 30`: a ramp over beats
    # 116-124 (bars 30-31), 88 bpm for the held last bar
    assert [(p.beat, p.bpm, p.ramp_to, p.ramp_end) for p in res.tempo_map] == [
        (0.0, 106.0, None, None), (116.0, 106.0, 88.0, 124.0), (124.0, 88.0, None, None)]
    assert set(res.instrument_info) == {"drums", "bass", "gtr", "keys", "pad", "lead", "tabla"}
    # tabla: intro tihai (bar 4), chorus theka (bars 5-12), verse keherwa
    # and tihai (bars 13-20), second chorus (21-28), outro (29-32)
    tabla = [t for t in res.tracks if t.instrument == "tabla"]
    assert [t.start_beat for t in tabla] == [12.0, 16.0, 48.0, 80.0, 112.0]
    assert all(t.events for t in tabla)
    assert res.instrument_info["tabla"].tune_hz == pitch_to_freq("C4")
    assert all(ev.drum_tune == pitch_to_freq("C4") for t in tabla for ev in t.events if ev.drum)
    assert {"kit", "arrangement", "use", "tie", "pan", "reverb", "program",
            "eq", "compress", "duck", "master", "automation", "bus"} <= res.features
    # pad section curve (intro swell, verse dip, swell into chorus 2),
    # lead lift in chorus 2, keys fade-in; the master has no fade-out, only
    # a 3 dB ease-down over the ritardando (bar 30 to bar 32)
    assert res.instrument_info["pad"].volume and res.instrument_info["keys"].volume
    assert res.instrument_info["lead"].volume
    (t0, t1, v0, v1), = res.master_volume
    assert (v0, v1) == (0.0, -3.0) and t1 < res.total_sec
    assert [b.name for b in res.buses] == ["room"]
    assert {n for n, i in res.instrument_info.items() if i.sends} == {"pad", "keys", "lead", "gtr", "tabla"}
    # chorus slot placed at bars 5 and 21, an octave up; the closing
    # cadence (melody_tag) on beat 3 of bar 31
    leads = [t for t in res.tracks if t.instrument == "lead"]
    assert [t.start_beat for t in leads] == [16.0, 80.0, 122.0]
    assert all(t.transpose == 12 for t in leads)


@pytest.fixture(scope="module")
def kangal_full_cli(tmp_path_factory):
    # one CLI render shared by the synth and MIDI tests: --export-midi runs
    # after the WAV is written and does not change it
    d = tmp_path_factory.mktemp("kangal_full")
    out, mid = d / "ki.wav", d / "ki.mid"
    return run(FULL, "-o", str(out), "--export-midi", str(mid)), out, mid


def test_kangal_full_synth_render(kangal_full_cli):
    r, out, _ = kangal_full_cli
    assert r.returncode == 0, r.stderr
    a, sr = read_wav(out)
    assert a.shape[1] == 2
    # 29 bars at 106 bpm, the 2-bar ritardando to 88 and 1 bar at 88 bpm
    # = 73.4 s, plus the tail: the
    # room bus reverb runs on the lead's delay tail too, so the buffer is
    # about 1 s longer than with the old pad-only reverb. The song ends on
    # a held chord with no fade-out, so the tail rings past the last bar
    # (73.4 s) and dies out by the end of the buffer (76.6 s)
    assert 72.0 <= len(a) / sr <= 77.0
    assert np.abs(a[int(73.0 * sr):]).max() > 0.01
    assert np.abs(a[-sr // 4:]).max() < 1e-3
    # `master loud`: -1 dBFS ceiling (16-bit rounding adds < 1 LSB); the
    # preset aims at -9 LUFS and the limiter lands near -9.5 (the window
    # moved from pop's -11 with the preset change)
    assert np.abs(a).max() <= 10 ** (-1 / 20) + 1 / 32768
    lufs = mixing.integrated_lufs([a[:, 0], a[:, 1]], sr)
    assert -10.1 <= lufs <= -8.9


def test_kangal_full_midi(kangal_full_cli):
    r, _, mid = kangal_full_cli
    assert r.returncode == 0, r.stderr
    m = mido.MidiFile(str(mid))
    names, programs = set(), {}
    assert len(m.tracks) == len(compile_file(FULL).tracks)    # one MTrk per scheduled play
    for t in m.tracks:
        name = next(x.name for x in t if x.type == "track_name")
        names.add(name)
        progs = {(x.channel, x.program) for x in t if x.type == "program_change"}
        assert len(progs) == 1, name
        programs[name] = progs.pop()
        if name in ("drums", "tabla"):
            assert {x.channel for x in t if x.type == "note_on"} == {9}
    assert names == {"drums", "bass", "gtr", "keys", "pad", "lead", "tabla"}
    assert programs == {"drums": (9, 0), "bass": (0, 33), "gtr": (1, 25),
                        "keys": (2, 4), "pad": (3, 88), "lead": (4, 73), "tabla": (9, 0)}
    # the outro ritardando is a staircase of tempo events (one per 1/16
    # note over the 8-beat ramp) falling from 106 to 88
    bpms = [mido.tempo2bpm(x.tempo) for t in m.tracks for x in t if x.type == "set_tempo"]
    assert round(bpms[0]) == 106 and round(bpms[-1]) == 88 and len(bpms) > 10
    assert all(a >= b for a, b in zip(bpms, bpms[1:]))


@pytest.mark.skipif(not HAVE_SF2, reason="tinysoundfont or a default soundfont not installed")
def test_kangal_full_sf2_render(tmp_path):
    out = tmp_path / "ki_sf2.wav"
    r = run(FULL, "--renderer", "sf2", "-o", str(out))
    assert r.returncode == 0, r.stderr
    a, sr = read_wav(out)
    assert a.shape[1] == 2
    # the synth length plus the soundfont release tail; the room bus reverb
    # adds about 1 s more (see test_kangal_full_synth_render)
    assert 72.0 <= len(a) / sr <= 79.0
    assert 0.1 < np.abs(a).max() <= 0.951
