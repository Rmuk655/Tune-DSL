"""Cross-track glue: one v2 song through the synth, the SoundFont renderer,
the MIDI writer and back through the transcriber; plus the transcriber's
harmonic-ghost filter, bass pick and emitted timbres."""
import os
import shutil
import subprocess
import sys
import wave
from fractions import Fraction

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import mido
import numpy as np
import pytest

import sf2_render
import transcribe_poly as tp
from parser import parse
from semantic import analyze

try:
    import tinysoundfont  # noqa: F401
    HAVE_SF2 = sf2_render.find_default_soundfont() is not None
except ImportError:
    HAVE_SF2 = False

# tempo change, time signature, triplets, ties, kit drums, pan, program,
# gain, per-track effects, use/transpose, section/song
SONG = """tempo 110
time 4/4
tempo 90 at bar 3
time 3/4 at bar 5

instrument drums = kit gain 0.9 program 1
instrument bass  = square envelope 0.005 0.05 gain 0.8 pan -0.2 program 34
instrument gtr   = pulse gain 0.6 pan 0.3 program 26
instrument pad   = saw gain 0.5 program 89
instrument lead  = triangle program 74

effect reverb 1.0 0.25 on pad
effect lowpass 1500 on pad
effect delay 0.28 0.3 on gtr

pattern beat {
  repeat 2 {
    hit [kick, hihat] : 1/2
    hit hihat : 1/2
    hit [snare, hihat] : 1/2 @ 0.9
    hit hihat : 1/2
  }
}
pattern cell { note C3 : 1  note G3 : 1 }
pattern bassline {
  use cell
  use cell transpose -2 @ 0.8
}
pattern strums {
  strum [C4, E4, G4] : 2 delay 0.02
  strum [D4, F4, A4] : 2 delay 0.02
}
pattern pads {
  chord [C4, Eb4, G4] : 2 ~
  chord [C4, Eb4, G4] : 2
}
pattern tune {
  triplet { note C5 : 1  note D5 : 1  note E5 : 1 }
  note G5 : 1 ~
  note G5 : 1
}
section verse {
  play drums beat repeat 2
  play bass bassline repeat 2
  play gtr strums repeat 2
  play pad pads repeat 2
  play lead tune at bar 2
}
song {
  verse
  verse transpose 2
  verse
}
"""


def run(script, *args):
    return subprocess.run([sys.executable, os.path.join(ROOT, script), *args],
                          capture_output=True, text=True, cwd=ROOT)


def read_wav(path):
    with wave.open(str(path)) as w:
        ch, n = w.getnchannels(), w.getnframes()
        a = np.frombuffer(w.readframes(n), dtype=np.int16).reshape(-1, ch) / 32768.0
    return a


@pytest.fixture(scope="module")
def song_file(tmp_path_factory):
    p = tmp_path_factory.mktemp("integ") / "song.tune"
    p.write_text(SONG)
    return p


def test_song_analyzes_with_every_feature(song_file):
    res = analyze(parse(song_file.read_text()))
    for f in ("kit", "pan", "track_effects", "reverb", "tempo_map", "time", "tie",
              "tuplet", "use", "arrangement", "transpose", "gain", "program"):
        assert res.features is not None
        assert f in res.features, f
    assert res.tempo_map is not None
    assert [p.bpm for p in res.tempo_map] == [110, 90]
    assert res.tracks is not None
    assert res.stereo and len(res.tracks) == 15


def test_synth_wav_and_midi(song_file, tmp_path):
    out, mid = tmp_path / "s.wav", tmp_path / "s.mid"
    r = run("tune.py", str(song_file), "-o", str(out), "--export-midi", str(mid))
    assert r.returncode == 0, r.stderr
    a = read_wav(out)
    assert a.shape[1] == 2 and 0.9 < np.abs(a).max() <= 0.951
    m = mido.MidiFile(str(mid))
    msgs = [x for t in m.tracks for x in t]
    assert len(m.tracks) == 15
    assert [round(mido.tempo2bpm(x.tempo)) for x in msgs if x.type == "set_tempo"] == [110, 90]
    assert [(x.numerator, x.denominator) for x in msgs if x.type == "time_signature"] == [(4, 4), (3, 4)]
    assert {x.note for x in msgs if x.type == "note_on" and x.channel == 9} == {36, 38, 42}
    assert {x.program for x in msgs if x.type == "program_change"} == {0, 33, 25, 88, 73}


@pytest.mark.skipif(shutil.which("g++") is None, reason="g++ not on PATH")
def test_cpp_backend_renders_every_feature(song_file, tmp_path):
    out = tmp_path / "c.wav"
    r = run("tune.py", str(song_file), "--backend", "cpp", "-o", str(out))
    assert r.returncode == 0, r.stderr + r.stdout
    a = read_wav(out)
    assert a.shape[1] == 2 and 0.9 < np.abs(a).max() <= 0.951


@pytest.mark.skipif(not HAVE_SF2, reason="tinysoundfont or a default soundfont not installed")
def test_sf2_wav(song_file, tmp_path):
    out = tmp_path / "f.wav"
    r = run("tune.py", str(song_file), "--renderer", "sf2", "-o", str(out))
    assert r.returncode == 0, r.stderr
    a = read_wav(out)
    assert a.shape[1] == 2 and np.abs(a).max() > 0.1


@pytest.mark.skipif(not tp.basic_pitch_available(), reason="basic-pitch not installed")
def test_transcribed_song_compiles(song_file, tmp_path):
    wav, tune = tmp_path / "s.wav", tmp_path / "t.tune"
    assert run("tune.py", str(song_file), "-o", str(wav)).returncode == 0
    r = run("transcribe_audio.py", str(wav), "-o", str(tune), "--midi-out", str(tmp_path / "t.mid"))
    assert r.returncode == 0, r.stderr
    src = tune.read_text()
    assert "instrument bass = triangle program 34" in src
    res = analyze(parse(src))
    assert res.tracks is not None
    assert sum(len(t.events) for t in res.tracks) > 20
    assert run("tune.py", str(tune), "-o", str(tmp_path / "t.wav")).returncode == 0


def test_harmonic_ghost_filter():
    R = tp.RawNote
    root = R(1.0, 2.0, 48, 0.8)
    ghost = R(1.0, 1.5, 67, 0.2)       # 19 semitones up (3rd harmonic), quiet
    loud_octave = R(1.0, 2.0, 60, 0.6)  # a real chord tone an octave up
    late = R(2.5, 3.0, 67, 0.2)        # starts after the root ended
    kept = tp._drop_harmonic_ghosts([root, ghost, loud_octave, late])
    assert kept == [root, loud_octave, late]


def test_bass_pick_prefers_strong_note_over_kick_ghost():
    Q = tp.QNote
    kick = Q(Fraction(0), Fraction(1, 4), 36, 0.4)
    bass = Q(Fraction(0), Fraction(2), 48, 0.9)
    tp.split_voices([kick, bass])
    assert bass.voice == "bass" and kick.voice == "chords"
    # equal strength: the lower note wins, as before
    a, b = Q(Fraction(0), Fraction(1), 40, 0.5), Q(Fraction(0), Fraction(1), 45, 0.5)
    tp.split_voices([a, b])
    assert a.voice == "bass"
