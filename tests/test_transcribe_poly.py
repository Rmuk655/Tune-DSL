import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import numpy as np
import pytest

import reference
import transcribe_eval as te
import transcribe_poly as tp
from audio_io import write_wav
from parser import parse
from semantic import analyze

SR = tp.ANALYSIS_SR

MELODY_100 = """tempo 100
instrument lead = triangle
pattern tune {
  repeat 4 {
    note C4 : 1/2
    note D4 : 1/2
    note E4 : 1/2
    note C4 : 1/2
    note E4 : 1
    note D4 : 1
  }
}
play lead tune
"""

MELODY_BASS = """tempo 96
instrument lead = sine
instrument bass = triangle
pattern tune {
  repeat 2 {
    note E5 : 1
    note G5 : 1
    note A5 : 1
    note G5 : 1
    note C6 : 1
    note B5 : 1
    note G5 : 2
  }
}
pattern low {
  repeat 2 {
    note C3 : 2
    note A2 : 2
    note F2 : 2
    note G2 : 2
  }
}
play lead tune
play bass low
"""

TRIPLETS_80 = """tempo 80
instrument lead = triangle
pattern tune {
  repeat 4 {
    note C5 : 1
    note E5 : 1/3
    note D5 : 1/3
    note C5 : 1/3
    note G4 : 1
    note A4 : 1/3
    note B4 : 1/3
    note C5 : 1/3
  }
}
play lead tune
"""


def _render(src):
    result = analyze(parse(src))
    y = np.asarray(reference.render_tracks(result, sample_rate=SR), dtype=np.float32)
    return result, (y.mean(axis=1) if y.ndim == 2 else y)


@pytest.fixture(scope="module")
def melody():
    return _render(MELODY_100)


@pytest.fixture(scope="module")
def melody_cqt(melody):
    _, y = melody
    return tp.transcribe_samples(y, SR, "cqt")


def test_tempo_of_a_100_bpm_melody_is_found_not_doubled(melody_cqt):
    assert abs(melody_cqt.tempo_bpm / 100 - 1) <= 0.02
    assert melody_cqt.tempo_bpm < 200


def test_estimate_tempo_on_click_tracks_across_the_range():
    fps = tp.ONSET_FPS
    for bpm in (72, 100, 128, 150):
        env = np.zeros(int(fps * 20))
        period = 60.0 / bpm * fps
        for k in np.arange(0, len(env) - 1, period):
            env[int(round(k))] = 1.0
            mid = int(round(k + period / 2))
            if mid < len(env):
                env[mid] = 0.3          # weaker off-beats
        est = tp.estimate_tempo(env, fps)
        assert abs(est / bpm - 1) <= 0.03, (bpm, est)


def test_given_tempo_is_used(melody):
    _, y = melody
    tr = tp.transcribe_samples(y, SR, "cqt", tempo_bpm=100)
    assert abs(tr.tempo_bpm - 100) < 1.5


@pytest.mark.parametrize("method", ["cqt", "mono"])
def test_monophonic_melody_f1(melody, method):
    result, y = melody
    tr = tp.transcribe_samples(y, SR, method)
    assert te.prf(te.ground_truth(result), tr.notes_sec())[2] >= 0.85


def test_quantized_grid_starts_on_the_downbeat(melody_cqt):
    first = min(n.start for n in melody_cqt.notes)
    assert first == 0
    assert [n.midi for n in sorted(melody_cqt.notes, key=lambda n: n.start)[:4]] == [60, 62, 64, 60]


def test_triplets_are_emitted_as_tuplets():
    result, y = _render(TRIPLETS_80)
    tr = tp.transcribe_samples(y, SR, "cqt", tempo_bpm=80)
    gt = te.triplet_beats(result)
    assert len(tr.triplet_beats) >= 0.8 * len(gt)
    src = tr.to_tune("v2")
    assert "tuplet 3:2" in src
    analyze(parse(src))


def test_triplets_off_never_emits_tuplets():
    _, y = _render(TRIPLETS_80)
    tr = tp.transcribe_samples(y, SR, "cqt", tempo_bpm=80, triplets="off")
    assert not tr.triplet_beats
    assert "tuplet" not in tr.to_tune("v2")


def test_melody_and_bass_are_split():
    result, y = _render(MELODY_BASS)
    tr = tp.transcribe_samples(y, SR, "cqt")
    mel = te.prf(te.ground_truth(result, {"lead"}), tr.notes_sec("melody"))[2]
    bass = te.prf(te.ground_truth(result, {"bass"}), tr.notes_sec("bass"))[2]
    assert mel >= 0.7 and bass >= 0.7, (mel, bass)
    src = tr.to_tune("v2")
    assert "instrument melody" in src and "instrument bass" in src


def test_no_split_keeps_one_voice():
    _, y = _render(MELODY_BASS)
    tr = tp.transcribe_samples(y, SR, "cqt", split=False)
    assert {n.voice for n in tr.notes} == {"chords"}


@pytest.mark.parametrize("syntax", ["v2", "legacy"])
def test_emitted_source_compiles(melody_cqt, syntax):
    src = melody_cqt.to_tune(syntax)
    result = analyze(parse(src))
    assert result.tracks
    if syntax == "legacy":
        assert " at bar" not in src and "time " not in src and "program" not in src


def test_waveform_override(melody_cqt):
    assert "instrument melody = square" in melody_cqt.to_tune("v2", waveform="square")


def test_round_trip_reproduces_the_transcription(melody_cqt):
    result = analyze(parse(melody_cqt.to_tune()))
    y = np.asarray(reference.render_tracks(result, sample_rate=SR), dtype=np.float32)
    y = y.mean(axis=1) if y.ndim == 2 else y
    tr2 = tp.transcribe_samples(y, SR, "cqt")
    a = sorted((float(n.start), n.midi) for n in melody_cqt.notes)
    b = sorted((float(n.start), n.midi) for n in tr2.notes)
    assert te.prf(a, b)[2] >= 0.8


def test_tempo_change_is_detected():
    src = MELODY_100.replace("play lead tune", "play lead tune\ntempo 75 at bar 5\n"
                             "play lead tune at bar 5")
    try:
        result, y = _render(src)
    except Exception:
        pytest.skip("this checkout's compiler has no `tempo ... at bar`")
    tr = tp.transcribe_samples(y, SR, "cqt")
    assert any(abs(bar - 5) <= 1 and abs(bpm / 75 - 1) <= 0.04 for bar, bpm in tr.tempo_changes)
    assert "tempo 75" in tr.to_tune("v2")


def test_time_signature_is_written(melody):
    _, y = melody
    tr = tp.transcribe_samples(y, SR, "cqt", time_sig=(3, 4))
    src = tr.to_tune("v2")
    assert "time 3/4" in src
    analyze(parse(src))


def test_errors_are_clean():
    with pytest.raises(tp.TranscribeError, match="too short"):
        tp.transcribe_samples(np.zeros(100, dtype=np.float32), SR, "cqt")
    with pytest.raises(tp.TranscribeError, match="triplets"):
        tp.transcribe_samples(np.zeros(SR, dtype=np.float32), SR, "cqt", triplets="maybe")
    with pytest.raises(tp.TranscribeError, match="unknown method"):
        tp.transcribe_samples(np.zeros(SR, dtype=np.float32), SR, "magic")
    with pytest.raises(tp.TranscribeError):
        tp.transcribe_samples(np.zeros(SR * 2, dtype=np.float32), SR, "cqt")   # silence


def test_auto_falls_back_to_cqt_without_basic_pitch(melody, monkeypatch):
    _, y = melody
    monkeypatch.setattr(tp, "basic_pitch_available", lambda: False)
    assert tp.transcribe_samples(y, SR, "auto").method == "cqt"
    with pytest.raises(tp.TranscribeError, match="basic-pitch"):
        tp.transcribe_samples(y, SR, "basic-pitch")


def test_basic_pitch_melody():
    if not tp.basic_pitch_available():
        pytest.skip("basic-pitch / onnxruntime not installed")
    result, y = _render(MELODY_100)
    tr = tp.transcribe_samples(y, SR, "basic-pitch")
    assert tr.method == "basic-pitch"
    assert te.prf(te.ground_truth(result), tr.notes_sec())[2] >= 0.9


def test_file_input_other_sample_rate_and_midi_out(tmp_path, melody):
    _, y = melody
    wav = tmp_path / "m.wav"
    write_wav(str(wav), tp_resample(y, SR, 44100), 44100, fmt="pcm24")
    tr = tp.transcribe(str(wav), method="cqt")
    assert abs(tr.tempo_bpm / 100 - 1) <= 0.02
    mid = tmp_path / "m.mid"
    tp.to_midi(tr, str(mid))
    assert mid.read_bytes()[:4] == b"MThd"


def tp_resample(y, a, b):
    from audio_io import resample
    return resample(y, a, b)


def test_cli(tmp_path, melody):
    import transcribe_audio
    _, y = melody
    wav = tmp_path / "m.wav"
    write_wav(str(wav), y, SR)
    out, mid = tmp_path / "d.tune", tmp_path / "d.mid"
    rc = transcribe_audio.main([str(wav), "-o", str(out), "--method", "cqt", "--tempo", "100",
                                "--triplets", "off", "--midi-out", str(mid)])
    assert rc == 0 and mid.exists()
    analyze(parse(out.read_text()))
    rc = transcribe_audio.main([str(wav), "-o", str(out), "--legacy", "--waveform", "triangle"])
    assert rc == 0 and "instrument transcribed = triangle" in out.read_text()
    assert transcribe_audio.main([str(tmp_path / "missing.wav")]) == 1
    with pytest.raises(SystemExit):
        transcribe_audio.main([str(wav), "--time", "3/5"])


def test_harmonic_ghost_filter_keeps_a_struck_triad_over_the_bass():
    # C2 bass, C3-E3-G3 and a C5 melody note struck with it: C3 and G3 sit
    # on the bass's 2nd and 3rd harmonics, but E3 next to them shows the
    # chord is played
    R = tp.RawNote
    bass = R(0.0, 1.0, 36, 0.9)
    chord = [R(0.0, 1.0, m, 0.3) for m in (48, 52, 55)] + [R(0.0, 1.0, 72, 0.8)]
    kept = tp._drop_harmonic_ghosts([bass] + chord)
    assert sorted(n.midi for n in kept) == [36, 48, 52, 55, 72]
    # a lone partial is still dropped, and so is one whose only neighbour
    # is the melody note on top
    assert [n.midi for n in tp._drop_harmonic_ghosts([bass, R(0.0, 1.0, 48, 0.3)])] == [36]
    lone = [bass, R(0.0, 1.0, 55, 0.3), R(0.0, 1.0, 57, 0.8)]
    assert sorted(n.midi for n in tp._drop_harmonic_ghosts(lone)) == [36, 57]
