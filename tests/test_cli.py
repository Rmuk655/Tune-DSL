import subprocess
import sys
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")


def run_cli(*args):
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, "tune.py"), *args],
        capture_output=True, text=True, cwd=ROOT,
    )


def test_cli_compiles_example_to_wav(tmp_path):
    out_path = tmp_path / "melody.wav"
    result = run_cli(os.path.join(ROOT, "examples", "melody.tune"), "-o", str(out_path))
    assert result.returncode == 0, result.stderr
    assert out_path.exists()
    assert out_path.stat().st_size > 44  # more than just a header
    assert "wrote" in result.stdout


def test_cli_missing_file_errors_cleanly():
    result = run_cli("does_not_exist.tune")
    assert result.returncode != 0
    assert "no such file" in result.stderr


def test_cli_syntax_error_reported(tmp_path):
    # tmp_path, not a fixed file under tests/: two runs at once would delete
    # each other's file.
    bad = tmp_path / "bad.tune"
    bad.write_text("tempo 120 instrument lead = sine\n")
    result = run_cli(str(bad))
    assert result.returncode != 0
    assert "error" in result.stderr.lower()


def test_cli_default_output_name(tmp_path):
    src = tmp_path / "song.tune"
    src.write_text("instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n")
    result = run_cli(str(src))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "song.wav").exists()


def test_cli_cpp_backend(tmp_path):
    import shutil
    if shutil.which("g++") is None:
        import pytest
        pytest.skip("g++ not available")
    src = tmp_path / "song.tune"
    src.write_text("instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n")
    out = tmp_path / "song.wav"
    result = run_cli(str(src), "-o", str(out), "--backend", "cpp")
    assert result.returncode == 0, result.stderr
    assert out.exists()
    assert out.stat().st_size > 44


def test_cli_mlir_backend(tmp_path):
    import shutil
    if any(shutil.which(t) is None for t in ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")):
        import pytest
        pytest.skip("MLIR toolchain not available")
    src = tmp_path / "song.tune"
    src.write_text("instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n")
    out = tmp_path / "song.wav"
    result = run_cli(str(src), "-o", str(out), "--backend", "mlir")
    assert result.returncode == 0, result.stderr
    assert out.exists()
    assert out.stat().st_size > 44


def test_cli_mlir_backend_handles_effects_and_alternate_waveforms(tmp_path):
    # regression test for the scope expansion: the MLIR backend now
    # supports everything the C++ backend does, not just the original
    # sine/square/saw/triangle-only subset
    import shutil
    if any(shutil.which(t) is None for t in ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")):
        import pytest
        pytest.skip("MLIR toolchain not available")
    src = tmp_path / "song.tune"
    src.write_text(
        "effect lowpass 800\ninstrument perc = noise\npattern m { note C4 : 1/4 }\nplay perc m\n"
    )
    out = tmp_path / "song.wav"
    result = run_cli(str(src), "-o", str(out), "--backend", "mlir")
    assert result.returncode == 0, result.stderr
    assert out.exists()
    assert out.stat().st_size > 44


def test_cli_export_midi(tmp_path):
    src = tmp_path / "song.tune"
    src.write_text(
        "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"
    )
    wav_out = tmp_path / "song.wav"
    midi_out = tmp_path / "song.mid"
    result = run_cli(str(src), "-o", str(wav_out), "--export-midi", str(midi_out))
    assert result.returncode == 0, result.stderr
    assert wav_out.exists()
    assert midi_out.exists()
    assert midi_out.stat().st_size > 20  # more than just a bare header
    assert midi_out.read_bytes()[:4] == b"MThd"


SONG = "instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n"


def _have_sf2():
    sys.path.insert(0, os.path.join(ROOT, "src"))
    try:
        import tinysoundfont  # noqa: F401
        from sf2_render import find_default_soundfont
    except ImportError:
        return False
    return find_default_soundfont() is not None


def _wav_channels(path):
    import wave
    with wave.open(str(path), "rb") as w:
        return w.getnchannels()


def test_cli_renderer_sf2_default_soundfont(tmp_path):
    import pytest
    if not _have_sf2():
        pytest.skip("sf2 extras not installed (requirements-sf2.txt)")
    src = tmp_path / "song.tune"
    src.write_text(SONG)
    out = tmp_path / "song.wav"
    result = run_cli(str(src), "-o", str(out), "--renderer", "sf2")
    assert result.returncode == 0, result.stderr
    assert _wav_channels(out) == 2
    assert "stereo" in result.stdout


def test_cli_missing_soundfont_errors_cleanly(tmp_path):
    src = tmp_path / "song.tune"
    src.write_text(SONG)
    result = run_cli(str(src), "-o", str(tmp_path / "x.wav"), "--soundfont", "/nonexistent.sf2")
    assert result.returncode == 1
    assert "soundfont not found: /nonexistent.sf2" in result.stderr
    assert not (tmp_path / "x.wav").exists()


def test_cli_sf2_without_tinysoundfont_gives_install_hint(tmp_path):
    # a shadowing tinysoundfont module that fails to import, as if absent
    blocker = tmp_path / "block"
    blocker.mkdir()
    (blocker / "tinysoundfont.py").write_text("raise ImportError('blocked for this test')\n")
    src = tmp_path / "song.tune"
    src.write_text(SONG)
    env = dict(os.environ, PYTHONPATH=str(blocker))
    result = subprocess.run(
        [sys.executable, os.path.join(ROOT, "tune.py"), str(src), "-o", str(tmp_path / "x.wav"),
         "--renderer", "sf2"], capture_output=True, text=True, cwd=ROOT, env=env)
    assert result.returncode == 1
    assert "pip install -r requirements-sf2.txt" in result.stderr
    assert "--no-deps" in result.stderr


def test_cli_stereo_flag_writes_two_channels(tmp_path):
    src = tmp_path / "song.tune"
    src.write_text(SONG)
    out = tmp_path / "song.wav"
    result = run_cli(str(src), "-o", str(out), "--stereo")
    assert result.returncode == 0, result.stderr
    assert _wav_channels(out) == 2


def test_cli_default_output_stays_mono(tmp_path):
    src = tmp_path / "song.tune"
    src.write_text(SONG)
    out = tmp_path / "song.wav"
    result = run_cli(str(src), "-o", str(out))
    assert result.returncode == 0, result.stderr
    assert _wav_channels(out) == 1


def test_cli_sf2_needs_python_backend(tmp_path):
    src = tmp_path / "song.tune"
    src.write_text(SONG)
    result = run_cli(str(src), "-o", str(tmp_path / "x.wav"), "--renderer", "sf2", "--backend", "cpp")
    assert result.returncode == 1
    assert "--backend python" in result.stderr

def test_export_midi_unwritable_tempo_exits_cleanly(tmp_path):
    # review regression: a tempo below the MIDI tempo-meta range used to
    # escape as an OverflowError traceback after the WAV was written
    src = tmp_path / "slow.tune"
    src.write_text("tempo 120\ntempo 3 at 4\ninstrument a = sine\n"
                   "pattern p { note C4 : 8 }\nplay a p\n")
    result = run_cli(str(src), "-o", str(tmp_path / "x.wav"),
                     "--export-midi", str(tmp_path / "x.mid"))
    assert result.returncode == 1
    assert "Traceback" not in result.stderr and "tempo 3 bpm" in result.stderr


def test_cli_stereo_flag_on_compiled_backends(tmp_path):
    """--stereo now works on every backend (C++/MLIR render stereo too)."""
    import shutil, wave
    src = tmp_path / "s.tune"
    src.write_text("instrument lead = sine\npattern m { note C4 : 1/4 }\nplay lead m\n")
    backends = []
    if shutil.which("g++"):
        backends.append("cpp")
    if shutil.which("mlir-opt-21") or shutil.which("mlir-opt"):
        backends.append("mlir")
    for backend in backends:
        out = tmp_path / f"s_{backend}.wav"
        result = run_cli(str(src), "-o", str(out), "--stereo", "--backend", backend)
        assert result.returncode == 0, result.stderr
        with wave.open(str(out)) as w:
            assert w.getnchannels() == 2


SIMPLE = "instrument s = sine\npattern p { note C4 : 1 }\nplay s p\n"


def test_cli_accepts_utf8_bom_source(tmp_path):
    src = tmp_path / "bom.tune"
    src.write_bytes(b"\xef\xbb\xbf" + SIMPLE.encode())
    result = run_cli(str(src), "-o", str(tmp_path / "bom.wav"))
    assert result.returncode == 0, result.stderr


def test_cli_non_utf8_source_errors_cleanly(tmp_path):
    src = tmp_path / "latin1.tune"
    src.write_bytes(b"# caf\xe9\n" + SIMPLE.encode())
    result = run_cli(str(src))
    assert result.returncode == 1
    assert "not UTF-8" in result.stderr and "Traceback" not in result.stderr


def test_cli_unwritable_outputs_error_cleanly(tmp_path):
    src = tmp_path / "ok.tune"
    src.write_text(SIMPLE)
    for args in (["-o", str(tmp_path / "missing" / "x.wav")],
                 ["-o", str(tmp_path)],
                 ["-o", str(tmp_path / "x.wav"), "--export-midi",
                  str(tmp_path / "missing" / "x.mid")]):
        result = run_cli(str(src), *args)
        assert result.returncode == 1, args
        assert "cannot write" in result.stderr and "Traceback" not in result.stderr


def test_cli_compare_to_a_non_wav_errors_cleanly(tmp_path):
    src = tmp_path / "ok.tune"
    src.write_text(SIMPLE)
    result = run_cli(str(src), "-o", str(tmp_path / "x.wav"), "--compare-to", str(src))
    assert result.returncode == 1
    assert "error comparing audio" in result.stderr and "Traceback" not in result.stderr


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
