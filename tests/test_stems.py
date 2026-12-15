"""src/stems.py (Demucs discovery, cache, input prep) and the --stems
plumbing in transcribe_audio.py. Demucs itself is only needed by the
last test, which skips when no interpreter can import it."""

import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import numpy as np
import pytest

import reference
import stems
import transcribe_audio
from audio_io import load_wav, write_wav
from parser import parse
from semantic import analyze

SR = 22050

KIT_BAND = """tempo 100
time 4/4
instrument d = kit
instrument bass = saw
instrument keys = square gain 0.5
pattern beat {
  repeat 4 {
    hit [kick, hihat] : 1/2
    hit hihat : 1/2
    hit [snare, hihat] : 1/2
    hit hihat : 1/2
  }
}
pattern bl { repeat 2 { note C2 : 1
 note G2 : 1 } }
pattern kl { chord [C4, E4, G4] : 2
 chord [A3, C4, F4] : 2 }
play d beat at bar 1
play bass bl at bar 1
play keys kl at bar 1
"""


def _render_parts(src, tmp_path):
    """One WAV per instrument of src, named like the Demucs stems."""
    res = analyze(parse(src))
    names = {"d": "drums", "bass": "bass", "keys": "other"}
    out = {}
    for inst, stem in names.items():
        part = analyze(parse(src))
        assert part.tracks is not None
        part.tracks = [t for t in part.tracks if t.instrument == inst]
        y = np.asarray(reference.render_tracks(part, sample_rate=SR), dtype=np.float32)
        y = y.mean(axis=1) if y.ndim == 2 else y
        p = str(tmp_path / f"{stem}.wav")
        write_wav(p, y, SR)
        out[stem] = p
    return res, out


@pytest.fixture(autouse=True)
def _fresh_runner_cache(monkeypatch):
    monkeypatch.setattr(stems, "_runner_cache", {})
    monkeypatch.delenv(stems.ENV_VAR, raising=False)


# --- discovery ---------------------------------------------------------------

def test_env_var_interpreter_wins(monkeypatch):
    monkeypatch.setenv(stems.ENV_VAR, "/opt/torch/bin/python")
    seen = []
    monkeypatch.setattr(stems, "_probe", lambda cmd, timeout=180.0: seen.append(cmd) or True)
    r = stems.find_demucs()
    assert r.kind == "subprocess" and r.cmd == ["/opt/torch/bin/python"]
    assert r.cuda and r.origin == stems.ENV_VAR
    assert seen == [["/opt/torch/bin/python"]]


def test_env_var_without_demucs_is_an_error(monkeypatch):
    monkeypatch.setenv(stems.ENV_VAR, "/usr/bin/python3")
    monkeypatch.setattr(stems, "_probe", lambda cmd, timeout=180.0: None)
    with pytest.raises(stems.StemsError, match=stems.ENV_VAR):
        stems.find_demucs()


def test_python_on_path(monkeypatch):
    monkeypatch.setattr(stems.shutil, "which",
                        lambda n: "/fake/bin/python" if n == "python" else None)
    monkeypatch.setattr(stems, "_probe", lambda cmd, timeout=180.0: False)
    monkeypatch.setattr(stems, "in_wsl", lambda: False)
    r = stems.find_demucs()
    assert r.cmd == ["/fake/bin/python"] and not r.cuda and not r.windows_paths
    assert "PATH" in r.origin


def test_windows_python_through_wsl_interop(monkeypatch):
    exe = "/mnt/c/Python311/python.exe"
    monkeypatch.setattr(stems.shutil, "which", lambda n: exe if n == "python.exe" else None)
    monkeypatch.setattr(stems, "_probe", lambda cmd, timeout=180.0: True if cmd == [exe] else None)
    monkeypatch.setattr(stems, "in_wsl", lambda: True)
    r = stems.find_demucs()
    assert r.cmd == [exe] and r.windows_paths and r.cuda
    assert "interop" in r.origin


def test_path_python_without_demucs_falls_through_to_interop(monkeypatch):
    exe = "/mnt/c/Python311/python.exe"
    paths = {"python": "/usr/bin/pythonX", "python.exe": exe}
    monkeypatch.setattr(stems.shutil, "which", lambda n: paths.get(n))
    monkeypatch.setattr(stems, "_probe", lambda cmd, timeout=180.0: True if cmd == [exe] else None)
    monkeypatch.setattr(stems, "in_wsl", lambda: True)
    assert stems.find_demucs().cmd == [exe]


def test_nothing_found_gives_a_clear_error(monkeypatch):
    monkeypatch.setattr(stems.shutil, "which", lambda n: None)
    monkeypatch.setattr(stems, "_probe_inprocess", lambda: None)
    monkeypatch.setattr(stems, "in_wsl", lambda: False)
    with pytest.raises(stems.StemsError, match="Demucs is not available"):
        stems.find_demucs()
    assert not stems.demucs_available()


def test_runner_is_cached(monkeypatch):
    calls = []
    fake = stems.DemucsRunner("subprocess", ["py"], False, False, "test")
    monkeypatch.setattr(stems, "_find_demucs", lambda: calls.append(1) or fake)
    assert stems.find_demucs() is fake and stems.find_demucs() is fake
    assert len(calls) == 1


# --- input prep, cache, folder lookup ------------------------------------------

def test_prepare_input_makes_44k_stereo(tmp_path):
    src = str(tmp_path / "in.wav")
    t = np.arange(SR // 2) / SR
    write_wav(src, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), SR)
    dst = str(tmp_path / "out.wav")
    stems.prepare_input(src, dst)
    data, sr = load_wav(dst)
    assert sr == stems.DEMUCS_SR and data.shape[1] == 2
    assert abs(data.shape[0] - stems.DEMUCS_SR // 2) < 50


def _fake_run(calls):
    """Stands in for stems._run: writes four short stems per input."""
    def run(runner, model, device, out_dir, wavs, log):
        calls.append((device, [os.path.basename(w) for w in wavs]))
        for w in wavs:
            key = os.path.splitext(os.path.basename(w))[0]
            d = os.path.join(out_dir, model, key)
            os.makedirs(d, exist_ok=True)
            for s in stems.STEM_NAMES:
                write_wav(os.path.join(d, f"{s}.wav"), np.zeros(441, np.float32), 44100)
    return run


def test_separate_caches_by_file_hash(tmp_path, monkeypatch):
    src = str(tmp_path / "mix.wav")
    write_wav(src, (0.1 * np.random.default_rng(0).standard_normal(SR // 4)).astype(np.float32), SR)
    calls = []
    monkeypatch.setattr(stems, "_run", _fake_run(calls))
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    runner = stems.DemucsRunner("subprocess", ["py"], False, True, "test")
    out = str(tmp_path / "cache")
    a = stems.separate(src, out, runner=runner, log=lambda m: None)
    assert set(a) == set(stems.STEM_NAMES) and all(os.path.isfile(p) for p in a.values())
    assert calls == [("cuda", [stems.file_hash(src) + ".wav"])]
    # the same bytes under another name: no second run
    copy = str(tmp_path / "copy.wav")
    with open(src, "rb") as f, open(copy, "wb") as g:
        g.write(f.read())
    b = stems.separate(copy, out, runner=runner, log=lambda m: None)
    assert b == a and len(calls) == 1
    assert not os.path.exists(os.path.join(out, "_input"))   # converted inputs removed


def test_separate_many_runs_once_and_dedups(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    paths = []
    for i in range(2):
        p = str(tmp_path / f"m{i}.wav")
        write_wav(p, (0.1 * rng.standard_normal(SR // 4)).astype(np.float32), SR)
        paths.append(p)
    calls = []
    monkeypatch.setattr(stems, "_run", _fake_run(calls))
    runner = stems.DemucsRunner("subprocess", ["py"], False, False, "test")
    res = stems.separate_many(paths + [paths[0]], str(tmp_path / "c"), runner=runner,
                              log=lambda m: None)
    assert len(calls) == 1 and len(calls[0][1]) == 2 and calls[0][0] == "cpu"
    assert res[0] == res[2] != res[1]


def test_auto_device_honours_hidden_gpus(monkeypatch):
    # a Windows python reached through WSL interop does not inherit
    # CUDA_VISIBLE_DEVICES, so a CPU-only run is decided on this side
    gpu = stems.DemucsRunner("subprocess", ["py"], True, True, "test")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert stems.auto_device(gpu) == "cuda"
    for hidden in ("-1", ""):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", hidden)
        assert stems.auto_device(gpu) == "cpu"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert stems.auto_device(gpu) == "cuda"
    cpu = stems.DemucsRunner("subprocess", ["py"], False, False, "test")
    assert stems.auto_device(cpu) == "cpu"


def test_separate_missing_file(tmp_path):
    with pytest.raises(stems.StemsError, match="no such file"):
        stems.separate(str(tmp_path / "nope.wav"), str(tmp_path / "c"))


def test_separate_reports_missing_output(tmp_path, monkeypatch):
    src = str(tmp_path / "mix.wav")
    write_wav(src, np.zeros(SR // 4, np.float32), SR)
    monkeypatch.setattr(stems, "_run", lambda *a: None)
    runner = stems.DemucsRunner("subprocess", ["py"], False, False, "test")
    with pytest.raises(stems.StemsError, match="wrote no stems"):
        stems.separate(src, str(tmp_path / "c"), runner=runner, log=lambda m: None)


def test_stems_in(tmp_path):
    track = tmp_path / "htdemucs" / "song"
    track.mkdir(parents=True)
    for s in ("drums", "bass"):
        write_wav(str(track / f"{s}.wav"), np.zeros(10, np.float32), SR)
    assert set(stems.stems_in(str(track))) == {"drums", "bass"}
    assert stems.stems_in(str(tmp_path)) == stems.stems_in(str(track))
    other = tmp_path / "htdemucs" / "song2"
    other.mkdir()
    write_wav(str(other / "other.wav"), np.zeros(10, np.float32), SR)
    with pytest.raises(stems.StemsError, match="2 tracks"):
        stems.stems_in(str(tmp_path))
    assert stems.stems_in(str(tmp_path / "htdemucs" / "song2")) == {"other": str(other / "other.wav")}


# --- transcribe_audio.py --stems -----------------------------------------------

def test_cli_flags_parse():
    args = transcribe_audio.build_parser().parse_args(
        ["x.mp3", "--stems", "--stems-dir", "d", "--vocals-as-melody"])
    assert args.stems and args.stems_dir == "d" and args.vocals_as_melody
    args = transcribe_audio.build_parser().parse_args(["x.mp3"])
    assert not args.stems and args.stems_dir is None and not args.vocals_as_melody


def test_cli_rejects_bad_combinations(tmp_path):
    src = str(tmp_path / "a.wav")
    write_wav(src, np.zeros(SR, np.float32), SR)
    with pytest.raises(SystemExit):
        transcribe_audio.main([src, "--stems", "--legacy"])
    with pytest.raises(SystemExit):
        transcribe_audio.main([src, "--vocals-as-melody"])


def test_cli_stems_end_to_end(tmp_path, monkeypatch):
    res, parts = _render_parts(KIT_BAND, tmp_path)
    mix = str(tmp_path / "mix.wav")
    write_wav(mix, np.zeros(SR, np.float32), SR)
    seen = []
    monkeypatch.setattr(stems, "separate", lambda src, d, **kw: seen.append((src, d)) or parts)
    out = str(tmp_path / "draft.tune")
    assert transcribe_audio.main([mix, "--stems", "--method", "cqt", "--tempo", "100",
                                  "-o", out]) == 0
    assert seen and seen[0][0] == mix and seen[0][1].endswith(os.path.join("build", "stems"))
    text = open(out).read()
    assert "= kit" in text and "hit " in text
    assert "drums" in text.splitlines()[4]          # "# Parts from the separated stems: ..."
    compiled = analyze(parse(text))
    assert compiled.tracks is not None
    assert any(getattr(e, "drum", None) for t in compiled.tracks for e in t.events)


def test_cli_stems_dir_with_stems_skips_separation(tmp_path, monkeypatch):
    _res, parts = _render_parts(KIT_BAND, tmp_path)
    mix = str(tmp_path / "mix.wav")
    write_wav(mix, np.zeros(SR, np.float32), SR)

    def boom(*a, **kw):
        raise AssertionError("separate() should not run")
    monkeypatch.setattr(stems, "separate", boom)
    out = str(tmp_path / "draft.tune")
    assert transcribe_audio.main([mix, "--stems", "--stems-dir", str(tmp_path),
                                  "--method", "cqt", "--tempo", "100", "-o", out]) == 0
    assert "= kit" in open(out).read()


def test_cli_stems_error_is_reported(tmp_path, monkeypatch, capsys):
    mix = str(tmp_path / "mix.wav")
    write_wav(mix, np.zeros(SR, np.float32), SR)

    def fail(*a, **kw):
        raise stems.StemsError("Demucs is not available: test")
    monkeypatch.setattr(stems, "separate", fail)
    assert transcribe_audio.main([mix, "--stems", "--stems-dir", str(tmp_path / "s")]) == 1
    assert "Demucs is not available" in capsys.readouterr().err


# --- real separation -------------------------------------------------------------

def test_real_demucs_separation(tmp_path):
    if not stems.demucs_available():
        pytest.skip("Demucs not available in any interpreter")
    res, _ = _render_parts(KIT_BAND, tmp_path)
    y = np.asarray(reference.render_tracks(res, sample_rate=SR), dtype=np.float32)
    y = y.mean(axis=1) if y.ndim == 2 else y
    mix = str(tmp_path / "mix.wav")
    write_wav(mix, y, SR)
    out = stems.separate(mix, str(tmp_path / "sep"), log=lambda m: None)
    assert set(out) == set(stems.STEM_NAMES)
    lengths = set()
    for p in out.values():
        data, sr = load_wav(p)
        assert sr == stems.DEMUCS_SR
        lengths.add(data.shape[0])
    assert len(lengths) == 1 and abs(lengths.pop() - len(y) * 2) < 100
