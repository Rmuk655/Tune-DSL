"""validate_songs.py: song discovery, stage caching, failure isolation
and the results table, with a fake stage runner (no renders, no
transcription)."""

import json
import os
import sys
import time

import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import stems as stems_mod
import validate_songs as vs


def _touch(path: str, data: bytes = b"x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def _song(root, name: str, ref: bool = True, stems: str = "match", refs: int = 1):
    d = os.path.join(root, name)
    os.makedirs(d, exist_ok=True)
    paths = []
    for i in range(refs if ref else 0):
        p = os.path.join(d, "ref", f"{name}_{i}.wav")
        _touch(p, f"{name}{i}".encode())
        paths.append(p)
    if stems == "match" and paths:
        key = stems_mod.file_hash(paths[0])
        for s in ("bass", "drums", "other", "vocals"):
            _touch(os.path.join(d, "stems", "htdemucs", key, f"{s}.wav"))
    elif stems == "other":
        for s in ("bass", "drums"):
            _touch(os.path.join(d, "stems", "htdemucs", "0123456789abcdef", f"{s}.wav"))
    return d


def test_discover_flags_missing_inputs(tmp_path):
    root = str(tmp_path)
    _song(root, "good")
    _song(root, "noref", ref=False)
    _song(root, "twoRefs", refs=2)
    _song(root, "nostems", stems="none")
    _song(root, "wrongstems", stems="other")
    os.makedirs(os.path.join(root, "_scratch"))
    _touch(os.path.join(root, "loose.wav"))
    songs = {s.name: s for s in vs.discover(root)}
    assert set(songs) == {"good", "noref", "twoRefs", "nostems", "wrongstems"}
    assert songs["good"].problem is None and songs["good"].track_dir
    assert "no reference" in (songs["noref"].problem or "")
    assert "several" in (songs["twoRefs"].problem or "")
    assert "no Demucs stems" in (songs["nostems"].problem or "")
    # stems of another file (hash mismatch) do not count
    assert "no Demucs stems" in (songs["wrongstems"].problem or "")
    assert [s.name for s in vs.discover(root, ["good"])] == ["good"]


def test_discover_accepts_flat_stem_folder(tmp_path):
    d = _song(str(tmp_path), "flat", stems="none")
    _touch(os.path.join(d, "stems", "drums.wav"))
    (song,) = vs.discover(str(tmp_path))
    assert song.problem is None and song.track_dir == os.path.join(d, "stems")


def _fake_runner(calls, fail=None, raise_on=None):
    """Writes the files a real stage writes; fails (song, stage, renderer) in `fail`."""
    def run(song, out_dir, stage, renderer):
        calls.append((song.name, stage, renderer))
        if raise_on == (song.name, stage, renderer):
            raise RuntimeError("runner bug")
        if fail == (song.name, stage, renderer):
            return False, "exit 1: boom"
        os.makedirs(out_dir, exist_ok=True)
        files = vs.stage_files(out_dir, stage, renderer)
        if "tune" in files:
            _touch(files["tune"], b"tempo 120\n")
        row = {"ok": True, "stage": stage, "renderer": renderer or "-", "seconds": 61.0}
        if stage != "transcribe":
            row.update(S=1.5, onset=0.4, chroma=0.7)
        if stage in ("parts", "mix"):
            row["S0"] = 1.4
        if stage == "draft":
            row["reference"] = "bgm"
        vs._write_row(files["row"], row)
        return True, ""
    return run


def test_validate_runs_all_stages_and_isolates_failures(tmp_path):
    root, out = str(tmp_path / "songs"), str(tmp_path / "out")
    _song(root, "a")
    _song(root, "b")
    _song(root, "c", ref=False)
    calls = []
    rows = vs.validate(vs.discover(root), ["cpp", "sf2"], out,
                       _fake_runner(calls, fail=("a", "parts", "cpp")), log=lambda s: None)
    by = {(r["song"], r["stage"], r["renderer"]): r for r in rows}
    # a: parts on cpp failed, so mix on cpp is skipped, sf2 still runs
    assert "FAILED" in by[("a", "parts", "cpp")]["note"]
    assert by[("a", "mix", "cpp")]["note"].startswith("skipped")
    assert ("a", "mix", "cpp") not in calls
    assert by[("a", "mix", "sf2")]["S"] == 1.5
    # b fully ran: 1 transcribe + 3 stages x 2 renderers
    assert len([c for c in calls if c[0] == "b"]) == 7
    assert by[("c", "-", "-")]["note"].startswith("skipped: no reference")
    table = vs.format_table(rows)
    assert table.splitlines()[0].startswith("| song | stage | renderer | S | onset | chroma | time")
    assert "| b | mix | sf2 | 1.5000 | 0.400 | 0.700 | 1m01s | dS +0.1000 |" in table


def test_validate_survives_runner_exception(tmp_path):
    root, out = str(tmp_path / "songs"), str(tmp_path / "out")
    _song(root, "a")
    _song(root, "b")
    calls = []
    rows = vs.validate(vs.discover(root), ["cpp"], out,
                       _fake_runner(calls, raise_on=("a", "transcribe", "")), log=lambda s: None)
    by = {(r["song"], r["stage"], r["renderer"]): r for r in rows}
    assert "runner bug" in by[("a", "transcribe", "-")]["note"]
    assert by[("a", "mix", "cpp")]["note"] == "skipped: transcribe failed"
    assert by[("b", "mix", "cpp")]["S"] == 1.5


def test_validate_resumes_from_cache_and_redoes_stale(tmp_path):
    root, out = str(tmp_path / "songs"), str(tmp_path / "out")
    _song(root, "a")
    songs = vs.discover(root)
    calls = []
    vs.validate(songs, ["cpp"], out, _fake_runner(calls), log=lambda s: None)
    assert len(calls) == 4
    calls.clear()
    rows = vs.validate(songs, ["cpp"], out, _fake_runner(calls), log=lambda s: None)
    assert calls == [] and all(r["note"] == "cached" for r in rows)
    # a newer parts tune makes only the mix stage stale
    parts_tune = vs.stage_files(os.path.join(out, "a"), "parts", "cpp")["tune"]
    later = time.time() + 5
    os.utime(parts_tune, (later, later))
    vs.validate(songs, ["cpp"], out, _fake_runner(calls), log=lambda s: None)
    assert calls == [("a", "mix", "cpp")]
    calls.clear()
    vs.validate(songs, ["cpp"], out, _fake_runner(calls), force=True, log=lambda s: None)
    assert len(calls) == 4


def test_cached_row_rejects_broken_or_failed_rows(tmp_path):
    root, out = str(tmp_path / "songs"), str(tmp_path / "out")
    _song(root, "a")
    (song,) = vs.discover(root)
    d = os.path.join(out, "a")
    files = vs.stage_files(d, "transcribe", "")
    _touch(files["tune"])
    _touch(files["row"], b"{not json")
    assert vs.cached_row(song, d, "transcribe", "") is None
    _touch(files["row"], json.dumps({"ok": False}).encode())
    assert vs.cached_row(song, d, "transcribe", "") is None
    _touch(files["row"], json.dumps({"ok": True}).encode())
    assert vs.cached_row(song, d, "transcribe", "") == {"ok": True}
    os.remove(files["tune"])                 # row without its tune is incomplete
    assert vs.cached_row(song, d, "transcribe", "") is None


def test_stage_mode_rejects_song_without_inputs(tmp_path, capsys):
    d = _song(str(tmp_path), "bare", ref=False)
    rc = vs.main(["--stage", "draft", "--song-dir", d, "--out", str(tmp_path / "o")])
    assert rc == 1 and "no reference" in capsys.readouterr().err


def test_main_writes_table_for_skipped_songs(tmp_path, capsys):
    root, out = str(tmp_path / "songs"), str(tmp_path / "out")
    _song(root, "nostems", stems="none")
    assert vs.main(["--songs-dir", root, "--out", out]) == 0
    with open(os.path.join(out, "results.md"), encoding="utf-8") as f:
        assert "skipped: no Demucs stems" in f.read()
    with pytest.raises(SystemExit):
        vs.main(["--songs-dir", root, "--out", out, "--renderers", "bogus"])


def test_song_config_reference_override(tmp_path):
    d = str(tmp_path)
    assert vs.song_config(d) == {}
    _touch(os.path.join(d, "song.json"), b'{"reference": "full"}')
    assert vs.song_config(d) == {"reference": "full"}
