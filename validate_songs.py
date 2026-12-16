#!/usr/bin/env python3
"""
Tune DSL -- run the replica pipeline on every song and tabulate the scores.

For every song folder under song_inputs/ (or --songs-dir) that holds one
reference recording in ref/*.wav and its Demucs stems in stems/, this
runs the generic replica tools in order:

    transcribe  transcribe_audio.py --stems   (draft .tune from the audio)
    draft       render the draft, score it against the reference
    parts       fit_replica.py --steps parts  (src/replica_parts.py content fixes)
    mix         fit_replica.py --no-parts     (src/replica_fit.py mix fit)

and writes one table: song | stage | renderer | S | onset | chroma | time.
S is the fitting target of src/replica_fit.py (score/100 + chroma +
0.5 * loudness). The reference is the BGM (non-vocal stems) when the
stems show vocals, else the recording itself, the same rule
fit_replica.py uses.

Each stage runs as its own subprocess (optionally behind --wrap, e.g. a
job gate), so one bad song never stops the others. Stage outputs are
cached in --out/<song>/ and reused on the next run unless an input is
newer or --force is given. Songs without a reference or stems are listed
as skipped; this script never runs Demucs.

Usage:
    python3 validate_songs.py
    python3 validate_songs.py --renderers cpp,sf2 --songs munbe_vaa,vaseegara
    python3 validate_songs.py --wrap ~/oss/bin/heavy.sh --out build/validate_songs

See docs/tooling/VALIDATE_SONGS.md.
"""

import argparse
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

STAGES = ("transcribe", "draft", "parts", "mix")
RENDERERS = ("cpp", "sf2")
DEFAULT_SONGS_DIR = os.path.join(ROOT, "song_inputs")
DEFAULT_OUT = os.path.join(ROOT, "build", "validate_songs")
DEFAULT_TIMEOUT = 4 * 3600          # seconds per stage


# ------------------------------------------------------------------ songs

@dataclass
class Song:
    name: str
    dir: str
    ref: Optional[str] = None
    track_dir: Optional[str] = None      # folder holding this ref's stem WAVs
    problem: Optional[str] = None        # why the song cannot run (None: ok)

    @property
    def stems_dir(self) -> str:
        return os.path.join(self.dir, "stems")


def _track_dir(ref: str, stems_dir: str) -> Optional[str]:
    """Folder with the Demucs stems of exactly this ref: the cache folder
    <stems_dir>/<model>/<hash of ref>/, or stem WAVs directly in
    stems_dir. A single track folder for another file does not count."""
    if not os.path.isdir(stems_dir):
        return None
    import stems as stems_mod
    if any(os.path.isfile(os.path.join(stems_dir, f"{s}.wav")) for s in stems_mod.STEM_NAMES):
        return stems_dir
    key = stems_mod.file_hash(ref)
    for model in sorted(os.listdir(stems_dir)):
        d = os.path.join(stems_dir, model, key)
        if os.path.isdir(d) and glob.glob(os.path.join(d, "*.wav")):
            return d
    return None


def discover(songs_dir: str, only: Optional[List[str]] = None) -> List[Song]:
    """Every song folder under songs_dir (sorted), with .problem set for
    the ones missing a single ref/*.wav or its stems."""
    out: List[Song] = []
    if not os.path.isdir(songs_dir):
        return out
    for name in sorted(os.listdir(songs_dir)):
        d = os.path.join(songs_dir, name)
        if not os.path.isdir(d) or name.startswith((".", "_")):
            continue
        if only and name not in only:
            continue
        song = Song(name, d)
        refs = sorted(glob.glob(os.path.join(d, "ref", "*.wav")))
        if not refs:
            song.problem = "no reference: ref/*.wav missing"
        elif len(refs) > 1:
            song.problem = "several ref/*.wav: keep one reference"
        else:
            song.ref = refs[0]
            try:
                song.track_dir = _track_dir(song.ref, song.stems_dir)
            except Exception as ex:          # unreadable ref or stems folder
                song.problem = f"stems check failed: {type(ex).__name__}: {ex}"
            if song.track_dir is None and song.problem is None:
                song.problem = "no Demucs stems for ref (run src/stems.py separate)"
        out.append(song)
    return out


def song_config(song_dir: str) -> dict:
    """Optional <song>/song.json, e.g. {"reference": "full"} for an
    instrumental whose vocal stem is only separation noise."""
    p = os.path.join(song_dir, "song.json")
    if not os.path.isfile(p):
        return {}
    with open(p, encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg if isinstance(cfg, dict) else {}


# ------------------------------------------------------------------ stage files

def stage_files(out_dir: str, stage: str, renderer: str) -> Dict[str, str]:
    """Paths a stage writes: "row" (summary JSON the table reads), "tune",
    "report" (fit_replica.py report), "wav" (draft render for parts)."""
    if stage == "transcribe":
        return {"row": os.path.join(out_dir, "transcribe.json"),
                "tune": os.path.join(out_dir, "draft.tune")}
    base = os.path.join(out_dir, f"{stage}_{renderer}")
    files = {"row": base + ".json", "log": base + ".log"}
    if stage == "draft":
        files["wav"] = base + ".wav"
    else:
        files.update(tune=base + ".tune", report=base + ".report.json")
    return files


def stage_inputs(song: Song, out_dir: str, stage: str, renderer: str) -> List[str]:
    """Files a stage reads; the cached output is stale when one is newer."""
    if stage == "transcribe":
        return [song.ref] if song.ref else []
    draft = stage_files(out_dir, "transcribe", renderer)["tune"]
    if stage in ("draft", "parts"):
        return [draft]
    return [stage_files(out_dir, "parts", renderer)["tune"]]


def cached_row(song: Song, out_dir: str, stage: str, renderer: str) -> Optional[dict]:
    """The stage's saved row when it is complete and newer than its inputs."""
    files = stage_files(out_dir, stage, renderer)
    row_path = files["row"]
    if not os.path.isfile(row_path) or ("tune" in files and not os.path.isfile(files["tune"])):
        return None
    t = os.path.getmtime(row_path)
    for p in stage_inputs(song, out_dir, stage, renderer):
        if not os.path.isfile(p) or os.path.getmtime(p) > t:
            return None
    try:
        with open(row_path, encoding="utf-8") as f:
            row = json.load(f)
    except (OSError, ValueError):
        return None
    return row if isinstance(row, dict) and row.get("ok") else None


def _write_row(path: str, row: dict):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(row, f, indent=1)
    os.replace(tmp, path)


# ------------------------------------------------------------------ stages (subprocess side)

def _reference(song: Song) -> Tuple[np.ndarray, int, bool, float]:
    """(mono reference, sample rate, use_bgm, vocal share) by
    fit_replica.py's rule; song.json {"reference": "full"|"bgm"}
    overrides it."""
    import fit_replica as fr
    import replica_fit as rf
    from audio_io import load_audio
    assert song.ref is not None and song.track_dir is not None
    mode = song_config(song.dir).get("reference", "auto")
    all_stems, _ = rf.load_stems(rf.find_stems(song.ref, song.stems_dir))
    share = rf.vocal_share(all_stems)
    if mode == "auto":
        use_bgm = share > fr.VOCAL_AUTO_SHARE
    else:
        use_bgm = mode == "bgm"
    if use_bgm:
        ref, sr, _ = rf.bgm_reference(song.ref, song.stems_dir, None, separate=False, log=lambda s: None)
    else:
        ref, sr = load_audio(song.ref)
    return np.asarray(ref, dtype=np.float64), int(sr), use_bgm, share


def _metrics_row(m: dict) -> dict:
    return {"S": round(float(m["S"]), 4),
            "onset": round(float(m["onset_correlation"]), 4),
            "chroma": round(float(m["chroma_similarity"]), 4),
            "score": round(float(m["similarity_score"]), 2),
            "loudness": round(float(m["loudness_correlation"]), 4)}


def run_transcribe(song: Song, out_dir: str) -> dict:
    files = stage_files(out_dir, "transcribe", "")
    tmp = files["tune"] + ".part"
    assert song.ref is not None and song.track_dir is not None
    cmd = [sys.executable, os.path.join(ROOT, "transcribe_audio.py"), song.ref, "--stems",
           "--stems-dir", song.track_dir, "-o", tmp]
    out = subprocess.run(cmd, capture_output=True, text=True)
    print(out.stdout[-4000:], out.stderr[-4000:], sep="\n")
    if out.returncode != 0 or not os.path.isfile(tmp):
        raise RuntimeError(f"transcribe_audio.py exit {out.returncode}")
    os.replace(tmp, files["tune"])
    return {}


def run_draft(song: Song, out_dir: str, renderer: str) -> dict:
    import fit_replica as fr
    import replica_fit as rf
    files = stage_files(out_dir, "draft", renderer)
    with open(stage_files(out_dir, "transcribe", renderer)["tune"], encoding="utf-8") as f:
        text = f.read()
    ref, sr, use_bgm, share = _reference(song)
    with tempfile.TemporaryDirectory(prefix="validate_draft_") as work:
        wav = fr.Renderer(renderer, work, tag="draft")(text)
        m = rf.score(ref, sr, *rf.load_mono(wav))
        shutil.move(wav, files["wav"])
    row = _metrics_row(m)
    row["reference"] = "bgm" if use_bgm else "full"
    row["vocal_share"] = round(share, 4)
    return row


def run_fit(song: Song, out_dir: str, renderer: str, stage: str, rounds: int) -> dict:
    import fit_replica as fr
    files = stage_files(out_dir, stage, renderer)
    src = stage_inputs(song, out_dir, stage, renderer)[0]
    draft_row = cached_row(song, out_dir, "draft", renderer) or {}
    assert song.ref is not None
    argv = [song.ref, src, "-o", files["tune"], "--renderer", renderer,
            "--stems-dir", song.stems_dir, "--report", files["report"]]
    # the reference the draft was scored on; fit_replica.py's own rule
    # (BGM when the vocal share is above VOCAL_AUTO_SHARE) picks the same
    # one unless song.json overrides it. --full-mix also drops the stems
    # from the parts step, so it is passed only when it changes the rule.
    reference = draft_row.get("reference")
    if reference == "bgm":
        argv.append("--bgm-only")
    elif reference == "full" and float(draft_row.get("vocal_share", 0.0)) > fr.VOCAL_AUTO_SHARE:
        argv.append("--full-mix")
    if stage == "parts":
        argv += ["--steps", "parts"]
        wav = stage_files(out_dir, "draft", renderer)["wav"]
        if os.path.isfile(wav):
            argv += ["--render", wav]
    else:
        argv += ["--no-parts", "--rounds", str(rounds)]
    rc = fr.main(argv)
    if rc != 0:
        raise RuntimeError(f"fit_replica.py exit {rc}")
    with open(files["report"], encoding="utf-8") as f:
        report = json.load(f)
    m = dict(report["final_metrics"], S=report["S"])
    row = _metrics_row(m)
    row["S0"] = round(float(report["S0"]), 4)
    row["kept"] = [s["step"] for s in report.get("steps", []) if s.get("kept")]
    row["renders"] = report.get("renders")
    if stage == "parts":
        for s in report.get("steps", []):
            if s.get("step") == "parts" and isinstance(s.get("info"), dict):
                info = s["info"]
                row["parts_kept"] = info.get("kept") or [
                    c.get("name") for c in info.get("candidates", [])
                    if c.get("kept") and not c.get("superseded")]
        wav = stage_files(out_dir, "draft", renderer)["wav"]
        if os.path.isfile(wav):
            os.remove(wav)                # only the parts stage needs the draft render
    return row


def run_stage(song: Song, out_dir: str, stage: str, renderer: str, rounds: int = 1) -> int:
    """Run one stage in this process and write its row JSON (subprocess side)."""
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    if stage == "transcribe":
        row = run_transcribe(song, out_dir)
    elif stage == "draft":
        row = run_draft(song, out_dir, renderer)
    else:
        row = run_fit(song, out_dir, renderer, stage, rounds)
    row.update(ok=True, stage=stage, renderer=renderer if stage != "transcribe" else "-",
               seconds=round(time.time() - t0, 1))
    _write_row(stage_files(out_dir, stage, renderer)["row"], row)
    return 0


# ------------------------------------------------------------------ driver (parent side)

StageRunner = Callable[[Song, str, str, str], Tuple[bool, str]]


def subprocess_runner(wrap: List[str], rounds: int, timeout: float) -> StageRunner:
    """Run each stage as `wrap... python validate_songs.py --stage ...`;
    returns (ok, last error line). The log is kept only on failure."""

    def run(song: Song, out_dir: str, stage: str, renderer: str) -> Tuple[bool, str]:
        os.makedirs(out_dir, exist_ok=True)
        log_path = os.path.join(out_dir, f"{stage}_{renderer or 'x'}.log")
        cmd = wrap + [sys.executable, os.path.abspath(__file__), "--stage", stage,
                      "--song-dir", song.dir, "--renderer", renderer or "cpp",
                      "--out", out_dir, "--rounds", str(rounds)]
        try:
            with open(log_path, "w", encoding="utf-8") as log:
                rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                    timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return False, f"timeout after {timeout:.0f} s (log {log_path})"
        except OSError as ex:
            return False, f"{type(ex).__name__}: {ex}"
        if rc == 0 and os.path.isfile(stage_files(out_dir, stage, renderer)["row"]):
            os.remove(log_path)
            return True, ""
        last = ""
        with open(log_path, encoding="utf-8", errors="replace") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        if lines:
            last = lines[-1][:200]
        return False, f"exit {rc}: {last} (log {log_path})"

    return run


def validate(songs: List[Song], renderers: List[str], out_root: str, runner: StageRunner,
             force: bool = False, log: Callable[[str], None] = print) -> List[dict]:
    """Run every stage for every song and renderer; returns table rows.
    A failed stage marks the later stages of that song/renderer skipped."""
    rows: List[dict] = []
    for song in songs:
        if song.problem:
            rows.append({"song": song.name, "stage": "-", "renderer": "-", "note": f"skipped: {song.problem}"})
            log(f"{song.name}: skipped ({song.problem})")
            continue
        out_dir = os.path.join(out_root, song.name)
        plan = [("transcribe", "")] + [(st, r) for r in renderers for st in STAGES[1:]]
        failed: Dict[str, str] = {}          # renderer ("" = all) -> failed stage
        for stage, r in plan:
            row = {"song": song.name, "stage": stage, "renderer": r or "-"}
            blocker = failed.get("") or failed.get(r)
            if blocker:
                row["note"] = f"skipped: {blocker} failed"
                rows.append(row)
                continue
            cached = None if force else cached_row(song, out_dir, stage, r)
            if cached is not None:
                row.update(cached, note="cached")
                row["renderer"] = r or "-"
                rows.append(row)
                continue
            log(f"{song.name}: {stage} {r or ''}".rstrip())
            try:
                ok, err = runner(song, out_dir, stage, r)
            except Exception as ex:          # a runner bug must not stop other songs
                ok, err = False, f"{type(ex).__name__}: {ex}"
            if ok:
                done = cached_row(song, out_dir, stage, r)
                if done is None:
                    ok, err = False, "stage wrote no usable row"
                else:
                    row.update(done)
                    row["renderer"] = r or "-"
            if not ok:
                failed[r] = stage
                row["note"] = f"FAILED: {err}"
                log(f"{song.name}: {stage} {r} failed: {err}")
            rows.append(row)
    return rows


def _fmt_time(sec) -> str:
    if not isinstance(sec, (int, float)):
        return ""
    sec = int(round(sec))
    return f"{sec // 60}m{sec % 60:02d}s" if sec >= 60 else f"{sec}s"


def _fmt(v, nd: int) -> str:
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else ""


def format_table(rows: List[dict]) -> str:
    """Markdown table song | stage | renderer | S | onset | chroma | time | note."""
    out = ["| song | stage | renderer | S | onset | chroma | time | note |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        note = r.get("note", "")
        if r.get("stage") in ("parts", "mix") and "S0" in r and "S" in r:
            gain = f"dS {r['S'] - r['S0']:+.4f}"
            note = f"{gain}; {note}" if note else gain
        if r.get("reference") and r.get("stage") == "draft":
            ref = f"ref {r['reference']}"
            note = f"{ref}; {note}" if note else ref
        out.append(f"| {r['song']} | {r['stage']} | {r['renderer']} | {_fmt(r.get('S'), 4)} | "
                   f"{_fmt(r.get('onset'), 3)} | {_fmt(r.get('chroma'), 3)} | "
                   f"{_fmt_time(r.get('seconds'))} | {note} |")
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Run the replica pipeline on every song and tabulate S.")
    ap.add_argument("--songs-dir", default=DEFAULT_SONGS_DIR, help="folder of song folders (default song_inputs/)")
    ap.add_argument("--songs", help="comma list of song folder names (default: all)")
    ap.add_argument("--renderers", default="cpp", help="comma list from cpp,sf2 (default cpp)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="stage cache and results (default build/validate_songs)")
    ap.add_argument("--rounds", type=int, default=1, help="mix fit rounds (default 1)")
    ap.add_argument("--force", action="store_true", help="ignore cached stage outputs")
    ap.add_argument("--wrap", help="command prefix for every stage, e.g. ~/oss/bin/heavy.sh")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="seconds per stage")
    ap.add_argument("--stage", choices=STAGES, help=argparse.SUPPRESS)      # internal: one stage
    ap.add_argument("--song-dir", help=argparse.SUPPRESS)
    ap.add_argument("--renderer", choices=RENDERERS, default="cpp", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.stage:
        if not args.song_dir:
            ap.error("--stage needs --song-dir")
        songs = discover(os.path.dirname(os.path.abspath(args.song_dir)),
                         [os.path.basename(os.path.abspath(args.song_dir))])
        if not songs or songs[0].problem:
            print(f"error: {songs[0].problem if songs else 'no such song'}", file=sys.stderr)
            return 1
        return run_stage(songs[0], args.out, args.stage, args.renderer, args.rounds)

    renderers = [r.strip() for r in args.renderers.split(",") if r.strip()]
    bad = [r for r in renderers if r not in RENDERERS]
    if bad or not renderers:
        ap.error(f"unknown renderer(s) {bad}; pick from {','.join(RENDERERS)}")
    only = [s.strip() for s in args.songs.split(",")] if args.songs else None
    songs = discover(args.songs_dir, only)
    if not songs:
        print(f"error: no song folders in {args.songs_dir}", file=sys.stderr)
        return 1
    wrap = [os.path.expanduser(w) for w in shlex.split(args.wrap)] if args.wrap else []
    t0 = time.time()
    rows = validate(songs, renderers, args.out, subprocess_runner(wrap, args.rounds, args.timeout),
                    force=args.force)
    table = format_table(rows)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write(table + "\n")
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1)
    print(table)
    print(f"{len(songs)} songs, {time.time() - t0:.0f} s; wrote {os.path.join(args.out, 'results.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
