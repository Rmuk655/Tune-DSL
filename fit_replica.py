#!/usr/bin/env python3
"""
Tune DSL -- fit the mix of a draft .tune to a reference recording.

Renders the draft, then fits master eq, a glue compressor, a lead /
tail cut, per-beat master volume automation and (with stems) the
instrument gains, keeping each step only if the real render's
S = score/100 + chroma + 0.5 * loudness (src/audio_compare.py) rises.
Content fixes from src/replica_parts.py run first when that module is
present (skip them with --no-parts). See src/replica_fit.py and
docs/tooling/REPLICA_FIT.md.

For a song with vocals the reference is its instrumental (BGM): the sum
of the non-vocal Demucs stems (src/stems.py cache, or --stems-dir).

Usage:
    python3 fit_replica.py song.wav draft.tune -o fitted.tune
    python3 fit_replica.py song.wav draft.tune -o fitted.tune --bgm-only \\
        --stems-dir song_inputs/x/stems --renderer sf2 --rounds 2
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Callable, List, Optional

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

import numpy as np  # noqa: E402

import replica_fit as rf  # noqa: E402
from audio_io import load_audio  # noqa: E402

VOCAL_AUTO_SHARE = 0.02      # vocals above this energy share: use the BGM reference


RENDER_ARGS = {
    "cpp": ["--backend", "cpp"],                          # built-in synth, C++ backend (fast)
    "sf2": ["--backend", "python", "--renderer", "sf2"],  # the cpp backend has no sf2 renderer
}


class Renderer:
    """Render tune text with tune.py into work_dir (callable: text ->
    WAV path). The last `keep` renders stay on disk and are reused when
    the same text comes again (e.g. the content step's last render, or
    a re-scored draft); older files are removed. .count is the number of
    renders made, .hits the renders saved."""

    def __init__(self, renderer: str, work_dir: str, tag: str = "cand", keep: int = 3):
        self.renderer, self.work_dir, self.tag, self.keep = renderer, work_dir, tag, keep
        self.count = self.hits = 0
        self.cache: List[tuple] = []          # (text hash, tune path, wav path), newest last

    def __call__(self, text: str) -> str:
        key = hashlib.sha1(text.encode("utf-8")).hexdigest()
        for k, _, wav in self.cache:
            if k == key and os.path.isfile(wav):
                self.hits += 1
                return wav
        self.count += 1
        tune = os.path.join(self.work_dir, f"{self.tag}{self.count}.tune")
        wav = os.path.join(self.work_dir, f"{self.tag}{self.count}.wav")
        with open(tune, "w", encoding="utf-8") as f:
            f.write(text)
        cmd = [sys.executable, os.path.join(ROOT, "tune.py"), tune, "-o", wav] + RENDER_ARGS[self.renderer]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0 or not os.path.isfile(wav):
            raise RuntimeError(f"render failed: {(out.stderr or out.stdout).strip()[-500:]}")
        self.cache.append((key, tune, wav))
        while len(self.cache) > self.keep:
            for p in self.cache.pop(0)[1:]:
                if os.path.isfile(p):
                    os.remove(p)
        return wav


def make_render_fn(renderer: str, work_dir: str) -> rf.RenderFn:
    """Render tune text with tune.py (cpp backend or the sf2 renderer)."""
    return Renderer(renderer, work_dir)


def _parts_fn(ref_path: str, stems_dir: Optional[str], render_fn: rf.RenderFn,
              log: Callable[[str], None]):
    try:
        from replica_parts import fit_parts      # type: ignore[import-not-found]
    except ImportError:
        log("parts: src/replica_parts.py not available, skipped")
        return None
    return lambda text: fit_parts(text, ref_path, stems_dir, render_fn)


def main(argv: Optional[List[str]] = None, render_fn: Optional[rf.RenderFn] = None) -> int:
    ap = argparse.ArgumentParser(description="Fit a draft .tune's mix to a reference recording.")
    ap.add_argument("song", help="reference recording (any format audio_io / ffmpeg reads)")
    ap.add_argument("draft", help="draft .tune to fit")
    ap.add_argument("-o", "--output", required=True, help="fitted .tune path")
    ap.add_argument("--stems-dir", help="Demucs stems of the song (default: <song dir>/stems)")
    ap.add_argument("--bgm-only", action="store_true",
                    help="always score against the instrumental (non-vocal stems); default: "
                         "only when the stems show vocals")
    ap.add_argument("--full-mix", action="store_true", help="score against the full song")
    ap.add_argument("--rounds", type=int, default=1, help="fit rounds (default 1)")
    ap.add_argument("--renderer", choices=("cpp", "sf2"), default="cpp",
                    help="renderer the fit is gated on: cpp (built-in synth, cpp backend) or sf2 "
                         "(soundfont, python backend)")
    ap.add_argument("--joint", action="store_true",
                    help="fit on both renderers: every candidate is rendered with cpp and sf2 and "
                         "kept only if --objective of their S rises (twice the renders)")
    ap.add_argument("--objective", choices=("mean", "min"), default="mean",
                    help="with --joint: gate on the mean (default) or the min of the two S")
    ap.add_argument("--max-db-per-bar", type=float, default=0.0,
                    help="limit the master automation's level change to this many dB per bar "
                         "(cuts exempt; default 0 = no limit; 12 trims only the deepest plunges)")
    ap.add_argument("--remeasure-gains", action="store_true",
                    help="measure the instrument group shares with mute renders every round "
                         "(default: first time only, later rounds predict them)")
    ap.add_argument("--eq-probe", type=int, default=12,
                    help="S-gated search around the spectral eq fit: max renders per eq step (0 = off, default 12)")
    ap.add_argument("--eq-probe-db", type=float, default=2.0, help="eq search step per band move in dB (default 2)")
    ap.add_argument("--no-half-step", action="store_true",
                    help="gains step: do not also render the half step (saves one render per gains step)")
    ap.add_argument("--jobs", type=int, default=1,
                    help="with --joint: renders run at once (2 renders both renderers in parallel)")
    ap.add_argument("--cross-check", action="store_true",
                    help="after the fit, render the draft and the fitted tune with the other "
                         "renderer and report S for both (two extra renders, not gated)")
    ap.add_argument("--render", help="an existing render of the draft (skips the first render)")
    ap.add_argument("--no-parts", action="store_true", help="skip src/replica_parts.py content fixes")
    ap.add_argument("--no-gains", action="store_true", help="skip the per-instrument gain step")
    ap.add_argument("--steps", help=f"comma list from {','.join(rf.STEPS)} (default: all)")
    ap.add_argument("--res-beats", type=float, default=1.0, help="automation points every N beats")
    ap.add_argument("--smooth", type=float, default=0.02, help="automation smoothness penalty")
    ap.add_argument("--report", help="write the fit report as JSON here")
    ap.add_argument("--work-dir", help="scratch folder for candidate renders (default: a temp dir)")
    args = ap.parse_args(argv)
    log = print

    for p in (args.song, args.draft):
        if not os.path.isfile(p):
            print(f"error: no such file: {p}", file=sys.stderr)
            return 1
    if os.path.abspath(args.output) == os.path.abspath(args.draft):
        print("error: -o must differ from the draft (the draft is never overwritten)", file=sys.stderr)
        return 1
    with open(args.draft, encoding="utf-8") as f:
        text = f.read()

    t0 = time.time()
    tmp = None
    work = args.work_dir
    if work is None:
        tmp = tempfile.TemporaryDirectory(prefix="fit_replica_")
        work = tmp.name
    os.makedirs(work, exist_ok=True)
    try:
        stems_dir = args.stems_dir or os.path.join(os.path.dirname(os.path.abspath(args.song)), "stems")
        stems = None
        ref_path = args.song
        paths = {} if args.full_mix else rf.find_stems(args.song, stems_dir)
        use_bgm = False
        if args.bgm_only:
            use_bgm = True
        elif paths:
            all_stems, _ = rf.load_stems(paths)
            use_bgm = rf.vocal_share(all_stems) > VOCAL_AUTO_SHARE
        if use_bgm:
            ref_path = os.path.join(work, "bgm_reference.wav")
            ref, sr_ref, stems = rf.bgm_reference(args.song, stems_dir, ref_path, log=log)
        else:
            ref, sr_ref = load_audio(args.song)
            log("reference: full mix")
        ref = np.asarray(ref, dtype=np.float64)

        render_fn = render_fn or make_render_fn(args.renderer, work)
        other = "sf2" if args.renderer == "cpp" else "cpp"
        others = {other: Renderer(other, work, tag="alt")} if args.joint else None
        n_before = getattr(render_fn, "count", None)
        if use_bgm and not paths:                # separated just now
            paths = rf.find_stems(args.song, stems_dir)
        track_dir = os.path.dirname(next(iter(paths.values()))) if paths else None
        parts_fn = None if args.no_parts else _parts_fn(ref_path, track_dir, render_fn, log)
        steps = tuple(s.strip() for s in args.steps.split(",")) if args.steps else rf.STEPS
        bad = [s for s in steps if s not in rf.STEPS]
        if bad:
            print(f"error: unknown step(s) {bad}", file=sys.stderr)
            return 1
        if args.no_gains:
            steps = tuple(s for s in steps if s != "gains")
        cfg = rf.FitConfig(rounds=args.rounds, steps=steps, res_beats=args.res_beats, smooth=args.smooth,
                           objective=args.objective,
                           max_db_per_bar=args.max_db_per_bar if args.max_db_per_bar > 0 else None,
                           remeasure_gains=args.remeasure_gains, jobs=args.jobs,
                           eq_probe_renders=max(0, args.eq_probe), eq_probe_db=args.eq_probe_db,
                           gain_half_step=not args.no_half_step)
        gate = f"{args.renderer}+{other} ({args.objective})" if others else args.renderer
        log(f"tempo {rf.read_tempo(text):g} bpm; renderer {gate}; steps {','.join(steps)}")
        fitted, report = rf.fit_replica(ref, sr_ref, text, render_fn, render_path=args.render,
                                        stems=stems, config=cfg, parts_fn=parts_fn, log=log,
                                        others=others, gate_name=args.renderer)
        report["gate_renderer"] = gate
        report["max_db_per_bar"] = cfg.max_db_per_bar
        if n_before is not None:
            report["renders"] = getattr(render_fn, "count") - n_before + \
                sum(r.count for r in (others or {}).values())
            report["render_cache_hits"] = getattr(render_fn, "hits", 0) + \
                sum(r.hits for r in (others or {}).values())
        report["fit_seconds"] = round(time.time() - t0, 1)
        if args.cross_check and not others:
            xr = Renderer(other, work, tag="cross")
            s_draft = rf.score(ref, sr_ref, *rf.load_mono(xr(text)))["S"]
            s_fit = rf.score(ref, sr_ref, *rf.load_mono(xr(fitted)))["S"]
            report["cross"] = {"renderer": other, "S_draft": s_draft, "S_fitted": s_fit}
            log(f"cross-check on {other} (not gated): S {s_draft:.4f} -> {s_fit:.4f}")
    finally:
        if tmp is not None:
            tmp.cleanup()
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(fitted)
    report["reference"] = "bgm" if use_bgm else "full"
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1, default=str)
    renders = f"; {report['renders']} renders" if "renders" in report else ""
    log(f"S {report['S0']:.4f} -> {report['S']:.4f} on {report.get('gate_renderer', args.renderer)}{renders}; "
        f"{report['fit_seconds']:.0f} s; wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
