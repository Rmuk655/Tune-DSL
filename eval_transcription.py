#!/usr/bin/env python3
"""
Tune DSL -- transcription accuracy harness.

Renders each ground-truth song in a suite (examples/eval/*.tune) with the
reference synth and/or the SoundFont renderer, transcribes the audio with
each method, and scores the result against the score the audio came from
(src/transcribe_eval.py: onset-only note F1, 50 ms, exact pitch).

Per song and renderer it reports, for every method:
  f1      -- F1 of the quantized notes (what the emitted .tune plays)
  raw_f1  -- F1 of the detector's notes before quantization
  tempo   -- estimated bpm and relative error against the score's tempo

plus, where the song asks for it with a comment directive:
  # eval-tempos: 60,85,...      render once per tempo (tempo accuracy set)
  # eval-stems: melody=lead bass=bass
                                score the melody/bass split against stems
  # eval-tempo-change: 9 80     check a `tempo 80 at bar 9 +-1` is emitted
and, for songs with triplets, the share of triplet beats emitted as
tuplets; with --roundtrip, re-render the emitted .tune and re-transcribe
it (F1 of the second transcription against the first).

With --stems, every render is also separated with Demucs (src/stems.py)
and transcribed from its stems (method "<method>+stems"); those rows add
chords_f1 (the pitched instruments outside the melody/bass stems) and,
for songs with a kit, drum_f1 (onset within 50 ms and the same piece
class, transcribe_eval.drum_prf). Separations are cached in --stems-dir.

Usage:
    python eval_transcription.py
    python eval_transcription.py --suite examples/eval --renderer synth,sf2 \
        --methods basic-pitch,cqt --json results.json
    python eval_transcription.py --renderer synth,sf2 --methods basic-pitch --stems
    python eval_transcription.py --renderer synth,sf2 --methods basic-pitch --melody-model salience
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import transcribe_eval as te  # noqa: E402
import transcribe_poly as tp  # noqa: E402
from parser import parse  # noqa: E402
from semantic import analyze  # noqa: E402

EVAL_SR = tp.ANALYSIS_SR


def _directives(src):
    d = {}
    for m in re.finditer(r"^#\s*eval-([a-z-]+):\s*(.+)$", src, re.M):
        d[m.group(1)] = m.group(2).strip()
    return d


def _with_tempo(src, bpm):
    return re.sub(r"^tempo\s+[0-9.]+\s*$", f"tempo {bpm:g}", src, count=1, flags=re.M)


def render(result, renderer, soundfont=None):
    """Mono float32 audio at EVAL_SR."""
    if renderer == "synth":
        import reference
        y = reference.render_tracks(result, sample_rate=EVAL_SR)
    elif renderer == "sf2":
        import sf2_render
        y = sf2_render.render_sf2(result, soundfont=soundfont, sample_rate=EVAL_SR)
    else:
        raise ValueError(f"unknown renderer {renderer!r}")
    y = np.asarray(y, dtype=np.float32)
    return y.mean(axis=1) if y.ndim == 2 else y


def default_soundfont():
    """FluidR3_GM when installed, else sf2_render's own default."""
    fluid = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
    if os.path.isfile(fluid):
        return fluid
    try:
        import sf2_render
        return sf2_render.find_default_soundfont()
    except ImportError:
        return None


def renderer_available(renderer):
    if renderer == "synth":
        return True, ""
    try:
        import sf2_render
        sf2_render._import_tinysoundfont()
    except Exception as e:  # missing module or missing tinysoundfont
        return False, f"sf2 renderer unavailable: {str(e).splitlines()[0]}"
    if default_soundfont() is None:
        return False, "sf2 renderer unavailable: no soundfont installed"
    return True, ""


def _stems(d):
    out = {}
    for item in d.get("stems", "").split():
        voice, inst = item.split("=")
        out[voice] = {inst}
    return out


def _triplet_ratio(result, tr):
    """Share of the score's triplet beats that the transcription emitted as
    a tuplet (matched by beat start time, within a quarter beat)."""
    gt = sorted(te.triplet_beats(result))
    if not gt:
        return None
    gt_sec = [_score_beat_sec(result, b) for b in gt]
    est_sec = [tr.beat_to_sec(b) for b in sorted(tr.triplet_beats)]
    period = 60.0 / result.tempo_bpm
    hit = sum(1 for t in gt_sec if any(abs(t - e) < period / 4 for e in est_sec))
    return hit / len(gt)


def _score_beat_sec(result, beat):
    from semantic import beat_to_sec
    return beat_to_sec(result, beat)


def _beat_notes(tr):
    """Quantized notes as [(beat, midi)], scaled so 0.05 'seconds' of
    tolerance is 1/20 beat: the re-rendered .tune starts its grid at 0 s,
    the source audio need not, so a round trip is compared in beats."""
    return sorted((float(n.start), n.midi) for n in tr.notes)


def _tempo_change_ok(tr, d):
    bar, bpm = d["tempo-change"].split()
    bar, bpm = int(bar), float(bpm)
    return any(abs(b - bar) <= 1 and abs(t / bpm - 1.0) <= 0.04 for b, t in tr.tempo_changes)


def _chord_insts(result, stems):
    """Pitched instruments outside the melody/bass stems (the chords part)."""
    named = set().union(*stems.values()) if stems else set()
    insts = {t.instrument for t in result.tracks
             if any(ev.freq_hz is not None and getattr(ev, "drum", None) is None for ev in t.events)}
    return insts - named


def evaluate_one(song, src, result, renderer, methods, soundfont, roundtrip, ref_bpm, d,
                 y=None, stem_paths=None):
    if y is None:
        y = render(result, renderer, soundfont)
    gt = te.ground_truth(result)
    stems = _stems(d)
    chords = _chord_insts(result, stems) if stems else set()
    drum_gt = te.drum_ground_truth(result)
    rows = []
    runs = [(m, False) for m in methods] + ([(m, True) for m in methods] if stem_paths else [])
    for method, use_stems in runs:
        t0 = time.time()
        if use_stems:
            assert stem_paths
            tr = tp.transcribe_stems(stem_paths, method, source_name=song)
        else:
            tr = tp.transcribe_samples(y, EVAL_SR, method, source_name=song)
        dt = time.time() - t0
        p, r, f = te.prf(gt, tr.notes_sec())
        _, _, raw_f = te.prf(gt, tr.raw_sec())
        rel, octave = te.tempo_error(ref_bpm, tr.tempo_bpm)
        row = {"song": song, "renderer": renderer,
               "method": tr.method + ("+stems" if use_stems else ""), "ref_bpm": ref_bpm,
               "est_bpm": tr.tempo_bpm, "tempo_rel_err": round(rel, 4), "octave_err": octave,
               "precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
               "raw_f1": round(raw_f, 3), "n_ref": len(gt), "n_est": len(tr.notes),
               "seconds": round(dt, 2), "melody_source": tr.melody_source}
        for voice, insts in stems.items():
            row[f"{voice}_f1"] = round(te.prf(te.ground_truth(result, insts),
                                              tr.notes_sec(voice))[2], 3)
        if chords:
            row["chords_f1"] = round(te.prf(te.ground_truth(result, chords),
                                            tr.notes_sec("chords"))[2], 3)
        if use_stems:
            row["stems_used"] = list(tr.stems)
            if drum_gt:
                row["drum_f1"] = round(te.drum_prf(drum_gt, tr.drums_sec())[2], 3)
                row["drum_any_f1"] = round(te.drum_prf(drum_gt, tr.drums_sec(), classes=False)[2], 3)
        trip = _triplet_ratio(result, tr)
        if trip is not None:
            row["triplet_beats_emitted"] = round(trip, 3)
        if "tempo-change" in d:
            row["tempo_changes"] = tr.tempo_changes
            row["tempo_change_ok"] = _tempo_change_ok(tr, d)
        if roundtrip:
            emitted = tr.to_tune()
            try:
                y2 = render(analyze(parse(emitted)), renderer, soundfont)
                tr2 = tp.transcribe_samples(y2, EVAL_SR, method)
                row["roundtrip_f1"] = round(te.prf(_beat_notes(tr), _beat_notes(tr2))[2], 3)
            except Exception as e:  # the emitted source must compile; report if not
                row["roundtrip_error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
    return rows


def run_suite(suite, renderers, methods, soundfont=None, roundtrip=False, only=None, log=print,
              stems_dir=None):
    """stems_dir: also transcribe from Demucs stems, cached there."""
    rows, skipped, jobs = [], [], []
    files = sorted(f for f in os.listdir(suite) if f.endswith(".tune"))
    for name in files:
        song = name.split("_")[0]
        if only and song not in only:
            continue
        with open(os.path.join(suite, name)) as f:
            src = f.read()
        d = _directives(src)
        tempos = [float(t) for t in d["tempos"].split(",")] if "tempos" in d else [None]
        for bpm in tempos:
            s = _with_tempo(src, bpm) if bpm else src
            label = f"{song}@{bpm:g}" if bpm else song
            try:
                result = analyze(parse(s))
            except Exception as e:  # e.g. new syntax on a checkout without it
                skipped.append({"song": label, "reason": f"does not compile: {e}"})
                log(f"skip {label}: does not compile ({type(e).__name__})")
                continue
            ref_bpm = result.tempo_map[0].bpm if result.tempo_map else result.tempo_bpm
            for renderer in renderers:
                jobs.append((label, s, result, renderer, ref_bpm, d))
    renders = [render(j[2], j[3], soundfont) for j in jobs]
    stem_paths = [None] * len(jobs)
    if stems_dir and jobs:
        import stems as stem_sep
        from audio_io import write_wav
        wav_dir = os.path.join(stems_dir, "_renders")
        os.makedirs(wav_dir, exist_ok=True)
        paths = []
        for (label, _s, _r, renderer, _b, _d), y in zip(jobs, renders):
            paths.append(os.path.join(wav_dir, f"{label.replace('@', '_')}_{renderer}.wav"))
            write_wav(paths[-1], y, EVAL_SR)
        stem_paths = stem_sep.separate_many(paths, stems_dir, log=log)
    for (label, s, result, renderer, ref_bpm, d), y, sp in zip(jobs, renders, stem_paths):
        out = evaluate_one(label, s, result, renderer, methods, soundfont,
                           roundtrip, ref_bpm, d, y=y, stem_paths=sp)
        for row in out:
            log(_fmt_row(row))
        rows.extend(out)
    return rows, skipped


def _fmt_row(r):
    extra = []
    for key in ("melody_f1", "bass_f1", "chords_f1", "drum_f1", "triplet_beats_emitted",
                "tempo_change_ok",
                "roundtrip_f1", "roundtrip_error"):
        if key in r:
            extra.append(f"{key}={r[key]}")
    return (f"{r['song']:<9} {r['renderer']:<5} {r['method']:<17} F1 {r['f1']:.3f} "
            f"(raw {r['raw_f1']:.3f}, P {r['precision']:.2f} R {r['recall']:.2f})  "
            f"tempo {r['est_bpm']:g}/{r['ref_bpm']:g}" + ("  " + " ".join(extra) if extra else ""))


def tempo_summary(rows):
    """g6 tempo-set accuracy per renderer/method: (within 2%, octave errors, runs)."""
    out = {}
    for r in rows:
        if not r["song"].startswith("g6@"):
            continue
        key = f"{r['renderer']}/{r['method']}"
        ok, octv, n = out.get(key, (0, 0, 0))
        out[key] = (ok + int(r["tempo_rel_err"] <= 0.02), octv + int(r["octave_err"]), n + 1)
    return {k: {"within_2pct": v[0], "octave_errors": v[1], "runs": v[2]} for k, v in out.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score audio transcription against known scores.")
    ap.add_argument("--suite", default=os.path.join("examples", "eval"))
    ap.add_argument("--renderer", default="synth", help="comma list of synth, sf2")
    ap.add_argument("--methods", default=None,
                    help="comma list of basic-pitch, cqt, mono (default: every available one)")
    ap.add_argument("--songs", default=None, help="comma list of song ids, e.g. g1,g5")
    ap.add_argument("--soundfont", default=None, help="SoundFont for --renderer sf2")
    ap.add_argument("--roundtrip", action="store_true",
                    help="also re-render and re-transcribe each emitted .tune")
    ap.add_argument("--json", default=None, help="write all results to this JSON file")
    ap.add_argument("--stems", action="store_true",
                    help="also separate each render with Demucs and transcribe the stems")
    ap.add_argument("--stems-dir", default=os.path.join("build", "eval_stems"),
                    help="cache for the separated stems (default build/eval_stems)")
    ap.add_argument("--melody-model", choices=list(tp.MELODY_MODELS), default=None,
                    help=f"lead melody source (default {tp.MELODY_MODEL}); salience needs the "
                         "Deep Salience weights (python -m src.melody_salience --download)")
    ap.add_argument("--salience-cache", default=os.path.join("build", "eval_salience"),
                    help="cache for salience maps (default build/eval_salience)")
    args = ap.parse_args(argv)
    if args.melody_model:
        tp.MELODY_MODEL = args.melody_model
    if args.salience_cache:
        os.environ.setdefault("TUNE_SALIENCE_CACHE", args.salience_cache)

    if args.methods:
        methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    else:
        methods = (["basic-pitch"] if tp.basic_pitch_available() else []) + ["cqt", "mono"]
    bad = [m for m in methods if m not in tp.METHODS or m == "auto"]
    if bad:
        ap.error(f"unknown method(s): {', '.join(bad)}")
    if "basic-pitch" in methods and not tp.basic_pitch_available():
        ap.error("basic-pitch is not installed (pip install -r requirements-transcribe.txt)")

    renderers = []
    for r in [r.strip() for r in args.renderer.split(",") if r.strip()]:
        if r not in ("synth", "sf2"):
            ap.error(f"unknown renderer {r!r}")
        ok, why = renderer_available(r)
        if ok:
            renderers.append(r)
        else:
            print(f"note: {why}; skipping renderer {r}")
    if not renderers:
        print("error: no renderer available", file=sys.stderr)
        return 1
    soundfont = args.soundfont or (default_soundfont() if "sf2" in renderers else None)
    only = set(args.songs.split(",")) if args.songs else None

    stems_dir = None
    if args.stems:
        import stems as stem_sep
        try:
            print(f"demucs: {stem_sep.find_demucs().describe()}")
        except stem_sep.StemsError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        stems_dir = args.stems_dir
    rows, skipped = run_suite(args.suite, renderers, methods, soundfont, args.roundtrip, only,
                              stems_dir=stems_dir)
    tempo = tempo_summary(rows)
    for key, v in tempo.items():
        print(f"g6 tempo set {key}: {v['within_2pct']}/{v['runs']} within 2%, "
              f"{v['octave_errors']} octave error(s)")
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"rows": rows, "skipped": skipped, "tempo_set": tempo,
                       "soundfont": soundfont}, f, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
