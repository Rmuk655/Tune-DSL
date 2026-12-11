#!/usr/bin/env python3
"""
Tune DSL -- standalone audio-to-source transcription CLI.

Best-effort POLYPHONIC transcription of an audio file into a starting-point
Tune DSL source file, meant to be tuned by hand afterward. The notes are
split into melody / bass / chords voices, quantized to a tracked beat grid
(with triplets where the audio has them) and written in the new syntax
(`time`, `tempo ... at bar`, `program`, `tuplet`, `play ... at bar`) when
this checkout's compiler accepts it, else in the legacy subset.

Detection methods (--method):
    auto         basic-pitch when installed (requirements-transcribe.txt),
                 else the numpy CQT detector
    basic-pitch  Spotify's basic-pitch model, run with onnxruntime
    cqt          numpy constant-Q salience with harmonic sum (no extra deps)
    mono         one note at a time (pitch autocorrelation), for a hummed
                 or whistled line
--stems first splits the mix with Demucs (src/stems.py) into drums, bass,
other and vocals: the bass stem decides the bass part, the other stem the
chords and lead melody, the drum stem becomes a `kit` instrument with
`hit` statements and steadies the beat grid; vocals are ignored unless
--vocals-as-melody. Demucs runs in any Python that has it (see
requirements-transcribe.txt); stems are cached by the input's hash.
--legacy runs the old monophonic transcriber (src/audio_transcribe.py)
unchanged. See docs/tooling/TRANSCRIPTION.md for accuracy figures.

Typical workflow this is built for:
    1. python3 transcribe_audio.py my_song.wav -o draft.tune
    2. open draft.tune, fix the notes/durations/velocities by ear
    3. python3 tune.py draft.tune --compare-to my_song.wav

Usage:
    python3 transcribe_audio.py input.wav                    # prints to stdout
    python3 transcribe_audio.py input.wav -o draft.tune
    python3 transcribe_audio.py input.mp3 -o draft.tune --tempo 100 --time 3/4
    python3 transcribe_audio.py input.wav --method cqt --triplets off --no-split
    python3 transcribe_audio.py input.wav --midi-out draft.mid
    python3 transcribe_audio.py input.wav --legacy --waveform triangle
    python3 transcribe_audio.py input.mp3 --stems -o draft.tune
    python3 transcribe_audio.py input.mp3 --stems --stems-dir build/stems --vocals-as-melody
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from audio_io import AudioReadError  # noqa: E402
import audio_transcribe  # noqa: E402
import transcribe_poly as tp  # noqa: E402
import stems  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))

WAVEFORMS = ["sine", "square", "saw", "triangle", "pulse", "noise"]


def _time_sig(text):
    try:
        num, den = (int(x) for x in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a time signature like 4/4, got {text!r}")
    if num < 1 or den < 1 or den & (den - 1):
        raise argparse.ArgumentTypeError(f"bad time signature {text!r}")
    return num, den


def build_parser():
    ap = argparse.ArgumentParser(
        description="Transcribe an audio file into a draft Tune DSL source file. "
                    "Best-effort -- meant to be tuned by hand afterward."
    )
    ap.add_argument("source", help="audio file to transcribe (WAV; mp3/flac/ogg need "
                                   "soundfile or ffmpeg)")
    ap.add_argument("-o", "--output", help="write generated Tune source here (default: print to stdout)")
    ap.add_argument("--method", choices=list(tp.METHODS), default="auto",
                    help="note detector (default: auto = basic-pitch if installed, else cqt)")
    ap.add_argument("--tempo", type=float, default=None,
                    help="assume this tempo (BPM) instead of estimating one; the beat grid "
                         "is still tracked against the audio")
    ap.add_argument("--time", type=_time_sig, default=(4, 4), metavar="N/D",
                    help="time signature of the audio (default: 4/4)")
    ap.add_argument("--triplets", choices=["auto", "on", "off"], default="auto",
                    help="triplet quantization: auto = only on beats where triplets fit "
                         "clearly better (default), on = prefer them, off = never")
    ap.add_argument("--no-split", action="store_true",
                    help="keep every note in one voice instead of melody/bass/chords")
    ap.add_argument("--midi-out", metavar="PATH", default=None,
                    help="also write the quantized notes as a MIDI file")
    ap.add_argument("--syntax", choices=["auto", "v2", "legacy"], default="auto",
                    help="output syntax (default: auto = new syntax when the compiler supports it)")
    ap.add_argument("--waveform", choices=WAVEFORMS, default=None,
                    help="waveform for the melody instrument (default triangle; legacy mode: "
                         "the only instrument, default sine)")
    ap.add_argument("--legacy", action="store_true",
                    help="use the old monophonic transcriber (one pattern, no split)")
    ap.add_argument("--stems", action="store_true",
                    help="separate the mix into drums/bass/other/vocals with Demucs first; "
                         "adds a drum kit part and per-part gains")
    ap.add_argument("--stems-dir", metavar="DIR", default=None,
                    help="where separated stems are cached (default: build/stems in this "
                         "checkout); a folder that already holds drums.wav/bass.wav/... "
                         "is used as is")
    ap.add_argument("--vocals-as-melody", action="store_true",
                    help="with --stems: take the lead melody from the vocals stem")
    ap.add_argument("--melody-model", choices=list(tp.MELODY_MODELS), default=None,
                    help=f"lead melody source: path (dynamic programming over the detected "
                         f"notes), salience (Deep Salience melody2 model; needs "
                         f"`python -m src.melody_salience --download`, else path is used) or "
                         f"auto (salience when its weights are there). Default {tp.MELODY_MODEL}")
    return ap


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)

    if not os.path.isfile(args.source):
        print(f"error: no such file: {args.source}", file=sys.stderr)
        return 1

    tr = None
    try:
        if args.legacy and args.stems:
            ap.error("--stems is not available with --legacy")
        if args.vocals_as_melody and not args.stems:
            ap.error("--vocals-as-melody needs --stems")
        if args.legacy:
            if args.midi_out:
                ap.error("--midi-out is not available with --legacy")
            source_text = audio_transcribe.transcribe_to_tune(
                args.source, tempo_bpm=args.tempo, waveform=args.waveform or "sine")
        elif args.stems:
            stems_dir = args.stems_dir or os.path.join(ROOT, "build", "stems")
            # a folder holding one track's stems is used as is; anything
            # else is a cache root, keyed by the input's hash
            paths = {}
            if any(os.path.isfile(os.path.join(stems_dir, f"{n}.wav")) for n in stems.STEM_NAMES):
                paths = stems.stems_in(stems_dir)
            if not paths:
                paths = stems.separate(args.source, stems_dir)
            tr = tp.transcribe_stems(paths, method=args.method, tempo_bpm=args.tempo,
                                     time_sig=args.time, triplets=args.triplets,
                                     vocals_as_melody=args.vocals_as_melody,
                                     source_name=os.path.basename(args.source),
                                     melody_model=args.melody_model)
            source_text = tr.to_tune(args.syntax, waveform=args.waveform)
        else:
            tr = tp.transcribe(args.source, method=args.method, tempo_bpm=args.tempo,
                               time_sig=args.time, triplets=args.triplets,
                               split=not args.no_split, melody_model=args.melody_model)
            source_text = tr.to_tune(args.syntax, waveform=args.waveform)
    except (tp.TranscribeError, audio_transcribe.TranscribeError, AudioReadError,
            stems.StemsError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if args.output:
        with open(args.output, "w") as f:
            f.write(source_text)
        print(f"wrote {args.output} -- open it and tune by ear; pitch/timing are best-effort guesses")
    else:
        print(source_text)
    if tr is not None and args.midi_out:
        tp.to_midi(tr, args.midi_out)
        print(f"wrote {args.midi_out}", file=sys.stderr if not args.output else sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
