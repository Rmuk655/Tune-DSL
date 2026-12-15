"""Differential fuzzing of the three backends and of the front end.

gen_program(seed) builds a small random valid Tune program from a seeded
generator: instruments (all waveforms, kit and tuned Indian kit), envelope,
gain, pan, vibrato, tempo maps and ramps, time signatures, tuplets, ties,
chords, slides, strums, bends, `use` with transpose, sections and songs,
global and per-instrument effects, eq, compress, duck, master, volume
automation, fades, buses and sends, and humanize. Each program is rendered
by the Python reference, the C++ backend and the MLIR backend; the three
16-bit WAVs must be identical (0 LSB).

The front-end fuzz mutates valid programs (token deletions, swaps,
duplications, odd numbers, stray characters) and requires the lexer,
parser and semantic stages to either accept the program or raise LexError,
ParseError or SemanticError; any other exception is a bug.

The committed tests run a small fixed set of seeds. For a long offline run:

    venv/bin/python tests/test_fuzz_backends.py --start 0 --count 300 --jobs 4
    venv/bin/python tests/test_fuzz_backends.py --frontend --count 20000
    venv/bin/python tests/test_fuzz_backends.py --extreme --count 200 --jobs 4
    venv/bin/python tests/test_fuzz_backends.py --long --count 50 --jobs 4
    venv/bin/python tests/test_fuzz_backends.py --numeric --count 300 --jobs 4

Set TUNE_SLOW=1 to also run the soak test (more seeds of each kind).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import random
import shutil
import subprocess
import tempfile
import threading
import traceback
import wave
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from lexer import LexError
from parser import parse, ParseError
from semantic import analyze, SemanticError
import reference as ref

CXXFLAGS = ["-O3", "-march=native", "-ffast-math", "-flto", "-funroll-loops"]  # as tune.py
MLIR_TOOLS = ("mlir-opt-21", "mlir-translate-21", "llc-21", "gcc")
HAVE_GXX = shutil.which("g++") is not None
HAVE_MLIR = all(shutil.which(t) is not None for t in MLIR_TOOLS)
# the tools the fuzz parity tests need but cannot find, for the skip reason
MISSING_TOOLS = [t for t in ("g++",) + MLIR_TOOLS if shutil.which(t) is None]
MISSING_REASON = "missing tool(s): " + ", ".join(MISSING_TOOLS)

WAVES = ["sine", "square", "saw", "triangle", "pulse", "noise"]
DRUMS = ["kick", "snare", "rim", "clap", "hihat", "pedalhat", "openhat", "shaker",
         "lowtom", "midtom", "hitom", "crash", "ride", "tambourine", "cowbell"]
INDIAN = ["na", "tin", "tun", "ge", "ka", "dha", "dhin", "tha", "thom", "nam", "dheem", "chapu"]
NAMES = ["C", "Cs", "D", "Eb", "E", "F", "Fs", "G", "Ab", "A", "Bb", "B"]
DURS = ["1/4", "1/2", "1", "3/4", "1/3", "2", "3/2"]


# -- program generator --

class _Gen:
    def __init__(self, seed):
        self.r = random.Random(seed)
        # one program in four uses extreme but valid pitches and velocities
        self.wild = seed % 4 == 0

    def chance(self, p):
        return self.r.random() < p

    def pick(self, seq):
        return self.r.choice(seq)

    def num(self, lo, hi, nd=2):
        return f"{self.r.uniform(lo, hi):.{nd}f}"

    def pitch(self, lo=2, hi=5):
        if self.wild:
            lo, hi = 0, 8
        return f"{self.pick(NAMES)}{self.r.randint(lo, hi)}"

    def vel(self):
        lo = 0.0 if self.wild else 0.3
        return f" @ {self.num(lo, 1.0)}" if self.chance(0.3) else ""

    def note_line(self):
        p = self.pitch()
        d = self.pick(DURS)
        opts = self.vel()
        if self.chance(0.15):
            opts += f" vib {self.num(3, 7, 1)} {self.num(0.05, 0.5)}"
            if self.chance(0.5):
                opts += f" delay {self.num(0, 0.3)}"
        elif self.chance(0.15):
            if self.chance(0.5):
                opts += f" bend {self.pick(['+1', '-1', '+2', '-2', '0.5'])}"
            else:
                opts += f" bend [0:{self.r.randint(-2, 2)}, 0.5:0, 1:{self.r.randint(-1, 1)}]"
        if self.chance(0.12):
            # a tie joins two notes of the same pitch (no vib or bend on a tie)
            v = self.vel()
            return [f"note {p} : {d}{v} ~", f"note {p} : {self.pick(DURS)}{v}"]
        return [f"note {p} : {d}{opts}"]

    def melodic_stmt(self, depth=0):
        k = self.r.random()
        if k < 0.40:
            return self.note_line()
        if k < 0.52:
            ps = ", ".join(self.pitch(3, 5) for _ in range(self.r.randint(2, 3)))
            v = self.vel()
            line = f"chord [{ps}] : {self.pick(DURS)}{v}"
            if self.chance(0.1):
                return [line + " ~", f"chord [{ps}] : {self.pick(DURS)}{v}"]
            return [line]
        if k < 0.60:
            return [f"rest : {self.pick(['1/4', '1/2', '1'])}"]
        if k < 0.68:
            # a slide glides from the previous pitched event
            return [f"note {self.pitch()} : {self.pick(DURS)}",
                    f"slide {self.pitch()} : {self.pick(DURS)}{self.vel()}"]
        if k < 0.76:
            ps = ", ".join(self.pitch(3, 4) for _ in range(self.r.randint(2, 4)))
            dl = f" delay {self.num(0.005, 0.05, 3)}" if self.chance(0.6) else ""
            return [f"strum [{ps}] : {self.pick(['1', '2', '1/2'])}{dl}{self.vel()}"]
        if k < 0.86 and depth == 0:
            inner = sum((self.note_line() for _ in range(3)), [])
            inner = [s for s in inner if not s.endswith("~")][:3]
            while len(inner) < 3:
                inner.append(f"note {self.pitch()} : 1/2")
            if self.chance(0.5):
                return ["triplet { " + "  ".join(inner) + " }"]
            return ["tuplet 3:2 { " + "  ".join(inner) + " }"]
        if k < 0.94 and depth == 0:
            body = sum((self.melodic_stmt(1) for _ in range(self.r.randint(1, 2))), [])
            return [f"repeat {self.r.randint(2, 3)} {{"] + body + ["}"]
        return self.note_line()

    def hit_stmt(self, pieces):
        if self.chance(0.3):
            ps = ", ".join(self.r.sample(pieces, 2))
            target = f"[{ps}]"
        else:
            target = self.pick(pieces)
        return [f"hit {target} : {self.pick(['1/4', '1/2', '1'])}{self.vel()}"]

    def program(self):
        g = self
        lines = []
        stems = g.chance(0.65)          # False: the legacy mono single-buffer path
        # tempo map
        if g.chance(0.15):
            lines.append(f"let bpm = {g.r.randint(40, 80)}")
            lines.append("tempo bpm * 2")
        else:
            lines.append(f"tempo {g.r.randint(80, 160)}")
        t = g.r.random()
        if t < 0.2:
            lines.append(f"tempo {g.r.randint(70, 170)} at bar {g.r.randint(2, 3)}")
        elif t < 0.35:
            lines.append(f"accel to {g.r.randint(130, 180)} over {g.r.randint(1, 2)} bars at bar 2")
        elif t < 0.45:
            lines.append(f"tempo {g.r.randint(100, 150)} to {g.r.randint(70, 140)} from bar 2 to bar 3")
        elif t < 0.5:
            lines.append(f"rit to {g.r.randint(60, 90)} over 4 beats at bar 2")
        if g.chance(0.25):
            ts = g.pick(["3/4", "6/8", "2/4", "5/4"])
            lines.append(f"time {ts}" + (f" at bar {g.r.randint(2, 3)}" if g.chance(0.5) else ""))

        # instruments
        n_inst = g.r.randint(1, 3)
        insts = []          # (name, kind) kind in melodic/kit/indian
        for i in range(n_inst):
            name = f"i{i}"
            kit = stems and g.chance(0.3)
            if kit:
                indian = g.chance(0.4)
                decl = f"instrument {name} = kit"
                if indian and g.chance(0.6):
                    decl += f" tune {g.pitch(3, 4)}"
                insts.append((name, "indian" if indian else "kit"))
            else:
                decl = f"instrument {name} = {g.pick(WAVES)}"
                insts.append((name, "melodic"))
                if g.chance(0.4):
                    decl += f" envelope {g.num(0.001, 0.05, 3)} {g.num(0.02, 0.3)}"
                if g.chance(0.3):
                    decl += f" vibrato {g.num(3, 7, 1)} {g.num(0.05, 0.4)}"
                    if g.chance(0.5):
                        decl += f" delay {g.num(0, 0.3)}"
            if g.chance(0.4):
                decl += f" gain {g.num(0.2, 1.0)}"
            if stems and g.chance(0.4):
                decl += f" pan {g.num(-0.9, 0.9)}"
            if g.chance(0.2):
                decl += f" program {g.r.randint(1, 100)}"
            lines.append(decl)

        # patterns: one or two per instrument
        pats = {}
        for name, kind in insts:
            for j in range(g.r.randint(1, 2)):
                pname = f"p_{name}_{j}"
                if kind == "melodic":
                    body = sum((g.melodic_stmt() for _ in range(g.r.randint(2, 5))), [])
                    if j == 1 and g.chance(0.4):
                        body.append(f"use p_{name}_0" + (f" transpose {g.r.randint(-7, 7)}"
                                                         if g.chance(0.6) else ""))
                else:
                    pieces = DRUMS if kind == "kit" else INDIAN
                    body = sum((g.hit_stmt(pieces) for _ in range(g.r.randint(2, 6))), [])
                lines.append(f"pattern {pname} {{")
                lines += ["  " + s for s in body]
                lines.append("}")
                pats.setdefault(name, []).append(pname)

        def play_line(name, opts=True):
            o = ""
            if opts:
                if g.chance(0.3):
                    o += f" at bar {g.r.randint(1, 3)}"
                if dict(insts)[name] == "melodic" and g.chance(0.2):
                    o += f" transpose {g.r.randint(-5, 5)}"
                if g.chance(0.3):
                    o += f" repeat {g.r.randint(2, 3)}"
                if g.chance(0.2):
                    o += f" @ {g.num(0.4, 1.0)}"
            return f"play {name} {g.pick(pats[name])}{o}"

        if g.chance(0.2):
            # arrangement: sections and a song
            secs = []
            for k in range(g.r.randint(1, 2)):
                sname = f"s{k}"
                bars = f" bars {g.r.randint(1, 2)}" if g.chance(0.4) else ""
                members = g.r.sample([n for n, _ in insts], g.r.randint(1, len(insts)))
                lines.append(f"section {sname}{bars} {{")
                lines += ["  " + play_line(m, opts=False) for m in members]
                lines.append("}")
                secs.append(sname)
            lines.append("song {")
            for s in secs:
                item = s
                if g.chance(0.3):
                    item += f" transpose {g.r.randint(-3, 3)}"
                if g.chance(0.2):
                    item += f" repeat {g.r.randint(2, 3)}"
                lines.append("  " + item)
                if g.chance(0.15):
                    lines.append(f"  tempo {g.r.randint(80, 150)}")
            lines.append("}")
        else:
            for name, _ in insts:
                for _ in range(g.r.randint(1, 2)):
                    lines.append(play_line(name))

        melodic = [n for n, k in insts if k == "melodic"]
        kits = [n for n, k in insts if k == "kit"]
        # effects
        for _ in range(g.r.randint(0, 2)):
            e = g.pick(["lowpass", "highpass", "distortion", "tremolo", "delay", "reverb"]
                       if stems else ["lowpass", "highpass", "distortion", "tremolo", "delay"])
            args = {"lowpass": lambda: g.num(400, 4000, 0),
                    "highpass": lambda: g.num(80, 600, 0),
                    "distortion": lambda: g.num(1, 5, 1),
                    "tremolo": lambda: f"{g.num(2, 8, 1)} {g.num(0.1, 0.9)}",
                    "delay": lambda: f"{g.num(0.05, 0.3)} {g.num(0.1, 0.5)}",
                    "reverb": lambda: f"{g.num(0.3, 1.5)} {g.num(0.1, 0.4)}"}[e]()
            on = f" on {g.pick([n for n, _ in insts])}" if stems and g.chance(0.5) else ""
            lines.append(f"effect {e} {args}{on}")

        if stems:
            if g.chance(0.25):
                band = g.pick(["highpass", "lowpass", "lowshelf", "highshelf", "peak"])
                s = f"eq {band} {g.num(60, 5000, 0)}"
                if band in ("lowshelf", "highshelf", "peak"):
                    s += f" gain {g.num(-6, 6, 1)}"
                if g.chance(0.4):
                    s += f" q {g.num(0.5, 2.0)}"
                lines.append(s + f" on {g.pick([n for n, _ in insts])}")
            if g.chance(0.2):
                lines.append(f"compress threshold {g.r.randint(-30, -10)} ratio {g.num(1.5, 6, 1)}"
                             f" attack {g.r.randint(1, 20)} ms release {g.r.randint(50, 200)} ms"
                             f" on {g.pick([n for n, _ in insts])}")
            if kits and melodic and g.chance(0.3):
                lines.append(f"duck from {g.pick(kits)} {g.pick(['kick', '[kick, snare]'])}"
                             f" depth {g.r.randint(2, 8)}"
                             f" release {g.r.randint(50, 150)} ms on {g.pick(melodic)}")
            if g.chance(0.2):
                lines.append(f"automate volume [bar 1: {g.r.randint(-12, 0)} dB, bar 2: 0 dB,"
                             f" bar 3: -inf]"
                             + (f" on {g.pick([n for n, _ in insts])}" if g.chance(0.7) else ""))
            if g.chance(0.15):
                lines.append(f"fade in {g.r.randint(1, 4)} beats at bar 1"
                             f" on {g.pick([n for n, _ in insts])}")
            if g.chance(0.15):
                lines.append(f"fade out {g.r.randint(1, 2)} bars")
            if g.chance(0.2):
                lines.append(f"bus fx = {g.pick(['reverb 1.0 1.0', 'delay 0.25 0.3'])}")
                if g.chance(0.4):
                    lines.append(f"effect lowpass {g.r.randint(1500, 5000)} on fx")
                lines.append(f"send {g.pick([n for n, _ in insts])} to fx -{g.r.randint(3, 12)} dB"
                             + (" pre" if g.chance(0.3) else ""))
            if g.chance(0.15):
                m = f"master {g.pick(['default', 'pop', 'loud', 'clean'])}"
                if g.chance(0.4):
                    m += f" loudness {g.r.randint(-16, -9)} ceiling -1"
                if g.chance(0.3):
                    m += f" width {g.num(0.5, 1.5)}"
                lines.append(m)
        if g.chance(0.2):
            on = f" on {g.pick([n for n, _ in insts])}" if g.chance(0.4) else ""
            lines.append(f"humanize timing {g.r.randint(1, 10)} ms velocity {g.num(0.02, 0.15)}"
                         f" seed {g.r.randint(1, 99)}{on}")
        return "\n".join(lines) + "\n"


def gen_program(seed):
    """A random valid program for seed (the generator retries the seed's
    stream until the front end accepts it; returns (source, result))."""
    for attempt in range(50):
        src = _Gen(seed * 1000 + attempt).program()
        try:
            return src, analyze(parse(src))
        except (LexError, ParseError, SemanticError):
            continue
    raise AssertionError(f"seed {seed}: no valid program in 50 attempts")


# -- rendering --

def _read_wav(path):
    with wave.open(str(path), "rb") as w:
        ch = w.getnchannels()
        a = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return ch, a


# Besides the int16 WAVs, every backend also hands back its float64 output
# just before the normalize (C++ and MLIR write it to <wav>.f64; the
# reference's is caught at its _normalize / master_bus call). The parity
# checks require these doubles to be bit-identical, so a difference that
# int16 rounding would hide (a last-bit change in a libm call, a summation
# order) still fails.
_tls = threading.local()
_DUMP_C = ('    {{ char p_[4096]; snprintf(p_, sizeof p_, "%s.f64", out_path);'
           ' FILE* d_ = fopen(p_, "wb"); fwrite({l}, 8, n, d_);'
           ' if ({stereo}) fwrite({r}, 8, n, d_); fclose(d_); }}\n')
_DUMP_CPP = ('    { std::string p_ = std::string(out_path) + ".f64"; FILE* d_ = std::fopen(p_.c_str(), "wb");'
             ' std::fwrite(left.data(), 8, left.size(), d_);'
             ' if (STEREO) std::fwrite(right.data(), 8, right.size(), d_); std::fclose(d_); }\n')
_PEAK = "    double peak = 0.0;"
_hook_lock = threading.Lock()


def _install_f64_hooks():
    """Wraps the MLIR C drivers and the reference's output stage so that,
    in a thread with _tls.on set, they dump or record the float64 output.
    Other threads and tests see the unchanged behavior."""
    import codegen_mlir as cm
    with _hook_lock:
        if getattr(cm, "_fuzz_f64_hooks", False):
            return
        legacy, stems = cm._legacy_driver, cm._stems_driver
        normalize, master_bus = ref._normalize, ref.mixing.master_bus

        def legacy_hook(*a, **k):
            c = legacy(*a, **k)
            if getattr(_tls, "on", False):
                c = c.replace(_PEAK, _DUMP_C.format(l="buf", r="buf", stereo=0) + _PEAK, 1)
            return c

        def stems_hook(*a, **k):
            c = stems(*a, **k)
            if getattr(_tls, "on", False):
                c = c.replace(_PEAK, _DUMP_C.format(l="left", r="right", stereo="ch == 2") + _PEAK, 1)
            return c

        def normalize_hook(b):
            if getattr(_tls, "on", False):
                _tls.cap.append(np.asarray(b, dtype=np.float64).T.reshape(-1))
            return normalize(b)

        def master_bus_hook(*a, **k):
            out = master_bus(*a, **k)
            if getattr(_tls, "on", False):
                _tls.cap.append(np.concatenate([np.asarray(c, dtype=np.float64) for c in out]))
            return out

        cm._legacy_driver, cm._stems_driver = legacy_hook, stems_hook
        ref._normalize, ref.mixing.master_bus = normalize_hook, master_bus_hook
        setattr(cm, "_fuzz_f64_hooks", True)   # module flag the f64 hooks set; not declared in codegen_mlir


def render_three(result, workdir):
    """(python, cpp, mlir) as (channels, int16 array) tuples; a backend
    whose tools are missing gives None. out["f64"] maps each backend to
    its float64 output before the normalize (see _install_f64_hooks)."""
    from codegen import generate_cpp
    from codegen_mlir import compile_and_run_mlir
    _install_f64_hooks()
    py = os.path.join(workdir, "py.wav")
    _tls.on, _tls.cap = True, []
    try:
        ref.write_wav(py, ref.render_program(result))
        # a program with no audible events renders 0 samples and never
        # reaches the output stage
        f64 = {"py": _tls.cap[-1] if _tls.cap else np.zeros(0)}
        out = {"py": _read_wav(py), "cpp": None, "mlir": None, "f64": f64}
        if HAVE_GXX:
            cpp = os.path.join(workdir, "prog.cpp")
            src = generate_cpp(result)
            assert "    // normalize to a 0.95 peak" in src
            src = "#include <string>\n" + src.replace(
                "    // normalize to a 0.95 peak", _DUMP_CPP + "    // normalize to a 0.95 peak", 1)
            with open(cpp, "w") as f:
                f.write(src)
            exe = os.path.join(workdir, "prog")
            p = subprocess.run(["g++", *CXXFLAGS, "-o", exe, cpp], capture_output=True, text=True)
            assert p.returncode == 0, p.stderr[-2000:]
            wav = os.path.join(workdir, "cpp.wav")
            subprocess.run([exe, wav], check=True, capture_output=True)
            out["cpp"] = _read_wav(wav)
            f64["cpp"] = np.fromfile(wav + ".f64")
        if HAVE_MLIR:
            wav = os.path.join(workdir, "mlir.wav")
            compile_and_run_mlir(result, wav)
            out["mlir"] = _read_wav(wav)
            f64["mlir"] = np.fromfile(wav + ".f64")
    finally:
        _tls.on = False
    return out


def _f64_diff(out, k):
    """'' when backend k's float64 output equals the reference's bit for
    bit (NaNs compare by bits too), else a short description."""
    a, b = out["f64"]["py"], out["f64"][k]
    if len(a) != len(b):
        return f"f64 length {len(a)} vs {len(b)}"
    bad = a.view(np.uint64) != b.view(np.uint64)
    if not bad.any():
        return ""
    i = int(np.argmax(bad))
    return f"f64 {int(bad.sum())} values differ, first at {i}: {a[i]!r} vs {b[i]!r}"


def _backend_mismatches(out):
    """['cpp=<lsb>', 'mlir=<f64 note>', ...] for every backend that differs
    from the reference in int16 or in float64."""
    bad = []
    for k in ("cpp", "mlir"):
        if out[k] is None:
            continue
        d = _lsb(out["py"], out[k])
        if d != 0:
            bad.append(f"{k}={d}")
        f = _f64_diff(out, k)
        if f:
            bad.append(f"{k}: {f}")
    return bad


def _lsb(a, b):
    (ca, x), (cb, y) = a, b
    if ca != cb or len(x) != len(y):
        return f"shape {ca}ch/{len(x)} vs {cb}ch/{len(y)}"
    if len(x) == 0:
        return 0
    return int(np.abs(x.astype(np.int32) - y.astype(np.int32)).max())


def check_seed(seed):
    """None when all backends agree bit for bit, else a report string."""
    src, result = gen_program(seed)
    with tempfile.TemporaryDirectory(dir=_TMP_BASE) as tmp:
        try:
            out = render_three(result, tmp)
        except Exception:
            return f"seed {seed}: backend error\n{traceback.format_exc()[-1500:]}\n{src}"
    bad = _backend_mismatches(out)
    if bad:
        assert result.features is not None
        return f"seed {seed}: {' '.join(bad)} features={sorted(result.features)}\n{src}"
    return None


# -- front-end mutation fuzz --

_ODD = ["0", "-1", "0.0", "1000", "0.001", "-0.5", "13", "128", "99", "1/0", "(", ")", "-inf",
        "[", "]", "{", "}", ":", "~", "@", ",", "bar", "at", "on", "to", "dB", "ms", "\n",
        "²", "٣", "é", "$", "\t", "C9", "Bb0", "Cs10", "B#4", "kit", "inf", "nan"]


def mutate(src, r):
    toks = src.replace("\n", " \n ").split(" ")
    for _ in range(r.randint(1, 3)):
        if not toks:
            break
        i = r.randrange(len(toks))
        op = r.random()
        if op < 0.3:
            del toks[i]
        elif op < 0.55:
            toks[i] = r.choice(_ODD)
        elif op < 0.7:
            toks.insert(i, r.choice(_ODD))
        elif op < 0.8:
            j = r.randrange(len(toks))
            toks[i], toks[j] = toks[j], toks[i]
        elif op < 0.9:
            toks.insert(i, toks[r.randrange(len(toks))])
        else:
            toks = toks[:i]
    out = " ".join(toks).replace(" \n ", "\n")
    if out and r.random() < 0.3:
        # one character-level edit: drop, or insert a printable/odd character
        i = r.randrange(len(out))
        if r.random() < 0.5:
            out = out[:i] + out[i + 1:]
        else:
            out = out[:i] + r.choice("0123456789.:/-+*()[]{}~@,=#;!\"'²é\x00") + out[i:]
    return out


def check_frontend(seed):
    """None when the front end accepts or rejects cleanly, else a report."""
    r = random.Random(seed)
    base = _Gen(seed % 997).program()
    src = mutate(base, r)
    try:
        analyze(parse(src))
    except (LexError, ParseError, SemanticError):
        return None
    except RecursionError:
        return f"frontend seed {seed}: RecursionError\n{src}"
    except Exception:
        return f"frontend seed {seed}: {traceback.format_exc()[-800:]}\n{src}"
    return None


_EXTREME = ["0", "0.0", "0.0001", "-1", "-0.5", "100000", "9999999", "1/3", "0.9999", "64", "-100",
            "9" * 400, "(99999999999 * 99999999999 * 99999999999) * (99999999999 * 99999999999)"
            " * (99999999999 * 99999999999 * 99999999999) * 99999999999"]


def check_numeric(seed, render=True, backends=False):
    """Replaces one number of a valid program by an extreme value. The front
    end must accept it or reject it cleanly; an accepted program of sane
    length must render (reference) to finite samples, and with backends=True
    the C++ and MLIR renders must match it at 0 LSB. None or a report."""
    import re
    r = random.Random(seed)
    base = gen_program(seed % 997)[0]
    spans = [m.span() for m in re.finditer(r"(?<![A-Za-z_\d.])\d+(\.\d+)?", base)]
    a, b = r.choice(spans)
    src = base[:a] + r.choice(_EXTREME) + base[b:]
    try:
        result = analyze(parse(src))
    except (LexError, ParseError, SemanticError):
        return None
    except Exception:
        return f"numeric seed {seed}: {traceback.format_exc()[-800:]}\n{src}"
    if not render:
        return None
    from codegen import backend_events, total_sample_count
    try:
        n = total_sample_count(result, backend_events(result), ref.SAMPLE_RATE)
        if n > ref.SAMPLE_RATE * (MAX_EXTREME_SEC if backends else 60):
            return None
        if backends:
            return _parity_report(f"numeric seed {seed}", (src, result))
        out = ref.render_program(result)
        if not np.all(np.isfinite(out)):
            return f"numeric seed {seed}: non-finite reference output\n{src}"
    except Exception:
        return f"numeric seed {seed}: render {traceback.format_exc()[-800:]}\n{src}"
    return None


# -- extreme-value backend parity --

# Valid values at or near the limits the semantic pass allows.
_X_TEMPO = ["600", "999", "1500", "2400"]
_X_DUR = ["1/64", "1/128", "1/1000", "1/5000", "0.0001", "6", "12"]
_X_VEL = ["0", "0.0", "0.001", "2.5", "4"]
_X_EFFECT = {
    "lowpass": ["10", "20000", "10.5", "19999"],
    "highpass": ["10", "20000", "11", "19999"],
    "distortion": ["100", "0.001", "99.9"],
    "tremolo": ["100 1", "0.01 0.001", "100 0.001", "0.5 1"],
    # 0.0000227 s rounds to one sample at 44100 Hz
    "delay": ["0.0000227 1", "0.0000227 (-1)", "0.5 1", "0.5 (-1)", "1.5 0.99", "0.001 0"],
    "reverb": ["0.0000227 1", "0.0000227 0", "4 1", "4 0", "0.001 0.5"],
}
MAX_EXTREME_SEC = 20


def gen_extreme(seed):
    """(source, result) for seed: a valid fuzz program whose tempos,
    durations, octaves, velocities, envelopes, vibrato, gain, pan and effect
    arguments are pushed to extreme but valid values, short enough to render
    (at most MAX_EXTREME_SEC). None when 40 attempts give no such program."""
    import re
    from codegen import backend_events, total_sample_count
    for attempt in range(40):
        r = random.Random(seed * 1000 + attempt)
        src = gen_program(seed * 7 + attempt)[0]

        def sub(pat, fn, p):
            return re.sub(pat, lambda m: fn(m) if r.random() < p else m.group(0), src)
        src = sub(r"(?m)^tempo \d+$", lambda m: f"tempo {r.choice(_X_TEMPO)}", 0.8)
        src = sub(r"(accel to|rit to|tempo \d+ to) \d+",
                  lambda m: f"{m.group(1)} {r.choice(_X_TEMPO)}", 0.6)
        src = sub(r"(note \S+|chord \[[^\]]*\]|slide \S+|hit \S+|rest) : [\d/.]+",
                  lambda m: f"{m.group(1)} : {r.choice(_X_DUR)}", 0.35)
        src = sub(r"\b([A-G][sb]?)\d\b", lambda m: f"{m.group(1)}{r.choice('08')}", 0.4)
        src = sub(r"@ [\d.]+", lambda m: f"@ {r.choice(_X_VEL)}", 0.6)
        src = sub(r"envelope [\d.]+ [\d.]+",
                  lambda m: f"envelope {r.choice(['0', '0.0001', '2'])} "
                            f"{r.choice(['0', '0.0001', '3'])}", 0.7)
        src = sub(r"vibrato [\d.]+ [\d.]+",
                  lambda m: f"vibrato {r.choice(['100', '0.01'])} {r.choice(['12', '0.001'])}",
                  0.7)
        src = sub(r"gain [\d.]+", lambda m: f"gain {r.choice(['0', '0.001', '3'])}", 0.3)
        src = sub(r"pan -?[\d.]+", lambda m: f"pan {r.choice(['-1', '1', '0'])}", 0.7)
        src = sub(r"(effect|=) (lowpass|highpass|distortion|tremolo|delay|reverb) [-\d. ]*\d",
                  lambda m: f"{m.group(1)} {m.group(2)} {r.choice(_X_EFFECT[m.group(2)])}", 0.8)
        for _ in range(r.randint(1, 2)):
            e = r.choice(sorted(_X_EFFECT))
            src += f"effect {e} {r.choice(_X_EFFECT[e])}\n"
        try:
            result = analyze(parse(src))
        except (LexError, ParseError, SemanticError):
            continue
        n = total_sample_count(result, backend_events(result), ref.SAMPLE_RATE)
        if 0 < n <= ref.SAMPLE_RATE * MAX_EXTREME_SEC:
            return src, result
    return None


def _parity_report(label, got):
    """None when the reference output of got = (source, result) is finite
    and the C++ and MLIR backends match it bit for bit, else a report."""
    if got is None:
        return f"{label}: no valid program of sane length"
    src, result = got
    with tempfile.TemporaryDirectory(dir=_TMP_BASE) as tmp:
        try:
            out = render_three(result, tmp)
        except Exception:
            return f"{label}: backend error\n{traceback.format_exc()[-1500:]}\n{src}"
    if not np.all(np.isfinite(ref.render_program(result))):
        return f"{label}: non-finite reference output\n{src}"
    bad = _backend_mismatches(out)
    if bad:
        return f"{label}: {' '.join(bad)} features={sorted(result.features)}\n{src}"
    return None


def check_extreme(seed):
    """None when the three backends agree bit for bit on gen_extreme(seed)
    and the reference output is finite, else a report string."""
    return _parity_report(f"extreme seed {seed}", gen_extreme(seed))


# -- long programs: many bars, tempo ramps over many bars --

MAX_LONG_SEC = 45


def gen_long(seed):
    """(source, result) for seed: a long song (60 to 240 bars at a fast
    tempo) with tempo ramps over many bars, far tempo and time-signature
    changes, plays that start late or repeat many times, and optionally an
    arrangement with repeated sections. Rounding drift in the bar and ramp
    timing grows with the song, so this is where it would show."""
    from codegen import backend_events, total_sample_count
    for attempt in range(40):
        g = _Gen(seed * 1000 + attempt)
        r = g.r
        bars = r.randint(60, 240)
        lines = [f"tempo {r.randint(300, 900)}"]
        at = 2
        while at < bars - 4:
            k = r.random()
            span = r.randint(4, 48)
            to = r.randint(200, 1000)
            if k < 0.35:
                lines.append(f"tempo {r.randint(200, 1000)} to {to} from bar {at} "
                             f"to bar {at + span}")
            elif k < 0.55:
                lines.append(f"{r.choice(['accel', 'rit'])} to {to} over {span} bars at bar {at}")
            elif k < 0.7:
                lines.append(f"rit to {to} over {r.randint(3, 40)} beats at bar {at}")
            else:
                lines.append(f"tempo {to} at bar {at}")
                span = 0
            if r.random() < 0.25:
                lines.append(f"time {r.choice(['3/4', '7/8', '4/4', '5/4'])} "
                             f"at bar {at + span + 1}")
            at += span + r.randint(1, 20)
        stems = r.random() < 0.6
        insts = []
        for i in range(r.randint(1, 3)):
            kit = stems and r.random() < 0.3
            decl = f"instrument i{i} = {'kit' if kit else r.choice(WAVES)}"
            if not kit and r.random() < 0.4:
                decl += f" envelope {g.num(0.001, 0.02, 3)} {g.num(0.02, 0.1)}"
            if stems and r.random() < 0.4:
                decl += f" pan {g.num(-0.9, 0.9)}"
            lines.append(decl)
            insts.append((f"i{i}", kit))
        for name, kit in insts:
            body = (sum((g.hit_stmt(DRUMS) for _ in range(r.randint(2, 4))), []) if kit else
                    sum((g.melodic_stmt() for _ in range(r.randint(2, 4))), []))
            lines += [f"pattern p_{name} {{"] + ["  " + b for b in body] + ["}"]
        if r.random() < 0.3:
            for name, _ in insts:
                lines.append(f"section s_{name} bars {r.randint(1, 4)} {{")
                lines.append(f"  play {name} p_{name}")
                lines.append("}")
            lines.append("song {")
            for name, _ in insts:
                lines.append(f"  s_{name} repeat {r.randint(10, 60)}")
            lines.append("}")
        else:
            for name, _ in insts:
                lines.append(f"play {name} p_{name} repeat {r.randint(20, 120)}")
                if r.random() < 0.5:
                    lines.append(f"play {name} p_{name} at bar {r.randint(bars // 2, bars)}"
                                 f" repeat {r.randint(2, 8)}")
        for _ in range(r.randint(0, 2)):
            e = r.choice(["lowpass 2500", "highpass 120", "tremolo 5 0.4", "delay 0.2 0.3",
                          "distortion 2"] + (["reverb 0.8 0.2"] if stems else []))
            lines.append(f"effect {e}")
        if stems and r.random() < 0.3:
            lines.append(f"automate volume [bar 1: -6 dB, bar {bars // 2}: 0 dB, "
                         f"bar {bars}: -12 dB]")
        src = "\n".join(lines) + "\n"
        try:
            result = analyze(parse(src))
        except (LexError, ParseError, SemanticError):
            continue
        n = total_sample_count(result, backend_events(result), ref.SAMPLE_RATE)
        if 0 < n <= ref.SAMPLE_RATE * MAX_LONG_SEC:
            return src, result
    return None


def check_long(seed):
    return _parity_report(f"long seed {seed}", gen_long(seed))


# -- committed tests --

# Under pytest every scratch directory lives in the test's own tmp_path
# (other pytest runs may share the system temp dir); run as a script, the
# harness falls back to the system temp dir.
_TMP_BASE = None


@pytest.fixture(autouse=True)
def _scratch_in_tmp_path(tmp_path, monkeypatch):
    monkeypatch.setattr(sys.modules[__name__], "_TMP_BASE", str(tmp_path))

FAST_SEEDS = list(range(10))


def test_generator_is_deterministic_and_valid():
    for s in FAST_SEEDS:
        a, _ = gen_program(s)
        b, _ = gen_program(s)
        assert a == b


@pytest.mark.skipif(not (HAVE_GXX and HAVE_MLIR), reason=MISSING_REASON)
def test_backends_agree_on_fuzz_seeds():
    with ThreadPoolExecutor(max_workers=4) as pool:
        failures = [f for f in pool.map(check_seed, FAST_SEEDS) if f]
    assert not failures, "\n\n".join(failures)


EXTREME_SEEDS = list(range(8))
LONG_SEEDS = list(range(3))
NUMERIC_PARITY_SEEDS = list(range(8))
# The soak runs below take minutes: set TUNE_SLOW=1 to run them.
SLOW = pytest.mark.skipif(not os.environ.get("TUNE_SLOW"),
                          reason="slow soak test: set TUNE_SLOW=1 to run it")
NEED_TOOLS = pytest.mark.skipif(not (HAVE_GXX and HAVE_MLIR),
                                reason=MISSING_REASON)


def _pool_failures(check, seeds):
    with ThreadPoolExecutor(max_workers=4) as pool:
        return [f for f in pool.map(check, seeds) if f]


def test_extreme_numbers_give_clean_errors_or_finite_output():
    failures = [f for f in (check_numeric(s) for s in range(30)) if f]
    assert not failures, "\n\n".join(failures[:3])


@NEED_TOOLS
def test_backends_agree_after_extreme_number_mutations():
    failures = _pool_failures(lambda s: check_numeric(s, backends=True), NUMERIC_PARITY_SEEDS)
    assert not failures, "\n\n".join(failures[:3])


@NEED_TOOLS
def test_backends_agree_on_extreme_values():
    failures = _pool_failures(check_extreme, EXTREME_SEEDS)
    assert not failures, "\n\n".join(failures)


_HEAD = "instrument a = saw envelope 0 0\ninstrument b = sine\n"
_DIRECTED = [
    # octaves 0 and 8, velocity 0 and above 1, notes shorter than a sample
    "tempo 2400\n" + _HEAD + "pattern m { note C0 : 1/5000  note B8 : 1/64 @ 0  "
    "chord [C0, B8] : 12 @ 4  note A0 : 0.0001 @ 0.001 }\nplay a m repeat 3\nplay b m\n",
    "tempo 1\n" + _HEAD + "pattern m { note C8 : 1/200 @ 0  note C0 : 1/500 }\nplay a m\n",
    "tempo 999\n" + _HEAD + "pattern m { note E4 : 1 }\nplay a m repeat 8\n"
    "effect lowpass 10\neffect highpass 20000\neffect distortion 100\n",
    "tempo 600\n" + _HEAD + "pattern m { note E8 : 1/2  note C0 : 1/2 }\nplay b m repeat 8\n"
    "effect lowpass 20000\neffect highpass 10\neffect tremolo 100 1\n",
    "tempo 600\n" + _HEAD + "pattern m { note G2 : 1 }\nplay a m repeat 4\n"
    "effect delay 0.0000227 1\neffect delay 0.5 (-1)\neffect distortion 0.001\n",
    "tempo 600\n" + _HEAD + "pattern m { note G6 : 1 @ 0 note G6 : 1 }\nplay b m repeat 4\n"
    "effect reverb 0.0000227 1\neffect reverb 4 1\neffect tremolo 0.01 0.001\n",
    "tempo 600\ninstrument a = noise pan -1\ninstrument b = square pan 1 gain 3\n"
    "pattern m { note C8 : 1/128  rest : 1/2  note C0 : 2 }\nplay a m repeat 4\nplay b m\n"
    "bus fx = reverb 0.0000227 1\neffect delay 1.5 0.99 on fx\nsend a to fx -3 dB\n"
    "effect lowpass 10 on b\neffect tremolo 100 1 on a\n",
]


@NEED_TOOLS
def test_backends_agree_on_directed_extreme_programs():
    """Hand-picked limit values (sample-short notes, tempo 1 and 2400,
    every effect argument at both ends of its range) at 0 LSB."""
    def check(i):
        src = _DIRECTED[i]
        return _parity_report(f"directed {i}", (src, analyze(parse(src))))
    failures = _pool_failures(check, range(len(_DIRECTED)))
    assert not failures, "\n\n".join(failures)


@NEED_TOOLS
def test_backends_agree_on_long_programs():
    failures = _pool_failures(check_long, LONG_SEEDS)
    assert not failures, "\n\n".join(failures)


@SLOW
@NEED_TOOLS
@pytest.mark.parametrize("check,seeds", [(check_extreme, range(8, 80)),
                                         (check_long, range(3, 30)),
                                         (check_seed, range(10, 100)),
                                         (lambda s: check_numeric(s, backends=True),
                                          range(8, 200))],
                         ids=["extreme", "long", "fuzz", "numeric"])
def test_backend_parity_soak(check, seeds):
    failures = _pool_failures(check, seeds)
    assert not failures, "\n\n".join(failures[:3])


def test_frontend_rejects_malformed_input_cleanly():
    failures = [f for f in map(check_frontend, range(600)) if f]
    assert not failures, "\n\n".join(failures[:5])


@pytest.mark.parametrize("src", [
    "tempo ²\n", "tempo ٣\n", "instrument a = sine\npattern m { note C² : 1 }\nplay a m\n",
    "tempo 120\n" * 3 + "(" * 5000 + "\n",
    "instrument a = sine\npattern m { note C4 : 1/0 }\nplay a m\n",
    "instrument a = sine\npattern m { note C4 : 1 }\nplay a m repeat 0\n",
])
def test_frontend_edge_inputs_give_clean_errors(src):
    try:
        analyze(parse(src))
    except (LexError, ParseError, SemanticError):
        pass


@pytest.mark.parametrize("effect", [
    "reverb 9999999 0.13", "delay 9999999 0.3", "delay 0.25 9999999", "delay 0.25 (-1.5)",
])
def test_effects_with_unbounded_tails_are_rejected(effect):
    """A huge reverb decay or delay time asked for terabytes of tail, and a
    feedback above 1 in size overflowed the samples to inf: both now fail in
    the semantic pass."""
    src = (f"instrument a = sine\npattern m {{ note C4 : 1 }}\nplay a m\n"
           f"effect {effect}\n")
    with pytest.raises(SemanticError):
        analyze(parse(src))


@pytest.mark.parametrize("effect,msg", [
    ("lowpass -500", "lowpass cutoff"), ("lowpass 0", "lowpass cutoff"),
    ("lowpass 9.9", "lowpass cutoff"), ("lowpass 20001", "lowpass cutoff"),
    ("highpass -1", "highpass cutoff"), ("highpass 25000", "highpass cutoff"),
    ("distortion 0", "distortion drive"), ("distortion -2", "distortion drive"),
    ("distortion 101", "distortion drive"),
    ("tremolo 0 0.5", "tremolo rate"), ("tremolo -3 0.5", "tremolo rate"),
    ("tremolo 101 0.5", "tremolo rate"), ("tremolo 5 0", "tremolo depth"),
    ("tremolo 5 (-0.5)", "tremolo depth"), ("tremolo 5 1.01", "tremolo depth"),
    ("delay 0 0.3", "delay time"), ("delay -0.25 0.3", "delay time"),
    ("delay 0.00001 0.3", "delay time"), ("delay 31 0.3", "delay time"),
    ("reverb 0 0.2", "reverb decay"), ("reverb -1 0.2", "reverb decay"),
    ("reverb 0.00001 0.2", "reverb decay"), ("reverb 1 (-0.1)", "reverb mix"),
])
def test_effect_arguments_out_of_range_are_rejected(effect, msg):
    """An effect argument outside the range the backends support (a zero or
    negative delay was a silent no-op, a negative cutoff an unstable filter)
    is a SemanticError naming the parameter, for global, per-instrument and
    bus effects alike."""
    base = "instrument a = sine\npattern m { note C4 : 1 }\nplay a m\n"
    for tail in (f"effect {effect}\n", f"effect {effect} on a\n",
                 f"bus fx = {effect}\nsend a to fx\n"):
        with pytest.raises(SemanticError, match=msg):
            analyze(parse(base + tail))


def test_negative_effect_argument_without_parentheses_gets_a_hint():
    src = "instrument a = sine\npattern m { note C4 : 1 }\nplay a m\neffect delay 0.3 -0.5\n"
    with pytest.raises(ParseError, match=r"\(-0.5\) for a negative argument"):
        parse(src)


@pytest.mark.parametrize("effect", [
    "lowpass 10", "lowpass 20000", "highpass 10", "highpass 20000", "distortion 100",
    "distortion 0.001", "tremolo 100 1", "tremolo 0.01 0.001", "delay 0.0000227 1",
    "delay 30 (-1)", "reverb 0.0000227 0", "reverb 30 1",
])
def test_effect_arguments_at_their_limits_are_accepted(effect):
    analyze(parse(f"instrument a = sine\npattern m {{ note C4 : 1 }}\nplay a m\n"
                  f"effect {effect}\n"))


def _main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--frontend", action="store_true")
    ap.add_argument("--extreme", action="store_true",
                    help="extreme-value programs (gen_extreme) instead of gen_program")
    ap.add_argument("--long", action="store_true",
                    help="long programs (gen_long) instead of gen_program")
    ap.add_argument("--numeric", action="store_true",
                    help="one number of a fuzz program set to an extreme value; "
                         "backend parity on the accepted ones")
    ap.add_argument("--show", type=int, help="print the program for one seed and exit")
    a = ap.parse_args(argv)
    if a.show is not None:
        gen = gen_extreme if a.extreme else gen_long if a.long else gen_program
        print((gen(a.show) or ("(none)",))[0])
        return 0
    seeds = range(a.start, a.start + a.count)
    check = (check_extreme if a.extreme else check_long if a.long else
             (lambda s: check_numeric(s, backends=True)) if a.numeric else check_seed)
    if a.frontend:
        fails = [f for f in map(check_frontend, seeds) if f]
    else:
        with ThreadPoolExecutor(max_workers=a.jobs) as pool:
            fails = []
            for f in pool.map(check, seeds):
                if f:
                    fails.append(f)
                    print(f, flush=True)
                    print("-" * 60, flush=True)
    print(f"{len(fails)} failing of {len(seeds)} seeds")
    if a.frontend:
        for f in fails[:10]:
            print(f)
            print("-" * 60)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
