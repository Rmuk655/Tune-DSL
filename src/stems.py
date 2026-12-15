"""
Tune DSL -- source separation with Demucs (stems for transcription).

separate(audio_path, out_dir) splits a mix into the four htdemucs stems
(drums, bass, other, vocals) and returns {stem: wav_path}. Demucs needs
PyTorch, which is large (about 2.5 GB with CUDA), so it is not a
dependency of this repo: separate() looks for an interpreter that can
import demucs, in this order:

  1. the TUNE_DEMUCS_PYTHON environment variable (a python executable);
  2. `python`, then `python3`, on PATH (`python -c "import demucs"`);
  3. `python.exe` through WSL interop, when running under WSL (a Windows
     Python with torch + CUDA); paths are converted with `wslpath -w`;
  4. demucs imported in this process.

The input is first converted to a 44.1 kHz stereo WAV (ffmpeg when on
PATH, else src/audio_io.py), the device is cuda when that interpreter's
torch sees a GPU, else cpu. Results are cached under
out_dir/<model>/<hash>/ by a hash of the input file's bytes, so a re-run
skips the separation.
"""

import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from audio_io import load_audio, load_wav, resample, write_wav

DEFAULT_MODEL = "htdemucs"
STEM_NAMES = ("drums", "bass", "other", "vocals")
DEMUCS_SR = 44100
ENV_VAR = "TUNE_DEMUCS_PYTHON"

_PROBE = "import demucs, torch; print('cuda=%d' % int(torch.cuda.is_available()))"


class StemsError(Exception):
    pass


@dataclass
class DemucsRunner:
    kind: str                 # "subprocess" or "inprocess"
    cmd: List[str]            # interpreter argv (empty for inprocess)
    windows_paths: bool       # convert paths with wslpath -w before passing them
    cuda: bool
    origin: str               # how it was found, for messages

    def describe(self) -> str:
        where = " ".join(self.cmd) if self.cmd else "this interpreter"
        return f"{where} ({self.origin}, device {'cuda' if self.cuda else 'cpu'})"


def in_wsl() -> bool:
    try:
        with open("/proc/version") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False


def _probe(cmd: List[str], timeout: float = 180.0) -> Optional[bool]:
    """None when `cmd` cannot import demucs and torch; else whether its
    torch sees a CUDA device."""
    try:
        out = subprocess.run(cmd + ["-c", _PROBE], capture_output=True, text=True,
                             timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    for line in out.stdout.splitlines():
        if line.startswith("cuda="):
            return line.strip() == "cuda=1"
    return None


def _probe_inprocess() -> Optional[bool]:
    if importlib.util.find_spec("demucs") is None:
        return None
    try:
        import torch
        import demucs  # noqa: F401
    except Exception:
        return None
    return bool(torch.cuda.is_available())


_runner_cache: Dict[str, DemucsRunner] = {}


def find_demucs(use_cache: bool = True) -> DemucsRunner:
    """The first demucs-capable interpreter (see the module docstring).
    Raises StemsError when none is found."""
    if use_cache and "runner" in _runner_cache:
        return _runner_cache["runner"]
    runner = _find_demucs()
    _runner_cache["runner"] = runner
    return runner


def _is_windows_exe(path: str) -> bool:
    return path.lower().endswith(".exe") and in_wsl()


def _find_demucs() -> DemucsRunner:
    env = os.environ.get(ENV_VAR)
    if env:
        cuda = _probe([env])
        if cuda is None:
            raise StemsError(f"{ENV_VAR}={env!r} cannot import demucs and torch")
        return DemucsRunner("subprocess", [env], _is_windows_exe(env), cuda, ENV_VAR)
    tried = []
    for name in ("python", "python3"):
        exe = shutil.which(name)
        if not exe or os.path.realpath(exe) == os.path.realpath(sys.executable):
            continue          # this interpreter is checked last, in-process
        tried.append(exe)
        cuda = _probe([exe])
        if cuda is not None:
            return DemucsRunner("subprocess", [exe], _is_windows_exe(exe), cuda, f"{name} on PATH")
    if in_wsl():
        exe = shutil.which("python.exe")
        if exe:
            tried.append(exe)
            cuda = _probe([exe])
            if cuda is not None:
                return DemucsRunner("subprocess", [exe], True, cuda, "python.exe via WSL interop")
    cuda = _probe_inprocess()
    if cuda is not None:
        return DemucsRunner("inprocess", [], False, cuda, "in-process import")
    raise StemsError(
        "Demucs is not available: no interpreter could import demucs and torch "
        f"(tried {ENV_VAR}, {', '.join(tried) or 'python/python3 on PATH'}, this "
        "interpreter). Install it in a PyTorch environment (pip install demucs) and "
        f"point {ENV_VAR} at that python, or pass --stems-dir with stems separated "
        "elsewhere.")


def _to_runner_path(path: str, runner: DemucsRunner) -> str:
    path = os.path.abspath(path)
    if not runner.windows_paths:
        return path
    out = subprocess.run(["wslpath", "-w", path], capture_output=True, text=True)
    if out.returncode != 0:
        raise StemsError(f"wslpath could not convert {path!r}: {out.stderr.strip()}")
    return out.stdout.strip()


def file_hash(path: str) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()[:16]


def prepare_input(src: str, dst: str):
    """Write src as a 44.1 kHz stereo 16-bit WAV at dst (ffmpeg when on
    PATH; else audio_io, which keeps WAV channels and reads other formats
    as mono)."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        out = subprocess.run([ffmpeg, "-y", "-v", "error", "-i", src, "-ar", str(DEMUCS_SR),
                              "-ac", "2", "-c:a", "pcm_s16le", dst], capture_output=True)
        if out.returncode == 0:
            return
    try:
        data, sr = load_wav(src)
    except Exception:
        mono, sr = load_audio(src)
        data = mono[:, None]
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    data = data[:, :2]
    if sr != DEMUCS_SR:
        data = np.stack([resample(data[:, c], sr, DEMUCS_SR) for c in range(2)], axis=1)
    write_wav(dst, data, DEMUCS_SR, "pcm16")


def stems_in(directory: str) -> Dict[str, str]:
    """{stem: path} for the stem WAVs found in a directory: either the
    stems themselves (drums.wav, bass.wav, ...) or a Demucs output root
    holding exactly one <model>/<track>/ folder."""
    found = {s: os.path.join(directory, f"{s}.wav") for s in STEM_NAMES}
    found = {s: p for s, p in found.items() if os.path.isfile(p)}
    if found:
        return found
    subdirs = []
    for root, _dirs, files in os.walk(directory):
        if any(f"{s}.wav" in files for s in STEM_NAMES):
            subdirs.append(root)
    if len(subdirs) == 1:
        return stems_in(subdirs[0])
    if len(subdirs) > 1:
        raise StemsError(f"{directory!r} holds stems for {len(subdirs)} tracks; "
                         "point at one track's folder")
    return {}


def _cached(out_dir: str, model: str, key: str) -> Optional[Dict[str, str]]:
    d = os.path.join(out_dir, model, key)
    found = {s: os.path.join(d, f"{s}.wav") for s in STEM_NAMES}
    return found if all(os.path.isfile(p) for p in found.values()) else None


def _run(runner: DemucsRunner, model: str, device: str, out_dir: str, wavs: List[str], log):
    args = ["-n", model, "-d", device, "-o", _to_runner_path(out_dir, runner)]
    args += [_to_runner_path(w, runner) for w in wavs]
    log(f"separating {len(wavs)} file(s) with Demucs {model} on {device}: {runner.describe()}")
    if runner.kind == "inprocess":
        from demucs.separate import main as demucs_main
        try:
            demucs_main(args)
        except SystemExit as e:  # demucs' argparse / its own fatal errors
            if e.code:
                raise StemsError(f"demucs failed (exit {e.code})")
        return
    out = subprocess.run(runner.cmd + ["-m", "demucs"] + args, capture_output=True, text=True)
    if out.returncode != 0:
        tail = (out.stderr or out.stdout).strip().splitlines()[-5:]
        raise StemsError("demucs failed: " + " | ".join(tail))


def auto_device(runner: DemucsRunner) -> str:
    """The Demucs device for device="auto": cuda when the runner's torch
    sees a GPU, unless CUDA_VISIBLE_DEVICES hides every GPU here. A Windows
    python reached through WSL interop does not inherit that variable, so
    it is checked on this side too."""
    hidden = os.environ.get("CUDA_VISIBLE_DEVICES")
    if hidden is not None and hidden.strip() in ("", "-1"):
        return "cpu"
    return "cuda" if runner.cuda else "cpu"


def separate_many(paths: List[str], out_dir: str, model: str = DEFAULT_MODEL,
                  device: str = "auto", runner: Optional[DemucsRunner] = None,
                  log=None) -> List[Dict[str, str]]:
    """separate() for several files with one Demucs run (the model loads
    once). Returns one {stem: path} dict per input, in order."""
    log = log or (lambda msg: print(msg, file=sys.stderr))
    os.makedirs(out_dir, exist_ok=True)
    keys = []
    for p in paths:
        if not os.path.isfile(p):
            raise StemsError(f"no such file: {p!r}")
        keys.append(file_hash(p))
    todo = [(p, k) for p, k in zip(paths, keys) if _cached(out_dir, model, k) is None]
    todo = list(dict((k, (p, k)) for p, k in todo).values())   # same audio twice: once
    if todo:
        runner = runner or find_demucs()
        if device == "auto":
            device = auto_device(runner)
        in_dir = os.path.join(out_dir, "_input")
        os.makedirs(in_dir, exist_ok=True)
        wavs = []
        for p, k in todo:
            w = os.path.join(in_dir, f"{k}.wav")
            prepare_input(p, w)
            wavs.append(w)
        try:
            _run(runner, model, device, out_dir, wavs, log)
        finally:
            for w in wavs:
                if os.path.isfile(w):
                    os.remove(w)
            if os.path.isdir(in_dir) and not os.listdir(in_dir):
                os.rmdir(in_dir)
    out = []
    for p, k in zip(paths, keys):
        found = _cached(out_dir, model, k)
        if found is None:
            raise StemsError(f"Demucs ran but wrote no stems for {p!r} "
                             f"(expected {os.path.join(out_dir, model, k)})")
        out.append(found)
    return out


def separate(audio_path: str, out_dir: str, model: str = DEFAULT_MODEL, device: str = "auto",
             runner: Optional[DemucsRunner] = None, log=None) -> Dict[str, str]:
    """Split audio_path into Demucs stems; returns {stem: wav_path} for
    drums, bass, other and vocals. Cached by the input's hash."""
    return separate_many([audio_path], out_dir, model, device, runner, log)[0]


def demucs_available() -> bool:
    try:
        find_demucs()
        return True
    except StemsError:
        return False
