"""
Tune DSL -- audio file *reading* (plus a small WAV writer for tests/eval).

Every WAV file Tune itself produces is written by hand-rolled writers
(src/reference.py, src/codegen.py, src/codegen_mlir.py) that only ever
emit 16-bit PCM -- there was never a need to read arbitrary WAV
files back in, so no reader existed.

audio_compare.py and the transcribers (audio_transcribe.py,
transcribe_poly.py) need to read audio that did NOT come from Tune (a
user's reference recording, an uploaded sample) -- which may be mono or
stereo, 8/16/24/32-bit PCM, or 32/64-bit IEEE float, and may be wrapped
in WAVE_FORMAT_EXTENSIBLE. The stdlib `wave` module rejects IEEE-float
files (format tag 3) outright, so WAV files are parsed here by a small
RIFF chunk walker instead; the format tag tells int and float apart, so
32-bit files are no longer guessed at.

Non-WAV input (FLAC/OGG/MP3/...) goes through load_audio(), which tries
the optional `soundfile` package first and then an `ffmpeg` binary on
PATH; with neither available it raises a clear AudioReadError instead
of guessing. Neither is ever required for WAV input.
"""

import os
import shutil
import struct
import subprocess
from typing import Optional

import numpy as np


class AudioReadError(Exception):
    pass


_WAVE_FORMAT_PCM = 1
_WAVE_FORMAT_IEEE_FLOAT = 3
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
MAX_WAV_RATE = 1_000_000   # Hz; above any real recording rate (768 kHz)


def _parse_riff_wav(path: str):
    """Returns (format_tag, n_channels, sample_rate, bits_per_sample, data_bytes)."""
    try:
        with open(path, "rb") as f:
            blob = f.read()
    except FileNotFoundError:
        raise AudioReadError(f"file not found: {path!r}")
    except OSError as e:
        raise AudioReadError(f"could not read {path!r}: {e}")

    if len(blob) < 12 or blob[:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise AudioReadError(f"could not read {path!r} as a WAV file: missing RIFF/WAVE header")

    fmt = None
    data = None
    pos = 12
    while pos + 8 <= len(blob):
        chunk_id = blob[pos:pos + 4]
        size = struct.unpack("<I", blob[pos + 4:pos + 8])[0]
        body = blob[pos + 8:pos + 8 + size]
        if chunk_id == b"fmt ":
            if len(body) < 16:
                raise AudioReadError(f"could not read {path!r} as a WAV file: short fmt chunk")
            tag, channels, rate, _byte_rate, _align, bits = struct.unpack("<HHIIHH", body[:16])
            if tag == _WAVE_FORMAT_EXTENSIBLE and len(body) >= 26:
                # the real format tag is the first 2 bytes of the SubFormat GUID
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, channels, rate, bits)
        elif chunk_id == b"data":
            data = body  # a truncated final chunk is read as far as it goes
        pos += 8 + size + (size & 1)  # chunks are word-aligned
    if fmt is None or data is None:
        raise AudioReadError(f"could not read {path!r} as a WAV file: no fmt/data chunk")
    return fmt[0], fmt[1], fmt[2], fmt[3], data


def _decode_pcm(tag: int, bits: int, raw: bytes, path: str) -> np.ndarray:
    width = bits // 8
    if width > 0:
        raw = raw[: len(raw) - len(raw) % width]
    if tag == _WAVE_FORMAT_IEEE_FLOAT:
        if bits == 32:
            return np.frombuffer(raw, dtype="<f4").astype(np.float32)
        if bits == 64:
            return np.frombuffer(raw, dtype="<f8").astype(np.float32)
        raise AudioReadError(f"unsupported float WAV sample width: {bits}-bit")
    if tag != _WAVE_FORMAT_PCM:
        raise AudioReadError(f"unsupported WAV format tag {tag} in {path!r} (only PCM and IEEE float)")
    if bits == 8:
        # WAV 8-bit PCM is stored unsigned, centered at 128
        data = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
        return (data - 128.0) / 128.0
    if bits == 16:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if bits == 24:
        # no native 24-bit dtype: widen each 3-byte little-endian sample
        # into the top of an int32, then shift back down (sign-extends)
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        ints = (b[:, 0] << 8) | (b[:, 1] << 16) | (b[:, 2] << 24)
        return (ints >> 8).astype(np.float32) / 8388608.0
    if bits == 32:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float64)
        return (data / 2147483648.0).astype(np.float32)
    raise AudioReadError(f"unsupported WAV sample width: {bits}-bit")


def load_wav(path: str):
    """Read a WAV file keeping its channels: (samples, sample_rate) with
    samples a float32 array of shape (frames, channels)."""
    tag, n_channels, sample_rate, bits, raw = _parse_riff_wav(path)
    if n_channels < 1:
        raise AudioReadError(f"WAV file {path!r} reports {n_channels} channels")
    # 0 Hz divides by zero later; GHz rates make resampling to them
    # allocate gigabytes. Real files stay far below 1 MHz.
    if not 1 <= sample_rate <= MAX_WAV_RATE:
        raise AudioReadError(f"WAV file {path!r} reports a sample rate of {sample_rate} Hz "
                             f"(expected 1 to {MAX_WAV_RATE})")
    samples = _decode_pcm(tag, bits, raw, path)
    samples = samples[: len(samples) - len(samples) % n_channels]
    return samples.reshape(-1, n_channels), int(sample_rate)


def load_wav_mono(path: str):
    """Read a WAV file (any common PCM/float sub-format, mono or
    stereo) and return (samples, sample_rate).

    samples: 1-D float32 numpy array, values in [-1, 1], mono (multi-
             channel input is averaged down to mono).
    sample_rate: int, Hz.
    """
    samples, sample_rate = load_wav(path)
    if samples.shape[1] == 1:
        return samples[:, 0], sample_rate
    return samples.mean(axis=1).astype(np.float32), sample_rate


def _load_with_soundfile(path: str):
    import soundfile  # optional dependency (requirements-transcribe.txt)
    data, sr = soundfile.read(path, dtype="float32", always_2d=True)
    return data.mean(axis=1).astype(np.float32), int(sr)


def _load_with_ffmpeg(path: str, ffmpeg: str):
    probe = shutil.which("ffprobe")
    sr = 44100
    if probe:
        out = subprocess.run([probe, "-v", "error", "-select_streams", "a:0",
                              "-show_entries", "stream=sample_rate", "-of", "csv=p=0", path],
                             capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip().isdigit():
            sr = int(out.stdout.strip())
    out = subprocess.run([ffmpeg, "-v", "error", "-i", path, "-f", "f32le", "-ac", "1",
                          "-ar", str(sr), "-"], capture_output=True)
    if out.returncode != 0:
        msg = out.stderr.decode(errors="replace").strip().splitlines()
        raise AudioReadError(f"ffmpeg could not decode {path!r}: {msg[-1] if msg else 'unknown error'}")
    return np.frombuffer(out.stdout, dtype="<f4").astype(np.float32), sr


def load_audio(path: str, sr: Optional[int] = None):
    """Read any supported audio file as (mono float32 samples, sample_rate).

    WAV is read by the built-in RIFF parser. Other formats (FLAC, OGG,
    MP3, ...) use `soundfile` if installed, else an `ffmpeg` binary on
    PATH. If `sr` is given the audio is resampled to it."""
    if not os.path.isfile(path):
        raise AudioReadError(f"file not found: {path!r}")
    samples = rate = None
    errors = []
    try:
        samples, rate = load_wav_mono(path)
    except AudioReadError as e:
        errors.append(str(e))
    if samples is None:
        try:
            samples, rate = _load_with_soundfile(path)
        except ImportError:
            errors.append("soundfile not installed")
        except Exception as e:  # soundfile raises its own error types
            errors.append(f"soundfile: {e}")
    if samples is None:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            try:
                samples, rate = _load_with_ffmpeg(path, ffmpeg)
            except AudioReadError as e:
                errors.append(str(e))
        else:
            errors.append("ffmpeg not on PATH")
    if samples is None:
        raise AudioReadError(
            f"could not read {path!r}: {'; '.join(errors)}. WAV is always supported; for "
            "FLAC/OGG/MP3 install soundfile (pip install -r requirements-transcribe.txt) or ffmpeg.")
    assert rate is not None  # set together with samples
    if sr is not None and sr != rate:
        samples = resample(samples, rate, sr)
        rate = sr
    return samples, rate


def resample(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Band-limited resampling via scipy.signal.resample_poly when scipy
    is installed, else resample_linear."""
    if src_rate == dst_rate or len(samples) == 0:
        return samples
    try:
        from math import gcd
        from scipy.signal import resample_poly
    except ImportError:
        return resample_linear(samples, src_rate, dst_rate)
    g = gcd(int(src_rate), int(dst_rate))
    return resample_poly(samples, dst_rate // g, src_rate // g).astype(np.float32)


def resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Simple linear-interpolation resampler -- adequate for comparison/
    transcription purposes (both are already approximate, correlation-
    or heuristic-based operations), not intended as a high-fidelity
    resampler for audio production use."""
    if src_rate == dst_rate or len(samples) == 0:
        return samples
    duration = len(samples) / src_rate
    n_dst = max(1, int(round(duration * dst_rate)))
    src_x = np.arange(len(samples)) / src_rate
    dst_x = np.arange(n_dst) / dst_rate
    return np.interp(dst_x, src_x, samples).astype(np.float32)


def write_wav(path: str, samples: np.ndarray, sample_rate: int, fmt: str = "pcm16"):
    """Small WAV writer for tests and the eval harness: fmt is 'pcm16',
    'pcm24' or 'float32'. A 2-D (N, channels) array writes that many
    channels. Tune's own renders still go through reference.write_wav."""
    data = np.asarray(samples, dtype=np.float64)
    channels = 1 if data.ndim == 1 else data.shape[1]
    if fmt == "float32":
        tag, bits, payload = _WAVE_FORMAT_IEEE_FLOAT, 32, data.astype("<f4").tobytes()
    elif fmt == "pcm24":
        ints = np.round(np.clip(data, -1.0, 1.0) * 8388607.0).astype("<i4").reshape(-1)
        payload = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
        tag, bits = _WAVE_FORMAT_PCM, 24
    elif fmt == "pcm16":
        tag, bits = _WAVE_FORMAT_PCM, 16
        payload = (np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    else:
        raise ValueError(f"unknown WAV fmt {fmt!r}")
    align = channels * bits // 8
    fmt_chunk = struct.pack("<HHIIHH", tag, channels, sample_rate, sample_rate * align, align, bits)
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt_chunk) + 8 + len(payload)) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(fmt_chunk)) + fmt_chunk)
        f.write(b"data" + struct.pack("<I", len(payload)) + payload)
