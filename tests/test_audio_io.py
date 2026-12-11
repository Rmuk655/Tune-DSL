import os
import shutil
import struct
import subprocess
import sys
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

import audio_io
from audio_io import AudioReadError, load_audio, load_wav_mono, resample, write_wav

SR = 22050


def _tone(sec=0.5, freq=440.0, amp=0.6):
    t = np.arange(int(SR * sec)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _int16_wav(path, samples, channels=1):
    """Independent reference writer: the stdlib wave module."""
    data = np.clip(samples, -1, 1)
    ints = (data * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(ints.tobytes())


def _int16_source(tmp_path):
    p = tmp_path / "src16.wav"
    _int16_wav(p, _tone())
    y, sr = load_wav_mono(str(p))
    assert sr == SR
    return y


@pytest.mark.parametrize("fmt", ["float32", "pcm24"])
def test_float32_and_24bit_load_within_1e3_of_int16_source(tmp_path, fmt):
    y16 = _int16_source(tmp_path)
    p = tmp_path / f"conv_{fmt}.wav"
    write_wav(str(p), y16, SR, fmt=fmt)
    y, sr = load_wav_mono(str(p))
    assert sr == SR and y.dtype == np.float32 and len(y) == len(y16)
    assert np.max(np.abs(y - y16)) < 1e-3


def test_24bit_written_by_stdlib_wave(tmp_path):
    y = _tone()
    ints = np.round(y * 8388607).astype("<i4")
    raw = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    p = tmp_path / "w24.wav"
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(3)
        w.setframerate(SR)
        w.writeframes(raw)
    got, _ = load_wav_mono(str(p))
    assert np.max(np.abs(got - y)) < 1e-5


def test_negative_24bit_samples_sign_extend(tmp_path):
    p = tmp_path / "neg.wav"
    write_wav(str(p), np.array([-1.0, -0.5, 0.0, 0.5, 1.0]), SR, fmt="pcm24")
    got, _ = load_wav_mono(str(p))
    assert np.allclose(got, [-1.0, -0.5, 0.0, 0.5, 1.0], atol=1e-6)


def test_stereo_is_averaged_to_mono(tmp_path):
    left, right = _tone(freq=440), _tone(freq=660)
    p = tmp_path / "st.wav"
    write_wav(str(p), np.stack([left, right], axis=1), SR, fmt="float32")
    got, _ = load_wav_mono(str(p))
    assert np.allclose(got, (left + right) / 2, atol=1e-6)


def _extensible_wav(path, samples, bits=24, float_=False):
    """WAVE_FORMAT_EXTENSIBLE header with a PCM or float subformat GUID."""
    if float_:
        payload = samples.astype("<f4").tobytes()
        guid = struct.pack("<I", 3)
    else:
        ints = np.round(samples * 8388607).astype("<i4")
        payload = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
        guid = struct.pack("<I", 1)
    guid += b"\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
    align = bits // 8
    fmt = struct.pack("<HHIIHH", 0xFFFE, 1, SR, SR * align, align, bits)
    fmt += struct.pack("<HHI", 22, bits, 4) + guid
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(payload)) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt)
        f.write(b"data" + struct.pack("<I", len(payload)) + payload)


@pytest.mark.parametrize("bits,float_", [(24, False), (32, True)])
def test_wave_format_extensible(tmp_path, bits, float_):
    y = _tone()
    p = tmp_path / "ext.wav"
    _extensible_wav(str(p), y, bits, float_)
    got, sr = load_wav_mono(str(p))
    assert sr == SR and np.max(np.abs(got - y)) < 1e-5


def test_extra_chunks_before_data_are_skipped(tmp_path):
    p = tmp_path / "list.wav"
    write_wav(str(p), _tone(), SR, fmt="pcm16")
    raw = p.read_bytes()
    i = raw.index(b"data")
    junk = b"LIST" + struct.pack("<I", 5) + b"abcde" + b"\x00"   # odd size: padded
    out = raw[:i] + junk + raw[i:]
    out = out[:4] + struct.pack("<I", len(out) - 8) + out[8:]
    p.write_bytes(out)
    got, _ = load_wav_mono(str(p))
    assert len(got) == len(_tone())


def test_missing_and_garbage_files_raise_clear_errors(tmp_path):
    with pytest.raises(AudioReadError, match="not found"):
        load_audio(str(tmp_path / "nope.wav"))
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"this is not audio at all")
    with pytest.raises(AudioReadError, match="WAV is always supported"):
        load_audio(str(bad))
    with pytest.raises(AudioReadError, match="RIFF"):
        load_wav_mono(str(bad))


def test_load_audio_resamples(tmp_path):
    p = tmp_path / "a.wav"
    write_wav(str(p), _tone(sec=1.0), SR, fmt="float32")
    y, sr = load_audio(str(p), sr=11025)
    assert sr == 11025 and abs(len(y) - 11025) <= 1


def test_resample_keeps_a_tone_in_place():
    y = _tone(sec=1.0, freq=440)
    out = resample(y, SR, 16000)
    spec = np.abs(np.fft.rfft(out))
    peak_hz = np.argmax(spec) * 16000 / len(out)
    assert abs(peak_hz - 440) < 2
    assert np.allclose(audio_io.resample_linear(y, SR, SR), y)


def _ffmpeg_encode(tmp_path, ext, args):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not installed")
    src = tmp_path / "enc.wav"
    write_wav(str(src), _tone(sec=1.0), SR, fmt="pcm16")
    out = tmp_path / f"enc.{ext}"
    r = subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(src)] + args + [str(out)],
                       capture_output=True)
    if r.returncode != 0:
        pytest.skip(f"ffmpeg cannot encode {ext}")
    return out


@pytest.mark.parametrize("ext,args", [("flac", []), ("mp3", ["-b:a", "128k"])])
def test_compressed_formats_load(tmp_path, ext, args):
    p = _ffmpeg_encode(tmp_path, ext, args)
    y, sr = load_audio(str(p), sr=SR)
    assert sr == SR
    assert abs(len(y) / SR - 1.0) < 0.1      # mp3 adds encoder padding
    spec = np.abs(np.fft.rfft(y))
    assert abs(np.argmax(spec) * SR / len(y) - 440) < 3


def test_compressed_format_falls_back_to_ffmpeg_without_soundfile(tmp_path, monkeypatch):
    p = _ffmpeg_encode(tmp_path, "flac", [])

    def no_soundfile(path):
        raise ImportError("no soundfile")
    monkeypatch.setattr(audio_io, "_load_with_soundfile", no_soundfile)
    y, sr = load_audio(str(p))
    assert sr == SR and len(y) > 0.9 * SR


def test_no_decoder_gives_install_hint(tmp_path, monkeypatch):
    p = tmp_path / "x.flac"
    p.write_bytes(b"fLaC not really")

    def no_soundfile(path):
        raise ImportError("no soundfile")
    monkeypatch.setattr(audio_io, "_load_with_soundfile", no_soundfile)
    monkeypatch.setattr(audio_io.shutil, "which", lambda name: None)
    with pytest.raises(AudioReadError, match="requirements-transcribe.txt"):
        load_audio(str(p))
