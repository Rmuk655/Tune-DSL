"""
Tune DSL -- release polish: a post-render stage for any backend.

`tune.py --polish` runs this on the finished WAV of every backend and
renderer (python, cpp, mlir, sf2), so it needs no backend code and the
C++ / MLIR equivalence with the Python backend is untouched (the stage
reads the backend's 16-bit file, so equal backend files give equal
polished files). Steps, in order:

  0. stereo        (Polish.stereo) a mono file becomes two equal channels,
                   so the reverb and the width step can open it up.
  1. reverb send   send = highpass 180 Hz -> lowpass 8 kHz of the mix;
                   wet = send convolved with a stereo-decorrelated hall
                   impulse response (predelay, early reflections, a
                   diffuse tail whose highs die faster than its lows);
                   mix = dry + level * wet. The tail rings out past the
                   last note.
  1b. tilt EQ      (Polish.tilt) the octave-band spectrum (63 Hz - 8 kHz)
                   is fitted with a line in dB per octave; a linear-phase
                   FIR tilts it part of the way toward TILT_TARGET
                   (-2.5 dB/oct, a little darker than pink noise), at most
                   TILT_MAX_DB at either end.
  1c. width        (Polish.width) mid/side: side * width (stereo only).
  2. master        mixing.master_bus with a preset (default: 25 Hz
                   highpass, gentle glue compressor), the loudness target
                   (default -14 LUFS integrated, BS.1770-4) and the
                   true-peak limiter (default ceiling -1 dBTP).
  3. end fade      a 20 ms fade to silence at the very end.
  4. output        16-bit PCM with deterministic TPDF dither (or 24-bit).

Everything is deterministic: the impulse response and the dither come
from the triple32 hash noise in reference.py with fixed seeds, the FFT
convolution is numpy's (same input, same bits).

Programs with their own `master` statement are already mastered; the
stage skips the master step for them unless a preset is forced
(Polish.master_mode = "force").
"""

import math
import struct
from typing import Optional
from dataclasses import dataclass

import numpy as np

import mixing
import reference as ref

SAMPLE_RATE = mixing.SAMPLE_RATE

REVERB_SEND_HP = 180.0          # Hz: keeps the low end out of the reverb (mud)
REVERB_SEND_LP = 8000.0         # Hz: keeps hiss/fizz out of the reverb
REVERB_PREDELAY = 0.020         # s
# RT60 per band as a share of the nominal decay: lows ring longer, highs
# die faster (air absorption), as in a real hall.
REVERB_BAND_SPLIT = (500.0, 4000.0)
REVERB_BAND_RT = (1.2, 1.0, 0.45)
REVERB_ER_TAPS = 12             # early reflections between 5 and 80 ms
# left / right (mono uses the left one). ref._noise indexes one hash
# sequence at seed + i, so the seeds sit far apart: seeds one apart would
# give the same noise shifted by a sample (no stereo width at all).
REVERB_SEEDS = (0x5EED1, 0x3C6EF372)
END_FADE_SEC = 0.020
DITHER_SEED = 0xD17E5

# Tilt EQ: octave bands, target slope of the octave-band levels, FIR
# length, limits. Pink noise has equal energy per octave (0 dB/oct), but
# commercial mixes fall off toward the top: a -2.5 dB/oct target brought
# the spectral correlation of polished sf2 renders back to the raw value
# on 3 songs (Kangal Irandal, Munbe Vaa, Vaseegara), where 0 lowered it.
TILT_BANDS = (63.0, 125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0)
TILT_TARGET = -2.5
TILT_PIVOT = 1000.0
TILT_MAX_DB = 6.0
TILT_TAPS = 4097

# GS sound modules start every channel at reverb send CC91 = 40 and
# chorus send CC93 = 0; TuneDSL sends no CC91/CC93, so each channel of an
# sf2 render would carry the same send. tinysoundfont applies none, so
# `--reverb-preset gs` adds it here on the whole mix (equal per channel).
GS_REVERB_SEND = 40 / 127
GS_REVERB_SEC = 2.0


@dataclass
class Polish:
    master: str = "default"          # mixing.MASTER_PRESETS key, or "none"
    master_mode: str = "auto"        # "auto": skip when the program has `master`; "force"
    loudness_lufs: float = -14.0
    ceiling_db: float = -1.0
    reverb: float = 0.25             # wet send level; 0 = no reverb
    reverb_sec: float = 1.8          # nominal RT60 (mid band)
    width: float = 1.3               # mid/side width of a stereo mix; 1 = unchanged
    stereo: bool = False             # a mono input becomes stereo
    tilt: float = 0.5                # share of the tilt toward TILT_TARGET; 0 = off
    bits: int = 16                   # 16 (TPDF dithered) or 24


def _noise(n: int, seed: int) -> np.ndarray:
    return ref._noise(n, seed)


def reverb_ir(decay_sec: float, seed: int, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Hall impulse response, unit energy: predelay, REVERB_ER_TAPS early
    reflections (hash-placed, decaying, alternating sign), then a diffuse
    noise tail split in three bands, each falling 60 dB over its own RT60
    (REVERB_BAND_RT * decay_sec) and faded in over 30 ms."""
    pre = int(round(REVERB_PREDELAY * sample_rate))
    n = int(round(decay_sec * max(REVERB_BAND_RT) * sample_rate))
    if n <= 0:
        return np.zeros(1)
    t = np.arange(n, dtype=np.float64) / sample_rate
    noise = _noise(n, seed)
    lo_hz, hi_hz = REVERB_BAND_SPLIT
    lp = mixing.biquad_coeffs(mixing.EqBand("lowpass", lo_hz), sample_rate)
    hp = mixing.biquad_coeffs(mixing.EqBand("highpass", hi_hz), sample_rate)
    low = mixing.biquad(mixing.biquad(noise, lp), lp)
    high = mixing.biquad(mixing.biquad(noise, hp), hp)
    mid = noise - low - high
    tail = np.zeros(n)
    for band, k in zip((low, mid, high), REVERB_BAND_RT):
        tail += band * np.exp(-6.907755278982137 * t / (decay_sec * k))
    tail *= np.minimum(1.0, t / 0.030)
    er = np.zeros(n)
    h = ref._hash_u32(np.arange(REVERB_ER_TAPS, dtype=np.int64) + seed * 7)
    for j in range(REVERB_ER_TAPS):
        ts = 0.005 + 0.075 * (j + float(h[j]) / 4294967295.0) / REVERB_ER_TAPS
        i = int(ts * sample_rate)
        if i < n:
            er[i] += (1.0 if j % 2 == 0 else -1.0) * 0.9 * math.exp(-ts / 0.040)
    ir = np.concatenate([np.zeros(pre), er * 3.0 * math.sqrt(np.mean(tail[:4410] ** 2)) + tail])
    return ir / math.sqrt(float(np.sum(ir * ir)))


def fft_convolve(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Full linear convolution (len(x) + len(h) - 1) by overlap-add with
    numpy's real FFT, in blocks so long songs stay within memory."""
    nh = len(h)
    nfft = 1 << max(16, (2 * nh - 1).bit_length())
    step = nfft - nh + 1
    H = np.fft.rfft(h, nfft)
    out = np.zeros(len(x) + nh - 1)
    for s in range(0, len(x), step):
        blk = x[s:s + step]
        y = np.fft.irfft(np.fft.rfft(blk, nfft) * H, nfft)[:len(blk) + nh - 1]
        out[s:s + len(y)] += y
    return out


def reverb_send(chs, level: float, decay_sec: float, sample_rate: int = SAMPLE_RATE,
                consume: bool = False):
    """dry + level * reverb(send) per channel; the result is longer by the
    impulse response (the tail rings out). A stereo mix uses a different
    impulse response per side, so the reverb widens the image.
    consume=True writes the results into the given list (frees the
    inputs early on long songs)."""
    if level <= 0.0 or len(chs[0]) == 0:
        return chs
    hp = mixing.biquad_coeffs(mixing.EqBand("highpass", REVERB_SEND_HP), sample_rate)
    lp = mixing.biquad_coeffs(mixing.EqBand("lowpass", REVERB_SEND_LP), sample_rate)
    out = chs if consume else list(chs)     # filled channel by channel
    n_dry = len(out[0])                     # every channel has the same length
    for i, c in enumerate(out):
        send = mixing.biquad(mixing.biquad(c, hp), lp)
        wet = fft_convolve(send, reverb_ir(decay_sec, REVERB_SEEDS[i % 2], sample_rate))
        del send
        wet *= level                        # dry + level * wet, in place
        wet[:len(c)] += c
        out[i] = wet
        del c, wet
    # trim the tail once every channel is 90 dB under the mix peak
    # (scanned back from the end in blocks, no full-length temporaries)
    peak = max(max(float(o.max()), -float(o.min())) for o in out)
    if peak > 0:
        thr = peak * 10 ** (-90 / 20)
        last = n_dry
        for o in out:
            e = len(o)
            while e > last:
                b = max(last, e - 65536)
                hit = np.nonzero(np.abs(o[b:e]) > thr)[0]
                if len(hit):
                    last = b + int(hit[-1]) + 1
                    break
                e = b
        for i, o in enumerate(out):
            out[i] = o[:last]
    return out


OCTAVE_BLOCK = 1 << 18           # samples per power-spectrum block (about 6 s)


def octave_levels(x: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Energy (dB) of x in the octave bands TILT_BANDS (edges at the
    geometric means). Up to OCTAVE_BLOCK samples: one power spectrum of the
    whole signal. Longer signals: power spectra of OCTAVE_BLOCK-sample
    blocks (last one zero-padded) are summed, because a single FFT of a
    whole song needs about 8x the song's size in temporary memory."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= OCTAVE_BLOCK:
        spec = np.abs(np.fft.rfft(x)) ** 2
        f = np.fft.rfftfreq(len(x), 1.0 / sample_rate)
    else:
        spec = np.zeros(OCTAVE_BLOCK // 2 + 1)
        for s in range(0, len(x), OCTAVE_BLOCK):
            X = np.fft.rfft(x[s:s + OCTAVE_BLOCK], OCTAVE_BLOCK)
            spec += X.real ** 2 + X.imag ** 2
        f = np.fft.rfftfreq(OCTAVE_BLOCK, 1.0 / sample_rate)
    out = []
    for c in TILT_BANDS:
        sel = (f >= c / math.sqrt(2.0)) & (f < c * math.sqrt(2.0))
        out.append(10.0 * math.log10(float(spec[sel].sum()) + 1e-30))
    return np.array(out)


def spectral_slope(x: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """Least-squares slope (dB per octave) of the octave-band levels."""
    lv = octave_levels(x, sample_rate)
    oc = np.log2(np.array(TILT_BANDS) / TILT_PIVOT)
    return float(np.polyfit(oc, lv, 1)[0])


def tilt_fir(slope_db: float, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Linear-phase FIR (TILT_TAPS, odd) whose gain is slope_db per octave
    around TILT_PIVOT, held flat outside 40 Hz - 16 kHz and limited to
    +-TILT_MAX_DB."""
    n = TILT_TAPS
    f = np.fft.rfftfreq(n, 1.0 / sample_rate)
    oc = np.log2(np.clip(f, 40.0, 16000.0) / TILT_PIVOT)
    g = 10.0 ** (np.clip(slope_db * oc, -TILT_MAX_DB, TILT_MAX_DB) / 20.0)
    h = np.fft.irfft(g, n)
    h = np.roll(h, n // 2) * np.hanning(n)
    return h


def tilt_eq(chs, amount: float, sample_rate: int = SAMPLE_RATE, consume: bool = False):
    """Tilts the mix part of the way (amount) toward TILT_TARGET; the
    same filter on every channel, delay removed, length unchanged.
    consume=True writes the results into the given list."""
    if amount <= 0.0 or len(chs[0]) < TILT_TAPS:
        return chs
    mid = chs[0] if len(chs) == 1 else 0.5 * (chs[0] + chs[1])
    if not np.any(mid):
        return chs
    corr = amount * (TILT_TARGET - spectral_slope(mid, sample_rate))
    if abs(corr) < 0.05:
        return chs
    h = tilt_fir(corr, sample_rate)
    d = TILT_TAPS // 2
    out = chs if consume else list(chs)
    for i, c in enumerate(out):
        out[i] = fft_convolve(c, h)[d:d + len(c)]
    return out


def count_clicks(chs, sample_rate: int = SAMPLE_RATE) -> int:
    """Onset-aware click count. A click is a burst of energy above 6 kHz
    in a 1 ms frame that (a) is at least 10x (10 dB) louder than any
    frame of the 20 ms before it, so periodic waveform edges do not count,
    and (b) is gone again 2 to 4 ms later (under 2x what came before), so
    a real onset (a drum hit, a bright note) that keeps sounding does not
    count, and (c) is not at a musical onset: the full-band energy of the
    5 ms after it is under 2x (3 dB over) that of the 20 ms before (a kick
    or a plucked note starts with a short bright attack, which is part of
    the sound). Frames under -70 dBFS energy are ignored."""
    hp = mixing.biquad_coeffs(mixing.EqBand("highpass", 6000.0), sample_rate)
    fl = max(1, int(0.001 * sample_rate))
    total = 0
    for c in chs:
        y = mixing.biquad(mixing.biquad(np.asarray(c, dtype=np.float64), hp), hp)
        nf = len(y) // fl
        if nf < 30:
            continue
        e = (y[:nf * fl] ** 2).reshape(nf, fl).mean(axis=1)
        full = (np.asarray(c, dtype=np.float64)[:nf * fl] ** 2).reshape(nf, fl).mean(axis=1)
        floor = 10.0 ** (-70.0 / 10.0)
        i = 20
        while i < nf - 4:
            prev = max(float(e[i - 20:i].max()), floor)
            onset = float(full[i:i + 5].mean()) > 2.0 * max(float(full[i - 20:i].mean()), floor)
            if (e[i] > 10.0 * prev and float(e[i + 2:i + 5].max()) < 2.0 * prev
                    and not onset):
                total += 1
                i += 5
            else:
                i += 1
    return total


def _end_fade(chs, sample_rate: int = SAMPLE_RATE):
    n = min(len(chs[0]), int(END_FADE_SEC * sample_rate))
    if n <= 1:
        return chs
    ramp = np.linspace(1.0, 0.0, n)
    return [np.concatenate([c[:-n], c[-n:] * ramp]) for c in chs]


LOUDNESS_TOL = 0.2              # LU: re-aim the master until this close
LOUDNESS_TRIES = 8


def _master_to_target(chs, p: Polish, sample_rate: int = SAMPLE_RATE):
    """Consumes chs (the list is emptied, so its arrays can be freed).
    mixing.master_bus aimed at p.loudness_lufs. On very peaky material
    (a drum loop) the limiter eats part of the loudness gain and the
    result lands off the target; the aim is then moved by the miss
    (secant step, or bisection once the target is bracketed and the
    secant step leaves the bracket) up to LOUDNESS_TRIES times. The aim
    never goes above 0 LUFS, and the closest result wins. The master
    front end (master_front) and the limiter detector run once; each try
    runs only master_back."""
    best_aim, best_err, aim = p.loudness_lufs, math.inf, p.loudness_lufs
    prev = None
    lo, hi = -math.inf, math.inf    # aims known to land under / over the target
    m = mixing.master_preset(p.master)
    m.ceiling_db = p.ceiling_db
    # the part of master_bus before the loudness gain (and the limiter's
    # detector on it) does not depend on the aim: run it once
    front = list(mixing.master_front(chs, m, sample_rate, consume=True))
    chs.clear()
    level = mixing.peak_level(front, mixing.limiter_constants(m, sample_rate)["tp"])
    for _ in range(LOUDNESS_TRIES):
        m.loudness_lufs = aim
        out = mixing.master_back(front, m, sample_rate, level=level)
        got = mixing.integrated_lufs(out, sample_rate)
        if got <= mixing.NO_LOUDNESS:
            return out
        err = abs(got - p.loudness_lufs)
        if err < best_err:
            best_err, best_aim = err, aim
        if err <= LOUDNESS_TOL:
            return out
        out = None                  # only the best try's aim is kept, not its audio
        if got < p.loudness_lufs:
            lo = max(lo, aim)
        else:
            hi = min(hi, aim)
        if prev is not None and abs(got - prev[1]) > 1e-6:
            slope = (got - prev[1]) / (aim - prev[0])
            nxt = aim + (p.loudness_lufs - got) / max(slope, 0.1)
        else:
            nxt = aim + (p.loudness_lufs - got)
        prev = (aim, got)
        if math.isfinite(lo) and math.isfinite(hi) and not lo < nxt < hi:
            nxt = 0.5 * (lo + hi)
        aim = min(0.0, nxt)
    # no try within the tolerance: render the closest one again (the
    # result is deterministic, so this costs time instead of memory)
    m.loudness_lufs = best_aim
    return mixing.master_back(front, m, sample_rate, level=level)


def polish(chs, p: Polish, has_master: bool = False, sample_rate: int = SAMPLE_RATE,
           consume: bool = False):
    """The whole stage on float channels (list of 1 or 2 arrays); returns
    float64 channels, still in [-1, 1] (true peak at most p.ceiling_db).
    consume=True empties the given list, so a long song's input arrays
    can be freed as soon as the first step has replaced them."""
    src = chs
    chs = [np.asarray(c, dtype=np.float64) for c in src]
    if consume:
        src.clear()
    del src
    if len(chs[0]) == 0:
        return chs
    if p.stereo and len(chs) == 1:
        chs = [chs[0], chs[0].copy()]
    inputs = {id(c) for c in chs}
    chs = reverb_send(chs, p.reverb, p.reverb_sec, sample_rate, consume=True)
    chs = tilt_eq(chs, p.tilt, sample_rate, consume=True)
    if len(chs) == 2 and p.width != 1.0:
        # mixing.apply_width, in place on arrays made here
        left, right = [c.copy() if id(c) in inputs else c for c in chs]
        side = left - right
        side *= mixing.width_side_gain(p.width)
        left += right
        left *= 0.5                                  # mid
        np.subtract(left, side, out=right)
        left += side
        chs = [left, right]
        del side, left, right
    run_master = p.master != "none" and (p.master_mode == "force" or not has_master)
    if run_master:
        chs = _master_to_target(chs, p, sample_rate)
    else:
        # no master: only keep the reverb from pushing the peak over 0.95
        peak = max(max(float(c.max()), -float(c.min())) for c in chs)
        if peak > 0.95:
            chs = [c * (0.95 / peak) for c in chs]
        # reverb, tilt and width can push a mastered program over the
        # ceiling: trim (a plain gain) back under it, measured with the
        # limiter's inter-sample detector and its margin (block-wise, so
        # a long song needs no 4x oversampled copy)
        if peak > 0:
            tp = float(mixing.peak_level(chs, mixing.tp_kernels()).max())
            tpc = 10.0 ** ((p.ceiling_db - mixing.TP_MARGIN_DB) / 20.0)
            if tp > tpc:
                chs = [c * (tpc / tp) for c in chs]
    return _end_fade(chs, sample_rate)


def quantize(chs, bits: int = 16) -> np.ndarray:
    """Interleaved integer samples: 16-bit with TPDF dither (+-1 LSB,
    hash noise with a fixed seed: deterministic), or 24-bit rounded."""
    x = np.stack(chs, axis=1) if len(chs) > 1 else chs[0][:, None]
    if bits == 24:
        full = 8388607.0
        return np.clip(np.round(x * full), -full - 1, full).astype(np.int32)
    full = 32767.0
    n = x.size
    d = (_noise(n, DITHER_SEED) + _noise(n, DITHER_SEED + 0x1000000)) * 0.5
    y = x * full + d.reshape(x.shape)
    return np.clip(np.round(y), -32768, 32767).astype(np.int16)


def write_wav(path: str, ints: np.ndarray, bits: int, sample_rate: int = SAMPLE_RATE):
    channels = ints.shape[1]
    if bits == 24:
        payload = ints.astype("<i4").reshape(-1).view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    else:
        payload = ints.astype("<i2").tobytes()
    align = channels * bits // 8
    fmt = struct.pack("<HHIIHH", 1, channels, sample_rate, sample_rate * align, align, bits)
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 4 + 8 + len(fmt) + 8 + len(payload)) + b"WAVE")
        f.write(b"fmt " + struct.pack("<I", len(fmt)) + fmt)
        f.write(b"data" + struct.pack("<I", len(payload)) + payload)


def polish_file(path: str, p: Polish, has_master: bool = False,
                out_path: Optional[str] = None):
    """Reads the rendered WAV at path, polishes it, writes out_path
    (default: path, in place). Returns the polished float channels."""
    from audio_io import load_wav
    x, sr = load_wav(path)
    chs = [np.ascontiguousarray(x[:, i], dtype=np.float64) for i in range(x.shape[1])]
    del x
    out = polish(chs, p, has_master, sr, consume=True)
    write_wav(out_path or path, quantize(out, p.bits), p.bits, sr)
    return out
