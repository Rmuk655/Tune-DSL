"""Tempo half/double choice (tp._half_time) and the mono detector's onset
refinement (tp._envelope_attack)."""
import os
import re
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import numpy as np
import pytest

import reference
import transcribe_poly as tp
from parser import parse
from semantic import analyze

SR = tp.ANALYSIS_SR
FPS = tp.ONSET_FPS


def _pulse_env(bpm, beats, levels, sub=None, sub_level=0.0, sec=24.0):
    """Onset envelope with an impulse per beat; levels cycles over the
    beats (e.g. (1.0, 0.5) for strong-weak). sub: also an impulse
    halfway between beats at sub_level."""
    env = np.zeros(int(FPS * sec))
    period = 60.0 / bpm * FPS
    for k, t in enumerate(np.arange(0, len(env) - 1, period)[:beats]):
        env[int(round(t))] = levels[k % len(levels)]
        if sub:
            m = int(round(t + period / 2))
            if m < len(env):
                env[m] = sub_level
    return env


def test_unsubdivided_pulse_with_weak_alternate_beats_is_halved():
    # 120 bpm pulse, nothing between the beats, every other beat weaker
    # and some of them left out: the 120 pulse is the eighth-note level of
    # a 60 bpm beat (quarter notes at 60 cover the next 120 beat)
    env = _pulse_env(120, 200, (1.0, 0.7, 1.0, 0.0))
    assert abs(tp._half_time(env, 120.0) / 60.0 - 1) < 0.01
    est = tp.estimate_tempo(env, FPS)
    assert abs(est / 60.0 - 1) <= 0.02, est


def test_accented_pulse_with_every_beat_played_is_not_halved():
    # 120 bpm quarters accented on 1 and 3, every beat played: weak
    # alternate beats alone are not the off-beats of a slower pulse
    env = _pulse_env(120, 200, (1.0, 0.5))
    assert tp._half_time(env, 120.0) == 120.0
    est = tp.estimate_tempo(env, FPS)
    assert abs(est / 120.0 - 1) <= 0.02, est


def test_gap_check_switch(monkeypatch):
    env = _pulse_env(120, 200, (1.0, 0.5))
    monkeypatch.setattr(tp, "HALF_GAP_CHECK", False)
    assert abs(tp._half_time(env, 120.0) / 60.0 - 1) < 0.01


def test_even_pulse_is_not_halved():
    # every beat equally strong: the half-speed pulse's off-beats are as
    # strong as its beats, so 120 is the beat
    env = _pulse_env(120, 200, (1.0,))
    assert tp._half_time(env, 120.0) == 120.0


def test_subdivided_pulse_is_not_halved():
    # eighths between the beats: the 120 pulse is subdivided, keep it
    env = _pulse_env(120, 200, (1.0, 0.5), sub=True, sub_level=0.4)
    assert tp._half_time(env, 120.0) == 120.0


def test_half_below_the_range_is_not_taken():
    env = _pulse_env(100, 200, (1.0, 0.5))
    assert tp._half_time(env, 100.0) == 100.0     # 50 bpm is out of range


def _riff_audio(bpm):
    with open(os.path.join(ROOT, "examples", "eval", "g6_riff_tempos.tune")) as f:
        src = f.read()
    src = re.sub(r"^tempo\s+[0-9.]+\s*$", f"tempo {bpm}", src, count=1, flags=re.M)
    y = np.asarray(reference.render_tracks(analyze(parse(src)), sample_rate=SR), dtype=np.float32)
    return y.mean(axis=1) if y.ndim == 2 else y


@pytest.mark.parametrize("bpm", [60, 128])
def test_riff_tempo_is_not_an_octave_off(bpm):
    # the same riff of eighths and quarters: at 60 the prior alone picks
    # 120; at 128 the half (64) must not be taken
    env, _low = tp.onset_envelope(_riff_audio(bpm))
    est = tp.estimate_tempo(env, FPS)
    assert abs(est / bpm - 1) <= 0.02, (bpm, est)


_ACCENTED_120 = """tempo 120
time 4/4
instrument lead = square program 28 gain 0.8
instrument bass = saw program 34
pattern mel {{ repeat 8 {{
  note E4 : 1
  note G4 : 1 @ {w}
  note A4 : 1
  note G4 : 1 @ {w}
}} }}
pattern low {{ repeat 16 {{ note E2 : 2 }} }}
play lead mel
{bass}
"""


@pytest.mark.parametrize("w,bass", [(0.3, False), (0.5, True), (0.7, True)])
def test_accented_quarters_at_120_are_not_halved(w, bass):
    # quarters on every beat, accents on 1 and 3 (soft 2 and 4, and a bass
    # note on 1 and 3): a real 120 bpm piece, read as 60 before the gap check
    src = _ACCENTED_120.format(w=w, bass="play bass low" if bass else "")
    y = np.asarray(reference.render_tracks(analyze(parse(src)), sample_rate=SR), dtype=np.float32)
    y = y.mean(axis=1) if y.ndim == 2 else y
    env, _low = tp.onset_envelope(y)
    est = tp.estimate_tempo(env, FPS)
    assert abs(est / 120 - 1) <= 0.02, (w, bass, est)


def test_envelope_attack_moves_a_late_onset_back_to_the_envelope_peak():
    env = np.zeros(400)
    env[100] = 2.0                         # attack at frame 100
    late = 100 / FPS + 0.03                # segment start 30 ms late
    assert abs(tp._envelope_attack(env, late) - 100 / FPS) < 1e-9


def test_envelope_attack_never_moves_forward_or_far():
    env = np.zeros(400)
    env[103] = 2.0                         # peak just after the onset
    on = 101 / FPS
    assert tp._envelope_attack(env, on) == on
    env = np.zeros(400)
    env[90] = 2.0                          # peak ~70 ms before: out of reach
    on = 96 / FPS
    assert tp._envelope_attack(env, on) == on
    env = np.zeros(400)
    env[88:100] = np.linspace(3.0, 1.0, 12)  # window opens on a falling slope
    on = 99 / FPS
    assert tp._envelope_attack(env, on) == on


def _soft_attack_line(attack=0.06, bpm=90, n=24):
    """Sine notes with a slow linear attack, a new pitch every beat."""
    period = 60.0 / bpm
    y = np.zeros(int(SR * (n * period + 1)))
    starts = []
    for k in range(n):
        f = 440.0 * 2 ** (((k * 5) % 12) / 12)
        a = int(round((0.5 + k * period) * SR))
        m = int(period * 0.95 * SR)
        t = np.arange(m) / SR
        envl = np.minimum(1.0, t / attack) * np.exp(-t * 1.5)
        y[a:a + m] += 0.5 * envl * np.sin(2 * np.pi * f * t)
        starts.append(a / SR)
    return y.astype(np.float32), np.array(starts)


def _median_lag(notes, starts):
    lags = [min((n.onset - s for n in notes), key=abs) for s in starts[1:]]
    return float(np.median(lags))


def test_mono_onsets_of_soft_attacks_are_not_late(monkeypatch):
    y, starts = _soft_attack_line()
    refined = _median_lag(tp.detect_mono(y, SR), starts)
    monkeypatch.setattr(tp, "MONO_ONSET_REFINE", False)
    coarse = _median_lag(tp.detect_mono(y, SR), starts)
    assert abs(refined) < abs(coarse)
    assert abs(refined) <= 0.025, (refined, coarse)
