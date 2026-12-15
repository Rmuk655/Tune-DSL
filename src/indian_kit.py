"""
Tune DSL -- Indian percussion kit pieces (tabla and mridangam).

Stroke recipes shared by every backend: reference.kit_voice synthesizes
them with numpy, codegen.py and codegen_mlir.py emit the same arithmetic
in C++ and MLIR, and semantic.py validates the names. No numpy here, so
the code generators can import it on their own.
"""

# Indian percussion pieces: tabla strokes (dayan = small treble drum, bayan
# = bass drum) and mridangam strokes (right head, left head). A stroke is a
# recipe on two head frequencies: the treble head rings at the kit's tune
# (default C#4) and the bass head at 0.4 times it (about A2 by default).
#   (length sec,
#    partials: ((head, ratio, amp, decay sec), ...)  damped sines at head * ratio,
#    glide: (start ratio, end ratio, sweep sec, amp, decay sec) or None,
#           a bass-head sine whose pitch glides start -> end (the bayan "wah"),
#    noise: (amp, decay sec, highpass Hz or 0[, lowpass Hz or 0]) or None,
#           the attack transient: seeded noise, one-pole highpassed and
#           lowpassed into the band where the recorded strokes' attack sits)
# Treble-head ratios follow the near-harmonic modes of a loaded membrane
# (the syahi makes the tabla dayan's modes close to 1:2:3:4), detuned by
# a few cents so the ring is not a pure organ tone.
INDIAN_KIT = {
    # tabla strokes (round 9): modes, decays, attack band and level measured
    # on the recorded takes (tabla_samples). The high "d" partials (4.5-12.6 x T)
    # are the attack: recorded 0-30 ms spectral peaks, fast decay, gain fitted
    # so the first 10 ms put the recorded share of energy above 2 kHz. A short
    # ("b", 1.0, amp, 0.06) partial is the low thump that sets the crest.
    # tabla, dayan (treble) strokes
    # na (round 11): the recorded ring falls 20 dB in 0.73 s, not the rim
    # mode's 0.26 s: a quiet 6.2 s bass-head mode at 0.39 T and the 1.345/
    # 3.376 T modes carry the tail, the attack partials die in 44 ms (the
    # recordings' 500-1000 Hz share of the first 250 ms is 78 %); round 12
    # moved tail energy from the bass mode to the 1.345 T mode, so the
    # 200-400 ms window has 12 % below 200 Hz (was 41 %, recordings 5 %)
    # and the 2 T mode stays the spectral peak
    "na":    (1.8, (("d", 2.0, 1.0, 0.79), ("d", 3.376, 0.086, 1.85),
              ("d", 1.345, 0.08, 1.81), ("d", 0.77, 0.083, 0.75), ("b", 1.0, 0.455, 0.06),
              ("d", 4.75, 0.617, 0.044), ("d", 6.22, 0.725, 0.044), ("d", 6.84, 0.661, 0.044),
              ("d", 7.36, 1.447, 0.044), ("d", 8.34, 0.852, 0.044), ("d", 9.22, 0.583, 0.044),
              ("b", 0.975, 0.05, 6.2)),
             None, (0.203, 0.01, 1000.0, 4000.0)),
    # tin (round 12): 2.643 T louder and shorter, 3.575 T louder and longer,
    # for the recordings' 500-1000 Hz share at 30-100 and 200-400 ms
    "tin":   (1.8, (("d", 1.0, 1.0, 1.83), ("d", 1.783, 0.79, 1.3), ("d", 2.643, 0.5, 0.6),
              ("d", 3.575, 0.15, 2.0), ("d", 9.56, 0.396, 0.32), ("d", 8.88, 0.225, 0.32),
              ("d", 11.89, 0.142, 0.32), ("d", 10.22, 0.128, 0.32),
              ("d", 11.17, 0.114, 0.32), ("d", 12.6, 0.114, 0.32)),
             None, (0.1, 0.01, 1000.0, 4000.0)),
    # tun (round 12): attack partials decay in 70 ms (the recordings keep
    # 0.5 % above 1 kHz at 30-100 ms), louder to keep the first 10 ms share
    "tun":   (3.0, (("d", 1.0, 1.0, 3.0), ("d", 1.783, 0.08, 1.5), ("d", 0.533, 0.06, 2.0),
              ("b", 1.0, 2.6, 0.06), ("d", 10.65, 0.696, 0.07), ("d", 4.48, 0.606, 0.07),
              ("d", 7.07, 0.415, 0.07), ("d", 8.17, 0.41, 0.07), ("d", 10.06, 0.4, 0.07),
              ("d", 8.89, 0.386, 0.07)),
             None, (0.1, 0.01, 1000.0, 4000.0)),
    # tabla, bayan (bass) strokes; the bayan pitch bends down (ge 97 -> 90 Hz)
    "ge":    (3.0, (("d", 0.907, 0.1, 1.7), ("d", 1.0, 0.1, 1.7), ("d", 0.645, 0.056, 2.5),
              ("d", 8.34, 0.12, 0.33), ("d", 7.13, 0.103, 0.33), ("d", 9.26, 0.087, 0.33),
              ("d", 7.5, 0.082, 0.33), ("d", 4.69, 0.067, 0.33), ("d", 5.47, 0.066, 0.33)),
             (0.877, 0.81, 0.12, 1.0, 3.1), (0.1, 0.01, 1000.0, 4000.0)),
    # ka (round 11): the slap's 500-1000 Hz body (1.55/1.76/2.52 T, the
    # recordings' 30-150 ms peaks) plus a 1.2 s ring at 2.52 T (the 0.2-
    # 0.4 s window keeps 18 % there), quieter low modes, a 12 ms attack;
    # no thump, so the peak-to-RMS crest is the recordings' 24.9 dB
    "ka":    (0.6, (("b", 1.2375, 1.0, 0.7), ("d", 0.4, 0.0416, 0.7), ("d", 0.62, 0.0371, 0.7),
              ("d", 0.7, 0.0297, 0.7), ("d", 0.58, 0.0267, 0.7),
              ("d", 1.55, 1.361, 0.121), ("d", 1.76, 1.361, 0.121), ("d", 2.52, 1.361, 0.121),
              ("d", 2.52, 0.17, 1.195),
              ("d", 10.59, 2.183, 0.0125), ("d", 8.3, 2.108, 0.0125), ("d", 6.85, 1.858, 0.0125),
              ("d", 9.84, 1.638, 0.0125), ("d", 8.74, 1.6, 0.0125), ("d", 5.62, 1.459, 0.0125)),
             None, (0.323, 0.03, 500.0, 1200.0)),
    # tabla, both hands
    # dha (round 12): 2.676 T at half the amp with a 1.25 s ring, so the
    # 500-1000 Hz share starts lower and falls less from 30-100 to
    # 200-400 ms (recordings 36 / 32 / 18 %) and the 2 T mode stays the
    # spectral peak; dhin: glide louder and 1.5 s, attack x1.25, for the
    # recordings' 6 / 6 / 16 % at 200-500 Hz
    "dha":   (3.0, (("d", 2.0, 1.0, 0.91), ("d", 2.676, 0.3, 1.25), ("d", 0.5, 0.22, 1.0),
              ("d", 0.76, 0.13, 1.6), ("d", 1.02, 0.18, 1.0), ("d", 4.79, 0.162, 0.25),
              ("d", 6.24, 0.087, 0.25), ("d", 8.18, 0.407, 0.25), ("d", 6.79, 0.06, 0.25),
              ("d", 5.25, 0.049, 0.25), ("d", 7.37, 0.272, 0.25)),
             (0.667, 0.622, 0.12, 0.67, 3.1), (0.1, 0.01, 1000.0, 4000.0)),
    "dhin":  (2.5, (("d", 1.0, 0.32, 2.5), ("d", 0.72, 0.063, 1.15), ("d", 4.5, 0.071, 0.24),
              ("d", 5.39, 0.025, 0.24), ("d", 10.74, 0.285, 0.24), ("d", 9.04, 0.281, 0.24),
              ("d", 9.85, 0.249, 0.24), ("d", 5.05, 0.02, 0.24)),
             (0.956, 0.893, 0.12, 1.25, 1.5), (0.1, 0.01, 1000.0, 4000.0)),
    # mridangam, left (bass) head
    "tha":   (0.2, (("b", 1.0, 1.0, 0.12), ("b", 1.6, 0.3, 0.06)), None, (0.3, 0.015, 0.0)),
    "thom":  (0.7, (), (1.1, 1.0, 0.05, 1.0, 0.6), (0.1, 0.015, 0.0)),
    # mridangam, right (treble) head
    "nam":   (0.7, (("d", 1.0, 0.8, 0.6), ("d", 2.0, 0.7, 0.4), ("d", 3.01, 0.45, 0.25),
                    ("d", 4.02, 0.3, 0.15)), None, (0.3, 0.01, 2500.0)),
    "dheem": (1.0, (("d", 1.0, 1.0, 0.9), ("d", 2.01, 0.35, 0.5), ("d", 3.01, 0.12, 0.3)),
              None, (0.12, 0.01, 2000.0)),
    "chapu": (0.7, (("d", 1.0, 0.25, 0.6), ("d", 2.0, 0.5, 0.6), ("d", 3.0, 1.0, 0.5),
                    ("d", 4.0, 0.6, 0.35)), None, (0.2, 0.008, 4000.0)),
}
KIT_DEFAULT_TUNE_HZ = 440.0 * (2.0 ** ((61 - 69) / 12.0))   # C#4 (pitch.midi_to_freq(61))
BASS_HEAD_RATIO = 0.4
NYQUIST_HZ = 22050.0   # every backend renders the kit at 44100 Hz


def kit_recipe(name: str, tune_hz=None):
    """INDIAN_KIT[name] with absolute frequencies for the given tune (None
    = KIT_DEFAULT_TUNE_HZ): (length, ((freq, amp, decay), ...),
    (f_start, f_end, sweep_sec, amp, decay) or None,
    (amp, decay, highpass Hz, lowpass Hz) or None; a 3-field noise gets
    lowpass 0 = none).
    Every backend builds its voice from this one function, so the
    frequency constants are the same Python floats everywhere."""
    length, partials, glide, noise = INDIAN_KIT[name]
    treble = KIT_DEFAULT_TUNE_HZ if tune_hz is None else float(tune_hz)
    bass = treble * BASS_HEAD_RATIO
    parts = tuple(((treble if head == "d" else bass) * ratio, amp, dec)
                  for head, ratio, amp, dec in partials)
    # a high tune lifts the attack partials (up to 12.6 x tune) past Nyquist,
    # where they would fold back as inharmonic tones: leave those out
    parts = tuple(p for p in parts if p[0] < NYQUIST_HZ)
    if glide is not None:
        r0, r1, sweep_sec, amp, dec = glide
        glide = (bass * r0, bass * r1, sweep_sec, amp, dec)
    if noise is not None and len(noise) == 3:
        noise = tuple(noise) + (0.0,)               # no lowpass
    return length, parts, glide, noise


def kit_seed(name: str) -> int:
    """Noise seed of a kit piece (derived from its name)."""
    return sum(ord(c) for c in name) * 1000003
