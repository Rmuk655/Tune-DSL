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
#    noise: (amp, decay sec, highpass Hz or 0) or None, the attack transient)
# Treble-head ratios follow the near-harmonic modes of a loaded membrane
# (the syahi makes the tabla dayan's modes close to 1:2:3:4), detuned by
# a few cents so the ring is not a pure organ tone.
INDIAN_KIT = {
    # tabla, dayan (treble) strokes
    "na":    (0.6, (("d", 1.0, 0.6, 0.5), ("d", 2.01, 0.9, 0.35), ("d", 3.02, 0.5, 0.22),
                    ("d", 4.05, 0.35, 0.15)), None, (0.35, 0.012, 3000.0)),
    "tin":   (0.9, (("d", 1.0, 1.0, 0.8), ("d", 2.01, 0.4, 0.45), ("d", 3.02, 0.15, 0.25)),
              None, (0.15, 0.01, 2000.0)),
    "tun":   (1.1, (("d", 1.0, 1.0, 1.0), ("d", 2.01, 0.2, 0.4)), None, (0.1, 0.01, 2000.0)),
    # tabla, bayan (bass) strokes
    "ge":    (0.8, (), (0.85, 1.2, 0.09, 1.0, 0.7), (0.1, 0.02, 0.0)),
    "ka":    (0.08, (("b", 1.0, 0.5, 0.04),), None, (1.0, 0.05, 300.0)),
    # tabla, both hands
    "dha":   (0.8, (("d", 1.0, 0.6, 0.5), ("d", 2.01, 0.9, 0.35), ("d", 3.02, 0.5, 0.22),
                    ("d", 4.05, 0.35, 0.15)), (0.85, 1.2, 0.09, 0.8, 0.7),
              (0.35, 0.012, 3000.0)),
    "dhin":  (0.9, (("d", 1.0, 1.0, 0.8), ("d", 2.01, 0.4, 0.45), ("d", 3.02, 0.15, 0.25)),
              (0.85, 1.2, 0.09, 0.8, 0.7), (0.15, 0.01, 2000.0)),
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


def kit_recipe(name: str, tune_hz=None):
    """INDIAN_KIT[name] with absolute frequencies for the given tune (None
    = KIT_DEFAULT_TUNE_HZ): (length, ((freq, amp, decay), ...),
    (f_start, f_end, sweep_sec, amp, decay) or None, noise or None).
    Every backend builds its voice from this one function, so the
    frequency constants are the same Python floats everywhere."""
    length, partials, glide, noise = INDIAN_KIT[name]
    treble = KIT_DEFAULT_TUNE_HZ if tune_hz is None else float(tune_hz)
    bass = treble * BASS_HEAD_RATIO
    parts = tuple(((treble if head == "d" else bass) * ratio, amp, dec)
                  for head, ratio, amp, dec in partials)
    if glide is not None:
        r0, r1, sweep_sec, amp, dec = glide
        glide = (bass * r0, bass * r1, sweep_sec, amp, dec)
    return length, parts, glide, noise


def kit_seed(name: str) -> int:
    """Noise seed of a kit piece (derived from its name)."""
    return sum(ord(c) for c in name) * 1000003
