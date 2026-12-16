"""
Tune DSL — C++ code generator.

Takes a SemanticResult and emits a self-contained .cpp file that:
  - holds the note events as a static const array (beats already converted
    to seconds here in Python -- the C++ side does zero music-theory logic,
    only numeric sample synthesis)
  - fills a sample buffer with a tight, vectorizable per-note loop
  - normalizes and writes a 16-bit PCM WAV file

Every program goes through one renderer, a port of reference.render_tracks
(shared buffer or per-track stems, slide, envelope, drum kit, pan law,
per-instrument and master effects, FFT reverb).

The math here is intentionally identical to reference.py so the two
outputs can be numerically diffed (see tests/test_codegen_diff.py).
"""

import math

from indian_kit import INDIAN_KIT, kit_recipe, kit_seed
import mixing
import reference as ref
from semantic import SemanticResult, beat_to_sec, has_pitch_mod

WAVEFORM_ID = {"sine": 0, "square": 1, "saw": 2, "triangle": 3, "pulse": 4, "noise": 5,
               # timbres (reference.timbre_sample)
               "supersaw": 9, "warmpad": 10, "subbass": 11, "epiano": 12,
               # harmonic stacks (reference.HARMONIC_TIMBRES)
               "flute": 13, "bowed": 14}
# band-limited (polyBLEP) variants, used when result.bandlimit (reference.blep_params);
# the supersaw keeps its id and runs polyBLEP when dt > 0
BL_WAVEFORM_ID = {"saw": 6, "square": 7, "pulse": 8, "supersaw": 9}


class CppBackendError(Exception):
    pass


def _beats_to_seconds(beats: float, tempo_bpm: float) -> float:
    return beats * (60.0 / tempo_bpm)


# -- helpers shared with codegen_mlir.py --
#
# Tempo map, time signatures, ties, tuplets, `use`, transpose, play
# scheduling and sections/song are all resolved by the semantic stage into
# SemanticResult.tracks, so the backends get them for free: they read each
# event's start_sec/dur_sec (rounded to samples HERE in Python, ARCH-001)
# and fold the instrument gain into the amplitude. Both compiled backends
# also render slide, envelope, the drum kit, stereo pan, per-instrument
# effects and reverb (see generate_cpp below and codegen_mlir.py).
# check_unsupported_features is no longer called by either backend; it is
# kept for any future backend that lacks a feature (ARCH-011).

def backend_events(result) -> list:
    """Every track's events, in the order reference.render_tracks sums them."""
    return [ev for track in result.tracks for ev in track.events]


def check_unsupported_features(result, backend: str, error_cls):
    infos = result.instrument_info
    used = [infos[t.instrument] for t in result.tracks if t.instrument in infos]
    checks = (
        ("kit", any(i.is_drums for i in used)
         or any(getattr(ev, "drum", None) for ev in backend_events(result))),
        ("pan", result.stereo or any(i.pan != 0 for i in infos.values())),
        ("track_effects", any(i.effects for i in infos.values())
         or any(getattr(t, "effects", None) for t in result.tracks)),
        ("reverb", any(name == "reverb" for name, _ in (result.effects or []))),
    )
    for feature, used_here in checks:
        if used_here:
            line = result.feature_lines.get(feature, 0)
            where = f" (line {line})" if line else ""
            raise error_cls(f"'{feature}' is not supported by the {backend} backend{where}; "
                            "use --backend python")


def event_sample_range(ev, result, sample_rate: int):
    """(start_sample, n_samples), rounded exactly as reference.py does."""
    start_sec = getattr(ev, "start_sec", None)
    dur_sec = getattr(ev, "dur_sec", None)
    if start_sec is None or dur_sec is None:
        start_sec = _beats_to_seconds(ev.start_beat, result.tempo_bpm)
        dur_sec = _beats_to_seconds(ev.duration_beats, result.tempo_bpm)
    return int(round(start_sec * sample_rate)), int(round(dur_sec * sample_rate))


def event_amplitude(ev, result) -> float:
    """velocity * instrument gain (x * 1.0 is skipped, so gain-free
    programs keep their bits), as reference.py applies it."""
    vel = getattr(ev, "velocity", 1.0)
    info = result.instrument_info.get(getattr(ev, "instrument", None))
    gain = info.gain if info is not None else 1.0
    return vel * gain if gain != 1.0 else vel


def total_sample_count(result, events, sample_rate: int) -> int:
    """Buffer length, computed the same way as reference.render_tracks."""
    if not events:
        return 1
    total_beats = max(ev.start_beat + ev.duration_beats for ev in events)
    return int(math.ceil(beat_to_sec(result, total_beats) * sample_rate)) + 1


# -- C++ renderer (every program): slide, envelope, kit, pan/stereo, effects, reverb --
#
# A port of reference.render_tracks: per-track stems (synth at
# velocity*gain, then the instrument's own effects), the equal-power pan
# law, the sum, the master effects per channel, peak normalize to 0.95,
# float32, int16 by truncation, mono or stereo WAV. Every rounding
# decision (start/length samples, envelope lengths, delay and reverb
# lengths, pan gains, kit lengths and seeds) is made here in Python with
# the reference's own expressions, so the C++ side only does arithmetic.

FULL_EFFECT_ID = {"lowpass": 0, "delay": 1, "highpass": 2, "distortion": 3,
                  "tremolo": 4, "reverb": 5}

# Kit pieces: (natural length in seconds, synthesis kind, p0, p1), kinds as
# in the C++ kit_voice(): 0 kick, 1 snare, 2 rim, 3 clap, 4 filtered noise
# (p0 = highpass cutoff), 5 tom (p0 -> p1 Hz sweep), 6 cymbal (p0 = noise
# amount), 7 tambourine, 8 cowbell, 9 tabla/mridangam stroke. Lengths
# match reference.kit_voice.
KIT_PIECES = {
    "kick": (0.35, 0, 0.0, 0.0), "snare": (0.18, 1, 0.0, 0.0), "rim": (0.04, 2, 0.0, 0.0),
    "clap": (0.2, 3, 0.0, 0.0), "hihat": (0.05, 4, 7000.0, 0.0),
    "pedalhat": (0.08, 4, 7000.0, 0.0), "openhat": (0.35, 4, 7000.0, 0.0),
    "shaker": (0.12, 4, 5000.0, 0.0), "lowtom": (0.4, 5, 110.0, 80.0),
    "midtom": (0.35, 5, 150.0, 110.0), "hitom": (0.3, 5, 200.0, 150.0),
    "crash": (1.2, 6, 0.8, 0.0), "ride": (1.2, 6, 0.35, 0.0),
    "tambourine": (0.25, 7, 0.0, 0.0), "cowbell": (0.3, 8, 0.0, 0.0),
}
# Kind 9: the Indian pieces (reference.INDIAN_KIT), built from
# reference.kit_recipe: damped partials (Part rows), a glide, a noise burst.
KIT_PIECES.update({name: (spec[0], 9, 0.0, 0.0) for name, spec in INDIAN_KIT.items()})


def kit_voice_key(ev):
    """(piece, tune Hz or None): one synthesized voice per key."""
    drum = ev.drum
    return (drum, getattr(ev, "drum_tune", None) if drum in INDIAN_KIT else None)


def _info_of(result, name):
    return result.instrument_info.get(name)


def _per_track(result) -> bool:
    """reference.render_tracks' choice between the shared-buffer path and
    per-track stems."""
    if result.stereo or any(getattr(t, "effects", None) for t in result.tracks):
        return True
    for name in {t.instrument for t in result.tracks}:
        info = _info_of(result, name)
        if info is not None and (info.effects or info.is_drums
                                 or mixing.has_track_mixing(info)):
            return True
    return mixing.has_bus_or_automation(result)


def bus_return_gains(stereo):
    """reference.bus_return_gains, same expression."""
    import numpy as np
    if not stereo:
        return 1.0, 0.0
    angle = (0.0 + 1.0) * np.pi / 4.0
    return float(np.cos(angle)), float(np.sin(angle))


def _auto_rows(pieces):
    return [f"    {{ {s0}, {s1}, {kind}, {float(a)!r}, {float(b)!r} }},"
            for s0, s1, kind, a, b in pieces]


def _effect_rows(effects, sample_rate, bus=False):
    rows = []
    for name, args in effects or []:
        a0 = float(args[0]) if len(args) > 0 else 0.0
        a1 = float(args[1]) if len(args) > 1 else 0.0
        n = 0
        if name in ("delay", "reverb"):
            n = int(round(args[0] * sample_rate))
        fid = 6 if bus and name == "delay" else FULL_EFFECT_ID[name]
        rows.append(f"    {{ {fid}, {a0!r}, {a1!r}, {n} }},")
    return rows


def _mod_row(ev, n, sample_rate, slide_from, mods):
    """Appends the Mod row (and its bend points) of a note whose pitch
    moves; returns its index. Constants are computed here with the same
    Python float ops reference.mod_phase uses."""
    from semantic import bend_segments
    pts = mods["pts"]
    pt_lo = len(pts)
    y0 = 0.0
    if ev.bend is not None:
        segs = bend_segments(ev.bend)
        y0 = segs[0][1]
        for x, y, slope in segs:
            pts.append(f"    {{ {float(x)!r}, {float(y)!r}, {float(slope)!r} }},")
    if ev.vibrato is not None:
        rate, depth, delay = ev.vibrato
        vib, w = 1, 2.0 * math.pi * rate
    else:
        vib, w, depth, delay = 0, 0.0, 0.0, 0.0
    f = float(ev.freq_hz)
    if slide_from is not None:
        slide, f1, df = 1, float(slide_from), f - float(slide_from)
    else:
        slide, f1, df = 0, 0.0, 0.0
    T = n / sample_rate
    mods["rows"].append(f"    {{ {f!r}, {f1!r}, {df!r}, {T!r}, {w!r}, {float(depth)!r}, "
                        f"{float(delay)!r}, {float(y0)!r}, {slide}, {vib}, {pt_lo}, {len(pts)} }},")
    return len(mods["rows"]) - 1


def _event_row(ev, gain, kit_index, result, sample_rate, mods):
    """One C++ Ev initializer, or None for a rest / empty note. gain is
    the lookup reference._mix_events does for this path."""
    drum = getattr(ev, "drum", None)
    if drum is not None:
        start, _ = event_sample_range(ev, result, sample_rate)
        amp = ev.velocity * gain
        idx = kit_index.setdefault(kit_voice_key(ev), len(kit_index))
        return f"    {{ 0.0, 0.0, 1.0, {start}, 0, 0, 0, {amp!r}, 0, 0, {idx}, -1, 0.0, 0.0 }},"
    if ev.freq_hz is None:
        return None
    start, n = event_sample_range(ev, result, sample_rate)
    if n <= 0:
        return None
    default_fade = int(0.005 * sample_rate)
    attack_sec = getattr(ev, "attack_sec", None)
    release_sec = getattr(ev, "release_sec", None)
    attack = int(round(attack_sec * sample_rate)) if attack_sec is not None else default_fade
    release = int(round(release_sec * sample_rate)) if release_sec is not None else default_fade
    attack, release = min(attack, n // 2), min(release, n // 2)
    velocity = getattr(ev, "velocity", 1.0)
    amp = velocity * gain if gain != 1.0 else velocity
    slide_from = getattr(ev, "slide_from_freq", None)
    if slide_from is not None:
        f0, two_t, slide = float(slide_from), 2.0 * (n / sample_rate), 1
    else:
        f0, two_t, slide = 0.0, 1.0, 0
    wid = WAVEFORM_ID[ev.waveform]
    blep = ref.blep_params(ev, getattr(result, "bandlimit", False), sample_rate)
    dt, idt = blep if blep is not None else (0.0, 0.0)
    if blep is not None:
        wid = BL_WAVEFORM_ID[ev.waveform]
    mod = -1
    if has_pitch_mod(ev):
        mod = _mod_row(ev, n, sample_rate, slide_from, mods)
    return (f"    {{ {float(ev.freq_hz)!r}, {f0!r}, {two_t!r}, {start}, {n}, {attack}, "
            f"{release}, {amp!r}, {wid}, {slide}, -1, {mod}, {dt!r}, {idt!r} }},")


def _bq_row(coeffs):
    return "    { " + ", ".join(repr(float(v)) for v in coeffs) + " },"


COMP_FIELDS = ("thr", "nslope", "knee", "half_knee", "two_knee", "lin_lo",
               "att", "oma", "rel", "omr", "makeup", "maxgr")


def _comp_row(comp, sample_rate):
    k = mixing.comp_constants(comp, sample_rate)
    return "    { " + ", ".join(repr(float(k[f])) for f in COMP_FIELDS) + " },"


def mixing_tables(result, sample_rate, event_rows, add_event, auto=None, sends=None,
                  extra=None):
    """The mixing stage as tables shared by the compiled backends.
    Returns (per-instrument rows, bq_rows, comp_rows, key ranges, master):
    per instrument name (bq_lo, bq_hi, comp, duck, key, vol_lo, vol_hi,
    snd_lo, snd_hi); keys are (ev_lo, ev_hi) ranges of extra event rows
    (added via add_event) that rebuild each duck's key; master is a dict
    or None. auto collects the volume automation pieces
    (mixing.automation_pieces) of every instrument, then the master's
    (extra["mv"] = (lo, hi)); sends collects (bus, gain, pre)."""
    auto = [] if auto is None else auto
    sends = [] if sends is None else sends
    bq_rows, comp_rows, keys, key_index, per_inst = [], [], [], {}, {}
    for name in dict.fromkeys(t.instrument for t in result.tracks):
        info = _info_of(result, name)
        if info is None or not mixing.has_track_mixing(info):
            continue
        bq_lo = len(bq_rows)
        bq_rows += [_bq_row(mixing.biquad_coeffs(b, sample_rate)) for b in info.eq]
        comp = duck = key = -1
        if info.compressor is not None:
            comp = len(comp_rows)
            comp_rows.append(_comp_row(info.compressor, sample_rate))
        if info.duck is not None:
            duck = len(comp_rows)
            comp_rows.append(_comp_row(info.duck, sample_rate))
            kid = (info.duck.key, info.duck.key_pieces)
            if kid not in key_index:
                kinfo = _info_of(result, info.duck.key)
                kgain = kinfo.gain if kinfo is not None else 1.0
                lo = len(event_rows)
                for ev in mixing.key_events(result, info.duck):
                    g = kgain if getattr(ev, "instrument", None) == info.duck.key else 1.0
                    add_event(ev, g)
                key_index[kid] = len(keys)
                keys.append((lo, len(event_rows)))
            key = key_index[kid]
        vol_lo = len(auto)
        if getattr(info, "volume", None):
            auto += mixing.automation_pieces(info.volume, sample_rate)
        snd_lo = len(sends)
        sends += list(getattr(info, "sends", None) or [])
        per_inst[name] = (bq_lo, len(bq_rows), comp, duck, key, vol_lo, len(auto),
                          snd_lo, len(sends))
    mv_lo = len(auto)
    if getattr(result, "master_volume", None):
        auto += mixing.automation_pieces(result.master_volume, sample_rate)
    mv_hi = len(auto)
    master = None
    m = getattr(result, "master", None)
    if m is not None:
        mbq_lo = len(bq_rows)
        bq_rows += [_bq_row(mixing.biquad_coeffs(b, sample_rate)) for b in m.eq]
        mbq_hi = len(bq_rows)
        kw_lo = len(bq_rows)
        bq_rows += [_bq_row(c) for c in mixing.kweight_coeffs(sample_rate)]
        mcomp = -1
        if m.compressor is not None:
            mcomp = len(comp_rows)
            comp_rows.append(_comp_row(m.compressor, sample_rate))
        mb_bq = mb_comp = -1
        if m.multiband is not None:
            lp1, hp1, _ = mixing.crossover_coeffs(m.multiband.lo_hz, sample_rate)
            lp2, hp2, ap2 = mixing.crossover_coeffs(m.multiband.hi_hz, sample_rate)
            mb_bq = len(bq_rows)
            bq_rows += [_bq_row(c) for c in (lp1, hp1, lp2, hp2, ap2)]
            mb_comp = len(comp_rows)
            comp_rows += [_comp_row(c, sample_rate) for c in m.multiband.bands]
        sat_bq, sk = -1, {"k": 1.0, "ik": 1.0, "wet": 0.0, "dry": 1.0}
        if m.drive_db > 0.0:
            sat_bq = len(bq_rows)
            bq_rows.append(_bq_row(mixing.biquad_coeffs(
                mixing.EqBand("lowpass", mixing.SAT_LP_HZ), sample_rate)))
            sk = mixing.saturation_constants(m)
        lk = mixing.limiter_constants(m, sample_rate)
        master = {
            "bq_lo": mbq_lo, "bq_hi": mbq_hi, "kw_lo": kw_lo, "comp": mcomp,
            "width": 1 if m.width != 1.0 else 0,
            "side_gain": mixing.width_side_gain(m.width),
            "target": float(m.loudness_lufs), "trim": float(mixing.TRIM_LUFS),
            "ceiling": lk["ceiling"], "tp_ceiling": lk["tp_ceiling"], "la": lk["la"], "rel": lk["rel"], "omr": lk["omr"],
            "seg": int(round(mixing.LUFS_SEGMENT_SEC * sample_rate)),
            "passes": mixing.LOUDNESS_PASSES,
            "mb_bq": mb_bq, "mb_comp": mb_comp, "sat_bq": sat_bq,
            "sat": (sk["k"], sk["ik"], sk["wet"], sk["dry"]),
        }
    if extra is not None:
        extra["mv"] = (mv_lo, mv_hi)
    return per_inst, bq_rows, comp_rows, keys, master


def harmonic_timbres_cpp() -> str:
    """timbre_sample<id> for each reference.HARMONIC_TIMBRES entry: the
    same Chebyshev recurrence as reference.harmonic_stack, op for op."""
    out = []
    for name, (weights, gain) in ref.HARMONIC_TIMBRES.items():
        lines = [f"template <> __attribute__((SYNTH_MATH)) inline double "
                 f"timbre_sample<{WAVEFORM_ID[name]}>(double, double phase, double, double, double) {{",
                 f"    // {name}: harmonic stack (reference.harmonic_stack)",
                 "    double a = 2.0 * M_PI * phase;",
                 "    double s1 = std::sin(a);",
                 "    double c = std::cos(a);",
                 "    double c2 = c + c;",
                 "    double prev = s1;",
                 "    double cur = c2 * s1;",
                 f"    double acc = s1 + {float(weights[0])!r} * cur;",
                 "    double nxt;"]
        for w in weights[1:]:
            lines.append(f"    nxt = c2 * cur - prev; prev = cur; cur = nxt; "
                         f"acc = acc + {float(w)!r} * cur;")
        lines += [f"    return acc * {float(gain)!r};", "}", ""]
        out.append("\n".join(lines))
    return "\n".join(out)


def generate_cpp(result: SemanticResult, sample_rate: int = 44100) -> str:
    """C++ source for any program (a port of reference.render_tracks)."""
    all_events = backend_events(result)
    stereo = bool(result.stereo)
    per_track = _per_track(result)
    # SemanticResult.__post_init__ fills these
    assert result.tracks is not None and result.instrument_info is not None
    kit_index = {}
    mods = {"rows": [], "pts": []}
    event_rows, track_rows, fx_rows = [], [], []

    if per_track:
        for track in result.tracks:
            info = _info_of(result, track.instrument)
            gain = info.gain if info is not None else 1.0
            ev_lo = len(event_rows)
            for ev in track.events:
                g = gain if getattr(ev, "instrument", None) == track.instrument else 1.0
                row = _event_row(ev, g, kit_index, result, sample_rate, mods)
                if row is not None:
                    event_rows.append(row)
            fx_lo = len(fx_rows)
            fx_rows += _effect_rows((list(info.effects) if info is not None else [])
                                    + list(getattr(track, "effects", None) or []), sample_rate)
            pan = info.pan if info is not None else 0.0
            angle = (pan + 1.0) * math.pi / 4.0
            left, right = (math.cos(angle), math.sin(angle)) if stereo else (1.0, 0.0)
            track_rows.append(f"    {{ {ev_lo}, {len(event_rows)}, {fx_lo}, {len(fx_rows)}, "
                              f"{left!r}, {right!r}, @MIX_{len(track_rows)}@ }},")
    else:
        # keyed by str; looked up with ev.instrument, which may be None (-> 1.0)
        gains: dict[str | None, float] = {
            name: info.gain for name, info in result.instrument_info.items()}
        for ev in all_events:
            row = _event_row(ev, gains.get(getattr(ev, "instrument", None), 1.0),
                             kit_index, result, sample_rate, mods)
            if row is not None:
                event_rows.append(row)
        track_rows.append(f"    {{ 0, {len(event_rows)}, 0, 0, 1.0, 0.0, 0, 0, -1, -1, -1, "
                          "0, 0, 0, 0 },")
    bus_rows = []
    for bus in getattr(result, "buses", None) or []:
        lo = len(fx_rows)
        fx_rows += _effect_rows(bus.effects, sample_rate, bus=True)
        bus_rows.append(f"    {{ {lo}, {len(fx_rows)} }},  // {bus.name}")
    global_lo = len(fx_rows)

    def add_event(ev, g):
        row = _event_row(ev, g, kit_index, result, sample_rate, mods)
        if row is not None:
            event_rows.append(row)
    auto, sends, extra = [], [], {}
    per_inst, bq_rows, comp_rows, keys, master = mixing_tables(
        result, sample_rate, event_rows, add_event, auto, sends, extra)
    mv_lo, mv_hi = extra["mv"]
    if per_track:
        for i, track in enumerate(result.tracks):
            mix = per_inst.get(track.instrument, (0, 0, -1, -1, -1, 0, 0, 0, 0))
            track_rows[i] = track_rows[i].replace(f"@MIX_{i}@", ", ".join(str(v) for v in mix))
    key_rows = [f"    {{ {lo}, {hi} }}," for lo, hi in keys]
    mm = master or {"bq_lo": 0, "bq_hi": 0, "kw_lo": 0, "comp": -1, "width": 0,
                    "side_gain": 0.5, "target": -14.0, "trim": -20.0, "ceiling": 1.0,
                    "tp_ceiling": 1.0,
                    "la": 1, "rel": 0.0, "omr": 1.0, "seg": 1, "passes": 1}
    fx_rows += _effect_rows(result.effects, sample_rate)

    kit_rows, part_rows = [], []
    for (name, tune), _ in sorted(kit_index.items(), key=lambda kv: kv[1]):
        length, kind, p0, p1 = KIT_PIECES[name]
        n = int(round(length * sample_rate))
        seed = kit_seed(name)
        part_lo = len(part_rows)
        glide = (0, 0.0, 0.0, 1.0, 0.0, 1.0)
        noise = (0, 0.0, 1.0, 0.0, 0.0)
        if kind == 9:
            _, partials, g, nz = kit_recipe(name, tune)
            for f, amp, dec in partials:
                part_rows.append(f"    {{ {2 * math.pi * f!r}, {float(amp)!r}, {float(dec)!r} }},")
            if g is not None:
                glide = (1,) + tuple(float(v) for v in g)
            if nz is not None:
                noise = (1,) + tuple(float(v) for v in nz)
        gtxt = ", ".join(repr(v) for v in glide)
        ntxt = ", ".join(repr(v) for v in noise)
        kit_rows.append(f"    {{ {kind}, {n}, {length!r}, {seed}ULL, {p0!r}, {p1!r}, "
                        f"{part_lo}, {len(part_rows)}, {gtxt}, {ntxt} }},  // {name}")

    def block(rows, empty):
        return "\n".join(rows) if rows else f"    {empty}"

    subs = {
        "@SAMPLE_RATE@": str(sample_rate),
        # no events at all: reference.render_tracks returns an empty buffer
        "@TOTAL_SAMPLES@": str(total_sample_count(result, all_events, sample_rate)
                               if all_events else 0),
        "@STEREO@": "1" if stereo else "0",
        "@PER_TRACK@": "1" if per_track else "0",
        "@NUM_EVENTS@": str(len(event_rows)),
        "@EVENTS@": block(event_rows, "{ 0.0, 0.0, 1.0, 0, 0, 0, 0, 0.0, 0, 0, -1, -1 }"),
        "@NUM_MODS@": str(len(mods["rows"])),
        "@MODS@": block(mods["rows"], "{ 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0 }"),
        "@NUM_PTS@": str(len(mods["pts"])),
        "@PTS@": block(mods["pts"], "{ 0.0, 0.0, 0.0 }"),
        "@NUM_TRACKS@": str(len(track_rows)),
        "@TRACKS@": block(track_rows, "{ 0, 0, 0, 0, 1.0, 0.0, 0, 0, -1, -1, -1, 0, 0, 0, 0 }"),
        "@NUM_FX@": str(len(fx_rows)),
        "@FX@": block(fx_rows, "{ 0, 0.0, 0.0, 0 }"),
        "@GLOBAL_FX_LO@": str(global_lo),
        "@NUM_KITS@": str(len(kit_rows)),
        "@KITS@": block(kit_rows, "{ 0, 0, 1.0, 0ULL, 0.0, 0.0, 0, 0, "
                                  "0, 0.0, 0.0, 1.0, 0.0, 1.0, 0, 0.0, 1.0, 0.0, 0.0 }"),
        "@NUM_PARTS@": str(len(part_rows)),
        "@PARTS@": block(part_rows, "{ 0.0, 0.0, 1.0 }"),
        "@NUM_BQS@": str(len(bq_rows)),
        "@BQS@": block(bq_rows, "{ 1.0, 0.0, 0.0, 0.0, 0.0 }"),
        "@NUM_COMPS@": str(len(comp_rows)),
        "@COMPS@": block(comp_rows, "{ 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0 }"),
        "@NUM_KEYS@": str(len(key_rows)),
        "@KEYS@": block(key_rows, "{ 0, 0 }"),
        "@MASTER@": "1" if master else "0",
        "@NUM_AUTO@": str(len(auto)),
        "@AUTO@": block(_auto_rows(auto), "{ 0, -1, 0, 1.0, 0.0 }"),
        "@MV_LO@": str(mv_lo), "@MV_HI@": str(mv_hi),
        "@NUM_SENDS@": str(len(sends)),
        "@SENDS@": block([f"    {{ {b}, {float(g)!r}, {1 if pre else 0} }},"
                          for b, g, pre in sends], "{ 0, 0.0, 0 }"),
        "@NUM_BUSES@": str(len(bus_rows)),
        "@BUSES@": block(bus_rows, "{ 0, 0 }"),
        "@RET_L@": repr(bus_return_gains(stereo)[0]),
        "@RET_R@": repr(bus_return_gains(stereo)[1]),
        "@MBQ_LO@": str(mm["bq_lo"]), "@MBQ_HI@": str(mm["bq_hi"]),
        "@KW_LO@": str(mm["kw_lo"]), "@MCOMP@": str(mm["comp"]),
        "@MWIDTH@": str(mm["width"]), "@SIDE_GAIN@": repr(float(mm["side_gain"])),
        "@MB_BQ@": str(mm.get("mb_bq", -1)), "@MB_COMP@": str(mm.get("mb_comp", -1)),
        "@SAT_BQ@": str(mm.get("sat_bq", -1)),
        "@SAT@": ", ".join(repr(float(v)) for v in mm.get("sat", (1.0, 1.0, 0.0, 1.0))),
        "@SAT_C3@": repr(mixing.SAT_C3),
        "@TARGET_LUFS@": repr(mm["target"]), "@TRIM_LUFS@": repr(mm["trim"]),
        "@CEILING@": repr(float(mm["ceiling"])), "@LA@": str(mm["la"]),
        "@TP_CEILING@": repr(float(mm["tp_ceiling"])),
        "@LREL@": repr(float(mm["rel"])), "@LOMR@": repr(float(mm["omr"])),
        "@SEG@": str(mm["seg"]), "@PASSES@": str(mm["passes"]),
        "@TP_HALF@": str(mixing.TP_HALF), "@TP_PHASES@": str(len(mixing.TP_PHASES)),
        "@TPK@": ",\n".join("    { " + ", ".join(repr(float(v)) for v in k) + " }"
                             for k in mixing.tp_kernels()),
    }
    subs["@HARMONIC_TIMBRES@"] = harmonic_timbres_cpp()
    src = _FULL_TEMPLATE
    for key, value in subs.items():
        src = src.replace(key, value)
    return src


_FULL_TEMPLATE = r"""// Auto-generated by Tune DSL codegen.py -- do not edit by hand.
//
// Renderer for every program: notes, rests, chords, slide, envelope, drum
// kit, pan/stereo, per-instrument and master effects, reverb. Port of
// reference.render_tracks (same order of operations).
//
// Build: g++ -O3 -march=native -ffast-math -flto -funroll-loops -o song song.cpp
//
// -ffast-math on the command line is harmless but not used. It defines
// __FAST_MATH__, which makes glibc declare its SIMD sin and tanh (libmvec);
// those differ from the scalar libm calls in the last bit for about a third
// of the inputs, so a vectorized sine loop or distortion only matched the
// reference after int16 rounding, by luck. The #undef below keeps every
// sin/tanh/exp a scalar libm call, as numpy's and the MLIR backend's are.
// The note loop opts out of the unsafe-math rewrites and FMA contraction
// (SYNTH_MATH below), so t = s / SAMPLE_RATE and every product round as
// numpy's do, and a phase that lands exactly on a waveform edge flips on the
// same sample in both backends. Everything after it -- kit voices, effects,
// the FFT reverb, mixing and normalization -- is compiled without fast-math
// and without contraction (#pragma below), so its rounding follows the
// Python reference's double ops; main() also clears the flush-to-zero bits
// that -ffast-math's startup code sets, so subnormals round as in numpy.
// The result is the same doubles, bit for bit, with or without -ffast-math.
#undef __FAST_MATH__
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif

static const int SAMPLE_RATE = @SAMPLE_RATE@;
static const long TOTAL_SAMPLES = @TOTAL_SAMPLES@;
static const int STEREO = @STEREO@;
static const int PER_TRACK = @PER_TRACK@;

// One note or drum hit. Sample counts, envelope lengths and the amplitude
// (velocity * gain) are computed in Python with the reference's rounding.
struct Ev {
    double freq;       // target frequency (Hz)
    double freq0;      // slide start frequency (Hz), if slide
    double two_T;      // 2 * duration in seconds, for the slide phase integral
    long start;        // start sample
    long n;            // note length in samples (0 for drum hits)
    long attack;       // attack ramp samples, already clamped to n/2
    long release;      // release ramp samples, already clamped to n/2
    double amp;        // velocity * gain
    int wave;          // 0=sine 1=square 2=saw 3=triangle 4=pulse 5=noise
                       // 6/7/8 = polyBLEP saw/square/pulse
    int slide;         // 1: linear frequency glide freq0 -> freq
    int drum;          // index into kits[], or -1 for a note
    int mod;           // index into mods[] (vibrato / bend), or -1
    double dt;         // polyBLEP phase step per sample (waves 6-8), else 0
    double idt;        // 1 / dt
};

// Pitch movement of one note (reference.mod_phase): offset in semitones
// = bend curve (points pts[pt_lo, pt_hi), y0 before the first) plus
// depth*sin(w*(t - delay)) once t >= delay; f(t) = base * 2^(offset/12).
struct Mod {
    double f, f1, df;  // target Hz; slide start Hz and f - f1 (slide only)
    double T;          // note length in seconds (n / SAMPLE_RATE)
    double w, depth, delay;
    double y0;
    int slide, vib, pt_lo, pt_hi;
};
struct Pt { double x, y, slope; };

// type: 0 lowpass(a0=cutoff) 1 delay(a0=sec, a1=feedback, n=samples)
//       2 highpass(a0=cutoff) 3 distortion(a0=drive) 4 tremolo(a0=rate, a1=depth)
//       5 reverb(a0=decay sec, a1=mix, n=IR samples)
//       6 bus delay: delay, echoes only (y - x; reference.apply_bus_effects)
struct Fx { int type; double a0; double a1; long n; };

// A track's events and effect chain (index ranges) and its pan gains.
// bq_lo..bq_hi: eq rows; comp, duck: Comp rows (-1 none); key: KeyR row;
// vol_lo..vol_hi: volume automation pieces; snd_lo..snd_hi: sends
struct Track { int ev_lo, ev_hi, fx_lo, fx_hi; double left, right; int bq_lo, bq_hi, comp, duck, key;
               int vol_lo, vol_hi, snd_lo, snd_hi; };

// kind 9 (Indian pieces) also uses: parts[part_lo, part_hi) damped sines,
// an optional glide (bass-head sine f0 -> f1) and an optional noise burst
// (amp, decay, highpass Hz or 0, lowpass Hz or 0); see indian_kit.kit_recipe.
struct Kit {
    int kind; long n; double length; unsigned long long seed; double p0, p1;
    int part_lo, part_hi;
    int has_glide; double g_f0, g_f1, g_sweep, g_amp, g_dec;
    int has_noise; double n_amp, n_dec, n_hp, n_lp;
};
struct Part { double w, amp, dec; };   // w = 2*pi*f

static const int NUM_EVENTS = @NUM_EVENTS@;
static const Ev events[NUM_EVENTS > 0 ? NUM_EVENTS : 1] = {
@EVENTS@
};
static const int NUM_MODS = @NUM_MODS@;
static const Mod mods[NUM_MODS > 0 ? NUM_MODS : 1] = {
@MODS@
};
static const int NUM_PTS = @NUM_PTS@;
static const Pt pts[NUM_PTS > 0 ? NUM_PTS : 1] = {
@PTS@
};
static const int NUM_TRACKS = @NUM_TRACKS@;
static const Track tracks[NUM_TRACKS > 0 ? NUM_TRACKS : 1] = {
@TRACKS@
};
static const int NUM_FX = @NUM_FX@;
static const int GLOBAL_FX_LO = @GLOBAL_FX_LO@;
static const Fx fx_list[NUM_FX > 0 ? NUM_FX : 1] = {
@FX@
};
static const int NUM_KITS = @NUM_KITS@;
static const Kit kits[NUM_KITS > 0 ? NUM_KITS : 1] = {
@KITS@
};
// -- mixing stage (mixing.py): biquads (b0, b1, b2, a1, a2 over a0),
// compressor constants (mixing.comp_constants), duck key event ranges,
// master bus constants
struct Bq { double b0, b1, b2, a1, a2; };
struct Comp { double thr, nslope, knee, half_knee, two_knee, lin_lo, att, oma, rel, omr, makeup, maxgr; };
struct KeyR { int ev_lo, ev_hi; };
// volume automation piece (mixing.automation_pieces): samples s0..s1
// (s1 = -1: to the end), j = i - s0; kind 0: g = a + b*j,
// kind 1: g = 10^((a + b*j) / 20)
struct Ap { long s0, s1; int kind; double a, b; };
// send into bus `bus` at linear gain g; pre: before the volume automation
struct Snd { int bus; double g; int pre; };
struct BusR { int fx_lo, fx_hi; };
static const int NUM_BQS = @NUM_BQS@;
static const Bq bqs[NUM_BQS > 0 ? NUM_BQS : 1] = {
@BQS@
};
static const int NUM_COMPS = @NUM_COMPS@;
static const Comp comps[NUM_COMPS > 0 ? NUM_COMPS : 1] = {
@COMPS@
};
static const int NUM_KEYS = @NUM_KEYS@;
static const KeyR keys[NUM_KEYS > 0 ? NUM_KEYS : 1] = {
@KEYS@
};
static const int NUM_AUTO = @NUM_AUTO@;
static const Ap aps[NUM_AUTO > 0 ? NUM_AUTO : 1] = {
@AUTO@
};
static const int MV_LO = @MV_LO@, MV_HI = @MV_HI@;
static const int NUM_SENDS = @NUM_SENDS@;
static const Snd snds[NUM_SENDS > 0 ? NUM_SENDS : 1] = {
@SENDS@
};
static const int NUM_BUSES = @NUM_BUSES@;
static const BusR buses[NUM_BUSES > 0 ? NUM_BUSES : 1] = {
@BUSES@
};
static const double RET_L = @RET_L@, RET_R = @RET_R@;
static const int MASTER = @MASTER@;
static const int MBQ_LO = @MBQ_LO@, MBQ_HI = @MBQ_HI@, KW_LO = @KW_LO@, MCOMP = @MCOMP@;
static const int MWIDTH = @MWIDTH@;
static const int MB_BQ = @MB_BQ@, MB_COMP = @MB_COMP@, SAT_BQ = @SAT_BQ@;
static const double SAT[4] = { @SAT@ };          // k, 1/k, wet, dry
static const double SAT_C3 = @SAT_C3@;
static const double SIDE_GAIN = @SIDE_GAIN@;
static const double TARGET_LUFS = @TARGET_LUFS@, TRIM_LUFS = @TRIM_LUFS@;
static const double CEILING = @CEILING@, LREL = @LREL@, LOMR = @LOMR@;
static const double TP_CEILING = @TP_CEILING@;
static const long LA = @LA@, SEG = @SEG@;
static const int PASSES = @PASSES@;
// true-peak interpolation kernels (mixing.tp_kernels)
static const int TP_HALF = @TP_HALF@, TP_PHASES = @TP_PHASES@;
static const double TPK[TP_PHASES][2 * TP_HALF] = {
@TPK@
};

static const int NUM_PARTS = @NUM_PARTS@;
static const Part parts[NUM_PARTS > 0 ? NUM_PARTS : 1] = {
@PARTS@
};

// Math options of the note loop. GCC does not inline a function built with
// other options, so the hash and the waveforms carry the same set; without
// that, wave_sample stays a call and the loop does not vectorize.
#define SYNTH_MATH optimize("no-unsafe-math-optimizations", "fp-contract=off", \
                            "no-trapping-math", "no-math-errno")

// triple32 hash, identical to reference._hash_u32 (uint32 wraparound).
__attribute__((SYNTH_MATH)) static inline uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

template <int W> __attribute__((SYNTH_MATH)) inline double wave_sample(double phase, uint32_t idx, double dt, double idt);
template <> __attribute__((SYNTH_MATH)) inline double wave_sample<0>(double phase, uint32_t, double, double) { return std::sin(2.0 * M_PI * phase); }
template <> __attribute__((SYNTH_MATH)) inline double wave_sample<1>(double phase, uint32_t, double, double) { return 1.0 - 2.0 * std::floor(2.0 * phase); }
template <> __attribute__((SYNTH_MATH)) inline double wave_sample<2>(double phase, uint32_t, double, double) { return 2.0 * phase - 1.0; }
template <> __attribute__((SYNTH_MATH)) inline double wave_sample<3>(double phase, uint32_t, double, double) { return 2.0 * std::fabs(2.0 * phase - 1.0) - 1.0; }
template <> __attribute__((SYNTH_MATH)) inline double wave_sample<4>(double phase, uint32_t, double, double) { return 1.0 - 2.0 * std::min(1.0, std::floor(4.0 * phase)); }
template <> __attribute__((SYNTH_MATH)) inline double wave_sample<5>(double, uint32_t idx, double, double) {
    return ((double)hash_u32(idx) / 4294967295.0) * 2.0 - 1.0;
}

// polyBLEP residual of a unit upward step at phase 0 (reference.poly_blep):
// the same operations in the same order, selects instead of branches.
__attribute__((SYNTH_MATH)) static inline double poly_blep(double t, double dt, double idt) {
    double x1 = t * idt;
    double a = ((x1 + x1) - x1 * x1) - 1.0;
    double x2 = (t - 1.0) * idt;
    double b = ((x2 * x2 + x2) + x2) + 1.0;
    double r = t > 1.0 - dt ? b : 0.0;
    return t < dt ? a : r;
}
template <> __attribute__((SYNTH_MATH)) inline double wave_sample<6>(double phase, uint32_t, double dt, double idt) {
    return (2.0 * phase - 1.0) - poly_blep(phase, dt, idt);
}
template <> __attribute__((SYNTH_MATH)) inline double wave_sample<7>(double phase, uint32_t, double dt, double idt) {
    double q = phase + 0.5;
    q = q - std::floor(q);
    return ((1.0 - 2.0 * std::floor(2.0 * phase)) + poly_blep(phase, dt, idt)) - poly_blep(q, dt, idt);
}
template <> __attribute__((SYNTH_MATH)) inline double wave_sample<8>(double phase, uint32_t, double dt, double idt) {
    double q = phase + 0.75;
    q = q - std::floor(q);
    // + 0.5: zero mean (reference.waveform_sample), no DC step per note
    return (((1.0 - 2.0 * std::min(1.0, std::floor(4.0 * phase))) + poly_blep(phase, dt, idt)) - poly_blep(q, dt, idt)) + 0.5;
}

// Timbres (reference.timbre_sample): raw is the unwrapped phase, t the time
// since the note start; detuned voices run at frac(raw * ratio + offset).
__attribute__((SYNTH_MATH)) static inline double frac_voice(double raw, double ratio, double offset) {
    double q = raw * ratio + offset;
    return q - std::floor(q);
}
__attribute__((SYNTH_MATH)) static inline double soft_voice(double p) {
    double s = std::sin(2.0 * M_PI * p);
    double c = std::cos(2.0 * M_PI * p);
    double h2 = (s + s) * c;
    double h3 = s * (3.0 - 4.0 * (s * s));
    return (s + 0.25 * h2) + 0.08 * h3;
}
template <int W> __attribute__((SYNTH_MATH)) inline double timbre_sample(double raw, double phase, double t, double dt, double idt);
template <> __attribute__((SYNTH_MATH)) inline double timbre_sample<9>(double raw, double phase, double, double dt, double idt) {
    // supersaw; dt = idt = 0 makes poly_blep 0 (no --bandlimit)
    double p1 = frac_voice(raw, 1.007, 0.31);
    double p2 = frac_voice(raw, 0.993, 0.67);
    double s0 = (2.0 * phase - 1.0) - poly_blep(phase, dt, idt);
    double s1 = (2.0 * p1 - 1.0) - poly_blep(p1, dt, idt);
    double s2 = (2.0 * p2 - 1.0) - poly_blep(p2, dt, idt);
    return ((s0 + 0.7 * s1) + 0.7 * s2) * 0.42;
}
template <> __attribute__((SYNTH_MATH)) inline double timbre_sample<10>(double raw, double phase, double, double, double) {
    double v0 = soft_voice(phase);
    double v1 = soft_voice(frac_voice(raw, 1.004, 0.23));
    double v2 = soft_voice(frac_voice(raw, 0.996, 0.61));
    return ((v0 + 0.4 * v1) + 0.4 * v2) * 0.5;
}
template <> __attribute__((SYNTH_MATH)) inline double timbre_sample<11>(double raw, double phase, double, double, double) {
    double s = std::sin(2.0 * M_PI * phase);
    double c = std::cos(2.0 * M_PI * phase);
    double sub = std::sin(2.0 * M_PI * frac_voice(raw, 0.5, 0.0));
    double h2 = (s + s) * c;
    double h3 = s * (3.0 - 4.0 * (s * s));
    return (((s + 0.5 * sub) + 0.3 * h2) + 0.15 * h3) * 0.7;
}
template <> __attribute__((SYNTH_MATH)) inline double timbre_sample<12>(double, double phase, double t, double, double) {
    double a = 2.0 * M_PI * phase;
    double index = 0.3 + 1.6 * std::exp(-6.907755278982137 * t / 0.8);
    return std::sin(a + index * std::sin(a)) * std::exp(-6.907755278982137 * t / 3.0);
}
@HARMONIC_TIMBRES@
// One note into buf[0, len): phase (plain f*t, or the slide integral
// f0*t + (f-f0)*t^2/(2T)), waveform, then the attack/release envelope
// exactly as numpy.linspace builds it (step*k + start, last point set to
// the end value), then the amplitude. Branch-free selects, so the loop
// vectorizes; the waveform and the slide are template parameters.
template <int W, int SLIDE>
__attribute__((noinline, SYNTH_MATH))
void synth_note(double* __restrict buf, long len, double f, double f0, double two_T,
                long start, long n, long a, long r, double amp, double dt, double idt) {
    // int counters: int -> double converts in vector registers on AVX2,
    // long -> double needs AVX-512 (n is far below 2^31 samples)
    int na = (int)a, nr = (int)r, nn = (int)n;
    double a_step = na > 1 ? 1.0 / (double)(na - 1) : 0.0;
    double r_step = nr > 1 ? -1.0 / (double)(nr - 1) : 0.0;
    int a_last = na > 1 ? na - 1 : -1;
    int r0 = nn - nr;
    int r_last = nr > 1 ? nn - 1 : -1;
    double df = f - f0;
    double T = two_T * 0.5;
    int hi = (int)std::min(n, len - start);
    double* __restrict out = buf + start;
    for (int s = 0; s < hi; ++s) {
        double t = (double)s / SAMPLE_RATE;
        double raw = SLIDE ? f0 * t + (df * (t * t)) / two_T : f * t;
        double phase = raw - std::floor(raw);
        double sdt = dt, sidt = idt;
        if constexpr (SLIDE && W >= 6 && W <= 9) {
            // band-limited glide: per-sample step f0 + (f-f0)*t/T (reference._mix_events);
            // a supersaw without --bandlimit (dt == 0) keeps dt = idt = 0
            double m = std::min((f0 + (df * t) / T) / SAMPLE_RATE, 0.5);
            sdt = dt > 0.0 ? m : dt;
            sidt = dt > 0.0 ? 1.0 / m : idt;
        }
        double w;
        if constexpr (W >= 9) w = timbre_sample<W>(raw, phase, t, sdt, sidt);
        else w = wave_sample<W>(phase, (uint32_t)(start + s), sdt, sidt);
        double att = s == a_last ? 1.0 : (double)s * a_step;
        double rel = s == r_last ? 0.0 : (double)(s - r0) * r_step + 1.0;
        double env = s < na ? att : 1.0;
        env = s >= r0 ? rel : env;
        out[s] += (w * env) * amp;
    }
}

// A note with vibrato and/or a bend: the phase is the running sum of
// f(t)/SAMPLE_RATE, added in sample order as numpy.cumsum does, so it is
// one scalar loop (exp2 and sin are plain libm calls). Envelope and
// amplitude as in synth_note.
template <int W>
__attribute__((noinline, SYNTH_MATH))
void synth_mod(double* __restrict buf, long len, const Ev& e, const Mod& m) {
    int na = (int)e.attack, nr = (int)e.release, nn = (int)e.n;
    double a_step = na > 1 ? 1.0 / (double)(na - 1) : 0.0;
    double r_step = nr > 1 ? -1.0 / (double)(nr - 1) : 0.0;
    int a_last = na > 1 ? na - 1 : -1;
    int r0 = nn - nr;
    int r_last = nr > 1 ? nn - 1 : -1;
    int hi = (int)std::min(e.n, len - e.start);
    double* __restrict out = buf + e.start;
    double acc = 0.0;
    for (int s = 0; s < hi; ++s) {
        double t = (double)s / SAMPLE_RATE;
        double u = t / m.T;
        double semis = m.y0;
        for (int j = m.pt_lo; j < m.pt_hi; ++j)
            if (u >= pts[j].x) semis = pts[j].y + pts[j].slope * (u - pts[j].x);
        if (m.vib) semis = semis + (t >= m.delay ? m.depth * std::sin(m.w * (t - m.delay)) : 0.0);
        double base = m.slide ? m.f1 + m.df * u : m.f;
        double fr = base * std::exp2(semis / 12.0);
        double raw = acc;
        double step = fr / SAMPLE_RATE;
        acc = acc + step;
        double phase = raw - std::floor(raw);
        double sdt = e.dt, sidt = e.idt;
        if constexpr (W >= 6 && W <= 9) {
            // band-limited: per-sample step (reference.blep_step); a
            // supersaw without --bandlimit (dt == 0) keeps dt = idt = 0
            double m = std::min(step, 0.5);
            sdt = e.dt > 0.0 ? m : e.dt;
            sidt = e.dt > 0.0 ? 1.0 / m : e.idt;
        }
        double w;
        if constexpr (W >= 9) w = timbre_sample<W>(raw, phase, t, sdt, sidt);
        else w = wave_sample<W>(phase, (uint32_t)(e.start + s), sdt, sidt);
        double att = s == a_last ? 1.0 : (double)s * a_step;
        double rel = s == r_last ? 0.0 : (double)(s - r0) * r_step + 1.0;
        double env = s < na ? att : 1.0;
        env = s >= r0 ? rel : env;
        out[s] += (w * env) * e.amp;
    }
}

static void synth_mod_dispatch(std::vector<double>& b, const Ev& e) {
    double* p = b.data();
    long len = (long)b.size();
    const Mod& m = mods[e.mod];
    switch (e.wave) {
        case 0: synth_mod<0>(p, len, e, m); break;
        case 1: synth_mod<1>(p, len, e, m); break;
        case 2: synth_mod<2>(p, len, e, m); break;
        case 3: synth_mod<3>(p, len, e, m); break;
        case 4: synth_mod<4>(p, len, e, m); break;
        case 5: synth_mod<5>(p, len, e, m); break;
        case 6: synth_mod<6>(p, len, e, m); break;
        case 7: synth_mod<7>(p, len, e, m); break;
        case 8: synth_mod<8>(p, len, e, m); break;
        case 9: synth_mod<9>(p, len, e, m); break;
        case 10: synth_mod<10>(p, len, e, m); break;
        case 11: synth_mod<11>(p, len, e, m); break;
        case 12: synth_mod<12>(p, len, e, m); break;
        case 13: synth_mod<13>(p, len, e, m); break;
        case 14: synth_mod<14>(p, len, e, m); break;
    }
}

template <int SLIDE>
static void synth_dispatch(std::vector<double>& b, const Ev& e) {
    double* p = b.data();
    long len = (long)b.size();
    switch (e.wave) {
        case 0: synth_note<0, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 1: synth_note<1, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 2: synth_note<2, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 3: synth_note<3, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 4: synth_note<4, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 5: synth_note<5, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 6: synth_note<6, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 7: synth_note<7, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 8: synth_note<8, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 9: synth_note<9, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 10: synth_note<10, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 11: synth_note<11, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 12: synth_note<12, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 13: synth_note<13, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
        case 14: synth_note<14, SLIDE>(p, len, e.freq, e.freq0, e.two_T, e.start, e.n, e.attack, e.release, e.amp, e.dt, e.idt); break;
    }
}

#pragma GCC push_options
#pragma GCC optimize("no-fast-math", "fp-contract=off")

// -- effects (reference.apply_*), in place or growing the buffer --

static void fx_lowpass(std::vector<double>& b, double cutoff) {
    if (cutoff <= 0.0 || b.empty()) return;
    double dt = 1.0 / SAMPLE_RATE;
    double rc = 1.0 / (2.0 * M_PI * cutoff);
    double alpha = dt / (rc + dt);
    double prev = 0.0;
    for (size_t i = 0; i < b.size(); ++i) { prev = prev + alpha * (b[i] - prev); b[i] = prev; }
}

static void fx_highpass(std::vector<double>& b, double cutoff) {
    if (cutoff <= 0.0 || b.empty()) return;
    double dt = 1.0 / SAMPLE_RATE;
    double rc = 1.0 / (2.0 * M_PI * cutoff);
    double alpha = rc / (rc + dt);
    double prev_y = 0.0, prev_x = b[0];
    for (size_t i = 0; i < b.size(); ++i) {
        double x = b[i];
        prev_y = alpha * (prev_y + x - prev_x);
        b[i] = prev_y;
        prev_x = x;
    }
}

static void fx_delay(std::vector<double>& b, long d, double feedback) {
    if (d <= 0 || b.empty()) return;
    b.resize(b.size() + (size_t)(d * 4), 0.0);
    for (size_t i = (size_t)d; i < b.size(); ++i) b[i] = b[i] + b[i - d] * feedback;
}

static void fx_distortion(std::vector<double>& b, double drive) {
    if (drive <= 0.0 || b.empty()) return;
    double norm = std::tanh(drive);
    if (norm < 1e-9) return;
    for (double& v : b) v = std::tanh(drive * v) / norm;
}

static void fx_tremolo(std::vector<double>& b, double rate, double depth) {
    if (rate <= 0.0 || depth <= 0.0 || b.empty()) return;
    depth = std::min(depth, 1.0);
    double w = 2.0 * M_PI * rate;
    for (size_t i = 0; i < b.size(); ++i) {
        double t = (double)i / SAMPLE_RATE;
        double lfo = 0.5 + 0.5 * std::sin(w * t);
        b[i] = b[i] * (1.0 - depth * lfo);
    }
}

// Radix-2 complex FFT. The forward pass is decimation in frequency
// (natural order in, bit-reversed order out) and the inverse is decimation
// in time (bit-reversed in, natural out), so convolution needs no
// bit-reversal permutation: the pointwise product is taken in bit-reversed
// order. Spans above FFT_BLOCK recurse (depth first, so the rest runs in
// cache); smaller spans finish with plain stage loops. Twiddles are stored
// per stage, contiguous: level d (span n >> d) holds exp(-2 pi i k / span).
struct Cpx { double re, im; };
static const size_t FFT_BLOCK = 2048;

struct Twiddles { size_t n = 0; std::vector<Cpx> data; std::vector<size_t> offset; };

static const Twiddles& twiddles(size_t n) {
    static Twiddles tw;
    if (tw.n != n) {
        tw.n = n;
        tw.data.clear();
        tw.offset.clear();
        for (size_t span = n; span >= 2; span >>= 1) {
            tw.offset.push_back(tw.data.size());
            for (size_t k = 0; k < span / 2; ++k) {
                // the same angle as k * (n / span) on the full circle
                double ang = 2.0 * M_PI * (double)(k * (n / span)) / (double)n;
                tw.data.push_back(Cpx{std::cos(ang), -std::sin(ang)});
            }
        }
    }
    return tw;
}

static inline void dif_stage(Cpx* a, size_t span, const Cpx* w) {
    size_t half = span >> 1;
    for (size_t k = 0; k < half; ++k) {
        Cpx u = a[k], v = a[k + half];
        a[k].re = u.re + v.re;
        a[k].im = u.im + v.im;
        double dr = u.re - v.re, di = u.im - v.im;
        a[k + half].re = dr * w[k].re - di * w[k].im;
        a[k + half].im = dr * w[k].im + di * w[k].re;
    }
}

static inline void dit_stage(Cpx* a, size_t span, const Cpx* w) {     // conj twiddles
    size_t half = span >> 1;
    for (size_t k = 0; k < half; ++k) {
        Cpx u = a[k], x = a[k + half];
        double vr = x.re * w[k].re + x.im * w[k].im;
        double vi = x.im * w[k].re - x.re * w[k].im;
        a[k].re = u.re + vr;
        a[k].im = u.im + vi;
        a[k + half].re = u.re - vr;
        a[k + half].im = u.im - vi;
    }
}

static void fft_dif(Cpx* a, size_t len, const Twiddles& tw, size_t depth) {
    if (len > FFT_BLOCK) {
        dif_stage(a, len, &tw.data[tw.offset[depth]]);
        fft_dif(a, len >> 1, tw, depth + 1);
        fft_dif(a + (len >> 1), len >> 1, tw, depth + 1);
        return;
    }
    for (size_t span = len, d = depth; span >= 2; span >>= 1, ++d)
        for (size_t i = 0; i < len; i += span) dif_stage(a + i, span, &tw.data[tw.offset[d]]);
}

static void ifft_dit(Cpx* a, size_t len, const Twiddles& tw, size_t depth) {   // unscaled
    if (len > FFT_BLOCK) {
        ifft_dit(a, len >> 1, tw, depth + 1);
        ifft_dit(a + (len >> 1), len >> 1, tw, depth + 1);
        dit_stage(a, len, &tw.data[tw.offset[depth]]);
        return;
    }
    size_t levels = 0;
    for (size_t span = len; span >= 2; span >>= 1) ++levels;
    for (size_t span = 2, d = depth + levels - 1; span <= len; span <<= 1, --d)
        for (size_t i = 0; i < len; i += span) dit_stage(a + i, span, &tw.data[tw.offset[d]]);
}

// Spectrum (bit-reversed order) of the unit-energy reverb IR, cached per
// (IR length, decay, FFT size): tracks that share a reverb setting reuse it.
struct IrSpectrum { long n_ir; double decay; size_t nfft; std::vector<Cpx> spec; };

static const std::vector<Cpx>& ir_spectrum(long n_ir, double decay_sec, size_t nfft) {
    static std::vector<IrSpectrum> cache;
    for (const IrSpectrum& c : cache)
        if (c.n_ir == n_ir && c.decay == decay_sec && c.nfft == nfft) return c.spec;
    std::vector<double> ir(n_ir);
    double energy = 0.0;
    for (long i = 0; i < n_ir; ++i) {
        double t = (double)i / SAMPLE_RATE;
        double noise = ((double)hash_u32((uint32_t)(0x5EEDull + (unsigned long long)i)) / 4294967295.0) * 2.0 - 1.0;
        ir[i] = noise * std::exp(-6.907755278982137 * t / decay_sec);
        energy += ir[i] * ir[i];
    }
    double scale = std::sqrt(energy);
    std::vector<Cpx> spec(nfft, Cpx{0.0, 0.0});
    for (long i = 0; i < n_ir; ++i) spec[i].re = ir[i] / scale;
    fft_dif(spec.data(), nfft, twiddles(nfft), 0);
    cache.push_back(IrSpectrum{n_ir, decay_sec, nfft, std::move(spec)});
    return cache.back().spec;
}

// reference.apply_reverb: IR = hash noise (seed 0x5EED) under a -60 dB
// exponential over decay_sec, unit energy; wet = linear convolution by FFT
// over nfft = next power of two >= len + n_ir; out = (1-mix)*dry + mix*wet.
static void fx_reverb(std::vector<double>& b, long n_ir, double decay_sec, double mix) {
    if (n_ir <= 0 || b.empty()) return;
    size_t len = b.size(), out_len = len + (size_t)n_ir, nfft = 1;
    while (nfft < out_len) nfft <<= 1;
    const std::vector<Cpx>& h = ir_spectrum(n_ir, decay_sec, nfft);
    const Twiddles& tw = twiddles(nfft);
    std::vector<Cpx> x(nfft, Cpx{0.0, 0.0});
    for (size_t i = 0; i < len; ++i) x[i].re = b[i];
    fft_dif(x.data(), nfft, tw, 0);
    for (size_t k = 0; k < nfft; ++k) {
        double r = x[k].re * h[k].re - x[k].im * h[k].im;
        double i = x[k].re * h[k].im + x[k].im * h[k].re;
        x[k].re = r;
        x[k].im = i;
    }
    ifft_dit(x.data(), nfft, tw, 0);
    double inv_n = 1.0 / (double)nfft;
    b.resize(out_len, 0.0);
    for (size_t i = 0; i < out_len; ++i) b[i] = (1.0 - mix) * b[i] + mix * (x[i].re * inv_n);
}

static void apply_chain(std::vector<double>& b, int lo, int hi) {
    for (int i = lo; i < hi; ++i) {
        const Fx& fx = fx_list[i];
        switch (fx.type) {
            case 0: fx_lowpass(b, fx.a0); break;
            case 1: fx_delay(b, fx.n, fx.a1); break;
            case 2: fx_highpass(b, fx.a0); break;
            case 3: fx_distortion(b, fx.a0); break;
            case 4: fx_tremolo(b, fx.a0, fx.a1); break;
            case 5: fx_reverb(b, fx.n, fx.a0, fx.a1); break;
            case 6: {
                std::vector<double> dry = b;
                fx_delay(b, fx.n, fx.a1);
                for (size_t k = 0; k < dry.size(); ++k) b[k] = b[k] - dry[k];
                break;
            }
        }
    }
}

// -- mixing stage (mixing.py), same operation order --

// transposed direct form II, scipy.signal.lfilter's order (mixing._biquad_py)
static void biquad(std::vector<double>& x, const Bq& c) {
    double z1 = 0.0, z2 = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        double v = x[i];
        double y = z1 + c.b0 * v;
        z1 = (z2 + v * c.b1) - y * c.a1;
        z2 = v * c.b2 - y * c.a2;
        x[i] = y;
    }
}

// mixing.compress_gain: detector level max(|d0|, |d1|), 0 past its end
static std::vector<double> comp_gain(const std::vector<double>& d0, const std::vector<double>* d1,
                                     size_t n, const Comp& k) {
    std::vector<double> g(n);
    double y = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double a = i < d0.size() ? std::fabs(d0[i]) : 0.0;
        if (d1) {
            double b = i < d1->size() ? std::fabs((*d1)[i]) : 0.0;
            if (b > a) a = b;
        }
        double r;
        if (a <= k.lin_lo) {
            r = 0.0;
        } else {
            double over = 20.0 * std::log10(a) - k.thr;
            if (k.knee > 0.0 && over < k.half_knee) {
                double t = over + k.half_knee;
                r = t > 0.0 ? k.nslope * (t * t) / k.two_knee : 0.0;
            } else {
                r = over > 0.0 ? k.nslope * over : 0.0;
            }
            if (r > k.maxgr) r = k.maxgr;
        }
        if (r > y) y = k.att * y + k.oma * r;
        else       y = k.rel * y + k.omr * r;
        g[i] = std::pow(10.0, (k.makeup - y) / 20.0);
    }
    return g;
}

static void apply_gain(std::vector<double>& x, const std::vector<double>& g) {
    for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * g[i];
}

// mixing.apply_automation: pieces aps[lo, hi)
static void apply_auto(std::vector<double>& x, int lo, int hi) {
    for (int p = lo; p < hi; ++p) {
        const Ap& a = aps[p];
        size_t e = a.s1 < 0 ? x.size() : std::min((size_t)a.s1, x.size());
        for (size_t i = (size_t)a.s0; i < e; ++i) {
            double j = (double)(i - (size_t)a.s0);
            double g = a.kind ? std::pow(10.0, (a.a + a.b * j) / 20.0) : a.a + a.b * j;
            x[i] = x[i] * g;
        }
    }
}

// mixing.integrated_lufs (BS.1770: K-weighting, 400 ms blocks from 100 ms
// segment sums, gates -70 LUFS and -10 LU); -1000 = no loudness
static double integrated_lufs(const std::vector<double>& L, const std::vector<double>* R) {
    long n = (long)L.size();
    long nseg = n / SEG;
    if (nseg < 4) return -1000.0;
    long nb = nseg - 3;
    std::vector<double> power(nb, 0.0);
    double denom = (double)(4 * SEG);
    for (int c = 0; c < (R ? 2 : 1); ++c) {
        std::vector<double> y = c == 0 ? L : *R;
        biquad(y, bqs[KW_LO]);
        biquad(y, bqs[KW_LO + 1]);
        std::vector<double> s(nseg);
        for (long j = 0; j < nseg; ++j) {
            double acc = 0.0;
            const double* p = &y[j * SEG];
            for (long q = 0; q < SEG; ++q) acc += p[q] * p[q];
            s[j] = acc;
        }
        for (long b = 0; b < nb; ++b) {
            double z = (((s[b] + s[b + 1]) + s[b + 2]) + s[b + 3]) / denom;
            power[b] = c == 0 ? z : power[b] + z;
        }
    }
    std::vector<double> loud(nb);
    for (long b = 0; b < nb; ++b)
        loud[b] = power[b] > 0.0 ? -0.691 + 10.0 * std::log10(power[b]) : -1000.0;
    double total = 0.0;
    long count = 0;
    for (long b = 0; b < nb; ++b) if (loud[b] > -70.0) { total += power[b]; ++count; }
    if (count == 0) return -1000.0;
    double gate = -0.691 + 10.0 * std::log10(total / (double)count) - 10.0;
    total = 0.0;
    count = 0;
    for (long b = 0; b < nb; ++b)
        if (loud[b] > -70.0 && loud[b] > gate) { total += power[b]; ++count; }
    if (count == 0) return -1000.0;
    return -0.691 + 10.0 * std::log10(total / (double)count);
}

static double loudness_gain(const std::vector<double>& L, const std::vector<double>* R, double target) {
    double lufs = integrated_lufs(L, R);
    if (lufs <= -1000.0) return 1.0;
    return std::pow(10.0, (target - lufs) / 20.0);
}

// mixing.tp_level: max(|x[i]|, |x(i + p)|) over the interpolated points
// (0 outside the buffer); first = 0 takes the max with peak[] already set
static void tp_level(const std::vector<double>& x, std::vector<double>& peak, int first) {
    long n = (long)x.size();
    std::vector<double> pad(n + 2 * TP_HALF, 0.0);
    for (long i = 0; i < n; ++i) pad[TP_HALF - 1 + i] = x[i];
    for (long i = 0; i < n; ++i) {
        double pk = std::fabs(x[i]);
        for (int p = 0; p < TP_PHASES; ++p) {
            double acc = 0.0;
            const double* w = &pad[i];
            for (int j = 0; j < 2 * TP_HALF; ++j) acc = acc + TPK[p][j] * w[j];
            double a = std::fabs(acc);
            if (a > pk) pk = a;
        }
        if (first || pk > peak[i]) peak[i] = pk;
    }
}

// mixing.limit on (x * g): lookahead hold (min over the next LA samples),
// release smoothing, LA-sample moving average, clip to +/-CEILING
static void limit(const std::vector<double>& L, const std::vector<double>* R, double gain,
                  const std::vector<double>& lvl,
                  std::vector<double>& outL, std::vector<double>& outR) {
    size_t n = L.size();
    outL.resize(n);
    for (size_t i = 0; i < n; ++i) outL[i] = L[i] * gain;
    if (R) {
        outR.resize(n);
        for (size_t i = 0; i < n; ++i) outR[i] = (*R)[i] * gain;
    }
    if (n == 0) return;
    std::vector<double> peak(n);
    for (size_t i = 0; i < n; ++i) peak[i] = lvl[i] * gain;
    std::vector<double> need(n, 1.0);
    for (size_t i = 0; i < n; ++i)
        if (peak[i] > CEILING) need[i] = CEILING / peak[i];
    // h[i] = min(need[i .. i+LA-1]) (values past the end are 1 >= need)
    std::vector<double> h(n);
    std::vector<size_t> dq(n);
    size_t head = 0, tail = 0;
    for (size_t ii = n; ii-- > 0;) {
        while (tail > head && need[dq[tail - 1]] >= need[ii]) --tail;
        dq[tail++] = ii;
        while (dq[head] >= ii + (size_t)LA) ++head;
        h[ii] = need[dq[head]];
    }
    double r = 1.0;
    for (size_t i = 0; i < n; ++i) {
        double s = LREL * r + LOMR * h[i];
        r = h[i] < s ? h[i] : s;
        h[i] = r;
    }
    // g[i] = (S[i+LA-1] - S[i-1]) / LA over the prefix sums S of
    // (LA-1 copies of h[0], then h), as numpy.cumsum
    std::vector<double> S(n + LA - 1);
    double acc = 0.0;
    for (long i = 0; i < LA - 1; ++i) { acc += h[0]; S[i] = acc; }
    for (size_t i = 0; i < n; ++i) { acc += h[i]; S[LA - 1 + i] = acc; }
    for (size_t i = 0; i < n; ++i) {
        double lo = i == 0 ? 0.0 : S[i - 1];
        double g = (S[i + LA - 1] - lo) / (double)LA;
        double v = outL[i] * g;
        outL[i] = std::min(std::max(v, -CEILING), CEILING);
        if (R) {
            v = outR[i] * g;
            outR[i] = std::min(std::max(v, -CEILING), CEILING);
        }
    }
}

// mixing.tp_trim: true-peak check on the limited output, uniform trim to TP_CEILING
static void tp_trim(std::vector<double>& L, std::vector<double>* R) {
    size_t n = L.size();
    if (n == 0) return;
    std::vector<double> peak(n);
    tp_level(L, peak, 1);
    if (R) tp_level(*R, peak, 0);
    double tp = 0.0;
    for (size_t i = 0; i < n; ++i) if (peak[i] > tp) tp = peak[i];
    if (tp > TP_CEILING) {
        double s = TP_CEILING / tp;
        for (size_t i = 0; i < n; ++i) L[i] = L[i] * s;
        if (R) for (double& v : *R) v = v * s;
    }
}

// mixing.split_bands: band 0 = AP2 LP1 LP1 x, rest = HP1 HP1 x,
// band 1 = LP2 LP2 rest, band 2 = HP2 HP2 rest (rows lp1 hp1 lp2 hp2 ap2)
static std::vector<double> split_band(const std::vector<double>& x, int b) {
    std::vector<double> y(x);
    if (b == 0) {
        biquad(y, bqs[MB_BQ]); biquad(y, bqs[MB_BQ]); biquad(y, bqs[MB_BQ + 4]);
    } else {
        biquad(y, bqs[MB_BQ + 1]); biquad(y, bqs[MB_BQ + 1]);
        int r = b == 1 ? MB_BQ + 2 : MB_BQ + 3;
        biquad(y, bqs[r]); biquad(y, bqs[r]);
    }
    return y;
}

// mixing.multiband: each band compressed (linked), (low + mid) + high
static void multiband(std::vector<double>& L, std::vector<double>* Rp) {
    std::vector<double> aL, aR;
    for (int b = 0; b < 3; ++b) {
        std::vector<double> bl = split_band(L, b), br;
        if (Rp) br = split_band(*Rp, b);
        std::vector<double> g = comp_gain(bl, Rp ? &br : nullptr, bl.size(), comps[MB_COMP + b]);
        apply_gain(bl, g);
        if (Rp) apply_gain(br, g);
        if (b == 0) {
            aL.swap(bl);
            if (Rp) aR.swap(br);
        } else {
            for (size_t i = 0; i < aL.size(); ++i) aL[i] = aL[i] + bl[i];
            if (Rp) for (size_t i = 0; i < aR.size(); ++i) aR[i] = aR[i] + br[i];
        }
    }
    L.swap(aL);
    if (Rp) Rp->swap(aR);
}

// mixing.saturate, then the SAT_LP_HZ lowpass
static void saturate(std::vector<double>& x) {
    for (double& v : x) {
        double u = v * SAT[0];
        u = u < -1.5 ? -1.5 : (u > 1.5 ? 1.5 : u);
        double s = u - SAT_C3 * (u * u * u);
        v = v * SAT[3] + (s * SAT[1]) * SAT[2];
    }
    biquad(x, bqs[SAT_BQ]);
}

// mixing.master_bus: trim, eq, multiband, glue compressor, saturation,
// width, loudness + limiter
static void master_bus(std::vector<double>& L, std::vector<double>& R) {
    if (L.empty()) return;
    std::vector<double>* Rp = STEREO ? &R : nullptr;
    double g0 = loudness_gain(L, Rp, TRIM_LUFS);
    if (g0 != 1.0) {
        for (double& v : L) v = v * g0;
        if (Rp) for (double& v : R) v = v * g0;
    }
    for (int b = MBQ_LO; b < MBQ_HI; ++b) {
        biquad(L, bqs[b]);
        if (Rp) biquad(R, bqs[b]);
    }
    if (MB_COMP >= 0) multiband(L, Rp);
    if (MCOMP >= 0) {
        std::vector<double> g = comp_gain(L, Rp, L.size(), comps[MCOMP]);
        apply_gain(L, g);
        if (Rp) apply_gain(R, g);
    }
    if (SAT_BQ >= 0) {
        saturate(L);
        if (Rp) saturate(R);
    }
    if (Rp && MWIDTH) {
        for (size_t i = 0; i < L.size(); ++i) {
            double mid = (L[i] + R[i]) * 0.5;
            double side = (L[i] - R[i]) * SIDE_GAIN;
            L[i] = mid + side;
            R[i] = mid - side;
        }
    }
    std::vector<double> lvl(L.size());
    tp_level(L, lvl, 1);
    if (Rp) tp_level(R, lvl, 0);
    double g = loudness_gain(L, Rp, TARGET_LUFS);
    std::vector<double> oL, oR;
    limit(L, Rp, g, lvl, oL, oR);
    for (int p = 1; p < PASSES; ++p) {
        double lufs = integrated_lufs(oL, Rp ? &oR : nullptr);
        if (lufs <= -1000.0) break;
        g = g * std::pow(10.0, (TARGET_LUFS - lufs) / 20.0);
        limit(L, Rp, g, lvl, oL, oR);
    }
    if (MV_HI > MV_LO) {
        apply_auto(oL, MV_LO, MV_HI);
        if (Rp) apply_auto(oR, MV_LO, MV_HI);
    }
    tp_trim(oL, Rp ? &oR : nullptr);
    L.swap(oL);
    if (Rp) R.swap(oR);
}

// -- drum kit voices (reference.kit_voice) --

static inline double decay_env(double t, double length) {
    return std::exp(-6.907755278982137 * t / length);
}

static inline double square_of(double x) {      // np.where(np.mod(x, 1) < 0.5, 1, -1)
    return std::fmod(x, 1.0) < 0.5 ? 1.0 : -1.0;
}

// sin of an exponential pitch glide f_start -> f_end; phase is the running
// sum of the frequency (numpy.cumsum order), as in reference._sweep.
static std::vector<double> sweep(long n, double f_start, double f_end, double sweep_sec) {
    std::vector<double> out(n);
    double acc = 0.0, first = 0.0;
    for (long i = 0; i < n; ++i) {
        double t = (double)i / SAMPLE_RATE;
        double freq = f_end + (f_start - f_end) * std::exp(-t / sweep_sec);
        if (i == 0) first = freq / SAMPLE_RATE;
        acc += freq;
        out[i] = std::sin(2.0 * M_PI * (acc / SAMPLE_RATE - first));
    }
    return out;
}

static std::vector<double> kit_voice(const Kit& k) {
    long n = k.n;
    std::vector<double> noise(n), env(n), wave(n, 0.0);
    for (long i = 0; i < n; ++i) {
        double t = (double)i / SAMPLE_RATE;
        noise[i] = ((double)hash_u32((uint32_t)(k.seed + (unsigned long long)i)) / 4294967295.0) * 2.0 - 1.0;
        env[i] = decay_env(t, k.length);
    }
    auto highpassed = [&](std::vector<double> x, double cutoff) { fx_highpass(x, cutoff); return x; };
    if (k.kind == 0) {                                  // kick
        std::vector<double> s = sweep(n, 150.0, 50.0, 0.05);
        for (long i = 0; i < n; ++i) wave[i] = s[i] * env[i];
    } else if (k.kind == 1) {                           // snare
        std::vector<double> h = highpassed(noise, 1500.0);
        for (long i = 0; i < n; ++i) {
            double t = (double)i / SAMPLE_RATE;
            wave[i] = 0.5 * std::sin(2.0 * M_PI * 185.0 * t) * decay_env(t, 0.1) + 0.7 * h[i] * env[i];
        }
    } else if (k.kind == 2) {                           // rim
        std::vector<double> h = highpassed(noise, 3000.0);
        for (long i = 0; i < n; ++i) {
            double t = (double)i / SAMPLE_RATE;
            wave[i] = (0.6 * std::sin(2.0 * M_PI * 1700.0 * t) + 0.4 * h[i]) * env[i];
        }
    } else if (k.kind == 3) {                           // clap: three bursts, then the tail
        std::vector<double> h = highpassed(noise, 1000.0);
        const double starts[3] = {0.0, 0.011, 0.022};
        for (long i = 0; i < n; ++i) {
            double t = (double)i / SAMPLE_RATE;
            double bursts = 0.0;
            for (double st : starts) {
                double tt = t - st;
                bursts += tt >= 0 ? decay_env(std::max(tt, 0.0), 0.02) : 0.0;
            }
            wave[i] = h[i] * std::max(bursts, 0.3 * env[i]);
        }
    } else if (k.kind == 4) {                           // hats, shaker
        std::vector<double> h = highpassed(noise, k.p0);
        for (long i = 0; i < n; ++i) wave[i] = h[i] * env[i];
    } else if (k.kind == 5) {                           // toms
        std::vector<double> s = sweep(n, k.p0, k.p1, 0.08);
        for (long i = 0; i < n; ++i) wave[i] = s[i] * env[i];
    } else if (k.kind == 6) {                           // crash, ride
        const double partials[5] = {296.0, 383.0, 517.0, 673.0, 811.0};
        std::vector<double> squares(n);
        for (long i = 0; i < n; ++i) {
            double t = (double)i / SAMPLE_RATE, sum = 0.0;
            for (double f : partials) sum += square_of(f * t);
            squares[i] = sum;
        }
        std::vector<double> hn = highpassed(noise, 4000.0);
        std::vector<double> hs = highpassed(squares, 2000.0);
        for (long i = 0; i < n; ++i) wave[i] = (k.p0 * hn[i] + 0.1 * hs[i]) * env[i];
    } else if (k.kind == 7) {                           // tambourine
        std::vector<double> h = highpassed(noise, 6000.0);
        for (long i = 0; i < n; ++i) {
            double t = (double)i / SAMPLE_RATE;
            double jingle = 0.5 + 0.5 * std::sin(2.0 * M_PI * 18.0 * t);
            wave[i] = h[i] * env[i] * jingle;
        }
    } else if (k.kind == 8) {                           // cowbell
        for (long i = 0; i < n; ++i) {
            double t = (double)i / SAMPLE_RATE;
            wave[i] = 0.5 * (square_of(540.0 * t) + square_of(800.0 * t)) * env[i];
        }
    } else {                                            // tabla / mridangam stroke
        // reference._tonal_voice: partials, then glide, then noise, in order
        for (int p = k.part_lo; p < k.part_hi; ++p) {
            const Part& pt = parts[p];
            for (long i = 0; i < n; ++i) {
                double t = (double)i / SAMPLE_RATE;
                wave[i] = wave[i] + pt.amp * std::sin(pt.w * t) * decay_env(t, pt.dec);
            }
        }
        if (k.has_glide) {
            std::vector<double> s = sweep(n, k.g_f0, k.g_f1, k.g_sweep);
            for (long i = 0; i < n; ++i) {
                double t = (double)i / SAMPLE_RATE;
                wave[i] = wave[i] + k.g_amp * s[i] * decay_env(t, k.g_dec);
            }
        }
        if (k.has_noise) {
            std::vector<double> h = k.n_hp > 0 ? highpassed(noise, k.n_hp) : noise;
            if (k.n_lp > 0) fx_lowpass(h, k.n_lp);
            for (long i = 0; i < n; ++i) {
                double t = (double)i / SAMPLE_RATE;
                wave[i] = wave[i] + k.n_amp * h[i] * decay_env(t, k.n_dec);
            }
        }
    }
    double peak = 0.0;
    for (double v : wave) peak = std::max(peak, std::fabs(v));
    if (peak > 0) for (double& v : wave) v = v / peak;
    long m = std::min(n, 22L);                         // 0.5 ms click guard (linspace 0..1)
    for (long i = 0; i < m; ++i) wave[i] *= (i == m - 1) ? 1.0 : (double)i * (1.0 / (double)(m - 1));
    return wave;
}

// reference._mix_events: notes are clipped to the current buffer, drum
// hits ring for the voice's full length and grow the buffer.
static void mix_events(std::vector<double>& b, int lo, int hi, const std::vector<std::vector<double>>& voices) {
    for (int i = lo; i < hi; ++i) {
        const Ev& e = events[i];
        if (e.drum >= 0) {
            const std::vector<double>& v = voices[e.drum];
            size_t end = (size_t)e.start + v.size();
            if (end > b.size()) b.resize(end, 0.0);
            for (size_t s = 0; s < v.size(); ++s) b[e.start + s] += v[s] * e.amp;
        } else if (e.mod >= 0) {
            synth_mod_dispatch(b, e);
        } else if (e.slide) {
            synth_dispatch<1>(b, e);
        } else {
            synth_dispatch<0>(b, e);
        }
    }
}

static void add_into(std::vector<double>& mix, const std::vector<double>& x, double g, int scaled) {
    if (mix.size() < x.size()) mix.resize(x.size(), 0.0);
    if (scaled) for (size_t i = 0; i < x.size(); ++i) mix[i] += x[i] * g;
    else        for (size_t i = 0; i < x.size(); ++i) mix[i] += x[i];
}

int main(int argc, char** argv) {
    const char* out_path = argc > 1 ? argv[1] : "output.wav";
#if defined(__SSE__)
    _mm_setcsr(_mm_getcsr() & ~0x8040u);   // FTZ and DAZ off (see the header)
#endif

    std::vector<std::vector<double>> voices;
    for (int k = 0; k < NUM_KITS; ++k) voices.push_back(kit_voice(kits[k]));

    // duck keys: the key instrument's events, synth only (reference.render_key)
    std::vector<std::vector<double>> key_bufs;
    for (int k = 0; k < NUM_KEYS; ++k) {
        key_bufs.emplace_back(TOTAL_SAMPLES, 0.0);
        mix_events(key_bufs.back(), keys[k].ev_lo, keys[k].ev_hi, voices);
    }

    std::vector<double> left, right;
    std::vector<std::vector<double>> bus_in(NUM_BUSES);
    if (PER_TRACK) {
        for (int t = 0; t < NUM_TRACKS; ++t) {
            const Track& tr = tracks[t];
            std::vector<double> stem(TOTAL_SAMPLES, 0.0);
            mix_events(stem, tr.ev_lo, tr.ev_hi, voices);
            apply_chain(stem, tr.fx_lo, tr.fx_hi);
            // studio chain (mixing.process_track): eq, compressor, duck
            for (int b = tr.bq_lo; b < tr.bq_hi; ++b) biquad(stem, bqs[b]);
            if (tr.comp >= 0) apply_gain(stem, comp_gain(stem, nullptr, stem.size(), comps[tr.comp]));
            if (tr.duck >= 0)
                apply_gain(stem, comp_gain(key_bufs[tr.key], nullptr, stem.size(), comps[tr.duck]));
            // sends and volume automation (reference._volume_and_sends)
            for (int s = tr.snd_lo; s < tr.snd_hi; ++s)
                if (snds[s].pre) add_into(bus_in[snds[s].bus], stem, snds[s].g, 1);
            if (tr.vol_hi > tr.vol_lo) apply_auto(stem, tr.vol_lo, tr.vol_hi);
            for (int s = tr.snd_lo; s < tr.snd_hi; ++s)
                if (!snds[s].pre) add_into(bus_in[snds[s].bus], stem, snds[s].g, 1);
            if (STEREO) {
                add_into(left, stem, tr.left, 1);
                add_into(right, stem, tr.right, 1);
            } else {
                add_into(left, stem, 1.0, 0);
            }
        }
    } else {
        left.assign(TOTAL_SAMPLES, 0.0);
        mix_events(left, 0, NUM_EVENTS, voices);
    }
    // bus returns, centered, in declaration order
    for (int b = 0; b < NUM_BUSES; ++b) {
        if (bus_in[b].empty()) continue;
        apply_chain(bus_in[b], buses[b].fx_lo, buses[b].fx_hi);
        if (STEREO) {
            add_into(left, bus_in[b], RET_L, 1);
            add_into(right, bus_in[b], RET_R, 1);
        } else {
            add_into(left, bus_in[b], 1.0, 0);
        }
    }
    apply_chain(left, GLOBAL_FX_LO, NUM_FX);
    if (STEREO) {
        apply_chain(right, GLOBAL_FX_LO, NUM_FX);
        size_t n = std::max(left.size(), right.size());
        left.resize(n, 0.0);
        right.resize(n, 0.0);
    }

    // the master bus (mixing.master_bus) replaces the normalize
    if (MASTER) master_bus(left, right);
    else if (MV_HI > MV_LO) {
        apply_auto(left, MV_LO, MV_HI);
        if (STEREO) apply_auto(right, MV_LO, MV_HI);
    }

    // normalize to a 0.95 peak (buffer / peak * 0.95), then float32, as
    // reference._normalize; int16 by truncation of x * 32767, as write_wav
    double peak = 0.0;
    for (double v : left) peak = std::max(peak, std::fabs(v));
    for (double v : right) peak = std::max(peak, std::fabs(v));
    size_t frames = left.size();
    int channels = STEREO ? 2 : 1;
    std::vector<int16_t> pcm(frames * channels);
    for (size_t i = 0; i < frames; ++i) {
        for (int c = 0; c < channels; ++c) {
            double v = c == 0 ? left[i] : right[i];
            if (!MASTER && peak > 1e-9) v = v / peak * 0.95;
            float x = (float)v;
            x = std::max(-1.0f, std::min(1.0f, x));
            pcm[i * channels + c] = (int16_t)(x * 32767.0f);
        }
    }

    FILE* f = std::fopen(out_path, "wb");
    if (!f) { std::fprintf(stderr, "failed to open %s for writing\n", out_path); return 1; }
    uint32_t data_bytes = (uint32_t)(pcm.size() * sizeof(int16_t));
    uint16_t num_channels = (uint16_t)channels, bits_per_sample = 16;
    uint32_t byte_rate = SAMPLE_RATE * num_channels * bits_per_sample / 8;
    uint16_t block_align = num_channels * bits_per_sample / 8;
    uint32_t riff_size = 36 + data_bytes, fmt_size = 16, sample_rate_u32 = SAMPLE_RATE;
    uint16_t audio_format = 1;
    std::fwrite("RIFF", 1, 4, f);
    std::fwrite(&riff_size, 4, 1, f);
    std::fwrite("WAVE", 1, 4, f);
    std::fwrite("fmt ", 1, 4, f);
    std::fwrite(&fmt_size, 4, 1, f);
    std::fwrite(&audio_format, 2, 1, f);
    std::fwrite(&num_channels, 2, 1, f);
    std::fwrite(&sample_rate_u32, 4, 1, f);
    std::fwrite(&byte_rate, 4, 1, f);
    std::fwrite(&block_align, 2, 1, f);
    std::fwrite(&bits_per_sample, 2, 1, f);
    std::fwrite("data", 1, 4, f);
    std::fwrite(&data_bytes, 4, 1, f);
    std::fwrite(pcm.data(), sizeof(int16_t), pcm.size(), f);
    std::fclose(f);

    std::printf("wrote %s (%zu samples, %.2f sec%s)\n", out_path, frames,
                (double)frames / SAMPLE_RATE, STEREO ? ", stereo" : "");
    return 0;
}

#pragma GCC pop_options
"""
