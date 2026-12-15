"""Drum transcription (transcribe_poly.detect_drums / quantize_drums) and
stem-based transcription (transcribe_stems) on synthetic kit renders.

Measured on these renders when the thresholds were set: kit hit F1
(50 ms, piece class) 0.84 with the reference synth and 0.77 with
FluidR3 sf2; the asserts leave about 0.1 of headroom."""

import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

import numpy as np
import pytest

import reference
import transcribe_eval as te
import transcribe_poly as tp
from parser import parse
from semantic import analyze

SR = tp.ANALYSIS_SR

KIT = """tempo 100
time 4/4
instrument d = kit
pattern a {
  hit [kick, crash] : 1/2
  hit hihat : 1/2
  hit [snare, hihat] : 1/2
  hit hihat : 1/2
  hit [kick, hihat] : 1/2
  hit kick : 1/2
  hit [snare, hihat] : 1/2
  hit openhat : 1/2
}
pattern b {
  hit [kick, hihat] : 1/2
  hit hihat : 1/4
  hit hihat : 1/4
  hit [snare, hihat] : 1/2
  hit hihat : 1/2
  hit [kick, hihat] : 1/2
  hit [kick, hihat] : 1/2
  hit [snare, hihat] : 1/2
  hit snare : 1/4
  hit snare : 1/4
}
pattern song { repeat 2 { use a
 use b } }
play d song at bar 1
"""

BASS = """tempo 100
time 4/4
instrument bass = saw
pattern bl { repeat 4 { note C2 : 1
 note C2 : 1/2
 note G2 : 1/2
 note A2 : 1
 note F2 : 1 } }
play bass bl at bar 1
"""

KEYS = """tempo 100
time 4/4
instrument lead = triangle
pattern ml { repeat 2 { note E5 : 1
 note G5 : 1
 note A5 : 1
 note C6 : 1
 note B5 : 2
 note G5 : 2 } }
play lead ml at bar 1
"""


def _synth(src):
    res = analyze(parse(src))
    y = np.asarray(reference.render_tracks(res, sample_rate=SR), dtype=np.float32)
    return res, (y.mean(axis=1) if y.ndim == 2 else y)


def _sf2(res):
    try:
        import sf2_render
        sf2_render._import_tinysoundfont()
    except Exception as e:
        pytest.skip(f"sf2 renderer unavailable: {e}")
    sf = "/usr/share/sounds/sf2/FluidR3_GM.sf2"
    if not os.path.isfile(sf):
        sf = sf2_render.find_default_soundfont()
    if not sf:
        pytest.skip("no soundfont")
    y = np.asarray(sf2_render.render_sf2(res, soundfont=sf, sample_rate=SR), dtype=np.float32)
    return y.mean(axis=1) if y.ndim == 2 else y


def _f1(res, y):
    ref = te.drum_ground_truth(res)
    est = [(h.onset, h.piece) for h in tp.detect_drums(y, SR)]
    return te.drum_prf(ref, est)[2], te.drum_prf(ref, est, classes=False)[2]


def test_detect_drums_synth_kit():
    res, y = _synth(KIT)
    f1, any_f1 = _f1(res, y)
    assert f1 >= 0.75, f1
    assert any_f1 >= 0.85, any_f1


def test_detect_drums_sf2_kit():
    res = analyze(parse(KIT))
    f1, any_f1 = _f1(res, _sf2(res))
    assert f1 >= 0.65, f1
    assert any_f1 >= 0.8, any_f1


def test_detect_drums_finds_kick_and_snare_classes():
    res, y = _synth(KIT)
    pieces = {h.piece for h in tp.detect_drums(y, SR)}
    assert {"kick", "snare", "hihat"} <= pieces


def test_detect_drums_silence_and_short_input():
    assert tp.detect_drums(np.zeros(SR, np.float32), SR) == []
    assert tp.detect_drums(np.ones(100, np.float32), SR) == []


def test_drum_prf_classes():
    ref = [(0.0, "kick"), (0.5, "snare"), (1.0, "hihat")]
    assert te.drum_prf(ref, ref)[2] == 1.0
    swapped = [(0.0, "snare"), (0.5, "kick"), (1.0, "hihat")]
    assert te.drum_prf(ref, swapped)[2] == pytest.approx(1 / 3)
    assert te.drum_prf(ref, swapped, classes=False)[2] == 1.0
    assert te.drum_prf(ref, [(0.0, "lowtom")])[0] == 1.0   # lowtom scores as kick


def test_quantize_drums_merges_hits_on_one_position():
    beats = np.arange(8) * 0.5
    hits = [tp.DrumHit(0.01, "kick", 1.0), tp.DrumHit(0.0, "hihat", 0.4),
            tp.DrumHit(0.26, "hihat", 0.5), tp.DrumHit(0.49, "snare", 0.8)]
    q = tp.quantize_drums(hits, beats, sub=4)
    assert [(float(d.start), d.pieces) for d in q] == [
        (0.0, ("kick", "hihat")), (0.5, ("hihat",)), (1.0, ("snare",))]
    assert q[0].vel == 1.0


def test_transcribe_stems_drums_and_gains():
    res_k, yk = _synth(KIT)
    _rb, yb = _synth(BASS)
    _rm, ym = _synth(KEYS)
    n = max(len(yk), len(yb), len(ym))
    pad = lambda y: np.pad(y, (0, n - len(y)))   # noqa: E731
    tr = tp.transcribe_stems({"drums": (pad(yk), SR), "bass": (pad(0.5 * yb), SR),
                              "other": (pad(ym), SR), "vocals": (np.zeros(n, np.float32), SR)},
                             method="cqt", tempo_bpm=100)
    assert "vocals" not in tr.stems and "drums" in tr.stems
    assert tr.drums and abs(tr.tempo_bpm - 100) < 1
    assert 0.25 <= tr.gains.get("drums", 1.0) <= 1.0
    # drum hits on the quantized grid still match the source pattern
    ref = te.drum_ground_truth(res_k)
    assert te.drum_prf(ref, tr.drums_sec(), classes=False)[2] >= 0.8
    text = tr.to_tune("v2")
    assert "instrument drums = kit" in text and "hit " in text
    compiled = analyze(parse(text))
    assert te.drum_prf(ref, te.drum_ground_truth(compiled), classes=False)[2] >= 0.8
    assert compiled.tracks is not None
    assert any(t.instrument == "bass" for t in compiled.tracks)


def test_transcribe_stems_quiet_drum_stem_is_skipped():
    _r, ym = _synth(KEYS)
    tr = tp.transcribe_stems({"drums": (np.zeros_like(ym), SR), "other": (ym, SR)},
                             method="cqt", tempo_bpm=100)
    assert not tr.drums and "drums" not in tr.stems
    text = tr.to_tune("v2")
    assert "= kit" not in text and "Drums are not transcribed" in text
    analyze(parse(text))


def test_transcribe_stems_legacy_syntax_compiles():
    _rk, yk = _synth(KIT)
    _rm, ym = _synth(KEYS)
    n = max(len(yk), len(ym))
    tr = tp.transcribe_stems({"drums": (np.pad(yk, (0, n - len(yk))), SR),
                              "other": (np.pad(ym, (0, n - len(ym))), SR)},
                             method="cqt", tempo_bpm=100)
    text = tr.to_tune("legacy")
    assert "hit " not in text
    analyze(parse(text))


def test_transcribe_stems_drum_stem_only():
    res, yk = _synth(KIT)
    tr = tp.transcribe_stems({"drums": (yk, SR)}, method="cqt", tempo_bpm=100)
    assert tr.drums and tr.stems == ("drums",)
    compiled = analyze(parse(tr.to_tune("v2")))
    ref = te.drum_ground_truth(res)
    assert te.drum_prf(ref, te.drum_ground_truth(compiled), classes=False)[2] >= 0.8


HATS_FAST = """tempo 170
time 4/4
instrument d = kit
pattern h { repeat 16 { hit [kick, hihat] : 1/4
 hit hihat : 1/4
 hit [snare, hihat] : 1/4
 hit hihat : 1/4 } }
play d h at bar 1
"""


def test_fast_16th_hihats_survive_the_duplicate_drop():
    # 16ths at 170 bpm are 88 ms apart, inside DRUM_DUP_GAP (0.1 s): once
    # the tempo is known the hits are found again with a gap under a 16th
    res, yk = _synth(HATS_FAST)
    ref = [r for r in te.drum_ground_truth(res) if r[1] == "hihat"]
    plain = [h for h in tp.detect_drums(yk, SR) if h.piece in ("hihat", "openhat")]
    assert len(plain) < 0.9 * len(ref), (len(plain), len(ref))   # the plain 0.1 s gap drops some
    tr = tp.transcribe_stems({"drums": (yk, SR)}, method="cqt", tempo_bpm=170)
    hats = [h for h in tr.drums_sec() if h[1] in ("hihat", "openhat")]
    assert len(hats) >= 0.9 * len(ref), (len(hats), len(ref))


def test_drop_near_duplicates_uses_the_given_gap():
    hits = [[0.0, "hihat", 1.0, 0, 2], [0.09, "hihat", 0.9, 8, 2], [0.09, "kick", 0.5, 8, 0]]
    assert len(tp._drop_near_duplicates([list(h) for h in hits], 0.1)) == 2
    assert len(tp._drop_near_duplicates([list(h) for h in hits], 0.07)) == 3


def test_percussive_share_kit_vs_pitched():
    _rk, yk = _synth(KIT)
    _rm, ym = _synth(KEYS)
    n = min(len(yk), len(ym))
    assert tp.percussive_share(ym) < 0.02
    # keys mixed under the kit at about the level of g4 (eval)
    assert tp.percussive_share(0.25 * ym[:n] + yk[:n]) >= tp.DRUM_FALLBACK_SHARE
    assert tp.percussive_share(np.zeros(SR, np.float32)) == 0.0


def test_transcribe_stems_kit_left_in_other_falls_back_to_the_mix(monkeypatch):
    # the separator put the kit in "other" and left the drum stem silent
    res_k, yk = _synth(KIT)
    _rm, ym = _synth(KEYS)
    n = max(len(yk), len(ym))
    other = np.pad(yk, (0, n - len(yk))) + 0.25 * np.pad(ym, (0, n - len(ym)))
    stems = {"drums": (np.zeros(n, np.float32), SR), "other": (other, SR)}
    tr = tp.transcribe_stems(stems, method="cqt", tempo_bpm=100)
    assert tr.drums and "drums" not in tr.stems
    ref = te.drum_ground_truth(res_k)
    assert te.drum_prf(ref, tr.drums_sec(), classes=False)[2] >= 0.6
    assert "instrument drums = kit" in tr.to_tune("v2")
    monkeypatch.setattr(tp, "DRUM_FALLBACK", False)
    assert not tp.transcribe_stems(stems, method="cqt", tempo_bpm=100).drums


def test_mix_fallback_masks_pitched_parts():
    """Drums read from a full synth mix (the stems fallback): strums, pad
    and lead read as hihats and kicks unless the pitched parts are masked
    out (DRUM_FALLBACK_HPSS) and the thresholds raised (DRUM_FALLBACK_THRESH)."""
    with open(os.path.join(ROOT, "examples", "eval", "g4_full_band.tune")) as f:
        res, y = _synth(f.read())
    ref = te.drum_ground_truth(res)

    def f1(**kw):
        est = [(h.onset, h.piece) for h in tp.detect_drums(y, SR, **kw)]
        return te.drum_prf(ref, est)[2]

    plain = f1()
    masked = f1(percussive=True, thresh_scale=tp.DRUM_FALLBACK_THRESH)
    assert masked >= plain + 0.1, (plain, masked)
