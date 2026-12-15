import os
import sys
from typing import cast

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest

import transcribe_eval as te
from parser import parse
from semantic import analyze


def test_perfect_match():
    ref = [(0.0, 60), (0.5, 62), (1.0, 64)]
    assert te.prf(ref, list(ref)) == (1.0, 1.0, 1.0)


def test_hand_counted_precision_recall_f1():
    ref = [(0.0, 60), (0.5, 62), (1.0, 64), (1.5, 65)]
    est = [(0.03, 60),    # hit (30 ms late)
           (0.5, 63),     # wrong pitch
           (1.07, 64),    # 70 ms late: miss
           (1.5, 65),     # hit
           (2.0, 67)]     # extra
    p, r, f = te.prf(ref, est)
    assert p == pytest.approx(2 / 5)
    assert r == pytest.approx(2 / 4)
    assert f == pytest.approx(2 * 0.4 * 0.5 / 0.9)


def test_tolerance_is_inclusive_at_50ms():
    assert te.prf([(1.0, 60)], [(1.05, 60)])[2] == 1.0
    assert te.prf([(1.0, 60)], [(1.0501, 60)])[2] == 0.0


def test_each_note_matches_once():
    ref = [(0.0, 60)]
    est = [(0.0, 60), (0.01, 60)]
    p, r, f = te.prf(ref, est)
    assert (p, r) == (0.5, 1.0)


def test_greedy_finds_the_maximum_matching():
    # a naive nearest-first match would pair 0.04 with ref 0.08 and lose one
    ref = [(0.0, 60), (0.08, 60)]
    est = [(0.04, 60), (0.12, 60)]
    assert te.prf(ref, est)[2] == 1.0


def test_empty_inputs_score_zero():
    assert te.prf([], [(0.0, 60)]) == (0.0, 0.0, 0.0)
    assert te.prf([(0.0, 60)], []) == (0.0, 0.0, 0.0)


def test_tempo_error_flags_octaves():
    assert te.tempo_error(100, 101) == (pytest.approx(0.01), False)
    rel, octave = te.tempo_error(100, 200)
    assert rel == pytest.approx(1.0) and octave
    assert te.tempo_error(120, 60)[1]
    assert te.tempo_error(60, 180)[1]
    assert not te.tempo_error(100, 130)[1]


def test_ground_truth_skips_rests_and_drums_and_dedups_unisons():
    src = """tempo 120
instrument a = sine
instrument b = square
instrument n = noise
pattern p {
  note C4 : 1
  rest : 1
  note E4 : 1
}
play a p
play b p
play n p
"""
    gt = te.ground_truth(analyze(parse(src)))
    assert gt == [(0.0, 60), (1.0, 64)]
    assert te.ground_truth(analyze(parse(src)), {"a"}) == [(0.0, 60), (1.0, 64)]


def test_triplet_beats_found_in_score():
    src = """tempo 60
instrument a = sine
pattern p {
  note C4 : 1
  note C4 : 1/3
  note D4 : 1/3
  note E4 : 1/3
}
play a p
"""
    assert te.triplet_beats(analyze(parse(src))) == {1}


def test_summarize_ignores_missing():
    assert te.summarize([{"f1": 0.5}, {"f1": None}, {"f1": 1.0}]) == 0.75
    assert te.summarize([]) is None


def _mir_eval_f1(ref, est):
    import mir_eval
    def arrays(notes):
        on = np.array([t for t, _ in notes], dtype=float)
        iv = np.stack([on, on + 0.1], axis=1) if len(on) else np.zeros((0, 2))
        hz = np.array([440.0 * 2 ** ((m - 69) / 12) for _, m in notes], dtype=float)
        return iv, hz
    ri, rp = arrays(ref)
    ei, ep = arrays(est)
    return mir_eval.transcription.precision_recall_f1_overlap(
        # offset_ratio=None (ignore offsets) is documented, but typed float in mir_eval
        ri, rp, ei, ep, onset_tolerance=0.05, offset_ratio=cast(float, None))[:3]


def test_matches_mir_eval_on_random_cases():
    pytest.importorskip("mir_eval")
    rng = np.random.default_rng(1234)
    for case in range(20):
        n_ref = int(rng.integers(5, 40))
        ref = [(float(t), int(m)) for t, m in zip(rng.uniform(0, 8, n_ref),
                                                    rng.integers(55, 67, n_ref))]
        est = []
        for t, m in ref:
            if rng.random() < 0.75:   # detected, maybe off in time or pitch
                est.append((max(0.0, t + float(rng.normal(0, 0.04))),
                            m + int(rng.choice([0, 0, 0, 0, 1, -1, 12]))))
        n_fp = int(rng.integers(0, 10))
        est += [(float(t), int(m)) for t, m in zip(rng.uniform(0, 8, n_fp),
                                                    rng.integers(55, 67, n_fp))]
        ours = te.prf(ref, est)
        theirs = _mir_eval_f1(ref, est)
        assert np.allclose(ours, theirs, atol=1e-9), (case, ours, theirs)
