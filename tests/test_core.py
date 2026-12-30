"""Unit tests for libnanobranch Python ctypes bindings and IssueProfile."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from nanobranch.core import IssueProfile, NanoBranchPredictor
from nanobranch.tier2 import InstantPrimitiveHead


def test_btb_prediction_and_momentum() -> None:
    pred = NanoBranchPredictor(max_context=4096)
    try:
        seq = [10, 20, 30, 40, 50, 60, 70, 80, 10, 20, 30, 40]
        pred.ingest_prompt(seq, warm_tage=True)
        toks, confs, tiers = pred.predict(-1, max_w=4)
        assert toks == [50, 60, 70, 80]
        assert tiers[0] == 0 and confs[0] > 0.70
        assert pred.has_momentum(0.70) is True
    finally:
        pred.close()


def test_issue_profile_selects_zero_on_low_confidence() -> None:
    prof = IssueProfile()
    assert prof.choose_w([0.20, 0.15, 0.10]) == 0
    assert prof.choose_w([0.92, 0.90, 0.88, 0.85], active_lanes=1, max_w=4) >= 2


def test_universal_288_primitive_instant_head() -> None:
    head = InstantPrimitiveHead(hidden_dim=128, horizon=12, num_prims=288, seed=7)
    rng = np.random.default_rng(7)
    z = rng.standard_normal((12, 128)).astype(np.float32)
    targets = np.arange(12, dtype=np.int32)
    before = head.predict(z)
    assert before.shape == (12, 288)
    for _ in range(5):
        head.update(z, targets, lr=0.05)
    after = head.predict(z)
    assert np.mean(after[np.arange(12), targets]) > np.mean(before[np.arange(12), targets])
