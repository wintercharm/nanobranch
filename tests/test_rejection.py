"""Empirical 50,000-draw proof test of exact point-mass rejection sampling."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from nanobranch.rejection import point_mass_rejection_step, truncated_probs, verify_burst_exact


def test_point_mass_rejection_matches_target_distribution() -> None:
    rng = np.random.default_rng(12345)
    logits = np.array([2.2, 1.5, 0.8, 0.1, -0.5, 1.9, 0.4, -1.2], dtype=np.float32)
    probs = truncated_probs(logits, temperature=1.0, top_k=5, top_p=0.95)
    draft_tok = 0
    n_draws = 50_000
    counts = np.zeros(probs.size, dtype=np.int64)
    for _ in range(n_draws):
        _ok, y = point_mass_rejection_step(probs, draft_tok, rng=rng)
        counts[y] += 1
    emp = counts / n_draws
    max_err = float(np.max(np.abs(emp - probs)))
    assert max_err < 0.008, f"Distribution mismatch: max_err={max_err:.5f}, emp={emp}, probs={probs}"


def test_point_mass_edge_cases() -> None:
    rng = np.random.default_rng(99)
    one_hot = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    ok, y = point_mass_rejection_step(one_hot, 1, rng=rng)
    assert ok is True and y == 1
    ok2, y2 = point_mass_rejection_step(one_hot, 0, rng=rng)
    assert ok2 is False and y2 == 1


def test_verify_burst_exact_greedy() -> None:
    step_logits = np.array(
        [
            [0.0, 5.0, 0.0, 0.0],
            [0.0, 0.0, 5.0, 0.0],
            [0.0, 0.0, 0.0, 5.0],
        ],
        dtype=np.float32,
    )
    n_acc, bonus, emitted = verify_burst_exact(step_logits, [1, 3], temperature=0.0)
    assert n_acc == 1 and bonus == 2 and emitted == [1, 2]
