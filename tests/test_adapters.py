"""Unit tests for mlx_vlm, mlx_lm, and 4-rank deterministic lockstep Exo adapters."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from nanobranch.adapters.exo import ExoLockstepNanoBranch
from nanobranch.adapters.mlx_lm import nanobranch_generate_step
from nanobranch.adapters.mlx_vlm import NanoBranchMLXVLM, nanobranch_rounds


class _MockCache:
    def __init__(self) -> None:
        self.offset = 0

    def trim(self, n: int) -> None:
        self.offset = max(0, self.offset - n)


def test_mlx_vlm_adapter_rounds_exact() -> None:
    # Deterministic sequence model: token t predicts (t + 1) % 32
    prompt = [1, 2, 3, 4, 5, 6, 7, 1, 2, 3, 4]
    commits: list[tuple[int, int]] = []

    def verify_fn(burst: list[int]) -> np.ndarray:
        out = np.full((len(burst), 32), -10.0, dtype=np.float32)
        for i, t in enumerate(burst):
            out[i, (t + 1) % 32] = 10.0
        return out

    def commit_fn(keep: int, blen: int) -> None:
        assert 1 <= keep <= blen
        commits.append((keep, blen))

    dr = NanoBranchMLXVLM(None, max_w=4, min_conf=0.50)
    try:
        gen = [tok for tok, _from_d in nanobranch_rounds(dr, prompt, verify_fn, commit_fn, max_tokens=10)]
        assert gen == [(prompt[-1] + 1 + i) % 32 for i in range(10)]
        assert any(blen > 1 for _k, blen in commits), "Expected at least one multi-token speculative burst"
    finally:
        dr.close()


def test_mlx_lm_cacheless_stepper_and_trim() -> None:
    prompt = [10, 11, 12, 13, 14, 15, 10, 11, 12, 13]
    cache = _MockCache()

    def fwd_fn(burst: list[int], c: _MockCache) -> np.ndarray:
        c.offset += len(burst)
        out = np.full((len(burst), 32), -10.0, dtype=np.float32)
        for i, t in enumerate(burst):
            out[i, (t + 1) % 32 if t < 15 else 10] = 10.0
        return out

    steps = list(nanobranch_generate_step(prompt, fwd_fn, cache, max_tokens=8, max_w=4, min_conf=0.50))
    assert len(steps) == 8
    assert cache.offset == 8


def test_exo_four_rank_lockstep_determinism() -> None:
    ranks = [ExoLockstepNanoBranch(None, rank=r, world_size=4, max_w=6, min_conf=0.55) for r in range(4)]
    try:
        prompt = [5, 6, 7, 8, 9, 10, 11, 5, 6, 7, 8]
        for rk in ranks:
            rk.begin(prompt)
        proposals = [rk.propose_lockstep(9) for rk in ranks]
        assert len(proposals[0]) > 0
        assert all(p == proposals[0] for p in proposals), f"TP ranks diverged: {proposals}"
        for rk in ranks:
            rk.commit_lockstep(proposals[0], len(proposals[0]), len(proposals[0]))
    finally:
        for rk in ranks:
            rk.close()
