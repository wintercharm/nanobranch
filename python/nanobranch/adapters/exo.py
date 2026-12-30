"""Deterministic lockstep Tensor-Parallel adapter for `exo-explore/exo`.

Every TP rank runs an identical integer-deterministic `libnanobranch` instance
(pure C99 Tier-0a BTB + Tier-0b BP-DAG + Tier-1 TAGE, NO floating-point Tier-2).
Given identical committed token IDs, every rank proposes the EXACT SAME burst
`[d_1..d_W]` with ZERO extra Thunderbolt 5 / RDMA all-gather collectives!
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

from ..core import IssueProfile, NanoBranchBPDAG, NanoBranchPredictor


class ExoLockstepNanoBranch:
    """Zero-collective lockstep drafter for distributed `exo` MLX TP workers."""

    def __init__(
        self,
        pack_path: Optional[str | Path] = None,
        *,
        rank: int = 0,
        world_size: int = 1,
        max_w: int = 8,
        min_conf: float = 0.60,
        max_context: int = 262144,
    ):
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.max_w = int(max_w)
        self.min_conf = float(min_conf)
        self.bpdag = NanoBranchBPDAG.open_mmap(pack_path) if pack_path else None
        self.profile = IssueProfile(max_w_1l=self.max_w, min_conf_w1=self.min_conf)
        self.predictor = NanoBranchPredictor(bpdag=self.bpdag, max_context=max_context, profile=self.profile)
        self.cooldown = 0
        self.miss_streak = 0

    def begin(self, prompt_tokens: Sequence[int]) -> None:
        self.cooldown = 0
        self.miss_streak = 0
        # keep_tage=False guarantees exact rank-to-rank determinism across fresh requests
        self.predictor.reset_lane(keep_tage=False)
        self.predictor.ingest_prompt(prompt_tokens, warm_tage=True)

    def propose_lockstep(self, last_token: int) -> list[int]:
        """Deterministic burst proposal identical across all TP ranks (0 collectives)."""
        if self.cooldown > 0:
            if self.predictor.has_momentum(0.68):
                self.cooldown = 0
            else:
                self.cooldown -= 1
                return []
        rec_w = self.predictor.recommended_max_w(active_lanes=1, fallback_max_w=self.max_w)
        toks, confs, _ = self.predictor.predict(int(last_token), max_w=min(self.max_w, rec_w))
        w = self.profile.choose_w(confs, active_lanes=1, max_w=min(self.max_w, rec_w))
        if w <= 0 or confs[0] < self.min_conf:
            return []
        return toks[:w]

    def commit_lockstep(self, retired_tokens: Sequence[int], n_accepted: int, n_drafted: int) -> None:
        """Advance lockstep predictor state on every rank identically."""
        self.predictor.observe_retired(retired_tokens, update_tage=True)
        if n_drafted > 0:
            if n_accepted == 0:
                self.miss_streak += 1
                self.cooldown = min(8, 1 << min(self.miss_streak, 4))
            else:
                self.miss_streak = 0
                self.cooldown = 0

    def close(self) -> None:
        self.predictor.close()
        if self.bpdag is not None:
            self.bpdag.close()
            self.bpdag = None
