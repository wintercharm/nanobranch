"""Adapter for Blaizzy/mlx-vlm (`draft_kind="nanobranch"`).

Uses upstream `verify_forward()` and `SpeculativeCacheTransaction` (plus greedy or
exact point-mass rejection sampling) with zero custom KV-cache layouts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Generator, Optional, Sequence

import numpy as np

from ..core import IssueProfile, NanoBranchBPDAG, NanoBranchPredictor
from ..rejection import verify_burst_exact


class NanoBranchMLXVLM:
    """Drop-in drafter object paired with `draft_kind='nanobranch'` in `mlx-vlm`."""

    requires_greedy_sampling = False  # Supports exact lossless point-mass rejection!

    def __init__(
        self,
        pack_path: Optional[str | Path] = None,
        *,
        max_w: int = 10,
        min_conf: float = 0.58,
        wake_conf: float = 0.68,
        max_cooldown: int = 8,
        profile: Optional[IssueProfile] = None,
    ):
        self.pack_path = Path(pack_path) if pack_path else None
        self.bpdag = NanoBranchBPDAG.open_mmap(self.pack_path) if self.pack_path else None
        self.max_w = int(max_w)
        self.min_conf = float(min_conf)
        self.wake_conf = float(wake_conf)
        self.max_cooldown = int(max_cooldown)
        self.profile = profile or IssueProfile(max_w_1l=self.max_w, min_conf_w1=self.min_conf)
        self.predictor = NanoBranchPredictor(bpdag=self.bpdag, profile=self.profile)
        self.cooldown = 0
        self.miss_streak = 0
        self.total_drafted = 0
        self.total_accepted = 0
        self.total_bursts = 0

    def reset(self, prompt_tokens: Sequence[int], *, keep_tage: bool = True) -> None:
        self.cooldown = 0
        self.miss_streak = 0
        self.predictor.reset_lane(keep_tage=keep_tage)
        self.predictor.ingest_prompt(prompt_tokens, warm_tage=True)

    def propose(self, last_token: int, *, active_lanes: int = 1) -> list[int]:
        if self.cooldown > 0:
            if self.predictor.has_momentum(self.wake_conf):
                self.cooldown = 0
            else:
                self.cooldown -= 1
                return []
        rec_w = self.predictor.recommended_max_w(active_lanes=active_lanes, fallback_max_w=self.max_w)
        toks, confs, _ = self.predictor.predict(int(last_token), max_w=min(self.max_w, rec_w))
        w = self.profile.choose_w(confs, active_lanes=active_lanes, max_w=min(self.max_w, rec_w))
        if w <= 0:
            return []
        return toks[:w]

    def record_outcome(self, emitted_tokens: Sequence[int], n_accepted: int, n_drafted: int) -> None:
        self.predictor.observe_retired(emitted_tokens, update_tage=True)
        if n_drafted > 0:
            self.total_bursts += 1
            self.total_drafted += n_drafted
            self.total_accepted += n_accepted
            if n_accepted == 0:
                self.miss_streak += 1
                self.cooldown = min(self.max_cooldown, 1 << min(self.miss_streak, 4))
            else:
                self.miss_streak = 0
                self.cooldown = 0

    def stats(self) -> dict[str, Any]:
        return {
            "bursts": self.total_bursts,
            "drafted": self.total_drafted,
            "accepted": self.total_accepted,
            "accept_rate": (self.total_accepted / self.total_drafted) if self.total_drafted else 0.0,
            "bpdag": self.predictor.stats(),
        }

    def close(self) -> None:
        self.predictor.close()
        if self.bpdag is not None:
            self.bpdag.close()
            self.bpdag = None


def load_nanobranch_drafter(
    path: str | Path,
    *,
    max_w: int = 10,
    min_conf: float = 0.58,
) -> tuple[NanoBranchMLXVLM, str]:
    """Mirror `mlx_vlm.speculative.drafters.load_drafter()` return contract."""
    return NanoBranchMLXVLM(path, max_w=max_w, min_conf=min_conf), "nanobranch"


def nanobranch_rounds(
    drafter: NanoBranchMLXVLM,
    prompt_tokens: Sequence[int],
    verify_fn: Callable[[list[int]], np.ndarray],
    commit_fn: Callable[[int, int], None],
    *,
    max_tokens: int = 128,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    eos_token_ids: Sequence[int] = (),
    rng: Optional[np.random.Generator] = None,
) -> Generator[tuple[int, bool], None, None]:
    """Framework-agnostic round loop matching `mlx_vlm`'s `SpeculativeCacheTransaction` contract.

    `verify_fn(burst_tokens)` executes one target forward pass returning `[len(burst), V]` logits.
    `commit_fn(keep, burst_len)` commits the first `keep = n_accepted + 1` positions and rolls back the rest.
    """
    if not prompt_tokens:
        return
    eos_set = {int(x) for x in eos_token_ids}
    # Ingest prefix strictly before the final token `cur_tok`
    drafter.reset(prompt_tokens[:-1])
    cur_tok = int(prompt_tokens[-1])
    emitted = 0

    while emitted < max_tokens:
        drafts = drafter.propose(cur_tok, active_lanes=1)
        if len(drafts) > max_tokens - emitted - 1:
            drafts = drafts[: max(0, max_tokens - emitted - 1)]
        burst = [cur_tok] + drafts
        step_logits = np.asarray(verify_fn(burst), dtype=np.float32)
        n_acc, bonus, out_toks = verify_burst_exact(
            step_logits, drafts, temperature=temperature, top_k=top_k, top_p=top_p, rng=rng
        )
        keep = n_acc + 1
        commit_fn(keep, len(burst))
        drafter.record_outcome([cur_tok] + out_toks[:-1], n_acc, len(drafts))

        stop = False
        for i, tok in enumerate(out_toks):
            if emitted >= max_tokens:
                break
            emitted += 1
            yield int(tok), (i < n_acc)
            if int(tok) in eos_set:
                stop = True
                break
        if stop:
            return
        cur_tok = int(bonus)
