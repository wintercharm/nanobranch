"""Framework-agnostic Multi-Lane Asymmetric Reorder Buffer (ROB) scheduler (`R_total <= 128`).

Designed for external inference engines (MLX, TensorFold, vLLM, SGLang, llama.cpp) implementing
single-pass verification across ``1..64`` concurrent lanes with asymmetric per-lane draft counts:
  - Allocates spare draft slots greedily to whichever lane maximizes ``E[accepted_tok / ms]``,
    dropping uncertain prose lanes cleanly to ``W_b = 0``.
  - Supports mixed greedy (``temp = 0``) and exact lossless point-mass rejection (``temp > 0``)
    batches inside one unified forward pass.
  - Enforces the mandatory rollback ordering invariant:
    **``commit_fn(keeps)`` ALWAYS executes BEFORE ``predictor.observe_retired()``**.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .core import IssueProfile, NB_MAX_DRAFT, NanoBranchPredictor
from .rejection import verify_burst_exact

# Measured AC-Power Apple M5 Max piecewise-optimal ROB curves (robwide R=1..11, robnax R=12..32).
_M5_MAX_QWEN38_16K_MS: tuple[float, ...] = (
    17.80, 20.85, 24.73, 28.25,
    32.08, 35.68, 39.50, 43.65, 48.31, 56.74, 69.75, 71.70,
    74.93, 78.60, 83.19, 88.01,
    93.26, 98.52, 103.77, 109.02,
    113.73, 118.44, 123.15, 127.86,
    131.73, 135.61, 139.48, 143.36,
    147.23, 151.10, 154.98, 158.85,
)

_M5_MAX_QWEN4_35B_4K_MS: tuple[float, ...] = (
    10.37, 12.93, 15.22, 17.51,
    18.61, 20.23, 22.27, 24.31, 26.93, 29.12, 30.39, 34.05,
    35.45, 36.85, 38.24, 39.64,
    41.60, 43.56, 45.52, 47.48,
    48.84, 50.19, 51.55, 52.90,
    53.92, 54.94, 55.96, 56.99,
    58.01, 59.03, 60.05, 61.07,
)


@dataclass
class MultiLaneIssueProfile(IssueProfile):
    """Multi-lane marginal-benefit ROB allocator scaling cleanly to ``64`` lanes / ``R_total <= 128``."""

    t_curve_ms: tuple[float, ...] = _M5_MAX_QWEN38_16K_MS
    t_replay_per_lane_ms: float = 0.75
    t_multilane_base_extra_ms: float = 0.93
    t_multilane_qsa_extra_ms: float = 1.35
    t_multilane_dense_extra_ms: float = 0.20

    @classmethod
    def for_m5_max_robnax(cls, model: str = "qwen38") -> "MultiLaneIssueProfile":
        """Preset calibrated to measured AC-Power Apple M5 Max ``robwide + robnax`` (`R=1..32`)."""
        key = str(model).lower()
        if "35b" in key or "qwen4" in key:
            return cls(
                t1_ms=_M5_MAX_QWEN4_35B_4K_MS[0],
                t_per_extra_ms=1.64,
                t_replay_ms=0.65,
                t_replay_per_lane_ms=0.45,
                t_multilane_base_extra_ms=0.45,
                t_multilane_qsa_extra_ms=0.70,
                t_multilane_dense_extra_ms=0.15,
                max_w_1l=10,
                max_w_ml=4,
                min_conf_w1=0.55,
                t_curve_ms=_M5_MAX_QWEN4_35B_4K_MS,
            )
        return cls(
            t1_ms=_M5_MAX_QWEN38_16K_MS[0],
            t_per_extra_ms=4.55,
            t_replay_ms=1.01,
            t_replay_per_lane_ms=0.75,
            t_multilane_base_extra_ms=0.93,
            t_multilane_qsa_extra_ms=1.35,
            t_multilane_dense_extra_ms=0.20,
            max_w_1l=10,
            max_w_ml=4,
            min_conf_w1=0.55,
            t_curve_ms=_M5_MAX_QWEN38_16K_MS,
        )

    @classmethod
    def for_m5_ultra_robnax(cls) -> "MultiLaneIssueProfile":
        """Conservative M5 Ultra (80-core, ~1.2 TB/s) starting preset for `R <= 64` experiments."""
        return cls.for_linear_cost(t_base_ms=10.5, t_per_row_ms=1.25, t_replay_ms=0.55, max_rows=64)

    @classmethod
    def for_linear_cost(
        cls,
        t_base_ms: float,
        t_per_row_ms: float,
        t_replay_ms: float = 0.0,
        *,
        max_rows: int = 128,
        max_w_1l: int = 10,
        max_w_ml: int = 4,
        min_conf_w1: float = 0.55,
    ) -> "MultiLaneIssueProfile":
        """Build a linear verify cost profile for any CUDA/Metal/GGML engine (`R = 1..max_rows`)."""
        n = max(2, min(128, int(max_rows)))
        curve = tuple(float(t_base_ms) + i * float(t_per_row_ms) for i in range(n))
        return cls(
            t1_ms=float(t_base_ms),
            t_per_extra_ms=float(t_per_row_ms),
            t_replay_ms=float(t_replay_ms),
            t_replay_per_lane_ms=float(t_replay_ms),
            t_multilane_base_extra_ms=0.0,
            t_multilane_qsa_extra_ms=0.0,
            t_multilane_dense_extra_ms=0.0,
            max_w_1l=int(max_w_1l),
            max_w_ml=int(max_w_ml),
            min_conf_w1=float(min_conf_w1),
            t_curve_ms=curve,
        )

    def verify_ms(self, r: int) -> float:
        idx = max(0, int(r) - 1)
        if idx < len(self.t_curve_ms):
            return self.t_curve_ms[idx]
        slope = (self.t_curve_ms[-1] - self.t_curve_ms[-2]) if len(self.t_curve_ms) >= 2 else self.t_per_extra_ms
        return self.t_curve_ms[-1] + (idx - (len(self.t_curve_ms) - 1)) * max(0.0, slope)

    def _multilane_ms(self, n_lanes: int, total_rows: int, *, is_sparse: bool) -> float:
        base = self.verify_ms(total_rows)
        if n_lanes <= 1:
            return base
        extra = self.t_multilane_qsa_extra_ms if is_sparse else self.t_multilane_dense_extra_ms
        return base + (n_lanes - 1) * self.t_multilane_base_extra_ms + max(0, total_rows - n_lanes) * extra

    def choose_multi_lane_w(
        self,
        confs_per_lane: Sequence[Sequence[float]],
        *,
        max_total_rows: int = 32,
        max_w_per_lane: Optional[int] = None,
        is_sparse: bool = True,
        min_conf_w1: Optional[float] = None,
    ) -> list[int]:
        """Greedy asymmetric slot allocator across ``1..64`` lanes (`sum(1 + W_b) <= max_total_rows`)."""
        n_lanes = len(confs_per_lane)
        if n_lanes == 0:
            return []
        row_cap = min(128, max(n_lanes, int(max_total_rows)))
        gate_w1 = self.min_conf_w1 if min_conf_w1 is None else float(min_conf_w1)
        if n_lanes == 1:
            cap = min(max(0, row_cap - 1), self.max_w_1l if max_w_per_lane is None else int(max_w_per_lane))
            prev_min = self.min_conf_w1
            try:
                self.min_conf_w1 = gate_w1
                return [self.choose_w(confs_per_lane[0], active_lanes=1, max_w=cap)]
            finally:
                self.min_conf_w1 = prev_min

        if n_lanes >= int(max_total_rows):
            return [0] * n_lanes
        lane_cap = min(
            NB_MAX_DRAFT,
            self.max_w_ml if max_w_per_lane is None else int(max_w_per_lane),
        )

        ws = [0] * n_lanes
        cum_prods = [1.0] * n_lanes
        exp_toks = float(n_lanes)
        total_rows = n_lanes
        cur_ms_per_tok = self._multilane_ms(n_lanes, total_rows, is_sparse=is_sparse) / exp_toks

        while total_rows < row_cap:
            best_b = -1
            best_delta = 0.0
            best_p = 0.0
            for b in range(n_lanes):
                wb = ws[b]
                cb = confs_per_lane[b]
                if wb >= lane_cap or wb >= len(cb):
                    continue
                p_next = max(0.0, min(1.0, float(cb[wb])))
                if wb == 0 and p_next < gate_w1:
                    continue
                delta = cum_prods[b] * p_next
                if delta > best_delta:
                    best_delta = delta
                    best_b = b
                    best_p = p_next
            if best_b < 0 or best_delta <= 0.0:
                break

            new_rows = total_rows + 1
            new_exp = exp_toks + best_delta
            new_prod_b = cum_prods[best_b] * best_p
            replay = 0.0
            for b in range(n_lanes):
                w_cand = ws[b] + (1 if b == best_b else 0)
                if w_cand > 0:
                    p_acc = new_prod_b if b == best_b else cum_prods[b]
                    replay += (1.0 - p_acc) * self.t_replay_per_lane_ms
            cand_ms_per_tok = (self._multilane_ms(n_lanes, new_rows, is_sparse=is_sparse) + replay) / new_exp
            if cand_ms_per_tok < cur_ms_per_tok:
                ws[best_b] += 1
                cum_prods[best_b] = new_prod_b
                exp_toks = new_exp
                total_rows = new_rows
                cur_ms_per_tok = cand_ms_per_tok
            else:
                break
        return ws


@dataclass
class LaneROBState:
    """Per-lane NanoBranch predictor, optional Tier-2 adapter, cooldown, and sampling state."""

    predictor: NanoBranchPredictor
    tier2: Any = None
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    tier2_residual_max_w: int = 1
    wake_conf: float = 0.68
    recent_tokens: list[int] = field(default_factory=list)
    cooldown_left: int = 0
    miss_streak: int = 0
    bursts: int = 0
    drafted: int = 0
    accepted: int = 0
    tier2_bursts: int = 0

    def ingest_prompt(self, prompt_tokens: Sequence[int]) -> None:
        self.cooldown_left = 0
        self.miss_streak = 0
        self.recent_tokens = [int(t) for t in prompt_tokens[-64:]]
        self.predictor.reset_lane(keep_tage=True)
        self.predictor.ingest_prompt(prompt_tokens, warm_tage=True)
        if self.tier2 is not None:
            self.tier2.ingest_prompt(prompt_tokens)

    def has_wake_signal(self) -> bool:
        if self.predictor.has_momentum(self.wake_conf):
            return True
        if self.tier2 is not None and self.miss_streak <= 1 and self.tier2.has_ftq_ready():
            return True
        return False


class MultiLaneROBScheduler:
    """Engine-agnostic multi-lane asymmetric ROB driver (1..64 lanes, greedy + sampled mixed)."""

    def __init__(
        self,
        profile: Optional[MultiLaneIssueProfile] = None,
        *,
        max_total_rows: int = 32,
        max_w_per_lane: int = 4,
        max_w_single: int = 10,
        sampled_min_conf: float = 0.65,
        cooldown_base: int = 1,
    ):
        self.profile = profile or MultiLaneIssueProfile.for_m5_max_robnax()
        self.max_total_rows = int(max_total_rows)
        self.max_w_per_lane = int(max_w_per_lane)
        self.max_w_single = int(max_w_single)
        self.sampled_min_conf = float(sampled_min_conf)
        self.cooldown_base = max(0, int(cooldown_base))

    def step(
        self,
        lanes: Sequence[LaneROBState],
        current_tokens: Sequence[int],
        verify_multi_fn: Callable[[list[list[int]]], list[np.ndarray]],
        commit_fn: Callable[[list[int]], None],
        *,
        is_sparse: bool = True,
        stop_ids: Optional[set[int]] = None,
        max_new_per_lane: Optional[Sequence[int]] = None,
    ) -> tuple[list[list[int]], list[int], list[int]]:
        """Execute one asymmetric multi-lane ROB step.

        ``verify_multi_fn(bursts)`` takes ``L`` token lists ``[t0_b, d1_b, ..., dW_b]`` and
        returns ``L`` logit arrays shaped ``[1 + W_b, vocab_size]``.
        ``commit_fn(keeps)`` is ALWAYS invoked BEFORE updating predictors/Tier-2.

        Returns ``(emitted_per_lane, next_t0_per_lane, keeps)``.
        """
        n_lanes = len(lanes)
        if n_lanes == 0:
            return [], [], []
        if len(current_tokens) != n_lanes:
            raise ValueError(f"Expected {n_lanes} current_tokens, got {len(current_tokens)}")
        stops = stop_ids or set()
        max_w_cfg = self.max_w_single if n_lanes == 1 else self.max_w_per_lane

        # 1. Zero-sync momentum / FTQ wakeup & per-lane prediction
        cand_toks: list[list[int]] = []
        cand_confs: list[list[float]] = []
        prof_confs: list[list[float]] = []
        cand_t2: list[bool] = []
        lane_caps: list[int] = []
        ftq_feats: list[Optional[dict[int, np.ndarray]]] = []

        for b, st in enumerate(lanes):
            t0 = int(current_tokens[b])
            rem = (int(max_new_per_lane[b]) - 1) if max_new_per_lane is not None else max_w_cfg
            if rem <= 0 or t0 in stops:
                cand_toks.append([]); cand_confs.append([]); prof_confs.append([])
                cand_t2.append(False); lane_caps.append(0); ftq_feats.append(None)
                continue

            if self.cooldown_base > 0 and st.cooldown_left > 0 and not st.has_wake_signal():
                st.cooldown_left -= 1
                cand_toks.append([]); cand_confs.append([]); prof_confs.append([])
                cand_t2.append(False); lane_caps.append(0); ftq_feats.append(None)
                continue

            rec_w = st.predictor.recommended_max_w(active_lanes=n_lanes, fallback_max_w=max_w_cfg)
            cap_b = min(max_w_cfg, rec_w, rem)
            toks, confs, _tiers = st.predictor.predict(extra_tok=t0, max_w=cap_b) if cap_b > 0 else ([], [], [])
            used_t2 = False
            feat_map: Optional[dict[int, np.ndarray]] = None

            if not toks and st.tier2 is not None and st.tier2.backbone is not None and cap_b > 0:
                ftq = st.tier2.pop_ftq(t0)
                if ftq is not None:
                    t2_t, t2_c, z_f = ftq
                    toks, confs = t2_t[: st.tier2_residual_max_w], t2_c[: st.tier2_residual_max_w]
                    feat_map = {t0: z_f}
                    used_t2 = bool(toks)
                else:
                    t2_t, t2_c, z_f = st.tier2.predict_tokens(
                        st.recent_tokens + [t0], max_w=min(cap_b, st.tier2_residual_max_w)
                    )
                    if t2_t and z_f is not None:
                        toks, confs = t2_t, t2_c
                        feat_map = {t0: z_f}
                        used_t2 = True

            if st.temperature > 0.0:
                if not confs or confs[0] < self.sampled_min_conf:
                    p_confs: list[float] = []
                    cap_b = 0
                elif st.temperature >= 0.7:
                    p_confs = [c * 0.90 for c in confs]
                else:
                    p_confs = list(confs)
            else:
                p_confs = list(confs)

            cand_toks.append(toks)
            cand_confs.append(confs)
            prof_confs.append(p_confs)
            cand_t2.append(used_t2)
            lane_caps.append(cap_b)
            ftq_feats.append(feat_map)

        # 2. Asymmetric marginal-benefit slot allocation across all active lanes
        ws = self.profile.choose_multi_lane_w(
            prof_confs,
            max_total_rows=self.max_total_rows,
            max_w_per_lane=max_w_cfg,
            is_sparse=is_sparse,
        )
        ws = [min(ws[b], lane_caps[b], len(cand_toks[b])) for b in range(n_lanes)]

        bursts = [[int(current_tokens[b])] + cand_toks[b][: ws[b]] for b in range(n_lanes)]
        logits_per_lane = verify_multi_fn(bursts)

        # 3. Exact greedy OR point-mass rejection per lane
        emitted_per_lane: list[list[int]] = []
        next_t0s: list[int] = []
        keeps: list[int] = []

        for b, st in enumerate(lanes):
            drafts = cand_toks[b][: ws[b]]
            n_acc, bonus, chunk = verify_burst_exact(
                logits_per_lane[b],
                drafts,
                temperature=st.temperature,
                top_k=st.top_k,
                top_p=st.top_p,
                rng=st.rng,
            )
            stop_pos = next((i for i, tok in enumerate(chunk[:-1]) if tok in stops), None)
            if stop_pos is not None:
                n_acc = stop_pos + 1
                bonus = chunk[stop_pos]
                committed = bursts[b][: 1 + n_acc]
            else:
                committed = bursts[b][: 1 + n_acc]
            emitted_per_lane.append(committed)
            next_t0s.append(int(bonus))
            keeps.append(len(committed))

        # 4. MANDATORY INVARIANT: commit/rollback KV + recurrent caches BEFORE observing retired tokens!
        commit_fn(keeps)

        for b, st in enumerate(lanes):
            committed = emitted_per_lane[b]
            if ws[b] > 0:
                st.bursts += 1
                st.drafted += ws[b]
                st.accepted += len(committed) - 1
                if cand_t2[b]:
                    st.tier2_bursts += 1
                if len(committed) - 1 > 0:
                    st.miss_streak = 0
                    st.cooldown_left = 0
                else:
                    st.miss_streak += 1
                    if self.cooldown_base > 0 and st.miss_streak >= 2:
                        cap_cd = 8 if n_lanes == 1 else 16
                        st.cooldown_left = max(self.cooldown_base, min(cap_cd, 2 << min(2, st.miss_streak - 2)))
            else:
                st.miss_streak += 1
                if self.cooldown_base > 0 and st.miss_streak >= 2:
                    cap_cd = 8 if n_lanes == 1 else 16
                    st.cooldown_left = max(self.cooldown_base, min(cap_cd, 2 << min(2, st.miss_streak - 2)))

            st.predictor.observe_retired(committed, update_tage=True)
            st.recent_tokens.extend(int(t) for t in committed)
            if len(st.recent_tokens) > 64:
                st.recent_tokens = st.recent_tokens[-64:]
            if st.tier2 is not None:
                st.tier2.observe_retired(committed, ftq_features=ftq_feats[b])

        return emitted_per_lane, next_t0s, keeps
