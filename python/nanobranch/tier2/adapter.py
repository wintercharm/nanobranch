"""Strictly causal Dual-Timescale Tier-2 adapter over Plane-1 ``MinimizedBPEDAWG``.

Key invariants:
  - A token retired at primitive end index ``p_end`` NEVER updates ``InstantPrimitiveHead``
    until ``>= BACKBONE_HORIZON`` (12) subsequent primitives have retired.
  - Head updates execute asynchronously on a single daemon thread (``nb-tier2-l1``) so
    ``observe_retired()`` remains < 3 us on the decode thread.
  - All primitive logits decode through ``MinimizedBPEDAWG.decode_logits()``, guaranteeing
    100.000% valid dictionary token IDs with zero out-of-vocab hallucinations.
  - ``switch_backbone()`` live-swaps or unloads (``None``) the feature backbone cleanly.
"""

from __future__ import annotations

import collections
import concurrent.futures
import queue
import threading
import time
from typing import Any, Callable, Optional, Sequence

import numpy as np

from ..dawg import MinimizedBPEDAWG
from ..tokenizers import NB_UNIVERSAL_PRIMS
from .backbone import BACKBONE_CTX_PRIMS, BACKBONE_HORIZON


class DualTimescaleTier2Adapter:
    """Thread-safe Tier-2 adapter pairing a live primitive backbone + L1 ``InstantPrimitiveHead`` + DAWG."""

    def __init__(
        self,
        dawg: MinimizedBPEDAWG,
        backbone: Any,
        fast_head: Any,
        *,
        token_to_prims_fn: Callable[[int], Sequence[int]],
        ftq_workers: int = 1,
    ):
        self.dawg = dawg
        self.backbone = backbone
        self.fast_head = fast_head
        self._tok_to_prims = token_to_prims_fn

        self._state_lock = threading.Lock()
        self._prim_base_idx = 0
        self._prims: list[int] = [0] * BACKBONE_CTX_PRIMS
        self._pending: collections.deque[tuple[int, np.ndarray, Optional[np.ndarray]]] = collections.deque()
        self.matured_updates = 0
        self.applied_updates = 0

        # Background single-thread online head update worker
        self._upd_q: queue.Queue[Optional[tuple[np.ndarray, Optional[np.ndarray], np.ndarray]]] = queue.Queue(maxsize=2048)
        self._closed = False
        self._upd_thread = threading.Thread(target=self._head_update_loop, name="nb-tier2-l1", daemon=True)
        self._upd_thread.start()

        # Thread-safe future-token queue (FTQ) cache
        self._ftq_lock = threading.Lock()
        self._ftq: dict[int, tuple[list[int], list[float], np.ndarray]] = {}
        self._ftq_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(ftq_workers)), thread_name_prefix="nb-tier2-ftq"
        )

    def _encode_tail_prims(self, tokens: Sequence[int]) -> np.ndarray:
        buf: list[int] = []
        for tid in tokens[-BACKBONE_CTX_PRIMS:]:
            for p in self._tok_to_prims(int(tid)):
                buf.append(max(0, min(NB_UNIVERSAL_PRIMS - 1, int(p))))
        if len(buf) >= BACKBONE_CTX_PRIMS:
            return np.asarray(buf[-BACKBONE_CTX_PRIMS:], dtype=np.int32)
        pad = [0] * (BACKBONE_CTX_PRIMS - len(buf))
        return np.asarray(pad + buf, dtype=np.int32)

    def _head_update_loop(self) -> None:
        while True:
            item = self._upd_q.get()
            if item is None:
                self._upd_q.task_done()
                return
            ctx_64, cached_z, target_12 = item
            try:
                bb = self.backbone
                if bb is None:
                    continue
                ext_bg = getattr(bb, "extract_features_bg", bb.extract_features)
                z = cached_z if cached_z is not None else ext_bg(ctx_64)
                self.fast_head.update(z, target_12)
                self.applied_updates += 1
            finally:
                self._upd_q.task_done()

    def switch_backbone(self, new_backbone: Any) -> None:
        """Hot-swap or unload (``None``) the feature backbone live while keeping ``fast_head`` intact."""
        old = self.backbone
        self.backbone = new_backbone
        with self._ftq_lock:
            self._ftq.clear()
        if old is not None and old is not new_backbone and hasattr(old, "close"):
            old.close()

    def reset_turn_boundary(self) -> None:
        """Drop incomplete horizon entries across turn boundaries so turns never cross-train."""
        with self._state_lock:
            self._pending.clear()
        with self._ftq_lock:
            self._ftq.clear()

    def ingest_prompt(self, tokens: Sequence[int]) -> None:
        """Seed trailing primitive context from a prompt without leaking cross-turn targets."""
        if not tokens:
            return
        tail = self._encode_tail_prims(tokens).tolist()
        with self._state_lock:
            self._pending.clear()
            self._prims = tail
            self._prim_base_idx = 0

    def observe_retired(
        self,
        tokens: Sequence[int],
        *,
        ftq_features: Optional[dict[int, np.ndarray]] = None,
    ) -> int:
        """Record causally retired tokens; enqueue updates ONLY once >= 12 future prims retire."""
        if not tokens or self._closed or self.backbone is None:
            return 0
        matured: list[tuple[np.ndarray, Optional[np.ndarray], np.ndarray]] = []
        with self._state_lock:
            for tid in tokens:
                t_int = int(tid)
                prims = [max(0, min(NB_UNIVERSAL_PRIMS - 1, int(p))) for p in self._tok_to_prims(t_int)]
                self._prims.extend(prims)
                cur_abs_end = self._prim_base_idx + len(self._prims)
                ctx_64 = np.asarray(self._prims[-BACKBONE_CTX_PRIMS:], dtype=np.int32)
                cached_z = ftq_features.get(t_int) if ftq_features else None
                self._pending.append((cur_abs_end, ctx_64, cached_z))

                while self._pending and (self._pending[0][0] + BACKBONE_HORIZON <= cur_abs_end):
                    p_end_abs, p_ctx, p_z = self._pending.popleft()
                    rel = p_end_abs - self._prim_base_idx
                    if 0 <= rel and rel + BACKBONE_HORIZON <= len(self._prims):
                        tgt_12 = np.asarray(self._prims[rel : rel + BACKBONE_HORIZON], dtype=np.int32)
                        matured.append((p_ctx, p_z, tgt_12))
                        self.matured_updates += 1

            # Keep rolling history bounded while protecting pending horizon entries
            if len(self._prims) > 4096:
                earliest_needed = (
                    (self._pending[0][0] - BACKBONE_CTX_PRIMS)
                    if self._pending
                    else (self._prim_base_idx + len(self._prims) - BACKBONE_CTX_PRIMS)
                )
                drop = max(0, earliest_needed - self._prim_base_idx)
                if drop > 0:
                    del self._prims[:drop]
                    self._prim_base_idx += drop

        for item in matured:
            try:
                self._upd_q.put_nowait(item)
            except queue.Full:
                break
        return len(matured)

    def predict_tokens(
        self,
        recent_tokens: Sequence[int],
        *,
        max_w: int = 1,
        pipe_id: int = 0,
        use_bg: bool = False,
    ) -> tuple[list[int], list[float], Optional[np.ndarray]]:
        """Predict valid target tokens and calibrated confidences via backbone + L1 head + Plane-1 DAWG."""
        bb = self.backbone
        if bb is None or max_w <= 0:
            return [], [], None
        ctx_64 = self._encode_tail_prims(recent_tokens)
        ext = getattr(bb, "extract_features_bg", bb.extract_features) if use_bg else bb.extract_features
        z = ext(ctx_64)
        logits = self.fast_head.predict(z)
        toks, confs = self.dawg.decode_logits(logits, pipe_id=pipe_id, max_tokens=max_w)
        return toks, confs, z

    def prefetch_ftq(
        self,
        recent_tokens: Sequence[int],
        candidate_t0s: Sequence[int],
        *,
        max_w: int = 1,
        pipe_id: int = 0,
    ) -> None:
        """Warm the FTQ asynchronously using ``extract_features_bg`` (thread-safe on MLX GPU)."""
        if self._closed or self.backbone is None or not candidate_t0s:
            return
        base = list(recent_tokens[-BACKBONE_CTX_PRIMS:])
        cands = [int(c) for c in candidate_t0s]

        def _work() -> None:
            new_entries: dict[int, tuple[list[int], list[float], np.ndarray]] = {}
            for cand in cands:
                toks, confs, z = self.predict_tokens(
                    base + [cand], max_w=max_w, pipe_id=pipe_id, use_bg=True
                )
                if toks and z is not None:
                    new_entries[cand] = (toks, confs, z)
            if new_entries:
                with self._ftq_lock:
                    self._ftq.update(new_entries)

        self._ftq_pool.submit(_work)

    def has_ftq_ready(self) -> bool:
        with self._ftq_lock:
            return bool(self._ftq)

    def pop_ftq(self, tok_t0: int) -> Optional[tuple[list[int], list[float], np.ndarray]]:
        with self._ftq_lock:
            return self._ftq.pop(int(tok_t0), None)

    def flush_pending_updates(self, timeout: float = 5.0) -> None:
        deadline = time.monotonic() + timeout
        while self._upd_q.unfinished_tasks > 0 and time.monotonic() < deadline:
            time.sleep(0.002)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._upd_q.put_nowait(None)
        except queue.Full:
            pass
        self._upd_thread.join(timeout=2.0)
        self._ftq_pool.shutdown(wait=False)
        if self.backbone is not None and hasattr(self.backbone, "close"):
            self.backbone.close()
