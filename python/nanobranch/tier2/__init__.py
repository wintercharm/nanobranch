"""Universal 288-primitive Tier-2 head, CPU-AMX/MLX-GPU backbones, and Dual-Timescale adapter.

All backbones share the universal 288-op ISA (256 raw UTF-8 bytes + 32 canonical control slots)
and decode strictly through Plane-1 ``MinimizedBPEDAWG`` so emitted drafts are 100% valid IDs.
"""

from __future__ import annotations

import threading
from typing import Optional, Sequence

import numpy as np

from ..tokenizers import NB_UNIVERSAL_PRIMS
from .adapter import DualTimescaleTier2Adapter
from .backbone import (
    BACKBONE_CTX_PRIMS,
    BACKBONE_DIM,
    BACKBONE_HEAD_DIM,
    BACKBONE_HORIZON,
    AccelerateCPUBackbone,
    MLXGPUBackbone,
)


class InstantPrimitiveHead:
    """79.0 KiB-class FP16/FP32 CPU-L1 online linear head over the universal 288-primitive ISA."""

    def __init__(
        self,
        hidden_dim: int = BACKBONE_HEAD_DIM,
        horizon: int = BACKBONE_HORIZON,
        num_prims: int = NB_UNIVERSAL_PRIMS,
        seed: int = 0,
        init_w: Optional[np.ndarray] = None,
        init_b: Optional[np.ndarray] = None,
    ):
        self.hidden_dim = int(hidden_dim)
        self.horizon = int(horizon)
        self.num_prims = int(num_prims)
        self._lock = threading.Lock()
        rng = np.random.default_rng(seed)
        w0 = (
            np.asarray(init_w, dtype=np.float32).copy()
            if init_w is not None
            else (rng.standard_normal((self.num_prims, self.hidden_dim)) * 0.02).astype(np.float32)
        )
        b0 = (
            np.asarray(init_b, dtype=np.float32).copy()
            if init_b is not None
            else np.zeros((self.horizon, self.num_prims), dtype=np.float32)
        )
        self._base_w = w0.copy()
        self._base_b = b0.copy()
        self.w = w0
        self.b = b0
        self._gw2 = np.ones_like(self.w) * 1e-4
        self._gb2 = np.ones_like(self.b) * 1e-4

    def predict(self, z: np.ndarray) -> np.ndarray:
        """Compute ``[horizon, num_prims]`` logits from ``[horizon, hidden_dim]`` features."""
        zf = np.asarray(z, dtype=np.float32)
        with self._lock:
            return (zf @ self.w.T) + self.b

    def update(
        self,
        z: np.ndarray,
        targets: np.ndarray,
        lr: float = 0.05,
        anchor_l2: float = 0.01,
    ) -> None:
        """Causal L2-anchored RMSProp update on matured retired primitive IDs."""
        zf = np.asarray(z, dtype=np.float32)
        with self._lock:
            logits = (zf @ self.w.T) + self.b
            logits -= logits.max(axis=-1, keepdims=True)
            ex = np.exp(logits)
            probs = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)
            h = min(zf.shape[0], len(targets))
            for i in range(h):
                t = int(targets[i])
                if 0 <= t < self.num_prims:
                    probs[i, t] -= 1.0
            probs /= max(1, h)
            gw = probs.T @ zf + anchor_l2 * (self.w - self._base_w)
            gb = probs + anchor_l2 * (self.b - self._base_b)
            self._gw2 = 0.9 * self._gw2 + 0.1 * (gw * gw)
            self._gb2 = 0.9 * self._gb2 + 0.1 * (gb * gb)
            self.w -= (lr * gw / np.sqrt(self._gw2 + 1e-8)).astype(np.float32)
            self.b -= (lr * gb / np.sqrt(self._gb2 + 1e-8)).astype(np.float32)

    def atomic_swap_base(
        self,
        new_w: np.ndarray,
        new_b: np.ndarray,
        catchup_samples: Optional[Sequence[tuple[np.ndarray, np.ndarray]]] = None,
        lr: float = 0.05,
    ) -> None:
        """Atomically promote a refreshed slow-timescale base head and replay catch-up samples."""
        nw = np.ascontiguousarray(new_w, dtype=np.float32).copy()
        nb = np.ascontiguousarray(new_b, dtype=np.float32).copy()
        with self._lock:
            self._base_w = nw.copy()
            self._base_b = nb.copy()
            self.w = nw
            self.b = nb
            self._gw2 = np.ones_like(self.w) * 1e-4
            self._gb2 = np.ones_like(self.b) * 1e-4
        if catchup_samples:
            for z_c, tgt_c in catchup_samples:
                self.update(z_c, tgt_c, lr=lr)

    def reset(self) -> None:
        """Revert online weights to the current anchored base weights."""
        with self._lock:
            self.w = self._base_w.copy()
            self.b = self._base_b.copy()
            self._gw2 = np.ones_like(self.w) * 1e-4
            self._gb2 = np.ones_like(self.b) * 1e-4


__all__ = [
    "AccelerateCPUBackbone",
    "BACKBONE_CTX_PRIMS",
    "BACKBONE_DIM",
    "BACKBONE_HEAD_DIM",
    "BACKBONE_HORIZON",
    "DualTimescaleTier2Adapter",
    "InstantPrimitiveHead",
    "MLXGPUBackbone",
    "NB_UNIVERSAL_PRIMS",
]
