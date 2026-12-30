"""Universal 288-primitive Tier-2 head & lightweight NumPy/Accelerate interface.

Optional ANE / MLX backbones share the same universal 288-op ISA (256 raw UTF-8 bytes
+ 32 canonical control slots) so a single ~2.5 MiB safetensors backbone serves all model families.
"""

from __future__ import annotations

import numpy as np

from ..tokenizers import NB_UNIVERSAL_PRIMS


class InstantPrimitiveHead:
    """79.0 KiB-class FP16 CPU-L1 online linear head over the universal 288-primitive ISA."""

    def __init__(self, hidden_dim: int = 128, horizon: int = 12, num_prims: int = NB_UNIVERSAL_PRIMS, seed: int = 0):
        self.hidden_dim = int(hidden_dim)
        self.horizon = int(horizon)
        self.num_prims = int(num_prims)
        rng = np.random.default_rng(seed)
        self.w = (rng.standard_normal((self.num_prims, self.hidden_dim)) * 0.02).astype(np.float32)
        self.b = np.zeros((self.horizon, self.num_prims), dtype=np.float32)
        self._gw2 = np.ones_like(self.w) * 1e-4
        self._gb2 = np.ones_like(self.b) * 1e-4

    def predict(self, z: np.ndarray) -> np.ndarray:
        """Compute `[horizon, num_prims]` logits from `[horizon, hidden_dim]` features."""
        return (np.asarray(z, dtype=np.float32) @ self.w.T) + self.b

    def update(self, z: np.ndarray, targets: np.ndarray, lr: float = 0.05) -> None:
        """Causal anchored RMSProp update on retired primitive IDs."""
        zf = np.asarray(z, dtype=np.float32)
        logits = self.predict(zf)
        logits -= logits.max(axis=-1, keepdims=True)
        ex = np.exp(logits)
        probs = ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)
        h = min(zf.shape[0], len(targets))
        for i in range(h):
            t = int(targets[i])
            if 0 <= t < self.num_prims:
                probs[i, t] -= 1.0
        probs /= max(1, h)
        gw = probs.T @ zf
        gb = probs
        self._gw2 = 0.9 * self._gw2 + 0.1 * (gw * gw)
        self._gb2 = 0.9 * self._gb2 + 0.1 * (gb * gb)
        self.w -= (lr * gw / np.sqrt(self._gw2 + 1e-8)).astype(np.float32)
        self.b -= (lr * gb / np.sqrt(self._gb2 + 1e-8)).astype(np.float32)
