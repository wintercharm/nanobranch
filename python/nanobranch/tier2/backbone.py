"""Standalone Tier-2 universal 288-primitive dilated causal Conv1d backbones.

Zero PyTorch dependency:
  - ``AccelerateCPUBackbone``: pure NumPy/BLAS (Apple Accelerate-AMX, ~0.46 ms/call).
  - ``MLXGPUBackbone``: optional thread-safe Metal MLX backbone (lazy ``import mlx.core``);
    executes ``mx.eval`` strictly on the calling main thread and routes background threads
    through an internal ``AccelerateCPUBackbone`` mirror.
"""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from ..tokenizers import NB_UNIVERSAL_PRIMS

BACKBONE_CTX_PRIMS = 64
BACKBONE_DIM = 256
BACKBONE_HEAD_DIM = 128
BACKBONE_HORIZON = 12
BACKBONE_DILATIONS = (1, 2, 4, 8)
BACKBONE_KERNEL = 5

_GELU_SQRT2PI = np.float32(math.sqrt(2.0 / math.pi))
_GELU_COEFF = np.float32(0.044715)
_HALF_F32 = np.float32(0.5)
_ONE_F32 = np.float32(1.0)
_LN_EPS_F32 = np.float32(1e-5)


def _np_gelu_f32(u: np.ndarray) -> np.ndarray:
    return _HALF_F32 * u * (_ONE_F32 + np.tanh(_GELU_SQRT2PI * (u + _GELU_COEFF * u * u * u)))


def _np_layernorm_f32(u: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = u.mean(axis=-1, keepdims=True)
    d0 = u - m
    v = (d0 * d0).mean(axis=-1, keepdims=True)
    return d0 * (w / np.sqrt(v + _LN_EPS_F32)) + b


def _as_f32(arr: Any) -> np.ndarray:
    if hasattr(arr, "detach"):
        arr = arr.detach().cpu().numpy()
    return np.ascontiguousarray(arr, dtype=np.float32)


def _init_random_state_dict(seed: int = 0) -> dict[str, np.ndarray]:
    """Deterministic lightweight initialization matching the SnowBot split backbone layout."""
    rng = np.random.default_rng(seed)
    scale = 0.02
    state: dict[str, np.ndarray] = {
        "emb": (rng.standard_normal((NB_UNIVERSAL_PRIMS, BACKBONE_DIM)) * scale).astype(np.float32),
        "head_norm_w": np.ones(BACKBONE_DIM, dtype=np.float32),
        "head_norm_b": np.zeros(BACKBONE_DIM, dtype=np.float32),
        "head_proj_w": (rng.standard_normal((BACKBONE_HORIZON * BACKBONE_HEAD_DIM, BACKBONE_DIM)) * scale).astype(np.float32),
        "head_proj_b": np.zeros(BACKBONE_HORIZON * BACKBONE_HEAD_DIM, dtype=np.float32),
        "z_norm_w": np.ones(BACKBONE_HEAD_DIM, dtype=np.float32),
        "z_norm_b": np.zeros(BACKBONE_HEAD_DIM, dtype=np.float32),
        "head_w": (rng.standard_normal((NB_UNIVERSAL_PRIMS, BACKBONE_HEAD_DIM)) * scale).astype(np.float32),
        "head_b": np.zeros((BACKBONE_HORIZON, NB_UNIVERSAL_PRIMS), dtype=np.float32),
    }
    for i, _dil in enumerate(BACKBONE_DILATIONS):
        state[f"blocks.{i}.dw_w"] = (rng.standard_normal((BACKBONE_KERNEL, BACKBONE_DIM)) * scale).astype(np.float32)
        state[f"blocks.{i}.dw_b"] = np.zeros(BACKBONE_DIM, dtype=np.float32)
        state[f"blocks.{i}.pw1_w"] = (rng.standard_normal((BACKBONE_DIM * 2, BACKBONE_DIM)) * scale).astype(np.float32)
        state[f"blocks.{i}.pw1_b"] = np.zeros(BACKBONE_DIM * 2, dtype=np.float32)
        state[f"blocks.{i}.pw2_w"] = (rng.standard_normal((BACKBONE_DIM, BACKBONE_DIM * 2)) * scale).astype(np.float32)
        state[f"blocks.{i}.pw2_b"] = np.zeros(BACKBONE_DIM, dtype=np.float32)
    return state


def _extract_snap(sd: Mapping[str, Any]) -> tuple:
    emb = _as_f32(sd["emb"])
    blocks = []
    for i, dil in enumerate(BACKBONE_DILATIONS):
        dw_w = _as_f32(sd[f"blocks.{i}.dw_w"])
        dw_b = _as_f32(sd[f"blocks.{i}.dw_b"])
        pw1_wT = np.ascontiguousarray(_as_f32(sd[f"blocks.{i}.pw1_w"]).T)
        pw1_b = _as_f32(sd[f"blocks.{i}.pw1_b"])
        pw2_wT = np.ascontiguousarray(_as_f32(sd[f"blocks.{i}.pw2_w"]).T)
        pw2_b = _as_f32(sd[f"blocks.{i}.pw2_b"])
        blocks.append((dil, dw_w, dw_b, pw1_wT, pw1_b, pw2_wT, pw2_b))
    hn_w = _as_f32(sd["head_norm_w"])
    hn_b = _as_f32(sd["head_norm_b"])
    hp_wT = np.ascontiguousarray(_as_f32(sd["head_proj_w"]).T)
    hp_b = _as_f32(sd["head_proj_b"])
    zn_w = _as_f32(sd["z_norm_w"])
    zn_b = _as_f32(sd["z_norm_b"])
    head_w = _as_f32(sd["head_w"])
    head_b = _as_f32(sd["head_b"])
    return (emb, tuple(blocks), hn_w, hn_b, hp_wT, hp_b, zn_w, zn_b, head_w, head_b)


class AccelerateCPUBackbone:
    """Zero-GPU NumPy/Accelerate-AMX 4-block dilated causal Conv1d primitive backbone.

    Accepts a right-aligned ``[64]`` int32 array of universal primitive IDs (``0..287``)
    and produces ``[12, 128]`` normalized float32 horizon features for ``InstantPrimitiveHead``.
    """

    backend_kind = "cpu"
    is_fast_sram = True
    is_inproc_gpu = False

    def __init__(self, weights_path: Optional[str | Path] = None, *, seed: int = 0):
        if weights_path is not None:
            p = Path(weights_path)
            if not p.is_file():
                raise FileNotFoundError(f"Tier-2 backbone weights not found: {p}")
            with np.load(p) as data:
                self._snap = _extract_snap(data)
        else:
            self._snap = _extract_snap(_init_random_state_dict(seed=seed))

    def extract_features(self, prim_ids_64: np.ndarray) -> np.ndarray:
        ids = np.ascontiguousarray(prim_ids_64, dtype=np.int32).reshape(BACKBONE_CTX_PRIMS)
        ids = np.clip(ids, 0, NB_UNIVERSAL_PRIMS - 1)
        emb, blocks, hn_w, hn_b, hp_wT, hp_b, zn_w, zn_b, _, _ = self._snap
        h = emb[ids]  # [64, 256]
        for dil, dw_w, dw_b, pw1_wT, pw1_b, pw2_wT, pw2_b in blocks:
            pad = (BACKBONE_KERNEL - 1) * dil
            xp = np.zeros((BACKBONE_CTX_PRIMS + pad, BACKBONE_DIM), dtype=np.float32)
            xp[pad:] = h
            y = dw_b.copy()
            for t in range(BACKBONE_KERNEL):
                y = y + xp[t * dil : t * dil + BACKBONE_CTX_PRIMS] * dw_w[t]
            y = _np_gelu_f32(y @ pw1_wT + pw1_b) @ pw2_wT + pw2_b
            h = h + y
        hl = _np_layernorm_f32(h[-1], hn_w, hn_b)
        z = _np_gelu_f32(hl @ hp_wT + hp_b).reshape(BACKBONE_HORIZON, BACKBONE_HEAD_DIM)
        return np.ascontiguousarray(_np_layernorm_f32(z, zn_w, zn_b), dtype=np.float32)

    def extract_features_bg(self, prim_ids_64: np.ndarray) -> np.ndarray:
        return self.extract_features(prim_ids_64)

    def atomic_swap_state(self, state_dict: Mapping[str, Any]) -> None:
        self._snap = _extract_snap(state_dict)

    def initial_head_weights(self) -> tuple[np.ndarray, np.ndarray]:
        snap = self._snap
        return snap[8].copy(), snap[9].copy()

    def close(self) -> None:
        pass


class MLXGPUBackbone:
    """Thread-safe in-process Apple Silicon MLX Metal Tier-2 backbone (lazy ``import mlx.core``).

    Thread-safety invariant: all ``mx.array`` allocations and ``mx.eval()`` calls execute
    strictly on the main calling thread inside ``extract_features()``. Background worker
    threads (``extract_features_bg()`` or threads named ``nb-tier2-*``) route through the
    lock-free ``AccelerateCPUBackbone`` mirror so Metal is never invoked off-thread.
    """

    backend_kind = "gpu"
    is_fast_sram = True
    is_inproc_gpu = True

    def __init__(self, weights_path: Optional[str | Path] = None, *, seed: int = 0):
        self._cpu_mirror = AccelerateCPUBackbone(weights_path, seed=seed)
        self._lock = threading.Lock()
        self._pending_snap: Optional[tuple] = self._cpu_mirror._snap
        self._gpu_fn: Any = None

    def _materialize_gpu_fn(self, snap: tuple) -> Any:
        import mlx.core as mx

        emb_np, blocks_np, hn_w_np, hn_b_np, hp_wT_np, hp_b_np, zn_w_np, zn_b_np, _, _ = snap
        emb = mx.array(emb_np.astype(np.float16))
        blocks = []
        eval_items = [emb]
        for dil, dw_w_np, dw_b_np, pw1_wT_np, pw1_b_np, pw2_wT_np, pw2_b_np in blocks_np:
            dw_w = [mx.array(dw_w_np[t].astype(np.float16)) for t in range(BACKBONE_KERNEL)]
            dw_b = mx.array(dw_b_np.astype(np.float16))
            pw1_wT = mx.array(pw1_wT_np.astype(np.float16))
            pw1_b = mx.array(pw1_b_np.astype(np.float16))
            pw2_wT = mx.array(pw2_wT_np.astype(np.float16))
            pw2_b = mx.array(pw2_b_np.astype(np.float16))
            pad_z = mx.zeros(((BACKBONE_KERNEL - 1) * dil, BACKBONE_DIM), dtype=mx.float16)
            blocks.append((dil, pad_z, dw_w, dw_b, pw1_wT, pw1_b, pw2_wT, pw2_b))
            eval_items.extend(dw_w + [dw_b, pw1_wT, pw1_b, pw2_wT, pw2_b, pad_z])
        hn_w = mx.array(hn_w_np)
        hn_b = mx.array(hn_b_np)
        hp_wT = mx.array(hp_wT_np.astype(np.float16))
        hp_b = mx.array(hp_b_np.astype(np.float16))
        zn_w = mx.array(zn_w_np)
        zn_b = mx.array(zn_b_np)
        eval_items.extend([hn_w, hn_b, hp_wT, hp_b, zn_w, zn_b])
        mx.eval(*eval_items)

        inv_sqrt2 = 1.0 / math.sqrt(2.0)

        def _gelu16(u):
            uf = u.astype(mx.float32)
            return (0.5 * uf * (1.0 + mx.erf(uf * inv_sqrt2))).astype(mx.float16)

        @mx.compile
        def _run_gpu(ids):
            h = mx.take(emb, ids, axis=0)
            for dil, pad_z, dw_w, dw_b, pw1_wT, pw1_b, pw2_wT, pw2_b in blocks:
                xp = mx.concatenate([pad_z, h], axis=0)
                y = dw_b
                for t in range(BACKBONE_KERNEL):
                    y = y + xp[t * dil : t * dil + BACKBONE_CTX_PRIMS] * dw_w[t]
                y = _gelu16(y @ pw1_wT + pw1_b) @ pw2_wT + pw2_b
                h = h + y
            hl = mx.fast.layer_norm(h[-1:].astype(mx.float32), hn_w, hn_b, eps=1e-5).astype(mx.float16)
            hp_out = (hl @ hp_wT + hp_b).astype(mx.float32)
            z = (0.5 * hp_out * (1.0 + mx.erf(hp_out * inv_sqrt2))).reshape(BACKBONE_HORIZON, BACKBONE_HEAD_DIM)
            return mx.fast.layer_norm(z, zn_w, zn_b, eps=1e-5)

        return _run_gpu

    def extract_features_bg(self, prim_ids_64: np.ndarray) -> np.ndarray:
        return self._cpu_mirror.extract_features(prim_ids_64)

    def extract_features(self, prim_ids_64: np.ndarray) -> np.ndarray:
        if threading.current_thread().name.startswith("nb-tier2-"):
            return self._cpu_mirror.extract_features(prim_ids_64)
        import mlx.core as mx

        snap_to_load = None
        with self._lock:
            if self._pending_snap is not None or self._gpu_fn is None:
                snap_to_load = self._pending_snap if self._pending_snap is not None else self._cpu_mirror._snap
                self._pending_snap = None
        if snap_to_load is not None:
            self._gpu_fn = self._materialize_gpu_fn(snap_to_load)
        ids = np.clip(np.ascontiguousarray(prim_ids_64, dtype=np.int32).reshape(BACKBONE_CTX_PRIMS), 0, NB_UNIVERSAL_PRIMS - 1)
        out = self._gpu_fn(mx.array(ids))
        mx.eval(out)
        return np.ascontiguousarray(np.asarray(out), dtype=np.float32)

    def atomic_swap_state(self, state_dict: Mapping[str, Any]) -> None:
        self._cpu_mirror.atomic_swap_state(state_dict)
        with self._lock:
            self._pending_snap = self._cpu_mirror._snap

    def initial_head_weights(self) -> tuple[np.ndarray, np.ndarray]:
        return self._cpu_mirror.initial_head_weights()

    def close(self) -> None:
        with self._lock:
            self._gpu_fn = None
            self._pending_snap = None
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass
