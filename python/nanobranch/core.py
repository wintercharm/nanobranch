"""ctypes bindings over the portable C99 `libnanobranch` core."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

NB_THEMED_E = 12
NB_NUM_EXPERTS = 14
NB_NUM_CATS = 32
NB_NUM_PIPES = 16
NB_WAYS = 4
NB_MAX_DRAFT = 16
NB_NUM_SENTINELS = 16

NB_MAGIC_BPD1 = 0x42504431
NB_MAGIC_NBD1 = 0x4E424431
NB_VERSION_BPD1 = 1
NB_VERSION_NBD1 = 2

NB_OP_BASE = 0xFF0000
NB_OP_INDENT = 0xFF0001
NB_OP_CLOSE = 0xFF0002
NB_OP_IDENT = 0xFF0003

NB_F_NEWLINE = 0x01
NB_F_INDENT = 0x02
NB_F_OPEN = 0x04
NB_F_CLOSE = 0x08
NB_F_IDENT = 0x10
NB_F_FENCE = 0x20
NB_F_MDPIPE = 0x40
NB_F_LATEX = 0x80

NB_PT_LEX3 = 1
NB_PT_HYB_MID = 2
NB_PT_HYB_LEFT = 3
NB_PT_HYB_RGHT = 4
NB_PT_LEX2 = 5
NB_PT_CAT3 = 6

EXPERT_NAMES = (
    "CODE_PY",
    "CODE_C_SYS",
    "CODE_WEB",
    "SHELL_SQL_OPS",
    "JSON_TOOL",
    "MATH_LATEX",
    "QUANT_TABLE",
    "MD_TECH_DOC",
    "THINK_REASON",
    "PROSE_EXPOS",
    "PROSE_CREATIVE",
    "MULTILINGUAL_DATA",
    "SHARED_STRUCT",
    "SHARED_LANG",
)

PORTAL_TYPE_NAMES = (
    "EMPTY",
    "P_LEX3",
    "P_HYB_MID",
    "P_HYB_LEFT",
    "P_HYB_RGHT",
    "P_LEX2",
    "P_CAT3",
)

DEFAULT_MAX_W_1L = (7, 7, 7, 7, 10, 7, 7, 7, 7, 2, 2, 6, 7, 4, 7, 7)
DEFAULT_MAX_W_ML = (4, 4, 4, 4, 5, 4, 4, 4, 3, 2, 1, 3, 4, 2, 4, 4)

_VOCAB_LOOKUP_CB = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int32,
    ctypes.POINTER(ctypes.c_char_p),
    ctypes.POINTER(ctypes.c_size_t),
    ctypes.c_void_p,
)


class _NBTreeNode(ctypes.Structure):
    _fields_ = [
        ("token_id", ctypes.c_int32),
        ("parent_idx", ctypes.c_int32),
        ("conf", ctypes.c_float),
        ("tier", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


class _NBStats(ctypes.Structure):
    _fields_ = [
        ("bpdag_lookups", ctypes.c_uint64),
        ("bpdag_hits", ctypes.c_uint64),
        ("bpdag_ptype_hits", ctypes.c_uint64 * 7),
        ("bpdag_expert_hits", ctypes.c_uint64 * NB_NUM_EXPERTS),
    ]


class _NBRouterState(ctypes.Structure):
    _fields_ = [
        ("in_think", ctypes.c_int32),
        ("expert_primary", ctypes.c_int32),
        ("expert_secondary", ctypes.c_int32),
        ("fence_expert", ctypes.c_int32),
        ("active_mask", ctypes.c_int32),
        ("pipe_id", ctypes.c_int32),
        ("probs", ctypes.c_float * NB_THEMED_E),
    ]


_LIB: Optional[ctypes.CDLL] = None
_LIB_LOCK = threading.Lock()


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _find_compiler() -> str:
    if sys.platform == "darwin":
        clt = "/Library/Developer/CommandLineTools/usr/bin/clang"
        if Path(clt).exists():
            return clt
    for cand in ("clang", "cc", "gcc"):
        hit = shutil.which(cand)
        if hit:
            return hit
    raise RuntimeError("No C99 compiler found (install clang/gcc or Command Line Tools).")


def load_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        env_lib = os.environ.get("NANOBRANCH_LIB")
        if env_lib and Path(env_lib).is_file():
            lib_path = Path(env_lib)
        else:
            root = _repo_root()
            src = root / "csrc" / "nanobranch_core.c"
            inc = root / "include"
            ext = ".dylib" if sys.platform == "darwin" else (".dll" if sys.platform == "win32" else ".so")
            cache_dir = Path.home() / ".cache" / "nanobranch" / "lib"
            cache_dir.mkdir(parents=True, exist_ok=True)
            lib_path = cache_dir / f"libnanobranch{ext}"
            need_build = (not lib_path.exists()) or (src.stat().st_mtime > lib_path.stat().st_mtime) or (
                (inc / "nanobranch.h").stat().st_mtime > lib_path.stat().st_mtime
            )
            if need_build:
                cc = _find_compiler()
                cmd = [cc, "-O3", "-std=c99", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror", f"-I{inc}"]
                if sys.platform == "darwin":
                    sdk = "/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk"
                    if Path(sdk).exists():
                        cmd.extend(["-isysroot", sdk])
                cmd.extend([str(src), "-lm", "-o", str(lib_path)])
                subprocess.run(cmd, check=True)
        lib = ctypes.CDLL(str(lib_path))

        lib.nb_fnv1a_64.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.nb_fnv1a_64.restype = ctypes.c_uint64

        lib.nb_dawg_create.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.nb_dawg_create.restype = ctypes.c_void_p
        lib.nb_dawg_destroy.argtypes = [ctypes.c_void_p]
        lib.nb_dawg_destroy.restype = None
        lib.nb_dawg_lookup_prims.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.nb_dawg_lookup_prims.restype = ctypes.c_int32
        lib.nb_dawg_decode_logits.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ]
        lib.nb_dawg_decode_logits.restype = ctypes.c_int

        lib.nb_bpdag_hash_batch.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_void_p]
        lib.nb_bpdag_hash_batch.restype = None
        lib.nb_bpdag_open_mmap.argtypes = [ctypes.c_char_p]
        lib.nb_bpdag_open_mmap.restype = ctypes.c_void_p
        lib.nb_bpdag_create_mem.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        lib.nb_bpdag_create_mem.restype = ctypes.c_void_p
        lib.nb_bpdag_destroy.argtypes = [ctypes.c_void_p]
        lib.nb_bpdag_destroy.restype = None
        lib.nb_bpdag_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.nb_bpdag_info.restype = None
        lib.nb_bpdag_verify_vocab.argtypes = [ctypes.c_void_p, _VOCAB_LOOKUP_CB, ctypes.c_void_p]
        lib.nb_bpdag_verify_vocab.restype = ctypes.c_int

        lib.nb_ctx_create.argtypes = [ctypes.c_int32]
        lib.nb_ctx_create.restype = ctypes.c_void_p
        lib.nb_ctx_destroy.argtypes = [ctypes.c_void_p]
        lib.nb_ctx_destroy.restype = None
        lib.nb_ctx_reset_lane.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.nb_ctx_reset_lane.restype = None
        lib.nb_ctx_set_bpdag.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32]
        lib.nb_ctx_set_bpdag.restype = None
        lib.nb_ctx_get_router.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NBRouterState)]
        lib.nb_ctx_get_router.restype = None
        lib.nb_ctx_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NBStats)]
        lib.nb_ctx_get_stats.restype = None
        lib.nb_ctx_recommended_max_w.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        lib.nb_ctx_recommended_max_w.restype = ctypes.c_int
        lib.nb_ctx_ingest_prompt.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int]
        lib.nb_ctx_ingest_prompt.restype = None
        lib.nb_ctx_append_tokens.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int]
        lib.nb_ctx_append_tokens.restype = None
        lib.nb_ctx_has_momentum.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.nb_ctx_has_momentum.restype = ctypes.c_int
        lib.nb_ctx_predict.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.nb_ctx_predict.restype = ctypes.c_int
        lib.nb_ctx_predict_tree.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_float,
            ctypes.POINTER(_NBTreeNode),
        ]
        lib.nb_ctx_predict_tree.restype = ctypes.c_int

        _LIB = lib
        return lib


@dataclass
class IssueProfile:
    """Cost model selecting burst width W minimizing expected ms/token."""

    t1_ms: float = 18.29
    t_per_extra_ms: float = 3.66
    t_replay_ms: float = 0.93
    max_w_1l: int = 10
    max_w_ml: int = 4
    min_conf_w1: float = 0.55

    def verify_ms(self, r: int) -> float:
        if r <= 1:
            return self.t1_ms
        return self.t1_ms + (r - 1) * self.t_per_extra_ms

    def choose_w(self, confs: Sequence[float], *, active_lanes: int = 1, max_w: Optional[int] = None) -> int:
        if not confs:
            return 0
        cap = max_w if max_w is not None else (self.max_w_1l if active_lanes <= 1 else self.max_w_ml)
        cap = min(cap, len(confs), NB_MAX_DRAFT)
        if cap <= 0 or float(confs[0]) < self.min_conf_w1:
            return 0
        best_w = 0
        best_cost = self.t1_ms
        surv = 1.0
        e_tok = 1.0
        for w in range(1, cap + 1):
            surv *= max(0.0, min(1.0, float(confs[w - 1])))
            e_tok += surv
            e_cost = (self.verify_ms(1 + w) + (1.0 - surv) * self.t_replay_ms) / e_tok
            if e_cost < best_cost:
                best_cost = e_cost
                best_w = w
        return best_w


class NanoBranchBPDAG:
    """Immutable mmap- or memory-backed NBD1/BPD1 pack."""

    def __init__(self, ptr: int, path: Optional[Path] = None, raw_buf: Optional[bytes] = None):
        self._lib = load_lib()
        self._ptr = ptr
        self.path = path
        self._raw_buf = raw_buf
        info = (ctypes.c_int32 * 6)()
        self._lib.nb_bpdag_info(ptr, info)
        self.vocab_size = int(info[0])
        self.portal_set_bits = int(info[1])
        self.num_nodes = int(info[2])
        self.num_edges = int(info[3])
        self.num_junc_pipes = int(info[4])
        self.think_open_id = int(info[5])

    @classmethod
    def open_mmap(cls, path: str | Path) -> "NanoBranchBPDAG":
        p = Path(path)
        lib = load_lib()
        ptr = lib.nb_bpdag_open_mmap(str(p).encode("utf-8"))
        if not ptr:
            raise OSError(f"Failed to mmap NanoBranch pack: {p}")
        return cls(ptr, path=p)

    @classmethod
    def from_buffer(cls, buf: bytes) -> "NanoBranchBPDAG":
        lib = load_lib()
        ptr = lib.nb_bpdag_create_mem(buf, len(buf))
        if not ptr:
            raise ValueError("Invalid NBD1/BPD1 buffer")
        return cls(ptr, raw_buf=buf)

    def verify_vocab(self, lookup_fn: Callable[[int], Optional[bytes]]) -> bool:
        """Verify all NBD1 header sentinels match host tokenizer byte sequences."""
        keepalive: list[bytes] = []

        def _cb(tid: int, out_bytes, out_len, _user) -> int:
            b = lookup_fn(int(tid))
            if b is None:
                return -1
            keepalive.append(b)
            out_bytes[0] = b
            out_len[0] = len(b)
            return 0

        cb = _VOCAB_LOOKUP_CB(_cb)
        return bool(self._lib.nb_bpdag_verify_vocab(self._ptr, cb, None) == 1)

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.nb_bpdag_destroy(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()


class NanoBranchPredictor:
    """Per-lane zero-DRAM branch predictor wrapping Tier-0a BTB, Tier-0b BP-DAG, and Tier-1 TAGE."""

    def __init__(
        self,
        bpdag: Optional[NanoBranchBPDAG] = None,
        *,
        max_context: int = 262144,
        forced_expert: int = -1,
        profile: Optional[IssueProfile] = None,
    ):
        self._lib = load_lib()
        self._ptr = self._lib.nb_ctx_create(int(max_context))
        if not self._ptr:
            raise MemoryError("Failed to allocate nb_ctx_t")
        self.bpdag = bpdag
        self.profile = profile or IssueProfile()
        if bpdag is not None:
            self._lib.nb_ctx_set_bpdag(self._ptr, bpdag._ptr, int(forced_expert))
        self._out_t = np.zeros(NB_MAX_DRAFT, dtype=np.int32)
        self._out_c = np.zeros(NB_MAX_DRAFT, dtype=np.float32)
        self._out_tier = np.zeros(NB_MAX_DRAFT, dtype=np.int32)

    def reset_lane(self, keep_tage: bool = True) -> None:
        self._lib.nb_ctx_reset_lane(self._ptr, 1 if keep_tage else 0)

    def ingest_prompt(self, tokens: Sequence[int] | np.ndarray, warm_tage: bool = True) -> None:
        arr = np.ascontiguousarray(tokens, dtype=np.int32)
        if arr.size == 0:
            return
        self._lib.nb_ctx_ingest_prompt(self._ptr, arr.ctypes.data, int(arr.size), 1 if warm_tage else 0)

    def observe_retired(self, tokens: Sequence[int] | np.ndarray, update_tage: bool = True) -> None:
        arr = np.ascontiguousarray(tokens, dtype=np.int32)
        if arr.size == 0:
            return
        self._lib.nb_ctx_append_tokens(self._ptr, arr.ctypes.data, int(arr.size), 1 if update_tage else 0)

    def has_momentum(self, min_conf: float = 0.68) -> bool:
        return bool(self._lib.nb_ctx_has_momentum(self._ptr, ctypes.c_float(min_conf)))

    def recommended_max_w(self, active_lanes: int = 1, fallback_max_w: int = 10) -> int:
        return int(self._lib.nb_ctx_recommended_max_w(self._ptr, int(active_lanes), int(fallback_max_w)))

    def predict(self, extra_tok: int = -1, max_w: int = 10) -> tuple[list[int], list[float], list[int]]:
        cap = min(int(max_w), NB_MAX_DRAFT)
        if cap <= 0:
            return [], [], []
        n = int(self._lib.nb_ctx_predict(
            self._ptr,
            int(extra_tok),
            cap,
            self._out_t.ctypes.data,
            self._out_c.ctypes.data,
            self._out_tier.ctypes.data,
        ))
        return (
            self._out_t[:n].tolist(),
            self._out_c[:n].tolist(),
            self._out_tier[:n].tolist(),
        )

    def predict_tree(
        self, extra_tok: int = -1, max_nodes: int = 16, min_conf: float = 0.50
    ) -> list[tuple[int, int, float, int]]:
        cap = max(1, int(max_nodes))
        buf = (_NBTreeNode * cap)()
        n = int(self._lib.nb_ctx_predict_tree(self._ptr, int(extra_tok), cap, ctypes.c_float(min_conf), buf))
        return [
            (int(buf[i].token_id), int(buf[i].parent_idx), float(buf[i].conf), int(buf[i].tier))
            for i in range(n)
        ]

    def router_state(self) -> dict:
        st = _NBRouterState()
        self._lib.nb_ctx_get_router(self._ptr, ctypes.byref(st))
        return {
            "in_think": bool(st.in_think),
            "expert_primary": EXPERT_NAMES[st.expert_primary] if 0 <= st.expert_primary < NB_NUM_EXPERTS else str(st.expert_primary),
            "expert_secondary": EXPERT_NAMES[st.expert_secondary] if 0 <= st.expert_secondary < NB_NUM_EXPERTS else str(st.expert_secondary),
            "fence_expert": int(st.fence_expert),
            "pipe_id": int(st.pipe_id),
            "probs": [float(st.probs[i]) for i in range(NB_THEMED_E)],
        }

    def stats(self) -> dict:
        st = _NBStats()
        self._lib.nb_ctx_get_stats(self._ptr, ctypes.byref(st))
        return {
            "lookups": int(st.bpdag_lookups),
            "hits": int(st.bpdag_hits),
            "portal_type_hits": {PORTAL_TYPE_NAMES[i]: int(st.bpdag_ptype_hits[i]) for i in range(7)},
            "expert_hits": {EXPERT_NAMES[i]: int(st.bpdag_expert_hits[i]) for i in range(NB_NUM_EXPERTS)},
        }

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.nb_ctx_destroy(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()
