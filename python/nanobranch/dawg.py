"""Plane 1: Full-Vocab Myhill-Nerode Minimized Canonical BPE DAWG (`MinimizedBPEDAWG`).

Operates directly on exact raw UTF-8 byte sequences (primitives 0..255) from `TokenizerAdapter`,
supporting HF `tokenizer.json`, Mistral Tekken v15 (offset-1000 BPE ranks), and `tiktoken.model`
with 100.000% bijective token ID recovery and zero vocabulary censorship.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional

import numpy as np

from .core import load_lib
from .tokenizers import TokenizerAdapter


class MinimizedBPEDAWG:
    """Minimal Acyclic Finite-State Transducer (DAWG/MAFST) over raw byte primitives."""

    def __init__(
        self,
        edge_start: np.ndarray,
        is_terminal: np.ndarray,
        node_junc_id: np.ndarray,
        edge_sym: np.ndarray,
        edge_dst: np.ndarray,
        edge_rank_delta: np.ndarray,
        rank_to_tid: np.ndarray,
        special_ids: np.ndarray,
        *,
        tree_nodes_before: int = 0,
    ):
        self._lib = load_lib()
        self.edge_start = np.ascontiguousarray(edge_start, dtype=np.uint32)
        self.is_terminal = np.ascontiguousarray(is_terminal, dtype=np.uint8)
        self.node_junc_id = np.ascontiguousarray(node_junc_id, dtype=np.uint16)
        self.edge_sym = np.ascontiguousarray(edge_sym, dtype=np.uint8)
        self.edge_dst = np.ascontiguousarray(edge_dst, dtype=np.uint32)
        self.edge_rank_delta = np.ascontiguousarray(edge_rank_delta, dtype=np.uint32)
        self.rank_to_tid = np.ascontiguousarray(rank_to_tid, dtype=np.int32)
        self.special_ids = np.ascontiguousarray(special_ids, dtype=np.int32)
        self.num_nodes = int(self.is_terminal.size)
        self.num_edges = int(self.edge_sym.size)
        self.num_terminals = int(self.rank_to_tid.size)
        self.num_specials = int(self.special_ids.size)
        self.tree_nodes_before = int(tree_nodes_before)

        indeg = (
            np.bincount(self.edge_dst, minlength=self.num_nodes)
            if self.num_edges
            else np.zeros(self.num_nodes, dtype=np.int64)
        )
        self.shared_in_deg_gt1_nodes = int(np.sum(indeg > 1))
        self.max_in_degree = int(indeg.max()) if indeg.size else 0

        self._ptr = self._lib.nb_dawg_create(
            self.num_nodes,
            self.num_edges,
            self.num_terminals,
            self.num_specials,
            0,
            0,
            self.edge_start.ctypes.data,
            self.is_terminal.ctypes.data,
            self.node_junc_id.ctypes.data,
            self.edge_sym.ctypes.data,
            self.edge_dst.ctypes.data,
            self.edge_rank_delta.ctypes.data,
            self.rank_to_tid.ctypes.data,
            self.special_ids.ctypes.data,
            None,
            None,
        )
        if not self._ptr:
            raise MemoryError("Failed to allocate nb_dawg_t")

    @property
    def nbytes(self) -> int:
        return int(
            self.edge_start.nbytes
            + self.is_terminal.nbytes
            + self.node_junc_id.nbytes
            + self.edge_sym.nbytes
            + self.edge_dst.nbytes
            + self.edge_rank_delta.nbytes
            + self.rank_to_tid.nbytes
            + self.special_ids.nbytes
        )

    def lookup_bytes(self, raw: bytes) -> int:
        if not raw:
            return -1
        arr = np.frombuffer(raw, dtype=np.uint8)
        return int(self._lib.nb_dawg_lookup_prims(self._ptr, arr.ctypes.data, int(arr.size)))

    def decode_logits(
        self,
        logits: np.ndarray,
        *,
        pipe_id: int = 0,
        max_tokens: int = 4,
    ) -> tuple[list[int], list[float]]:
        """Decode ``[n_steps, n_prims]`` primitive logits into 100% valid dictionary token IDs."""
        lg = np.ascontiguousarray(logits, dtype=np.float32)
        if lg.ndim != 2 or lg.shape[0] <= 0 or lg.shape[1] <= 0 or max_tokens <= 0:
            return [], []
        n_steps, n_prims = int(lg.shape[0]), int(lg.shape[1])
        cap = int(max_tokens)
        out_t = np.zeros(cap, dtype=np.int32)
        out_c = np.zeros(cap, dtype=np.float32)
        n = int(
            self._lib.nb_dawg_decode_logits(
                self._ptr,
                lg.ctypes.data,
                n_steps,
                n_prims,
                int(pipe_id),
                out_t.ctypes.data,
                out_c.ctypes.data,
                cap,
            )
        )
        return out_t[:n].tolist(), out_c[:n].tolist()

    def save_npz(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            edge_start=self.edge_start,
            is_terminal=self.is_terminal,
            node_junc_id=self.node_junc_id,
            edge_sym=self.edge_sym,
            edge_dst=self.edge_dst,
            edge_rank_delta=self.edge_rank_delta,
            rank_to_tid=self.rank_to_tid,
            special_ids=self.special_ids,
            tree_nodes_before=np.asarray([self.tree_nodes_before], dtype=np.int64),
        )

    @classmethod
    def load_npz(cls, path: str | Path) -> "MinimizedBPEDAWG":
        arrs = np.load(Path(path))
        return cls(
            arrs["edge_start"],
            arrs["is_terminal"],
            arrs["node_junc_id"],
            arrs["edge_sym"],
            arrs["edge_dst"],
            arrs["edge_rank_delta"],
            arrs["rank_to_tid"],
            arrs["special_ids"],
            tree_nodes_before=int(arrs["tree_nodes_before"][0]),
        )

    @classmethod
    def from_adapter(
        cls,
        adapter: TokenizerAdapter,
        *,
        cache_path: Optional[str | Path] = None,
    ) -> "MinimizedBPEDAWG":
        if cache_path is not None and Path(cache_path).is_file():
            return cls.load_npz(cache_path)

        # Deduplicate raw byte sequences cleanly (keep lowest canonical tid if tokenizer has aliases)
        seen_bytes: dict[bytes, int] = {}
        for tid in sorted(adapter.base_id_to_bytes.keys()):
            raw = adapter.base_id_to_bytes[tid]
            if not raw:
                continue
            if raw not in seen_bytes:
                seen_bytes[raw] = int(tid)

        # 1. Build canonical prefix tree over raw bytes 0..255
        children: list[dict[int, int]] = [{}]
        term_tid: list[int] = [-1]
        for raw, tid in seen_bytes.items():
            node = 0
            for b in raw:
                nxt = children[node].get(b)
                if nxt is None:
                    nxt = len(children)
                    children[node][b] = nxt
                    children.append({})
                    term_tid.append(-1)
                node = nxt
            term_tid[node] = tid
        tree_nodes = len(children)

        # 2. Iterative BFS topological order -> reverse post-order Revuz suffix minimization
        bfs = [0]
        for u in bfs:
            if children[u]:
                bfs.extend(children[u].values())

        old_to_canon = [-1] * tree_nodes
        sig_to_canon: dict[tuple, int] = {}
        c_edges_raw: list[list[tuple[int, int]]] = []
        c_is_term: list[int] = []
        c_sub_cnt: list[int] = []

        for u in reversed(bfs):
            ist = 1 if term_tid[u] >= 0 else 0
            ed = tuple((sym, old_to_canon[ch]) for sym, ch in sorted(children[u].items()))
            sig_u = (ist, ed)
            cid = sig_to_canon.get(sig_u)
            if cid is None:
                cid = len(c_is_term)
                sig_to_canon[sig_u] = cid
                c_is_term.append(ist)
                c_edges_raw.append(list(ed))
                cnt = ist
                for _sym, cdst in ed:
                    cnt += c_sub_cnt[cdst]
                c_sub_cnt.append(cnt)
            old_to_canon[u] = cid

        # Re-index so canonical root is node 0
        old_root = old_to_canon[0]
        n_nodes = len(c_is_term)
        perm = list(range(n_nodes))
        if old_root != 0:
            perm[0] = old_root
            perm[old_root] = 0
        inv_perm = [0] * n_nodes
        for new_i, old_i in enumerate(perm):
            inv_perm[old_i] = new_i

        # 3. Emit CSR arrays + exact minimal-perfect-hash edge_rank_delta
        edge_start = np.zeros(n_nodes + 1, dtype=np.uint32)
        is_terminal = np.zeros(n_nodes, dtype=np.uint8)
        node_junc_id = np.full(n_nodes, 0xFFFF, dtype=np.uint16)
        edge_sym_list: list[int] = []
        edge_dst_list: list[int] = []
        edge_rdelta_list: list[int] = []

        for new_u in range(n_nodes):
            old_u = perm[new_u]
            ist = c_is_term[old_u]
            is_terminal[new_u] = ist
            edge_start[new_u] = len(edge_sym_list)
            running = ist
            for sym, old_dst in c_edges_raw[old_u]:
                edge_sym_list.append(sym)
                edge_dst_list.append(inv_perm[old_dst])
                edge_rdelta_list.append(running)
                running += c_sub_cnt[old_dst]
        edge_start[n_nodes] = len(edge_sym_list)

        # 4. Populate rank_to_tid[rank] by walking every unique base token through the DAWG
        n_terms = int(c_sub_cnt[old_root])
        rank_to_tid = np.full(n_terms, -1, dtype=np.int32)
        edge_sym = np.asarray(edge_sym_list, dtype=np.uint8)
        edge_dst = np.asarray(edge_dst_list, dtype=np.uint32)
        edge_rank_delta = np.asarray(edge_rdelta_list, dtype=np.uint32)

        for raw, tid in seen_bytes.items():
            node = 0
            rank = 0
            for b in raw:
                lo = int(edge_start[node])
                hi = int(edge_start[node + 1])
                idx = int(np.searchsorted(edge_sym[lo:hi], b))
                pos = lo + idx
                rank += int(edge_rank_delta[pos])
                node = int(edge_dst[pos])
            rank_to_tid[rank] = tid

        special_ids = np.asarray(adapter.special_ids, dtype=np.int32)
        dawg = cls(
            edge_start,
            is_terminal,
            node_junc_id,
            edge_sym,
            edge_dst,
            edge_rank_delta,
            rank_to_tid,
            special_ids,
            tree_nodes_before=tree_nodes,
        )
        if cache_path is not None:
            dawg.save_npz(cache_path)
        return dawg

    def verify_bijection(self, adapter: TokenizerAdapter, max_checks: int = 5000) -> tuple[int, int]:
        """Verify exact raw-byte -> canonical token_id recovery on a stratified vocab sample."""
        # Deduplicate aliases so canonical lowest tid matches
        canon_by_bytes: dict[bytes, int] = {}
        for tid in sorted(adapter.base_id_to_bytes.keys()):
            b = adapter.base_id_to_bytes[tid]
            if b and b not in canon_by_bytes:
                canon_by_bytes[b] = int(tid)
        items = list(canon_by_bytes.items())
        step = max(1, len(items) // max(1, max_checks))
        checked = 0
        for raw, expected_tid in items[::step]:
            got = self.lookup_bytes(raw)
            if got != expected_tid:
                raise AssertionError(
                    f"DAWG bijection mismatch for bytes={raw!r}: got={got}, expected={expected_tid}"
                )
            checked += 1
        return checked, checked

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.nb_dawg_destroy(self._ptr)
            self._ptr = None

    def __del__(self):
        self.close()


def dawg_cache_sig(adapter: TokenizerAdapter) -> str:
    return hashlib.sha256(f"{adapter.file_sha256}:{adapter.vocab_size}".encode()).hexdigest()[:16]
