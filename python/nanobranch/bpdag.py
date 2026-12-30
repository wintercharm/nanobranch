"""Plane 2: Model-agnostic Workflow-Adaptive Category-Piped BP-DAG (`NBD1` v2) builder & packer."""

from __future__ import annotations

import collections
import ctypes
import re
import struct
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .core import (
    DEFAULT_MAX_W_1L,
    DEFAULT_MAX_W_ML,
    EXPERT_NAMES,
    NB_F_CLOSE,
    NB_F_FENCE,
    NB_F_IDENT,
    NB_F_INDENT,
    NB_F_LATEX,
    NB_F_MDPIPE,
    NB_F_NEWLINE,
    NB_F_OPEN,
    NB_MAGIC_NBD1,
    NB_NUM_CATS,
    NB_NUM_EXPERTS,
    NB_NUM_PIPES,
    NB_NUM_SENTINELS,
    NB_OP_INDENT,
    NB_PT_CAT3,
    NB_PT_HYB_LEFT,
    NB_PT_HYB_MID,
    NB_PT_HYB_RGHT,
    NB_PT_LEX2,
    NB_PT_LEX3,
    NB_THEMED_E,
    NB_VERSION_NBD1,
    NB_WAYS,
    PORTAL_TYPE_NAMES,
    NanoBranchBPDAG,
    NanoBranchPredictor,
    load_lib,
)
from .tokenizers import TokenizerAdapter

OOS_SLOT_CATS = frozenset({7, 8, 9, 15, 16, 17, 18, 25, 26, 27})

_TOK_META_DTYPE = np.dtype(
    [("cat_id", np.uint8), ("struct_flags", np.uint8), ("expert_lo", np.int8, (NB_THEMED_E,)), ("delim_pair", np.uint8), ("_pad", np.uint8)]
)
_PORTAL_DTYPE = np.dtype(
    [("key_tag", np.uint64), ("dag_node", np.uint32), ("expert_mask", np.uint16), ("base_conf_q8", np.uint8), ("pipe_override", np.uint8)]
)
_NODE_DTYPE = np.dtype([("edge_start", np.uint32), ("out_deg", np.uint16), ("pipe_idx", np.uint16)])
_EDGE_DTYPE = np.dtype([("tok_or_op", np.uint32), ("dst_node", np.uint32)])
_PIPE_DTYPE = np.dtype([("edge_rank0", np.uint8), ("conf0_q8", np.uint8), ("edge_rank1", np.uint8), ("conf1_q8", np.uint8)])

_RE_LATEX = re.compile(r"\\(frac|sum|int|alpha|beta|gamma|theta|lambda|sigma|left|right|begin|end|text|sqrt|cdot|times|le|ge|neq|approx|infty|partial)")
_RE_KW_CTRL = re.compile(r"^\s*(if|else|elif|for|while|return|break|continue|match|case|try|except|finally|yield|await|switch|default)\s*$")
_RE_KW_DECL = re.compile(r"^\s*(def|class|import|from|async|const|let|var|function|struct|typedef|static|inline|void|public|private|fn|pub|impl)\s*$")
_RE_TYPE = re.compile(r"^\s*(int|float|str|bool|list|dict|tuple|set|bytes|None|True|False|true|false|null|uint32_t|int32_t|uint8_t|size_t|string|number|boolean)\s*$")
_RE_THINK = re.compile(r"\s*(Wait|Therefore|Thus|Hence|Let's|Check|Verify|Actually|However|First|Second|Next|Notice|Suppose|Step)\b")


def make_portal_key(ptype: int, a: int, b: int, c: int) -> int:
    return ((ptype & 0xF) << 60) | ((a & 0xFFFFF) << 40) | ((b & 0xFFFFF) << 20) | (c & 0xFFFFF)


def _align64_bytes(data: bytes) -> bytes:
    rem = len(data) & 63
    return data if rem == 0 else (data + b"\x00" * (64 - rem))


def classify_vocab(
    adapter: TokenizerAdapter,
    domain_corpora: Optional[dict[int, Sequence[np.ndarray]]] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Deterministically classify every token in `[0..vocab_size-1]` into 32 categories + flags + 12-expert log-odds."""
    V = adapter.vocab_size
    special_set = set(adapter.special_ids)
    t_open = adapter.think_open_id
    t_close = adapter.think_close_id

    delim_close_toks = [-1] * 8
    for idx, ch in ((1, ")"), (2, "]"), (3, "}"), (4, '"'), (5, "'"), (6, ">")):
        tid = adapter.str_to_id.get(ch)
        if tid is not None:
            delim_close_toks[idx] = int(tid)

    fence_spec = [
        ("python", 0), ("py", 0), ("c", 1), ("cpp", 1), ("metal", 1), ("rust", 1),
        ("js", 2), ("ts", 2), ("typescript", 2), ("javascript", 2),
        ("sh", 3), ("bash", 3), ("sql", 3), ("yaml", 3),
        ("json", 4), ("latex", 5),
    ]
    fence_lang_toks = [-1] * 16
    fence_lang_expert = [0] * 16
    for i, (lang, exp_id) in enumerate(fence_spec):
        tid = adapter.str_to_id.get(lang)
        if tid is not None:
            fence_lang_toks[i] = int(tid)
            fence_lang_expert[i] = int(exp_id)

    tok_meta = np.zeros(V, dtype=_TOK_META_DTYPE)
    morph = np.zeros((V, NB_THEMED_E), dtype=np.float32)

    func_det = {" the", " a", " an", " of", " in", " to", " for", " on", " with", " at", " by", " from", " as", " into", "the", "of", "in", "to", "for", "on", "with"}
    func_aux = {" is", " are", " was", " were", " be", " been", " has", " have", " had", " will", " would", " can", " could", " should", " and", " or", " but", " that", " which", " this", " these", " those", " not"}
    open_map = {"(": 1, " (": 1, "[": 2, " [": 2, "{": 3, " {": 3, '"': 4, ' "': 4}
    close_map = {")": 1, "]": 2, "}": 3, '")': 1, '"]': 2, '"}': 3, ");": 1, "],": 2, "},": 3}

    for tid, s in adapter.id_to_str.items():
        if tid < 0 or tid >= V:
            continue
        flags = 0
        dpair = 0
        if "\n" in s:
            flags |= NB_F_NEWLINE
        if s and s.strip(" \t") == "" and ("\n" not in s) and (len(s) >= 2 or s == "\t"):
            flags |= NB_F_INDENT
        if "```" in s:
            flags |= NB_F_FENCE
        if "|" in s and "||" not in s:
            flags |= NB_F_MDPIPE
        if s in ("$", "$$", "\\[", "\\]", "\\(", "\\)") or s.startswith("\\begin") or s.startswith("\\end"):
            flags |= NB_F_LATEX
        if s in open_map:
            flags |= NB_F_OPEN
            dpair = open_map[s]
        elif s in close_map:
            flags |= NB_F_CLOSE
            dpair = close_map[s]

        st = s.strip()
        if tid == t_open or tid == t_close:
            cat = 28
        elif tid in special_set:
            cat = 29
        elif "\n" in s:
            cat = 1
        elif flags & NB_F_INDENT:
            cat = 0
        elif flags & NB_F_OPEN:
            cat = 2
        elif flags & NB_F_CLOSE:
            cat = 3
        elif st in (".", ";", "!", "?"):
            cat = 4
        elif st in (",", ":", "::", "->", "=>"):
            cat = 5
        elif st in ("=", "==", "!=", "+=", "-=", "*=", "/=", "+", "-", "*", "/", "<", ">", "<=", ">=", "&", "^", "%"):
            cat = 6
        elif st.isdigit():
            cat = 7 if len(st) <= 3 else 8
        elif any(ch.isdigit() for ch in st) and ("." in st or "%" in st or st.startswith("0x")):
            cat = 9
        elif s.startswith("\\") or _RE_LATEX.search(s):
            cat = 10 if s.startswith("\\") else 11
        elif _RE_KW_CTRL.match(s):
            cat = 12
        elif _RE_KW_DECL.match(s):
            cat = 13
        elif _RE_TYPE.match(s):
            cat = 14
        elif "_" in st and len(st) >= 3 and st.replace("_", "").isalnum():
            cat = 15
            flags |= NB_F_IDENT
        elif len(st) >= 3 and any(c.isupper() for c in st[1:]) and st.isalnum():
            cat = 16
            flags |= NB_F_IDENT
        elif len(st) >= 2 and st.isupper() and st.replace("_", "").isalpha():
            cat = 17
            flags |= NB_F_IDENT
        elif len(st) in (1, 2) and st.isalpha() and not s.startswith(" "):
            cat = 18
        elif '":' in s or '{"' in s or '", ' in s or '",' in s:
            cat = 19
        elif any(ext in s for ext in (".py", ".md", ".json", ".c", ".h", ".ts", ".js", ".cpp", "/")):
            cat = 20
        elif flags & (NB_F_MDPIPE | NB_F_FENCE) or s.startswith("##") or s.startswith("|---"):
            cat = 21
        elif _RE_THINK.search(s):
            cat = 22
        elif s in func_det:
            cat = 23
        elif s in func_aux:
            cat = 24
        elif any(ord(ch) > 0x2E7F for ch in s):
            cat = 30
        elif st and st[0].isupper() and st.isalpha():
            cat = 25
        elif st and st.islower() and st.isalpha():
            cat = 26
        elif len(st) >= 2 and st.isalpha() and not s.startswith(" "):
            cat = 27
        else:
            cat = 31

        tok_meta[tid]["cat_id"] = cat
        tok_meta[tid]["struct_flags"] = flags
        tok_meta[tid]["delim_pair"] = dpair

        # Morphological domain priors across 12 themed experts
        if cat in (15, 13):
            morph[tid, 0] += 1.0
            morph[tid, 1] += 0.8
            morph[tid, 2] += 0.6
        if cat == 16:
            morph[tid, 2] += 1.0
            morph[tid, 0] += 0.5
        if cat == 17:
            morph[tid, 1] += 0.9
            morph[tid, 3] += 0.8
        if cat == 19:
            morph[tid, 4] += 1.8
        if cat in (10, 11) or (flags & NB_F_LATEX):
            morph[tid, 5] += 1.8
        if cat == 9 or (flags & NB_F_MDPIPE):
            morph[tid, 6] += 1.2
        if cat == 21 or (flags & NB_F_FENCE):
            morph[tid, 7] += 1.2
        if cat == 22 or tid in (t_open, t_close):
            morph[tid, 8] += 1.5
        if cat in (23, 24):
            morph[tid, 9] += 0.4
            morph[tid, 10] += 0.4
        if cat == 30:
            morph[tid, 11] += 1.6

    # Empirical corpus log-odds (when domain corpora provided)
    lo = morph.copy()
    if domain_corpora:
        counts = np.ones((V, NB_THEMED_E), dtype=np.float64) * 0.5
        for eid, segs in domain_corpora.items():
            if not (0 <= eid < NB_THEMED_E):
                continue
            for seg in segs:
                a = np.asarray(seg, dtype=np.int32).ravel()
                valid = a[(a >= 0) & (a < V)]
                if valid.size:
                    counts[:, eid] += np.bincount(valid, minlength=V)
        totals = counts.sum(axis=0, keepdims=True)
        probs = counts / np.maximum(totals, 1.0)
        bg = counts.sum(axis=1, keepdims=True) / max(float(counts.sum()), 1.0)
        emp = np.log(np.maximum(probs, 1e-12) / np.maximum(bg, 1e-12)).astype(np.float32)
        emp = np.clip(emp, -6.0, 6.0)
        lo = 0.25 * morph + 0.75 * emp

    lo_q = np.clip(np.round(lo * 16.0), -127, 127).astype(np.int8)
    tok_meta["expert_lo"] = lo_q

    # Build deterministic pipe_lut[14, 32] -> 0..15
    pipe_lut = np.zeros((NB_NUM_EXPERTS, NB_NUM_CATS), dtype=np.uint8)
    for e in range(NB_NUM_EXPERTS):
        for c in range(NB_NUM_CATS):
            pipe_lut[e, c] = (e if e < NB_NUM_PIPES else 0) & 0x0F

    meta_info = {
        "think_open_id": t_open,
        "think_close_id": t_close,
        "pipe_lut": pipe_lut,
        "delim_close_toks": delim_close_toks,
        "fence_lang_toks": fence_lang_toks,
        "fence_lang_expert": fence_lang_expert,
    }
    return tok_meta, meta_info


def canonicalize_dynamic_ops(segs: Sequence[np.ndarray], tok_meta: np.ndarray) -> list[np.ndarray]:
    flags_arr = tok_meta["struct_flags"]
    V = len(flags_arr)
    out: list[np.ndarray] = []
    for seg in segs:
        a = np.asarray(seg, dtype=np.int32).ravel()
        c = a.copy()
        if a.size == 0:
            out.append(c)
            continue
        in_range = (a >= 0) & (a < V)
        fl = np.where(in_range, flags_arr[np.clip(a, 0, V - 1)], 0)
        prev_nl = np.zeros(a.size, dtype=np.bool_)
        if a.size > 1:
            prev_nl[1:] = (fl[:-1] & NB_F_NEWLINE) != 0
        idxs = np.flatnonzero(prev_nl & ((fl & NB_F_INDENT) != 0))
        cur_ind = -1
        for i in idxs.tolist():
            tid = int(a[i])
            if cur_ind >= 0 and tid == cur_ind:
                c[i] = NB_OP_INDENT
            cur_ind = tid
        out.append(c)
    return out


def mine_generalized_portals(
    segs_raw: Sequence[np.ndarray],
    segs_canon: Sequence[np.ndarray],
    tok_meta: np.ndarray,
    *,
    expert_id: int,
    ptype: int,
    max_len: int = 8,
    min_count: int = 3,
    min_step_count: int = 2,
    min_doc_freq: int = 3,
    alpha1: float = 3.2,
    alpha_step: float = 2.0,
    min_p1: float = 0.58,
    min_pj: float = 0.45,
    conf_scale: float = 0.90,
) -> list[tuple[int, int, int, int, int, float, list[int], list[float], int, int]]:
    cat_arr = tok_meta["cat_id"]
    V = len(cat_arr)
    parts_raw: list[np.ndarray] = []
    parts_can: list[np.ndarray] = []
    doc_parts: list[np.ndarray] = []
    sent = np.asarray([-1], dtype=np.int32)
    next_doc = 0
    for sr, sc in zip(segs_raw, segs_canon):
        if sr.size >= 5:
            parts_raw.append(sr)
            parts_raw.append(sent)
            parts_can.append(sc)
            parts_can.append(sent)
            doc_parts.append(np.full(sr.size, next_doc, dtype=np.int32))
            doc_parts.append(sent)
            next_doc += 1
    if not parts_raw:
        return []
    pad = np.full(max_len + 4, -1, dtype=np.int32)
    raw = np.concatenate(parts_raw + [pad])
    can = np.concatenate(parts_can + [pad])
    docs = np.concatenate(doc_parts + [pad])

    n_pos = raw.size - (3 + max_len)
    if n_pos <= 0:
        return []
    r0, r1, r2 = raw[:n_pos], raw[1 : n_pos + 1], raw[2 : n_pos + 2]
    d1 = can[3 : n_pos + 3]
    d1_ok = ((d1 >= 0) & (d1 < V)) | (d1 == NB_OP_INDENT)
    if ptype == NB_PT_LEX2:
        vmask = (r1 >= 0) & (r1 < V) & (r2 >= 0) & (r2 < V) & d1_ok
    else:
        vmask = (r0 >= 0) & (r0 < V) & (r1 >= 0) & (r1 < V) & (r2 >= 0) & (r2 < V) & d1_ok
    pos = np.flatnonzero(vmask)
    if pos.size < min_count:
        return []

    t0, t1, t2 = raw[pos], raw[pos + 1], raw[pos + 2]
    c0 = cat_arr[np.clip(t0, 0, V - 1)].astype(np.int32)
    c1 = cat_arr[np.clip(t1, 0, V - 1)].astype(np.int32)
    c2 = cat_arr[np.clip(t2, 0, V - 1)].astype(np.int32)

    oos_arr = np.zeros(32, dtype=np.bool_)
    for c_id in OOS_SLOT_CATS:
        oos_arr[c_id] = True

    if ptype == NB_PT_LEX3:
        ka, kb, kc = t0, t1, t2
    elif ptype == NB_PT_HYB_MID:
        keep = oos_arr[c1]
        pos = pos[keep]; ka, kb, kc = t0[keep], c1[keep], t2[keep]
    elif ptype == NB_PT_HYB_LEFT:
        keep = oos_arr[c0]
        pos = pos[keep]; ka, kb, kc = c0[keep], t1[keep], t2[keep]
    elif ptype == NB_PT_HYB_RGHT:
        keep = oos_arr[c2]
        pos = pos[keep]; ka, kb, kc = t0[keep], t1[keep], c2[keep]
    elif ptype == NB_PT_LEX2:
        ka = np.zeros(pos.size, dtype=np.int32)
        kb, kc = t1, t2
    else:
        ka = np.zeros(pos.size, dtype=np.int32)
        kb = (c0 << 5) | c1
        kc = c2

    if pos.size < min_count:
        return []

    d_cols_raw = [can[pos + 3 + j] for j in range(max_len)]
    cols = [ka, kb, kc] + d_cols_raw
    order = np.lexsort(cols[::-1])
    scols = [c[order] for c in cols]
    sdocs = docs[pos][order]
    sa, sb, sc = scols[0], scols[1], scols[2]
    d_cols = scols[3:]
    n_s = sa.size

    if n_s > 1:
        diff = (sa[1:] != sa[:-1]) | (sb[1:] != sb[:-1]) | (sc[1:] != sc[:-1])
        starts = np.concatenate(([0], np.flatnonzero(diff) + 1))
    else:
        starts = np.asarray([0], dtype=np.int64)
    ends = np.concatenate((starts[1:], [n_s]))
    keep_runs = np.flatnonzero((ends - starts) >= min_count)

    out: list[tuple[int, int, int, int, int, float, list[int], list[float], int, int]] = []
    for ridx in keep_runs.tolist():
        lo, hi = int(starts[ridx]), int(ends[ridx])
        cur_lo, cur_hi = lo, hi
        denom = float(hi - lo)
        ptoks: list[int] = []
        pconfs: list[float] = []
        for step in range(max_len):
            col = d_cols[step]
            span = cur_hi - cur_lo
            if span <= 0:
                break
            sub = col[cur_lo:cur_hi]
            chg = np.flatnonzero(sub[1:] != sub[:-1])
            r_s = np.concatenate(([0], chg + 1))
            r_e = np.concatenate((chg + 1, [span]))
            r_vals = sub[r_s]
            r_cnts = r_e - r_s
            vm = ((r_vals >= 0) & (r_vals < V)) | (r_vals == NB_OP_INDENT)
            if not np.any(vm):
                break
            bi = int(np.argmax(np.where(vm, r_cnts, -1)))
            bc = int(r_cnts[bi])
            bt = int(r_vals[bi])
            ba = cur_lo + int(r_s[bi])
            bb = cur_lo + int(r_e[bi])
            if step == 0:
                if bc < min_count:
                    break
                dsub = sdocs[ba:bb]
                if dsub.size < min_doc_freq or int(np.unique(dsub).size) < min_doc_freq:
                    break
                p = (float(bc) / (denom + alpha1)) * conf_scale
                if p < min_p1:
                    break
            else:
                if bc < min_step_count:
                    break
                dsub = sdocs[ba:bb]
                if dsub.size < 2 or int(dsub.min()) == int(dsub.max()):
                    break
                p = (float(bc) / (denom + alpha_step)) * 0.94
                if p < min_pj:
                    break
            ptoks.append(bt)
            pconfs.append(min(0.99, max(0.01, p)))
            cur_lo, cur_hi = ba, bb
            denom = float(bc)
        if ptoks:
            out.append((ptype, int(sa[lo]), int(sb[lo]), int(sc[lo]), expert_id, pconfs[0], ptoks, pconfs, hi - lo, 0))
    return out


def pack_nbdag_buffer(
    *,
    vocab_size: int,
    think_open_id: int,
    think_close_id: int,
    tok_meta: np.ndarray,
    portal_records: Sequence[tuple[int, int, int, int, int, float, Sequence[int], Sequence[float], int, int]],
    pipe_lut: np.ndarray,
    delim_close_toks: Sequence[int],
    fence_lang_toks: Sequence[int],
    fence_lang_expert: Sequence[int],
    sentinels: Sequence[tuple[int, int, int]],
    portal_set_bits: int = 16,
    expert_max_w_1l: Sequence[int] = DEFAULT_MAX_W_1L,
    expert_max_w_ml: Sequence[int] = DEFAULT_MAX_W_ML,
    expert_min_conf_q8: Optional[Sequence[int]] = None,
) -> tuple[bytes, dict[str, Any]]:
    """Pack a 64-byte-aligned `NBD1` (v2) buffer with 16 vocab sentinels + shared Macro-DAG."""
    lib = load_lib()
    num_sets = 1 << portal_set_bits
    set_mask = num_sets - 1

    nodes_edges: list[list[tuple[int, int]]] = []
    nodes_pipe: list[int] = []
    pipe_rows: list[np.ndarray] = []
    suffix_intern: dict[tuple[int, int], int] = {}

    def _intern_tail(toks: Sequence[int], confs: Sequence[float]) -> int:
        dst = 0xFFFFFFFF
        for j in range(len(toks) - 1, -1, -1):
            cq = max(1, min(255, int(round(float(confs[j]) * 255.0))))
            packed = ((cq & 0xFF) << 24) | (int(toks[j]) & 0xFFFFFF)
            sig = (packed, dst)
            nid = suffix_intern.get(sig)
            if nid is None:
                nid = len(nodes_edges)
                suffix_intern[sig] = nid
                nodes_edges.append([(packed, dst)])
                nodes_pipe.append(0xFFFF)
            dst = nid
        return dst

    grouped: dict[int, list[tuple[int, float, tuple[int, ...], tuple[float, ...], int, int]]] = collections.defaultdict(list)
    for rec in portal_records:
        ptype, a, b, c, eid, bconf, ptoks, sconfs, sup, pov = rec
        if not ptoks:
            continue
        ktag = make_portal_key(ptype, a, b, c)
        grouped[ktag].append((int(eid), float(bconf), tuple(int(x) for x in ptoks), tuple(float(x) for x in sconfs), int(sup), int(pov)))

    packed_portals_list: list[tuple[float, int, int, int, int, int]] = []
    branching_shared = 0

    for ktag, items in grouped.items():
        by_seq: dict[tuple[int, ...], list[tuple[int, float, tuple[float, ...], int, int]]] = collections.defaultdict(list)
        for eid, bconf, ptoks, sconfs, sup, pov in items:
            by_seq[ptoks].append((eid, bconf, sconfs, sup, pov))
        if len(by_seq) == 1:
            ptoks, group = next(iter(by_seq.items()))
            emask = 0
            best_bc = 0.0
            tot_sup = 0
            best_sc = group[0][2]
            best_pov = group[0][4]
            for eid, bconf, sconfs, sup, pov in group:
                if 0 <= eid < NB_NUM_EXPERTS:
                    emask |= (1 << eid)
                if bconf > best_bc:
                    best_bc, best_sc, best_pov = bconf, sconfs, pov
                tot_sup += sup
            if emask == 0:
                continue
            dag_node = _intern_tail(ptoks, best_sc)
            cq = max(1, min(255, int(round(best_bc * 255.0))))
            packed_portals_list.append((float(tot_sup) * best_bc * (1.0 + 0.1 * len(ptoks)), ktag, dag_node, emask, cq, best_pov))
        else:
            branches = sorted(by_seq.items(), key=lambda kv: sum(x[3] * x[1] for x in kv[1]), reverse=True)[:8]
            j_edges: list[tuple[int, int]] = []
            pipe_to_cands: dict[int, list[tuple[float, int, int]]] = collections.defaultdict(list)
            emask_all = 0
            max_bc = 0.0
            tot_sup = 0
            for rel_idx, (ptoks, group) in enumerate(branches):
                tail_dst = _intern_tail(ptoks[1:], group[0][2][1:]) if len(ptoks) > 1 else 0xFFFFFFFF
                b_best_c = max(x[1] for x in group)
                cq_def = max(1, min(255, int(round(b_best_c * 255.0))))
                j_edges.append((((cq_def & 0xFF) << 24) | (ptoks[0] & 0xFFFFFF), tail_dst))
                for eid, bconf, _sc, sup, _pov in group:
                    if 0 <= eid < NB_NUM_EXPERTS:
                        emask_all |= (1 << eid)
                        for pid in sorted({int(p) for p in pipe_lut[eid].tolist()}):
                            pipe_to_cands[pid].append((bconf * (1.0 + 0.05 * len(ptoks)), rel_idx, max(1, min(255, int(round(bconf * 255.0))))))
                    if bconf > max_bc:
                        max_bc = bconf
                    tot_sup += sup
            if emask_all == 0 or not j_edges:
                continue
            junc_pid = len(pipe_rows)
            if junc_pid < 0xFFFE:
                prow = np.zeros(NB_NUM_PIPES, dtype=_PIPE_DTYPE)
                prow["edge_rank0"] = 0xFF
                prow["edge_rank1"] = 0xFF
                for pid, cands in pipe_to_cands.items():
                    if not (0 <= pid < NB_NUM_PIPES):
                        continue
                    cands.sort(key=lambda x: x[0], reverse=True)
                    seen_r: set[int] = set()
                    uniq = []
                    for _sc, ridx, cq in cands:
                        if ridx not in seen_r:
                            seen_r.add(ridx)
                            uniq.append((ridx, cq))
                    if uniq:
                        prow[pid]["edge_rank0"] = uniq[0][0]
                        prow[pid]["conf0_q8"] = uniq[0][1]
                    if len(uniq) >= 2:
                        prow[pid]["edge_rank1"] = uniq[1][0]
                        prow[pid]["conf1_q8"] = uniq[1][1]
                pipe_rows.append(prow)
                j_nid = len(nodes_edges)
                nodes_edges.append(j_edges)
                nodes_pipe.append(junc_pid)
                branching_shared += 1
                cq = max(1, min(255, int(round(max_bc * 255.0))))
                packed_portals_list.append((float(tot_sup) * max_bc * 1.25, ktag, j_nid, emask_all, cq, 0))

    portals = np.zeros((num_sets, NB_WAYS), dtype=_PORTAL_DTYPE)
    pt_counts = [0] * 7
    dropped = 0
    if packed_portals_list:
        ktags_arr = np.ascontiguousarray(np.asarray([x[1] for x in packed_portals_list], dtype=np.uint64))
        sets_arr = np.empty(len(packed_portals_list), dtype=np.uint32)
        lib.nb_bpdag_hash_batch(ktags_arr.ctypes.data, int(len(packed_portals_list)), ctypes.c_uint32(set_mask), sets_arr.ctypes.data)
        buckets: dict[int, list[tuple[float, int, int, int, int, int]]] = collections.defaultdict(list)
        for idx, item in enumerate(packed_portals_list):
            buckets[int(sets_arr[idx])].append(item)
        for s_idx, b_items in buckets.items():
            b_items.sort(key=lambda x: x[0], reverse=True)
            way = 0
            for _prio, ktag, dag_node, emask, cq, pov in b_items:
                if way >= NB_WAYS:
                    dropped += 1
                    continue
                portals[s_idx, way]["key_tag"] = np.uint64(ktag)
                portals[s_idx, way]["dag_node"] = np.uint32(dag_node)
                portals[s_idx, way]["expert_mask"] = np.uint16(emask)
                portals[s_idx, way]["base_conf_q8"] = np.uint8(cq)
                portals[s_idx, way]["pipe_override"] = np.uint8(pov & 0x0F)
                pt = int((ktag >> 60) & 0xF)
                if 0 <= pt < 7:
                    pt_counts[pt] += 1
                way += 1

    num_nodes = len(nodes_edges)
    num_edges = sum(len(ed) for ed in nodes_edges)
    num_junc_pipes = len(pipe_rows)
    nodes_arr = np.zeros(max(1, num_nodes), dtype=_NODE_DTYPE)
    edges_arr = np.zeros(max(1, num_edges), dtype=_EDGE_DTYPE)
    indeg = np.zeros(max(1, num_nodes), dtype=np.int32)
    epos = 0
    for u in range(num_nodes):
        ed_list = nodes_edges[u]
        nodes_arr[u]["edge_start"] = epos
        nodes_arr[u]["out_deg"] = len(ed_list)
        nodes_arr[u]["pipe_idx"] = nodes_pipe[u]
        for tok_op, dst in ed_list:
            edges_arr[epos]["tok_or_op"] = np.uint32(tok_op)
            edges_arr[epos]["dst_node"] = np.uint32(dst)
            if dst < num_nodes:
                indeg[dst] += 1
            epos += 1
    for _, _, dag_node, _, _, _ in packed_portals_list:
        if dag_node < num_nodes:
            indeg[dag_node] += 1

    pipe_arr = (
        np.ascontiguousarray(np.stack(pipe_rows, axis=0))
        if num_junc_pipes > 0
        else np.zeros((0, NB_NUM_PIPES), dtype=_PIPE_DTYPE)
    )

    hdr = struct.pack(
        "<IIiiiIIIII6I",
        NB_MAGIC_NBD1,
        NB_VERSION_NBD1,
        int(vocab_size),
        int(think_open_id),
        int(think_close_id),
        int(portal_set_bits),
        int(num_nodes),
        int(num_edges),
        int(num_junc_pipes),
        0,
        0, 0, 0, 0, 0, 0,
    )
    assert len(hdr) == 64

    min_conf_q8 = list(expert_min_conf_q8) if expert_min_conf_q8 is not None else [140] * 16
    meta_bytes = (
        np.ascontiguousarray(pipe_lut, dtype=np.uint8).tobytes()
        + bytes([int(x) & 0xFF for x in list(expert_max_w_1l)[:16]])
        + bytes([int(x) & 0xFF for x in list(expert_max_w_ml)[:16]])
        + bytes([int(x) & 0xFF for x in min_conf_q8[:16]])
        + struct.pack("<8i", *[int(x) for x in list(delim_close_toks)[:8]])
        + struct.pack("<16i", *[int(x) for x in list(fence_lang_toks)[:16]])
        + bytes([int(x) & 0xFF for x in list(fence_lang_expert)[:16]])
        + b"\x00" * 32
    )
    assert len(meta_bytes) == 640

    sent_chunks: list[bytes] = []
    for i in range(NB_NUM_SENTINELS):
        if i < len(sentinels):
            tid, blen, hval = sentinels[i]
            sent_chunks.append(struct.pack("<iIQ", int(tid), int(blen), int(hval) & 0xFFFFFFFFFFFFFFFF))
        else:
            sent_chunks.append(struct.pack("<iIQ", -1, 0, 0))
    sent_bytes = b"".join(sent_chunks)
    assert len(sent_bytes) == 256

    tok_meta_b = _align64_bytes(np.ascontiguousarray(tok_meta, dtype=_TOK_META_DTYPE).tobytes())
    portals_b = _align64_bytes(portals.tobytes())
    nodes_b = _align64_bytes(nodes_arr[:num_nodes].tobytes() if num_nodes > 0 else b"")
    edges_b = _align64_bytes(edges_arr[:num_edges].tobytes() if num_edges > 0 else b"")
    pipes_b = pipe_arr.tobytes()

    buf = hdr + meta_bytes + sent_bytes + tok_meta_b + portals_b + nodes_b + edges_b + pipes_b
    stats = {
        "total_bytes": len(buf),
        "total_mib": round(len(buf) / 2**20, 2),
        "portal_set_bits": portal_set_bits,
        "portals_stored": sum(pt_counts),
        "portals_dropped_overflow": dropped,
        "portals_by_type": {PORTAL_TYPE_NAMES[i]: pt_counts[i] for i in range(1, 7) if pt_counts[i] > 0},
        "num_nodes": num_nodes,
        "num_edges": num_edges,
        "num_junc_pipes": num_junc_pipes,
        "branching_shared_portals": branching_shared,
        "shared_in_deg_gt1_nodes": int(np.sum(indeg > 1)) if num_nodes > 0 else 0,
    }
    return buf, stats


def eval_bpdag_episodes(
    bd: NanoBranchBPDAG,
    episodes: Sequence[tuple[int, bool, np.ndarray]],
) -> dict[str, Any]:
    pred = NanoBranchPredictor(bpdag=bd)
    tot_pos = hits = s1_ok = tot_acc = tot_draft = wakes = wake_ok = 0
    conf_sum = 0.0
    by_ptype = {i: {"hits": 0, "ok": 0, "acc": 0, "conf_sum": 0.0} for i in range(1, 7)}
    by_pair: dict[tuple[int, int], dict[str, float]] = collections.defaultdict(lambda: {"hits": 0, "ok": 0, "conf_sum": 0.0})
    by_dom = {i: {"pos": 0, "hits": 0, "ok": 0, "acc": 0} for i in range(NB_THEMED_E)}

    for dom, _has_think, toks in episodes:
        if len(toks) < 24:
            continue
        pred.reset_lane(keep_tage=False)
        pred.ingest_prompt(toks[:8], warm_tage=False)
        for i in range(8, len(toks) - 10):
            cur = int(toks[i])
            st0 = pred.stats()
            dt, dc, _ = pred.predict(cur, max_w=10)
            st1 = pred.stats()
            tot_pos += 1
            by_dom[dom]["pos"] += 1
            if st1["hits"] > st0["hits"] and dt:
                fired_pt = 1
                for pt_i in range(1, 7):
                    nm = PORTAL_TYPE_NAMES[pt_i]
                    if st1["portal_type_hits"][nm] > st0["portal_type_hits"][nm]:
                        fired_pt = pt_i
                        break
                fired_e = 12
                for ei in range(NB_NUM_EXPERTS):
                    nm = EXPERT_NAMES[ei]
                    if st1["expert_hits"][nm] > st0["expert_hits"][nm]:
                        fired_e = ei
                        break
                hits += 1
                by_dom[dom]["hits"] += 1
                by_ptype[fired_pt]["hits"] += 1
                by_ptype[fired_pt]["conf_sum"] += float(dc[0])
                by_pair[(fired_pt, fired_e)]["hits"] += 1
                by_pair[(fired_pt, fired_e)]["conf_sum"] += float(dc[0])
                conf_sum += float(dc[0])

                w = pred.profile.choose_w(dc, active_lanes=1, max_w=10)
                if w > 0:
                    tot_draft += w
                    acc = 0
                    for j in range(w):
                        if dt[j] == int(toks[i + 1 + j]):
                            acc += 1
                        else:
                            break
                    if acc >= 1:
                        s1_ok += 1
                        by_dom[dom]["ok"] += 1
                        by_ptype[fired_pt]["ok"] += 1
                        by_pair[(fired_pt, fired_e)]["ok"] += 1
                    tot_acc += acc
                    by_dom[dom]["acc"] += acc
                    by_ptype[fired_pt]["acc"] += acc
                    if dc[0] >= 0.72 and (len(dt) >= 2 or dc[0] >= 0.80):
                        wakes += 1
                        if acc >= 1:
                            wake_ok += 1
            pred.observe_retired([cur], update_tage=False)

    return {
        "tokens": tot_pos,
        "hits": hits,
        "hit_rate_pct": round(100.0 * hits / max(1, tot_pos), 2),
        "s1_prec_pct": round(100.0 * s1_ok / max(1, hits), 1),
        "pred_conf1_pct": round(100.0 * conf_sum / max(1, hits), 1),
        "mean_acc_per_hit": round(tot_acc / max(1, hits), 2),
        "mean_draft_per_hit": round(tot_draft / max(1, hits), 2),
        "accepted_per_100_toks": round(100.0 * tot_acc / max(1, tot_pos), 2),
        "wake_triggers": wakes,
        "wake_prec_pct": round(100.0 * wake_ok / max(1, wakes), 1),
        "by_portal_type": {
            PORTAL_TYPE_NAMES[k]: {
                "hits": v["hits"],
                "s1_prec_pct": round(100.0 * v["ok"] / max(1, v["hits"]), 1),
                "mean_acc": round(v["acc"] / max(1, v["hits"]), 2),
            }
            for k, v in by_ptype.items() if v["hits"] > 0
        },
        "by_domain": {
            EXPERT_NAMES[k]: {
                "pos": v["pos"],
                "hits": v["hits"],
                "hit_pct": round(100.0 * v["hits"] / max(1, v["pos"]), 2),
                "s1_prec_pct": round(100.0 * v["ok"] / max(1, v["hits"]), 1),
                "mean_acc": round(v["acc"] / max(1, v["hits"]), 2),
            }
            for k, v in by_dom.items() if v["pos"] > 0
        },
        "_raw_by_ptype": by_ptype,
        "_raw_by_pair": {f"{pt}:{e}": v for (pt, e), v in by_pair.items()},
    }
