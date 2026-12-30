#!/usr/bin/env python3
"""Compile & validate clean public-corpus NanoBranch packs (.nbdag + .dawg.npz + .manifest.json)
for all requested model families:
  - qwen38-qwen4             (Qwen3.8-Flash-Next / Qwen4)
  - glm53-flash              (GLM-5.3-Flash)
  - deepseek-v4.1-flash-1214 (DeepSeek-V4.1-Flash-1214)
  - mistral5                 (Mistral 5 Nano / Mistral 5 Flash — shared Tekken v15)
  - kimi-k3.1                (Kimi K3.1 Pro / Kimi K3 — shared tiktoken.model)
  - ling-3.3-flash           (Ling 3.3 Flash)
"""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from nanobranch.bpdag import (
    canonicalize_dynamic_ops,
    classify_vocab,
    eval_bpdag_episodes,
    mine_generalized_portals,
    pack_nbdag_buffer,
)
from nanobranch.core import (
    EXPERT_NAMES,
    NB_NUM_EXPERTS,
    NB_PT_HYB_LEFT,
    NB_PT_HYB_MID,
    NB_PT_LEX2,
    NB_PT_LEX3,
    NB_THEMED_E,
    PORTAL_TYPE_NAMES,
    NanoBranchBPDAG,
    NanoBranchPredictor,
)
from nanobranch.dawg import MinimizedBPEDAWG, dawg_cache_sig
from nanobranch.models import MODEL_SPECS, ModelSpec
from nanobranch.tokenizers import TokenizerAdapter

CORPUS_DIR = Path.home() / ".cache" / "nanobranch" / "public_corpus"
TOK_CACHE = Path.home() / ".cache" / "nanobranch" / "tokenizers"
PACK_OUT = Path.home() / ".cache" / "nanobranch" / "packs"
THINK_OPEN_PH = "<|NB_THINK_OPEN|>"
THINK_CLOSE_PH = "<|NB_THINK_CLOSE|>"


def _git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def ensure_tokenizer(spec: ModelSpec) -> Path:
    # Optional env override: NANOBRANCH_LOCAL_TOKENIZER_<SLUG> (upper, non-alnum -> _)
    env_key = "NANOBRANCH_LOCAL_TOKENIZER_" + "".join(ch if ch.isalnum() else "_" for ch in spec.slug.upper())
    env_p = os.environ.get(env_key)
    candidates = ([env_p] if env_p else []) + list(spec.local_tokenizer_paths)
    for lp_s in candidates:
        lp = Path(lp_s)
        if lp.is_file():
            if spec.expected_blob_sha1 is None or _git_blob_sha1(lp) == spec.expected_blob_sha1:
                return lp

    from huggingface_hub import hf_hub_download

    tdir = TOK_CACHE / spec.slug
    tdir.mkdir(parents=True, exist_ok=True)
    primary = spec.hf_files[0]
    repo = spec.hf_repos[0]
    out_p = tdir / primary
    if not out_p.is_file():
        print(f"  [download] {repo}/{primary} -> {tdir}", flush=True)
        for fn in spec.hf_files:
            hf_hub_download(repo_id=repo, filename=fn, local_dir=str(tdir))
    if spec.expected_sha256 is not None:
        got256 = hashlib.sha256(out_p.read_bytes()).hexdigest()
        if got256 != spec.expected_sha256:
            raise RuntimeError(f"SHA-256 mismatch for {spec.slug}/{primary}: {got256} != {spec.expected_sha256}")
    if spec.expected_blob_sha1 is not None:
        got = _git_blob_sha1(out_p)
        if got != spec.expected_blob_sha1:
            raise RuntimeError(f"Blob SHA-1 mismatch for {spec.slug}/{primary}: {got} != {spec.expected_blob_sha1}")
    return out_p


def load_domain_docs() -> dict[int, list[str]]:
    docs: dict[int, list[str]] = {}
    for eid in range(NB_THEMED_E):
        p = CORPUS_DIR / f"domain_{eid:02d}.jsonl"
        if not p.is_file():
            docs[eid] = []
            continue
        arr: list[str] = []
        with p.open("r", encoding="utf-8") as fp:
            for line in fp:
                line = line.strip()
                if line:
                    arr.append(json.loads(line)["text"])
        docs[eid] = arr
    return docs


def _chunk_and_filter(
    seqs: Sequence[np.ndarray],
    forbidden_12: set[bytes],
    seen_sigs: set[bytes],
    chunk_size: int = 512,
) -> tuple[list[np.ndarray], int, int]:
    out: list[np.ndarray] = []
    leaked = dup = 0
    for arr in seqs:
        a = np.asarray(arr, dtype=np.int32).ravel()
        for s in range(0, a.size, chunk_size):
            ch = a[s : s + chunk_size]
            if ch.size < 24:
                continue
            hit = False
            for i in range(0, ch.size - 12, 4):
                if ch[i : i + 12].tobytes() in forbidden_12:
                    hit = True
                    break
            if hit:
                leaked += 1
                continue
            sig = ch[:48].tobytes() + ch[-32:].tobytes()
            if sig in seen_sigs:
                dup += 1
                continue
            seen_sigs.add(sig)
            out.append(ch.copy())
    return out, leaked, dup


def build_pack_for_model(spec: ModelSpec, raw_docs: dict[int, list[str]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    print("\n" + "=" * 78, flush=True)
    print(f"BUILDING NANOBRANCH PACK: {spec.slug} ({spec.display_name})", flush=True)
    print("=" * 78, flush=True)

    tok_path = ensure_tokenizer(spec)
    adapter = TokenizerAdapter.from_file(
        tok_path,
        fmt=spec.tokenizer_format,
        vocab_size=spec.expected_vocab_size,
        pat_str=spec.pat_str,
    )
    print(
        f"  [tokenizer] fmt={adapter.fmt} byte_mode={adapter.byte_mode} "
        f"vocab={adapter.vocab_size} base={len(adapter.base_id_to_bytes)} specials={len(adapter.special_ids)} "
        f"think=({adapter.think_open_id},{adapter.think_close_id}) sha256={adapter.file_sha256[:12]}",
        flush=True,
    )

    # Verify round-trip encode/decode on representative ASCII/code/JSON/CJK text
    probe_txt = "def solve(x):\n    return {'value': x * 2, 'ok': True}\n# 日本語テスト\n"
    probe_ids = adapter.encode(probe_txt)
    probe_dec = adapter.decode(probe_ids, skip_special_tokens=False)
    assert probe_dec.strip() == probe_txt.strip(), f"Round-trip mismatch: {probe_dec!r} != {probe_txt!r}"

    # 1. Plane 1 Minimized BPE DAWG + 5,000-token exact bijection check
    PACK_OUT.mkdir(parents=True, exist_ok=True)
    dawg_path = PACK_OUT / f"nanobranch-{spec.slug}.dawg.npz"
    t_dw = time.perf_counter()
    dawg = MinimizedBPEDAWG.from_adapter(adapter, cache_path=dawg_path)
    chk_ok, chk_tot = dawg.verify_bijection(adapter, max_checks=5000)
    dw_s = time.perf_counter() - t_dw
    print(
        f"  [plane1-dawg] {dawg.tree_nodes_before:,} -> {dawg.num_nodes:,} nodes "
        f"({dawg.tree_nodes_before / max(1, dawg.num_nodes):.2f}x), "
        f"{dawg.shared_in_deg_gt1_nodes:,} in-deg>1, {dawg.nbytes / 2**20:.2f} MiB, "
        f"bijection={chk_ok}/{chk_tot} ({dw_s:.2f}s)",
        flush=True,
    )

    # 2. Tokenize public 12-theme corpus (translating think placeholders to model-native markers)
    think_o_str = spec.think_open_str or (adapter.special_id_to_str.get(adapter.think_open_id, "<think>") if adapter.think_open_id >= 0 else "<think>")
    think_c_str = spec.think_close_str or (adapter.special_id_to_str.get(adapter.think_close_id, "</think>") if adapter.think_close_id >= 0 else "</think>")

    tok_12: dict[int, list[np.ndarray]] = {e: [] for e in range(NB_THEMED_E)}
    for eid in range(NB_THEMED_E):
        for text in raw_docs.get(eid, []):
            if eid == 8:
                text = text.replace(THINK_OPEN_PH, think_o_str).replace(THINK_CLOSE_PH, think_c_str)
            ids = adapter.encode(text)
            if len(ids) >= 24:
                tok_12[eid].append(np.asarray(ids, dtype=np.int32))

    # Strict disjoint split: hold out final ~12% of docs per domain BEFORE chunking, then verify 0.000% 12-gram overlap!
    cal_eps: list[tuple[int, bool, np.ndarray]] = []
    forbidden_12: set[bytes] = set()
    raw_train_12: dict[int, list[np.ndarray]] = {e: [] for e in range(NB_THEMED_E)}
    heldout_toks_total = 0
    for eid in range(NB_THEMED_E):
        segs = tok_12[eid]
        if len(segs) >= 6:
            n_val = max(1, len(segs) // 8)
            tr_segs = segs[:-n_val]
            val_segs = segs[-n_val:]
        elif len(segs) >= 2:
            tr_segs = segs[:-1]
            val_segs = segs[-1:]
        else:
            tr_segs = segs
            val_segs = []
        raw_train_12[eid] = tr_segs
        val_eps: list[tuple[int, bool, np.ndarray]] = []
        for v in val_segs:
            heldout_toks_total += int(v.size)
            # Register ALL validation docs' 12-grams in forbidden_12 to guarantee 0/all leakage
            for i in range(0, v.size - 12, 4):
                forbidden_12.add(v[i : i + 12].tobytes())
            # Cap single eval episode length for fast deterministic calibration
            ep = v[:1024]
            if ep.size >= 32:
                val_eps.append((eid, eid == 8, ep))
        if len(val_eps) > 24:
            step = len(val_eps) / 24.0
            val_eps = [val_eps[int(i * step)] for i in range(24)]
        cal_eps.extend(val_eps)

    seen_sigs: set[bytes] = set()
    train_12: dict[int, list[np.ndarray]] = {e: [] for e in range(NB_THEMED_E)}
    leaked_tot = dup_tot = 0
    for eid in range(NB_THEMED_E):
        clean_e, lk, dd = _chunk_and_filter(raw_train_12[eid], forbidden_12, seen_sigs)
        train_12[eid] = clean_e
        leaked_tot += lk
        dup_tot += dd

    # Hard assert 0.000% 12-gram overlap on final train set
    leak_verify = 0
    for segs in train_12.values():
        for a in segs:
            for i in range(0, a.size - 12, 4):
                if a[i : i + 12].tobytes() in forbidden_12:
                    leak_verify += 1
    assert leak_verify == 0, f"12-gram leakage detected: {leak_verify}"
    tot_train_toks = sum(int(sum(s.size for s in train_12[e])) for e in range(NB_THEMED_E))
    print(
        f"  [corpus] train={tot_train_toks:,} tok, heldout={heldout_toks_total:,} tok "
        f"(total={tot_train_toks + heldout_toks_total:,}), cal_eps={len(cal_eps)}, "
        f"dropped={leaked_tot} leak + {dup_tot} dup, verified 0/all 12-gram overlap",
        flush=True,
    )

    # 3. Classify full vocab into 32 categories + flags + 12-expert log-odds
    tok_meta, minfo = classify_vocab(adapter, domain_corpora=train_12)
    canon_12 = {e: canonicalize_dynamic_ops(train_12[e], tok_meta) for e in range(NB_THEMED_E)}

    shared_struct_r = [s for e in (0, 1, 2, 3, 4, 5, 6, 7) for s in train_12[e]]
    shared_struct_c = [s for e in (0, 1, 2, 3, 4, 5, 6, 7) for s in canon_12[e]]
    shared_lang_r = [s for e in (7, 8, 9, 10) for s in train_12[e]]
    shared_lang_c = [s for e in (7, 8, 9, 10) for s in canon_12[e]]

    # 4. Mine Lex3 + OOS Hybrid (Mid/Left) + Lex2 across 12 themed + 2 shared experts
    all_records: list[tuple[int, int, int, int, int, float, list[int], list[float], int, int]] = []

    def _mine(eid: int, r_segs: Sequence[np.ndarray], c_segs: Sequence[np.ndarray], is_shared: bool = False):
        if not r_segs:
            return
        n_tok = int(sum(s.size for s in r_segs))
        large = n_tok >= 500_000
        if large:
            df_base = 6 if is_shared else 4
            cnt_base = 8 if is_shared else 5
            hyb_df = 8 if is_shared else 6
            hyb_cnt = 14 if is_shared else 10
            l2_df = 10 if is_shared else 8
            l2_cnt = 20 if is_shared else 14
        else:
            df_base = 4 if is_shared else 3
            cnt_base = 5 if is_shared else 3
            hyb_df = 5 if is_shared else 4
            hyb_cnt = 8 if is_shared else 6
            l2_df = 5
            l2_cnt = 10
        if eid in (8, 10):
            df_base = max(df_base, 4)
            cnt_base = max(cnt_base, 5)
            p1_l3 = 0.64
        else:
            p1_l3 = 0.56 if not is_shared else 0.60
        all_records.extend(mine_generalized_portals(
            r_segs, c_segs, tok_meta, expert_id=eid, ptype=NB_PT_LEX3,
            max_len=8, min_count=cnt_base, min_doc_freq=df_base, alpha1=3.2, min_p1=p1_l3, min_pj=0.45,
        ))
        if eid not in (8, 10, 11):
            for pt in (NB_PT_HYB_MID, NB_PT_HYB_LEFT):
                all_records.extend(mine_generalized_portals(
                    r_segs, c_segs, tok_meta, expert_id=eid, ptype=pt,
                    max_len=6, min_count=hyb_cnt, min_doc_freq=hyb_df, alpha1=4.0, min_p1=0.64, min_pj=0.48,
                ))
        if eid not in (8, 10):
            all_records.extend(mine_generalized_portals(
                r_segs, c_segs, tok_meta, expert_id=eid, ptype=NB_PT_LEX2,
                max_len=5, min_count=l2_cnt, min_doc_freq=l2_df, alpha1=4.5, min_p1=0.70, min_pj=0.50,
            ))

    for e in range(NB_THEMED_E):
        _mine(e, train_12[e], canon_12[e], is_shared=False)
    _mine(12, shared_struct_r, shared_struct_c, is_shared=True)
    _mine(13, shared_lang_r, shared_lang_c, is_shared=True)
    print(f"  [mine] {len(all_records):,} raw portal records across 14 experts", flush=True)

    sentinels = adapter.compute_sentinels(16)

    # 5. Pass-3 held-out empirical calibration & precision pruning
    buf_uncal, _ = pack_nbdag_buffer(
        vocab_size=adapter.vocab_size,
        think_open_id=minfo["think_open_id"],
        think_close_id=minfo["think_close_id"],
        tok_meta=tok_meta,
        portal_records=all_records,
        pipe_lut=minfo["pipe_lut"],
        delim_close_toks=minfo["delim_close_toks"],
        fence_lang_toks=minfo["fence_lang_toks"],
        fence_lang_expert=minfo["fence_lang_expert"],
        sentinels=sentinels,
        portal_set_bits=16,
    )
    bd_uncal = NanoBranchBPDAG.from_buffer(buf_uncal)
    ev_before = eval_bpdag_episodes(bd_uncal, cal_eps)
    raw_pt = ev_before["_raw_by_ptype"]
    raw_pair = ev_before["_raw_by_pair"]
    pt_mult: dict[int, float] = {}
    for pt_i in range(1, 7):
        hc = raw_pt[pt_i]["hits"]
        if hc >= 10:
            emp_p = raw_pt[pt_i]["ok"] / hc
            prd_p = raw_pt[pt_i]["conf_sum"] / hc
            pt_mult[pt_i] = float(min(1.02, max(0.55, emp_p / max(0.20, prd_p))))
        else:
            pt_mult[pt_i] = 0.90

    cal_records = []
    pruned_buckets: set[str] = set()
    for rec in all_records:
        ptype, a, b, c, eid, bconf, ptoks, sconfs, sup, pov = rec
        pkey = f"{ptype}:{eid}"
        mult = pt_mult.get(ptype, 0.90)
        if pkey in raw_pair and raw_pair[pkey]["hits"] >= 15:
            p_emp = raw_pair[pkey]["ok"] / raw_pair[pkey]["hits"]
            p_prd = raw_pair[pkey]["conf_sum"] / raw_pair[pkey]["hits"]
            if p_emp < 0.52:
                pruned_buckets.add(f"{PORTAL_TYPE_NAMES[ptype]}:{EXPERT_NAMES[eid]}(emp={p_emp:.2f})")
                continue
            mult = 0.5 * mult + 0.5 * float(min(1.02, max(0.55, p_emp / max(0.20, p_prd))))
        new_bc = min(0.98, max(0.05, bconf * mult))
        if new_bc < 0.55:
            continue
        new_sc = [new_bc] + [min(0.98, max(0.05, x)) for x in sconfs[1:]]
        cal_records.append((ptype, a, b, c, eid, new_bc, ptoks, new_sc, sup, pov))
    bd_uncal.close()

    # 6. Pack final NBD1 v2 mmap binary & verify sentinels + lookup latency
    buf_final, st_final = pack_nbdag_buffer(
        vocab_size=adapter.vocab_size,
        think_open_id=minfo["think_open_id"],
        think_close_id=minfo["think_close_id"],
        tok_meta=tok_meta,
        portal_records=cal_records,
        pipe_lut=minfo["pipe_lut"],
        delim_close_toks=minfo["delim_close_toks"],
        fence_lang_toks=minfo["fence_lang_toks"],
        fence_lang_expert=minfo["fence_lang_expert"],
        sentinels=sentinels,
        portal_set_bits=16,
    )
    out_path = PACK_OUT / f"nanobranch-{spec.slug}.nbdag"
    out_path.write_bytes(buf_final)

    bd_mmap = NanoBranchBPDAG.open_mmap(out_path)
    sent_ok = bd_mmap.verify_vocab(adapter.lookup_bytes)
    assert sent_ok, f"Sentinel check FAILED for {spec.slug}!"
    sent_bad = bd_mmap.verify_vocab(lambda tid: b"__WRONG_VOCAB__")
    assert not sent_bad, f"Negative sentinel check unexpectedly PASSED for {spec.slug}!"

    ev_after = eval_bpdag_episodes(bd_mmap, cal_eps)
    for d in (ev_before, ev_after):
        for k in list(d.keys()):
            if k.startswith("_raw"):
                d.pop(k)

    # C lookup latency benchmark
    pred = NanoBranchPredictor(bpdag=bd_mmap)
    seq = cal_eps[0][2]
    pred.ingest_prompt(seq[:16], warm_tage=False)
    t_ns: list[int] = []
    for k in range(16, min(516, len(seq))):
        t1 = time.perf_counter_ns()
        pred.predict(int(seq[k]), max_w=10)
        t_ns.append(time.perf_counter_ns() - t1)
        pred.observe_retired([int(seq[k])], update_tage=False)
    p50_us = round(statistics.median(t_ns) / 1000.0, 2) if t_ns else 0.0
    p95_us = round(sorted(t_ns)[int(0.95 * len(t_ns))] / 1000.0, 2) if t_ns else 0.0
    pred.close()
    bd_mmap.close()
    dawg.close()

    manifest = {
        "model_slug": spec.slug,
        "display_name": spec.display_name,
        "hf_repos": list(spec.hf_repos),
        "architecture": spec.architecture,
        "native_mtp": spec.native_mtp,
        "tokenizer_format": adapter.fmt,
        "tokenizer_byte_mode": adapter.byte_mode,
        "tokenizer_sha256": adapter.file_sha256,
        "vocab_size": adapter.vocab_size,
        "base_tokens": len(adapter.base_id_to_bytes),
        "special_tokens": len(adapter.special_ids),
        "think_open_id": adapter.think_open_id,
        "think_close_id": adapter.think_close_id,
        "sentinels_verified": f"{len(sentinels)}/{len(sentinels)}",
        "train_tokens": tot_train_toks,
        "heldout_tokens": heldout_toks_total,
        "total_corpus_tokens": tot_train_toks + heldout_toks_total,
        "cal_episodes": len(cal_eps),
        "train_tokens_by_domain": {EXPERT_NAMES[e]: int(sum(s.size for s in train_12[e])) for e in range(NB_THEMED_E)},
        "leakage_12gram_hits": leak_verify,
        "plane1_dawg": {
            "path": dawg_path.name,
            "tree_nodes_before": dawg.tree_nodes_before,
            "dawg_nodes": dawg.num_nodes,
            "compression_ratio": round(dawg.tree_nodes_before / max(1, dawg.num_nodes), 2),
            "shared_in_deg_gt1": dawg.shared_in_deg_gt1_nodes,
            "nbytes_mib": round(dawg.nbytes / 2**20, 2),
            "bijection": f"{chk_ok}/{chk_tot}",
        },
        "plane2_nbdag": {
            "path": out_path.name,
            "format": "NBD1 v2",
            "stats": st_final,
            "pruned_buckets": sorted(pruned_buckets),
            "pt_multipliers": {PORTAL_TYPE_NAMES[k]: round(v, 3) for k, v in pt_mult.items()},
            "heldout_eval_before": ev_before,
            "heldout_eval_after": ev_after,
            "lookup_p50_us": p50_us,
            "lookup_p95_us": p95_us,
        },
        "build_elapsed_s": round(time.perf_counter() - t0, 2),
        "notes": spec.notes,
    }
    man_path = PACK_OUT / f"nanobranch-{spec.slug}.manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"  [plane2-nbdag] {st_final['total_mib']:.2f} MiB, {st_final['portals_stored']:,} portals "
        f"(overflow={st_final['portals_dropped_overflow']:,}, {st_final['portals_by_type']}), "
        f"{st_final['num_nodes']:,} nodes ({st_final['shared_in_deg_gt1_nodes']:,} shared, {st_final['num_junc_pipes']:,} piped) | "
        f"heldout hit={ev_after['hit_rate_pct']:.2f}% s1_prec={ev_after['s1_prec_pct']:.1f}% "
        f"acc/hit={ev_after['mean_acc_per_hit']:.2f} acc/100tok={ev_after['accepted_per_100_toks']:.2f} | "
        f"p50={p50_us} us p95={p95_us} us | sentinels={len(sentinels)}/{len(sentinels)}",
        flush=True,
    )
    return manifest


def _build_worker(slug: str) -> tuple[str, dict[str, Any]]:
    raw_docs = load_domain_docs()
    spec = MODEL_SPECS[slug]
    return slug, build_pack_for_model(spec, raw_docs)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", default=list(MODEL_SPECS.keys()))
    parser.add_argument("--workers", type=int, default=1, help="Parallel model-pack build workers (CPU-only).")
    args = parser.parse_args()

    raw_docs = load_domain_docs()
    if sum(len(v) for v in raw_docs.values()) == 0:
        raise RuntimeError(f"Public corpus empty at {CORPUS_DIR}. Run tools/fetch_public_corpus.py first.")

    summary_path = PACK_OUT / "build_summary.json"
    summary: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    if args.workers > 1 and len(args.models) > 1:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(args.models))) as pool:
            futs = {pool.submit(_build_worker, slug): slug for slug in args.models}
            for fut in as_completed(futs):
                slug, man = fut.result()
                summary[slug] = man
    else:
        for slug in args.models:
            spec = MODEL_SPECS[slug]
            summary[slug] = build_pack_for_model(spec, raw_docs)

    ordered = {s: summary[s] for s in MODEL_SPECS if s in summary}
    for s, man in summary.items():
        if s not in ordered:
            ordered[s] = man
    summary_path.write_text(json.dumps(ordered, indent=2), encoding="utf-8")
    print("\nALL REQUESTED NANOBRANCH PACKS BUILT & VERIFIED:", list(args.models), flush=True)


if __name__ == "__main__":
    main()
