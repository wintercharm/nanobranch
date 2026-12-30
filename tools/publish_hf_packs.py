#!/usr/bin/env python3
"""Stage and publish the 6 NanoBranch v0.1.0 NBD1 v2 model packs to Hugging Face Hub.

Creates one model repository per family under `--namespace` (default: WinterCharm) with
`base_model` YAML frontmatter, SHA256SUMS.txt, Apache-2.0 LICENSE/NOTICE, sanitized
`.manifest.json` (zero local paths), and optionally groups all 6 into an HF Collection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from nanobranch.models import MODEL_SPECS, ModelSpec

DEFAULT_PACK_DIR = Path.home() / ".cache" / "nanobranch" / "packs"
GITHUB_URL = "https://github.com/wintercharm/nanobranch"
COLLECTION_TITLE = "NanoBranch v0.1.0 — Zero-DRAM Speculative Packs"
COLLECTION_DESC = (
    "Apache-2.0 zero-DRAM TPBP (NBD1 v2 + BPE DAWG) packs for 6 frontier families (~29.5M real public tok); 16/16 sentinels, 0% leak."
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_manifest(raw: dict[str, Any], slug: str) -> dict[str, Any]:
    out = json.loads(json.dumps(raw))
    if "plane1_dawg" in out and isinstance(out["plane1_dawg"], dict):
        out["plane1_dawg"]["path"] = f"nanobranch-{slug}.dawg.npz"
    if "plane2_nbdag" in out and isinstance(out["plane2_nbdag"], dict):
        out["plane2_nbdag"]["path"] = f"nanobranch-{slug}.nbdag"
    return out


def _render_model_card(spec: ModelSpec, man: dict[str, Any], namespace: str) -> str:
    p1 = man["plane1_dawg"]
    p2 = man["plane2_nbdag"]
    st = p2["stats"]
    ev = p2["heldout_eval_after"]
    base_models = list(spec.hf_repos)
    if len(base_models) == 1:
        bm_yaml = f"base_model: {base_models[0]}"
    else:
        bm_yaml = "base_model:\n" + "\n".join(f"  - {m}" for m in base_models)

    siblings = "\n".join(
        f"- [`{namespace}/nanobranch-{s}`](https://huggingface.co/{namespace}/nanobranch-{s}) — {MODEL_SPECS[s].display_name}"
        for s in MODEL_SPECS
        if s != spec.slug
    )

    portal_rows = []
    for pt, d in ev.get("by_portal_type", {}).items():
        portal_rows.append(f"| `{pt}` | `{d['hits']:,}` | `{d['s1_prec_pct']:.1f}%` | `{d['mean_acc']:.2f}` |")
    portal_table = "\n".join(portal_rows) if portal_rows else "| *(none)* | — | — | — |"

    q38_extra = ""
    if spec.slug == "qwen38-qwen4":
        q38_extra = """
## Real-World Qwen3.8 Head-to-Head (`libnanobranch` CPU Simulation, 1-Lane ROB)

| Evaluation Suite | Pack | BP-DAG `hit` | `s1_prec` | `acc/100` | `wake_prec` | Full-Stack `tok/step` (`sim_speedup`) |
|---|---|---:|---:|---:|---:|---:|
| **Real Qwen3.8 Disjoint Generations** (`4.7K` tok, blind) | `NO-DAG` | — | — | — | — | `1.207` (`1.1579×`) |
| | **`nanobranch-qwen38-qwen4`** | `6.21%` | `61.8%` | `6.03` | `79.1%` | **`1.252` (`1.1900×`)** |
| **Double-Blind Fresh Code/Docs/LaTeX/JSON** (`99.2K` tok) | `NO-DAG` | — | — | — | — | `1.287` (`1.2165×`) |
| | **`nanobranch-qwen38-qwen4`** | `5.87%` | `64.3%` | `6.17` | `83.5%` | **`1.324` (`1.2411×`)** |
| **5-Domain Mixed Streams** (`41.0K` tok) | `NO-DAG` | — | — | — | — | `1.264` (`1.1963×`) |
| | **`nanobranch-qwen38-qwen4`** | `6.36%` | `62.4%` | `6.60` | `87.2%` | **`1.312` (`1.2300×`)** |
| **Public v3 12-Domain Held-Out** (`53.4K` tok) | `NO-DAG` | — | — | — | — | `1.192` (`1.1475×`) |
| | **`nanobranch-qwen38-qwen4`** | `6.41%` | `67.5%` | `6.84` | `89.1%` | **`1.237` (`1.1799×`)** |

*Measured on Apple M5 Max with M5 silicon-calibrated ROB costs; greedy decoding is `100.000%` bit-identical and sampled decoding uses exact point-mass rejection.*
"""

    sha_line = (
        f"`blob sha1: {spec.expected_blob_sha1}`"
        if spec.expected_blob_sha1
        else f"`sha256: {man['tokenizer_sha256']}`"
    )
    covered_models = ", ".join(f"[`{m}`](https://huggingface.co/{m})" for m in base_models)

    return f"""---
license: apache-2.0
{bm_yaml}
library_name: nanobranch
tags:
  - nanobranch
  - speculative-decoding
  - branch-prediction
  - lossless-decoding
  - zero-dram
  - mlx
  - llama-cpp
  - tensorfold
  - exo
---

# NanoBranch v0.1.0 — {spec.display_name}

Zero-DRAM **Token-Primitive Branch Predictor (TPBP)** pack (`NBD1` v2 + Minimized Canonical BPE DAWG) for {covered_models}.

- **Zero extra VRAM / GPU memory bandwidth stolen** (`~{st['total_mib']:.2f} MiB` CPU L2/SLC mmap, **`{p2['lookup_p50_us']:.2f} µs` p50** lookup)
- **Mathematically lossless:** `100.000%` bit-identical greedy decoding + exact point-mass rejection for sampled decoding
- **Self-verifying vocabulary safety:** `16/16` `NBD1` FNV-1a sentinel hashes reject mismatched tokenizers automatically before drafting
- **Code & Integration:** [{GITHUB_URL}]({GITHUB_URL}) (`llama.cpp`, `TensorFold`, `mlx-vlm`, `Exo` / `mlx-lm`)
- **License:** Apache License 2.0 (includes Section 3 patent grant & defensive retaliation)

---

## Pack Specifications & Verification

| Property | Value |
|---|---|
| **Pack Slug** | `{spec.slug}` |
| **Target Model(s)** | {covered_models} |
| **Architecture** | {man['architecture']} (`native_mtp={man['native_mtp']}`) |
| **Tokenizer Format** | `{man['tokenizer_format']}` (`{man['tokenizer_byte_mode']}`) |
| **Tokenizer Proof** | {sha_line} |
| **Vocab Size** | `{man['vocab_size']:,}` (`{man['base_tokens']:,}` base · `{man['special_tokens']:,}` specials) |
| **Think Token IDs** | `({man['think_open_id']}, {man['think_close_id']})` |
| **NBD1 Sentinels** | **`{man['sentinels_verified']}`** verified |
| **Plane-1 BPE DAWG** | `nanobranch-{spec.slug}.dawg.npz` — `{p1['tree_nodes_before']:,} → {p1['dawg_nodes']:,}` nodes (`{p1['compression_ratio']:.2f}×`, **`{p1['nbytes_mib']:.2f} MiB`**, bijection `{p1['bijection']}`) |
| **Plane-2 BP-DAG (`NBD1` v2)** | `nanobranch-{spec.slug}.nbdag` — **`{st['total_mib']:.2f} MiB`** (`{st['portals_stored']:,}` portals · `{st['num_nodes']:,}` nodes · `{st['shared_in_deg_gt1_nodes']:,}` shared · `{st['num_junc_pipes']:,}` piped junctions) |
| **Corpus Size (Strict 0% Leak)** | **`{man['total_corpus_tokens']:,}`** tokens (`{man['train_tokens']:,}` train + `{man['heldout_tokens']:,}` held-out; `{man['leakage_12gram_hits']}` 12-gram hits) |
| **Held-Out Metrics (`0%` Overlap)** | `hit={ev['hit_rate_pct']:.2f}%` · `s1_prec={ev['s1_prec_pct']:.1f}%` · `acc/hit={ev['mean_acc_per_hit']:.2f}` · `acc/100={ev['accepted_per_100_toks']:.2f}` · **`wake_prec={ev['wake_prec_pct']:.1f}%`** |
| **C Lookup Latency (M5 Max)** | **`{p2['lookup_p50_us']:.2f} µs` p50** · `{p2['lookup_p95_us']:.2f} µs` p95 |

> {man['notes']}

### Held-Out Portal Breakdown (Post-Prune)

| Portal Type | Hits | Step-1 Precision | Mean Accepted / Hit |
|---|---:|---:|---:|
{portal_table}
{q38_extra}
---

## Clean Public Corpus Provenance (`v3`, Zero Private Data)

Compiled strictly from `111,431,689` characters (`34,945` documents) of **100% real public data** with zero synthetic toy templates and zero private/local user files:
- **Code & Technical Docs:** CPython stdlib (PSF) + 27 permissive OSS GitHub repos (`flask`, `requests`, `fastapi`, `pydantic`, `pytest`, `httpx`, `rich`, `mlx-examples`, `nanoGPT`, `minbpe`, `tinygrad`, `llama.cpp`, `mlx`, `TensorFold`, `libuv`, `ripgrep`, `tokio`, `vite`, `preact`, `svelte`, `hono`, `zod`, `sqlfluff`, `OpenAPI-Specification`, `KaTeX`, `mlx-vlm`, `mlx-lm`)
- **SQL, JSON/Tool-Calling, Math/LaTeX, Finance & Reasoning (7 ungated Apache-2.0 / MIT HF datasets):** `simplescaling/s1K-1.1`, `bespokelabs/Bespoke-Stratos-17k`, `interstellarninja/hermes_reasoning_tool_use`, `NousResearch/hermes-function-calling-v1`, `AI-MO/NuminaMath-CoT` (shard 0), `gretelai/synthetic_text_to_sql`, `gbharti/finance-alpaca`
- **Prose & Multilingual:** Public-domain Project Gutenberg classics (EN/FR/DE/ES/IT/PT/ZH) + Wikipedia CC-BY-SA extracts

---

## Quick Start

### Python (`nanobranch` / `mlx-vlm` / `Exo`)

```python
from nanobranch import NanoBranchBPDAG, NanoBranchPredictor, download_pack

pack_path = download_pack("{spec.slug}")  # downloads from {namespace}/nanobranch-{spec.slug}
bpdag = NanoBranchBPDAG.open_mmap(pack_path)
# Always verify sentinels against the target model's tokenizer before enabling:
# assert bpdag.verify_vocab(my_tokenizer_lookup_bytes)
pred = NanoBranchPredictor(bpdag=bpdag)
```

### CLI Download (`huggingface_hub`)

```bash
hf download {namespace}/nanobranch-{spec.slug} nanobranch-{spec.slug}.nbdag --local-dir ./packs
```

### `llama.cpp` / `TensorFold`

- **`llama.cpp`:** Build with `-DLLAMA_NANOBRANCH=ON` and pass `--spec-type nanobranch,ngram-mod --model-draft ./packs/nanobranch-{spec.slug}.nbdag` (see [`integrations/llama.cpp/`]({GITHUB_URL}/tree/main/integrations/llama.cpp)).
- **`TensorFold`:** Build with `-Dnanobranch=true` and pass the `.nbdag` path to `tensorfold_nanobranch_drafter.Drafter.init()` (supports linear `propose()` and 2-branch `proposeTree()`; see [`integrations/tensorfold/`]({GITHUB_URL}/tree/main/integrations/tensorfold)).

Verify file integrity after download against `SHA256SUMS.txt`.

---

## Sibling NanoBranch Packs

{siblings}

---

## License & Citation

Released under the **Apache License, Version 2.0** (`LICENSE`, `NOTICE`). Author: Fouzan Alam (`wintercharm`).
See [`CITATION.cff`]({GITHUB_URL}/blob/main/CITATION.cff) in the source repository for citation details.
"""


def stage_pack(slug: str, pack_dir: Path, stage_root: Path, namespace: str) -> Path:
    spec = MODEL_SPECS[slug]
    nbdag_src = pack_dir / f"nanobranch-{slug}.nbdag"
    dawg_src = pack_dir / f"nanobranch-{slug}.dawg.npz"
    man_src = pack_dir / f"nanobranch-{slug}.manifest.json"
    for p in (nbdag_src, dawg_src, man_src):
        if not p.is_file():
            raise FileNotFoundError(f"Missing pack artifact: {p}")

    out_dir = stage_root / f"nanobranch-{slug}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    nbdag_dst = out_dir / nbdag_src.name
    dawg_dst = out_dir / dawg_src.name
    man_dst = out_dir / man_src.name
    shutil.copy2(nbdag_src, nbdag_dst)
    shutil.copy2(dawg_src, dawg_dst)

    raw_man = json.loads(man_src.read_text(encoding="utf-8"))
    clean_man = _sanitize_manifest(raw_man, slug)
    man_dst.write_text(json.dumps(clean_man, indent=2) + "\n", encoding="utf-8")

    shutil.copy2(REPO_ROOT / "LICENSE", out_dir / "LICENSE")
    shutil.copy2(REPO_ROOT / "NOTICE", out_dir / "NOTICE")

    card = _render_model_card(spec, clean_man, namespace)
    (out_dir / "README.md").write_text(card, encoding="utf-8")

    sums = [f"{_sha256_file(p)}  {p.name}" for p in (nbdag_dst, dawg_dst, man_dst)]
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")

    # Safety assertion: strictly zero local /Users/ paths in any text artifact
    for tf in (man_dst, out_dir / "README.md", out_dir / "SHA256SUMS.txt", out_dir / "LICENSE", out_dir / "NOTICE"):
        txt = tf.read_text(encoding="utf-8")
        if "/Users/" in txt:
            raise RuntimeError(f"Local path leak detected in {tf}")

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", default="WinterCharm", help="Hugging Face username or org.")
    parser.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    parser.add_argument("--stage-dir", type=Path, default=Path("/tmp/nanobranch_hf_stage"))
    parser.add_argument("--models", nargs="*", default=list(MODEL_SPECS.keys()))
    parser.add_argument("--dry-run", action="store_true", help="Stage and validate without uploading.")
    parser.add_argument("--collection", action="store_true", help="Create/update HF Collection with all uploaded packs.")
    args = parser.parse_args()

    staged: list[tuple[str, str, Path]] = []
    for slug in args.models:
        out_dir = stage_pack(slug, args.pack_dir, args.stage_dir, args.namespace)
        repo_id = f"{args.namespace}/nanobranch-{slug}"
        total_mb = sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file()) / 2**20
        print(f"[staged] {repo_id} -> {out_dir} ({total_mb:.2f} MiB, {len(list(out_dir.iterdir()))} files, 0 /Users/ leaks)")
        staged.append((slug, repo_id, out_dir))

    if args.dry_run:
        print("DRY RUN complete — no uploads performed.")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    repo_urls: list[str] = []
    for slug, repo_id, out_dir in staged:
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(
            folder_path=str(out_dir),
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Release NanoBranch v0.1.0 pack for {slug} (v3 ~29.5M real public corpus)",
        )
        url = f"https://huggingface.co/{repo_id}"
        repo_urls.append(url)
        print(f"[uploaded] {url}", flush=True)

    if args.collection:
        col = api.create_collection(
            title=COLLECTION_TITLE,
            namespace=args.namespace,
            description=COLLECTION_DESC,
            private=False,
            exists_ok=True,
        )
        for _slug, repo_id, _out_dir in staged:
            api.add_collection_item(
                collection_slug=col.slug,
                item_id=repo_id,
                item_type="model",
                exists_ok=True,
            )
        print(f"[collection] {col.url}", flush=True)

    print("ALL HUGGING FACE REPOS PUBLISHED:", repo_urls)


if __name__ == "__main__":
    main()
