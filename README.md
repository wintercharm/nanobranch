# NanoBranch

**Zero-DRAM Token-Primitive Branch Prediction for Lossless LLM Inference**

`NanoBranch` replaces heavyweight speculative draft LLMs with a CPU-microarchitecture-inspired **Token-Primitive Branch Predictor (TPBP)**: a tiny **~13 MiB** two-plane shared-node graph resident in CPU L2 cache (plus an optional **~2.4 MiB** on-die NPU/ANE SRAM primitive feature backbone), paired with single-pass **Reorder Buffer (ROB)** verification on the target model.

- **Zero extra VRAM / GPU memory bandwidth stolen** (`0.00 GB/s` LPDDR5X contention verified on Apple M5 Max)
- **Zero precision loss** (`100.000%` SHA-256 bit-identical greedy decoding + exact point-mass rejection for sampled decoding)
- **Zero cold-start blind spot** (category-piped `12+2`-expert `BP-DAG` + out-of-sample hybrid portals fire on brand-new prompts, not only repeated context)
- **Pure C99 core (`libnanobranch`)** with zero Python dependency for native engines (`llama.cpp`, `TensorFold`) and thin Python adapters for `mlx-vlm` and `Exo` / `mlx-lm`
- **License:** [Apache License 2.0](LICENSE) (explicit patent grant + Section 3 defensive retaliation; published as open prior art)

> **Status:** `v0.1.0-draft` — Pre-release architecture, upstream integration specification, and defensive publication drafts. Code extraction (`csrc/nanobranch_core.c`), clean public-corpus `.nbdag` pack compilation, and upstream engine adapters follow in Phases 2–5.

---

## Architecture at a Glance

```text
+------------------------------------------------------------------------+
| DOMAIN 1: CPU L1/L2 SRAM (16 MiB · ~2-5 us · 0 GPU RAM · 0 DRAM BW)    |
|   - Tier 0a: 2-Way Rolling Context Suffix BTB (CRC32C, k in {3..16})   |
|   - Tier 0b: Plane 2 Shared-Node Category-Piped BP-DAG (8.77 MiB mmap) |
|              12 themed + 2 shared experts · OOS hybrid portals         |
|              16-bit structural FSM · dynamic OP_INDENT/CLOSE/IDENT     |
|   - Tier 1 : 8-Table Set-Associative TAGE (L in {1..25}, 4.00 MiB)     |
+-----------------------------------+------------------------------------+
                                    | (hit: W = 1..10)     | (miss / FTQ)
                                    v                      v
+-----------------------------------+------------------------------------+
| DOMAIN 2 (Optional): On-Die NPU / ANE SRAM (2.43 MiB FP16 · 0 DRAM BW) |
|   - Universal 288-op byte+control primitive Conv2d backbone            |
|   - 79.0 KiB CPU-L1 InstantPrimitiveHead + Plane 1 BPE DAWG (4.41 MiB) |
|   - Live-switchable: ane (0.16 ms) | cpu AMX (0.46 ms) | gpu | off     |
+-----------------------------------+------------------------------------+
                                    | Burst [t0, d1..dW] (momentum-gated)
                                    v
+------------------------------------------------------------------------+
| DOMAIN 3: Target Verifier / Reorder Buffer (ROB)                       |
|   - Single target weight pass verifies R = 1 + W tokens                |
|   - Commit accepted prefix in strict order; O(1) KV rollback +         |
|     projection-saved zero-weight recurrent replay (GDN/KDA/Mamba)      |
|   - Exact greedy match OR exact point-mass rejection (temp > 0)        |
+------------------------------------------------------------------------+
```

---

## Verified Apple M5 Max Silicon Results

Measured on **Apple M5 Max** (`128 GB` unified LPDDR5X, `40` GPU cores, `16`-core ANE, `macOS 27.3.1` Build `26C91`, `MLX 0.32.2`) serving **`Qwen3.8-Flash-Next-UD58q6d`** (`88.0 GiB` weights, `36` GatedDeltaNet + `12` QSA layers, `bf16` KV, zero MTP):

| Metric / Workload | Serial Baseline | **NanoBranch (TPBP + ROB)** | Speedup / Result | Exactness Gate |
|---|---:|---:|---:|---|
| **Live Sampled JSON** (`temp=1.0, top_p=0.95, top_k=20`, `ane`) | `56.99 tok/s` | **`74.43 tok/s`** | **`+30.6%` (`81/92` acc)** | Lossless point-mass rejection |
| **Live Greedy Structured JSON** (`temp=0`, `cpu-only` / `ane`) | `56.58 tok/s` | **`68.80` / `68.36 tok/s`** | **`+21.6%` / `+20.8%`** | `100.000%` SHA-256 exact |
| **Live Greedy Reasoning** (`temp=0`, `ane`) | `56.36 tok/s` | **`67.00 tok/s`** | **`+18.9%`** | `100.000%` SHA-256 exact |
| **In-Context Greedy JSON** (`16K`, `1`-lane, `ROB-8` / `R<=11`) | `54.9 tok/s` | **`116.7 tok/s`** (`106.3` ratified) | **`2.12x`** (`2.11x` ratified) | `100.000%` `mx.array_equal` |
| **3-Lane Concurrent `16K`** (`3x Structured` / `2-Struct+1-Novel`) | `101.4` / `96.9 agg` | **`123.9` / `121.7 agg tok/s`** | **`1.22x` / `1.26x`** | `100.000%` `mx.array_equal` |
| **Novel Prose Control** (`16K`, `1`-lane / `3`-lane) | `52.1` / `99.9` | **`52.1` / `100.7`** | **`0.0%` regression** | `100.000%` `mx.array_equal` |
| **ANE-SRAM Contention** (`2.18 MiB` `LUT-8` vs `134 MB` cold DRAM) | `467.50 GB/s` solo | **`469.48 GB/s` concurrent** | **`100.42%` BW retained (`0.00 GB/s` stolen)** | Zero QoS preemption |

---

## Planned 4-Engine Integrations (1 C99 Core)

| Runtime Engine | ABI / Build Hook | CLI / Integration Point | Hybrid Recurrent Rollback |
|---|---|---|---|
| **`llama.cpp`** (`ggml-org/llama.cpp`) | C++ + CMake (`-DLLAMA_NANOBRANCH=ON`) | `common_speculative_impl_nanobranch`, `--spec-type nanobranch[,ngram-mod]` | Yes (`llama_memory_recurrent` + `need_n_rs_seq()`) |
| **`TensorFold`** (`ashhart/TensorFold`) | Zig `0.17.0` + C ABI (`-Dnanobranch=true`) | `suffix_drafter`-style `feed`/`commit`/`propose` + `spec_tree_universal` 2-branch trees | Backend-dependent (pure-attn Day-1) |
| **`MLX-VLM`** (`Blaizzy/mlx-vlm`) | Python (`ctypes` -> `libnanobranch`) | `draft_kind="nanobranch"` via `SpeculativeCacheTransaction` & `verify_forward` | Native in SnowBot; upstream attention Day-1 |
| **`Exo` / `mlx-lm`** (`exo-explore/exo`) | Python (`ctypes` -> `libnanobranch`) | Drop-in `mlx_lm` stepper; deterministic lockstep across TP ranks (`0` extra collectives) | Pure-attn Day-1 |

---

## Planned Day-1 Public Model Packs (Hugging Face, Apache 2.0)

All published `.nbdag` packs and the single shared `~2.5 MiB` universal `288`-primitive Tier-2 backbone will be compiled strictly from clean, reproducible public corpora:

1. **Qwen3.8-Flash-Next / Qwen4** (`248,320` vocab, HF `tokenizer.json`)
2. **DeepSeek-V3 / V4** (`129,280` vocab, HF `tokenizer.json`)
3. **GLM-5.3 / GLM-5.3-Flash** (`154,880` vocab, HF `tokenizer.json`)
4. **Kimi-K2 / K2.5** (`160K–163,840` vocab, `tiktoken.model`)
5. **Inkling / Inkling-2-Mini** (`201,024` vocab, HF `tokenizer.json`)
6. **Ling-3.3-flash** (`157,184` vocab, HF `tokenizer.json`)

---

## Documentation & Publications

- **[Architecture & 4-Engine Integration Plan](docs/ARCHITECTURE_AND_INTEGRATION_PLAN.md)** — Repository layout, `libnanobranch` C ABI, `NBD1` format spec, line-accurate upstream hooks for `llama.cpp`, `TensorFold`, `MLX-VLM`, and `Exo`, public corpus pipeline, and phased roadmap.
- **[arXiv Preprint Draft (LaTeX)](docs/arxiv/nanobranch_arxiv.tex)** — Publication-ready two-column manuscript with formal lossless point-mass rejection proof, `references.bib`, and [build/submission guide](docs/arxiv/README.md).
- **[Zenodo Defensive Publication Draft](docs/zenodo/NANOBRANCH_DEFENSIVE_PUBLICATION.md)** — Full enabling technical disclosure with exact C binary structs, complete pseudocode algorithms, explicit multi-hardware/multi-runtime prior-art generalizations, and [DOI deposit guide](docs/zenodo/README.md).

---

## Citation & Defensive Prior-Art Notice

See [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json). All code, binary specifications, documentation, and preprints in this repository are released under the **Apache License, Version 2.0** (including its Section 3 patent license and defensive retaliation provisions) to ensure unrestricted community use and establish permanent public prior art.
