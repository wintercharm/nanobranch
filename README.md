# NanoBranch

**Zero-DRAM Token-Primitive Branch Prediction for Lossless LLM Inference**

`NanoBranch` replaces heavyweight speculative draft LLMs with a CPU-microarchitecture-inspired **Token-Primitive Branch Predictor (TPBP)**: a tiny **~11–13 MiB** two-plane shared-node graph resident in CPU L2/SLC cache (plus an optional **~2.4 MiB** on-die NPU/ANE SRAM primitive feature backbone), paired with single-pass **Reorder Buffer (ROB)** verification on the target model.

- **Zero extra VRAM / GPU memory bandwidth stolen** (`0.00 GB/s` LPDDR5X contention verified on Apple M5 Max)
- **Zero precision loss** (`100.000%` SHA-256 bit-identical greedy decoding + exact point-mass rejection for sampled decoding)
- **Zero cold-start blind spot** (category-piped `12+2`-expert `BP-DAG` + out-of-sample hybrid portals fire on brand-new prompts, not only repeated context)
- **Pure C99 core (`libnanobranch`)** with zero Python dependency for native engines (`llama.cpp`, `TensorFold`) and thin Python adapters for `mlx-vlm` and `Exo` / `mlx-lm`
- **License:** [Apache License 2.0](LICENSE) (explicit patent grant + Section 3 defensive retaliation; published as open prior art)

> **Status:** `v0.1.0` — Verified across **CMake 4.5.2** (static + shared + `ctest` + install), **Zig 0.17.1** (`10/10` steps, `3/3` test suites), **C++17** (`llama.cpp` adapter over all 6 packs), and **Python** (`pytest` over all 6 model families). All **6** clean public-corpus model packs (`~29.2–30.4M` real tokens each, `16/16` `NBD1` sentinels) — including **Mistral 5 Nano & Flash** (shared Tekken v15), **Kimi K3.1 Pro & Kimi K3** (shared `tiktoken.model`), and **Ling 3.3 Flash** — are live on Hugging Face in the **[NanoBranch v0.1.0 Collection](https://huggingface.co/collections/WinterCharm/nanobranch-v010-zero-dram-speculative-packs-6b34917137628ae395c4192c)**.

> **Start Here — Adding NanoBranch to Your Inference Engine:** Read **[`docs/INTEGRATING.md`](docs/INTEGRATING.md)** for the self-contained C99 / Python / Zig lifecycle contract, copy-paste greedy & exact point-mass rejection loops, `IssueProfile` calibration, footgun checklist, and verification gates. Standalone runnable reference implementations for **Tier-2 Dual-Timescale drafting** and **12-lane Asymmetric `R <= 32` / M5 NAX `0SRAM-B` ROB verification** live under [`examples/tier2_rob_example.py`](examples/tier2_rob_example.py) and [`examples/multilane_nax_rob_example.py`](examples/multilane_nax_rob_example.py). Pre-built integrations live under [`integrations/llama.cpp/`](integrations/llama.cpp/README.md), [`integrations/tensorfold/`](integrations/tensorfold/README.md), [`integrations/mlx_vlm/`](integrations/mlx_vlm/README.md), and [`integrations/exo/`](integrations/exo/README.md).

---

## Architecture at a Glance

```text
+------------------------------------------------------------------------+
| DOMAIN 1: CPU L1/L2 SRAM (16 MiB · ~2-5 us · 0 GPU RAM · 0 DRAM BW)    |
|   - Tier 0a: 2-Way Rolling Context Suffix BTB (CRC32C, k in {3..16})   |
|   - Tier 0b: Plane 2 Shared-Node Category-Piped BP-DAG (~12 MiB mmap)  |
|              12 themed + 2 shared experts · OOS hybrid portals         |
|              16-bit structural FSM · dynamic OP_INDENT/CLOSE/IDENT     |
|   - Tier 1 : 8-Table Set-Associative TAGE (L in {1..25}, 4.00 MiB)     |
+-----------------------------------+------------------------------------+
                                    | (hit: W = 1..10)     | (miss / FTQ)
                                    v                      v
+-----------------------------------+------------------------------------+
| DOMAIN 2 (Optional): On-Die NPU / ANE SRAM (2.43 MiB FP16 · 0 DRAM BW) |
|   - Universal 288-op byte+control primitive Conv2d backbone            |
|   - 79.0 KiB CPU-L1 InstantPrimitiveHead + Plane 1 BPE DAWG (2-5 MiB)  |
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

## Published Model Packs (`NBD1` v2, Apache 2.0)

**[Browse the full Hugging Face Collection](https://huggingface.co/collections/WinterCharm/nanobranch-v010-zero-dram-speculative-packs-6b34917137628ae395c4192c)** — **6** packs compiled strictly from `111.4M` chars (`~29.2–30.4M` unique real tokens/model) of public OSS + 7 ungated Apache-2.0/MIT Hugging Face datasets + Project Gutenberg + Wikipedia, with **`0/all` 12-gram overlap** and **`16/16` `NBD1` vocab sentinels** (zero private data, zero synthetic templates). See [`docs/MODEL_PACKS.md`](docs/MODEL_PACKS.md) for full details.

| Hugging Face Repo | Models Covered | DAWG (Size · Ratio) | `.nbdag` (`NBD1` v2) | Train / Held-Out Tok | Held-Out `wake_prec` (`p50`) |
|---|---|---|---|---:|---:|
| [`WinterCharm/nanobranch-qwen38-qwen4`](https://huggingface.co/WinterCharm/nanobranch-qwen38-qwen4) | `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` | `4.41 MiB` (`4.30×`) | **`12.61 MiB`** (`116,987` portals) | `25.12M / 4.50M` | `90.3%` (`2.38 µs`) |
| [`WinterCharm/nanobranch-glm53-flash`](https://huggingface.co/WinterCharm/nanobranch-glm53-flash) | `GLM-5.3-Flash` | `2.58 MiB` (`4.58×`) | **`11.34 MiB`** (`124,032` portals) | `25.13M / 4.29M` | `86.1%` (`2.54 µs`) |
| [`WinterCharm/nanobranch-deepseek-v4.1-flash-1214`](https://huggingface.co/WinterCharm/nanobranch-deepseek-v4.1-flash-1214) | `DeepSeek-V4.1-Flash-1214` (and `1017`) | `2.16 MiB` (`4.37×`) | **`11.42 MiB`** (`131,168` portals) | `25.14M / 4.40M` | `86.6%` (`2.46 µs`) |
| [`WinterCharm/nanobranch-mistral5`](https://huggingface.co/WinterCharm/nanobranch-mistral5) | **Mistral 5 Nano** (`NemoChonk-Nano-95B`) & **Mistral 5 Flash** (`NemoChonk-Flash-422B`) | `5.00 MiB` (`3.65×`) | **`12.94 MiB`** (`123,141` portals) | `24.91M / 4.28M` | `86.8%` (`2.46 µs`) |
| [`WinterCharm/nanobranch-kimi-k3.1`](https://huggingface.co/WinterCharm/nanobranch-kimi-k3.1) | **Kimi K3.1 Pro** (`Kimi-K3.1-Pro`) & **Kimi K3** (`tiktoken.model`) | `2.80 MiB` (`4.74×`) | **`11.34 MiB`** (`126,632` portals) | `25.20M / 4.32M` | `87.2%` (`2.50 µs`) |
| [`WinterCharm/nanobranch-ling-3.3-flash`](https://huggingface.co/WinterCharm/nanobranch-ling-3.3-flash) | **Ling 3.3 Flash** (`inclusionAI/Ling-3.3-flash`) | `2.62 MiB` (`4.66×`) | **`11.36 MiB`** (`128,152` portals) | `25.80M / 4.61M` | **`91.4%`** (`2.38 µs`) |

---

## Quick Start

### Python (`download_pack()` + `libnanobranch`)

```bash
pip install -e ".[hf]"
```

```python
from nanobranch import NanoBranchBPDAG, NanoBranchPredictor, download_pack

pack_path = download_pack("qwen38-qwen4")  # from WinterCharm/nanobranch-qwen38-qwen4
bpdag = NanoBranchBPDAG.open_mmap(pack_path)
# Always verify 16/16 NBD1 sentinels against your target tokenizer:
# assert bpdag.verify_vocab(my_tokenizer_lookup_bytes)
pred = NanoBranchPredictor(bpdag=bpdag)
```

### CMake (C99 static + shared library & tests)

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DNANOBRANCH_BUILD_SHARED=ON -DNANOBRANCH_BUILD_TESTS=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

### Zig (`0.17.1`, static lib + C99 / Zig / TensorFold tests)

```bash
zig build --summary all
zig build test --summary all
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

## 4-Engine Integrations (1 C99 Core)

| Runtime Engine | ABI / Build Hook | CLI / Integration Point | Hybrid Recurrent Rollback |
|---|---|---|---|
| **`llama.cpp`** (`ggml-org/llama.cpp`) | C++ + CMake (`-DLLAMA_NANOBRANCH=ON`) | `common_speculative_impl_nanobranch`, `--spec-type nanobranch[,ngram-mod]` | Yes (`llama_memory_recurrent` + `need_n_rs_seq()`) |
| **`TensorFold`** (`ashhart/TensorFold`) | Zig `0.17.1` + C ABI (`-Dnanobranch=true`) | `suffix_drafter`-style `feed`/`commit`/`propose` + `spec_tree_universal` 2-branch trees (`proposeTree`) | Backend-dependent (pure-attn Day-1) |
| **`MLX-VLM`** (`Blaizzy/mlx-vlm`) | Python (`ctypes` -> `libnanobranch`) | `draft_kind="nanobranch"` via `SpeculativeCacheTransaction` & `verify_forward` | Native in SnowBot; upstream attention Day-1 |
| **`Exo` / `mlx-lm`** (`exo-explore/exo`) | Python (`ctypes` -> `libnanobranch`) | Drop-in `mlx_lm` stepper; deterministic lockstep across TP ranks (`0` extra collectives) | Pure-attn Day-1 |

---

## Documentation & Publications

- **[Engine Integration Guide (`docs/INTEGRATING.md`)](docs/INTEGRATING.md)** — Start here to wire `libnanobranch` into any inference engine (human- and agent-ready): 7-stage lifecycle contract, copy-paste C99/Python/Zig loops, exact point-mass rejection, `IssueProfile` calibration, footgun checklist, and pass/fail gates.
- **[Model Packs & Verified Benchmarks](docs/MODEL_PACKS.md)** — Exact tokenizer hashes, DAWG compression ratios, `.nbdag` stats, real-world Qwen3.8 head-to-head table, and rebuild commands for all 6 families.
- **[Architecture & 4-Engine Integration Plan](docs/ARCHITECTURE_AND_INTEGRATION_PLAN.md)** — Repository layout, `libnanobranch` C ABI, `NBD1` format spec, line-accurate upstream hooks for `llama.cpp`, `TensorFold`, `MLX-VLM`, and `Exo`, public corpus pipeline, and phased roadmap.
- **[arXiv Preprint Draft (LaTeX)](docs/arxiv/nanobranch_arxiv.tex)** — Publication-ready two-column manuscript with formal lossless point-mass rejection proof, `references.bib`, and [build/submission guide](docs/arxiv/README.md).
- **[Zenodo Defensive Publication Draft](docs/zenodo/NANOBRANCH_DEFENSIVE_PUBLICATION.md)** — Full enabling technical disclosure with exact C binary structs, complete pseudocode algorithms, explicit multi-hardware/multi-runtime prior-art generalizations, and [DOI deposit guide](docs/zenodo/README.md).

---

## Citation & Defensive Prior-Art Notice

See [`CITATION.cff`](CITATION.cff) and [`.zenodo.json`](.zenodo.json). All code, binary specifications, documentation, and preprints in this repository are released under the **Apache License, Version 2.0** (including its Section 3 patent license and defensive retaliation provisions) to ensure unrestricted community use and establish permanent public prior art.
