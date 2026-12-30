# NanoBranch Architecture & 4-Engine Integration Plan

**Version:** `0.1.0` · **Date:** `2026-12-30` · **License:** Apache License 2.0  
**Repository:** `nanobranch` (standalone, cleanly separated from `snowbot-server`)

This document is the implementation blueprint for extracting **NanoBranch** (our Zero-DRAM RISC Token-Primitive Branch Predictor, formerly prototyped as `TPBP` inside `snowbot-server`) into a clean, cross-platform **Apache 2.0** library (`libnanobranch`) with Day-1 integrations across **`llama.cpp`**, **`TensorFold`**, **`Blaizzy/mlx-vlm`**, and **`Exo` / `mlx-lm`**, plus clean public-corpus packs for six frontier open-weight model families.

---

## 1. Repository & Package Layout

```text
nanobranch/
├── LICENSE                         # Apache License 2.0 (verbatim, Section 3 patent retaliation)
├── NOTICE                          # Attribution & prior-art notice
├── CITATION.cff                    # CFF v1.2.0 citation metadata
├── .zenodo.json                    # Zenodo DOI deposit metadata
├── .gitignore
├── README.md
├── CMakeLists.txt                  # Builds static/shared libnanobranch + C unit tests
├── build.zig                       # Zig 0.17.1 package exporting libnanobranch + zig/nanobranch.zig
├── build.zig.zon
├── pyproject.toml                  # Python package `nanobranch` (pure ctypes + optional ANE/MLX/torch extras)
├── include/
│   └── nanobranch.h                # Public C99 ABI (`nb_*` symbols, zero platform headers)
├── csrc/
│   └── nanobranch_core.c           # Single-file portable C99 core (ARMv8 CRC32C, x86 SSE4.2, fallback)
├── zig/
│   └── nanobranch.zig              # Idiomatic Zig wrapper (feed/commit/propose + 2-branch tree)
├── python/
│   └── nanobranch/
│       ├── __init__.py
│       ├── core.py                 # ctypes wrapper around libnanobranch
│       ├── tokenizers.py           # Unified TokenizerAdapter (HF tokenizer.json + tiktoken.model)
│       ├── dawg.py                 # Plane 1 Myhill-Nerode MinimizedBPEDAWG builder
│       ├── tier2/
│       │   ├── ane_worker.py       # Cross-env Core ML on-die SRAM worker (auto-compiles .mlmodelc)
│       │   ├── cpu_amx.py          # Accelerate/BLAS in-process CPU backbone
│       │   └── mlx_gpu.py          # Optional thread-safe MLX Metal FP16 backbone
│       └── adapters/
│           ├── mlx_vlm.py          # Adapter for Blaizzy/mlx-vlm (`draft_kind="nanobranch"`)
│           ├── mlx_lm.py           # Adapter for ml-explore/mlx-lm (drop-in stream_generate)
│           └── exo.py              # Lockstep TP/PP distributed adapter for exo-explore/exo
├── integrations/
│   ├── llama.cpp/                  # Self-contained patch + CMake (-DLLAMA_NANOBRANCH=ON) + ABBA bench
│   ├── tensorfold/                 # Optional -Dnanobranch=true package wiring + parity test
│   ├── mlx_vlm/                    # Thin PR patch for Blaizzy/mlx-vlm speculative registry
│   └── exo/                        # Integration patch & TP-lockstep verification test
├── tools/
│   ├── compile_nbdag.py            # Reproducible public-corpus -> .nbdag pack compiler
│   ├── train_tier2_universal.py    # Universal 288-op Tier-2 backbone trainer (safetensors export)
│   └── bench_ab.py                 # Cross-engine ABBA harness (vs serial & vs ngram-mod)
├── tests/
│   ├── test_core.c                 # C99 unit tests (DAWG, NBD1, BTB, TAGE, sentinel check)
│   └── test_rejection.py           # Lossless point-mass rejection distribution proof test
└── docs/
    ├── ARCHITECTURE_AND_INTEGRATION_PLAN.md
    ├── arxiv/                      # arXiv LaTeX manuscript, references.bib, build guide
    └── zenodo/                     # Zenodo Defensive Publication & DOI deposit guide
```

---

## 2. Portable C99 Core (`libnanobranch`) & `NBD1` Binary Spec

### 2.1 Generalizing `tpbp_*` -> Clean `nb_*` C ABI

The prototype `_tpbp_fast.c` (`2,322` lines in `snowbot-server`) is already pure C99 with portable hash fallback. Extraction introduces four clean upgrades:

1. **Cross-platform `CRC32C`:**
   - ARMv8 (`__ARM_FEATURE_CRC32` / `__aarch64__`): `__crc32cw(crc, v)`
   - x86_64 (`__SSE4_2__`): `_mm_crc32_u32(crc, v)`
   - Portable fallback: splitmix/murmur32 finalizer (already present)
2. **Cross-platform file mapping:** POSIX `mmap(PROT_READ, MAP_PRIVATE)` plus Windows `CreateFileMappingA` / `MapViewOfFile` so `llama.cpp` Windows builds get zero-copy mmap too.
3. **Clean `nb_*` public header (`include/nanobranch.h`):**
   - `nb_dawg_t *nb_dawg_open_mmap(const char *path)` / `nb_dawg_create(...)` / `nb_dawg_decode_logits(...)` / `nb_dawg_destroy(...)`
   - `nb_bpdag_t *nb_bpdag_open_mmap(const char *path)` / `nb_bpdag_create_mem(...)` / `nb_bpdag_destroy(...)`
   - `nb_ctx_t *nb_ctx_create(int32_t max_context)` / `nb_ctx_reset_lane(ctx, keep_tage)` / `nb_ctx_set_bpdag(ctx, bd, forced_expert)` / `nb_ctx_destroy(ctx)`
   - `int nb_ctx_verify_vocab(const nb_bpdag_t *bd, nb_vocab_lookup_fn lookup, void *user_data)` — validates sentinel token IDs against the runtime's loaded vocabulary (critical for GGUF compatibility!)
   - `void nb_ingest_prompt(ctx, tokens, n_tokens, warm_tage)` / `void nb_append_tokens(ctx, tokens, n_tokens, update_tage)`
   - `int nb_has_momentum(ctx, float min_conf)` — `< 1 us` zero-sync wakeup check
   - `int nb_predict_chain(ctx, out_tokens, out_confs, max_w, min_conf)` — linear burst `[d_1..d_W]`
   - `int nb_predict_tree(ctx, out_nodes, max_nodes, min_conf)` — top-2 branching tree using `bpdag_pipe_entry_t`'s `(edge_rank0, conf0_q8, edge_rank1, conf1_q8)` for tree-capable verifiers (`TensorFold`, `mlx-vlm` DDTree)
   - `nb_stats_t nb_ctx_get_stats(ctx)` — bursts, drafts, accepts, `bpdag_hits`, portal histogram, active expert/co-expert

### 2.2 Pre-Release Fixes Over the Prototype

| # | Prototype Limitation | `NanoBranch` v0.1.0 Fix |
|---|---|---|
| 1 | Local `tpbp_bpdag_v1.bin` & `tpbp_base_weights.npz` were mined partly from private/local files (`winter-mlx`, `rime`) | Rebuild **all** published `.nbdag` packs & universal Tier-2 weights strictly from a clean, reproducible public corpus (`~15–25M` tokens across code, JSON, math, Markdown, reasoning, prose). Never upload local `.bin`/`.npz` files. |
| 2 | Hardcoded `NUM_PRIMS = 289` (`256 + 33`) silently disables Tier-2 when `trie.num_prims > 289` (breaking Kimi K2.5 and Inkling) | Adopt a **universal `288`-primitive ISA** (`256` raw UTF-8 bytes + `32` canonical control slots: BOS, EOS, PAD, THINK_OPEN, THINK_CLOSE, IM_START, IM_END, TOOL_CALL, TOOL_RESP, etc.). **One** `~2.5 MiB` `safetensors` Tier-2 backbone works across all 6 models Day-1; Apple Silicon auto-compiles `.mlmodelc` locally in `~0.43 s` (never distribute `.mlmodelc` binaries). |
| 3 | `CanonicalBPETrie.from_tokenizer_json` only handles HF `tokenizer.json` (fails on `tiktoken.model` in Kimi K2/K2.5) | Unified `TokenizerAdapter` supporting both HF `tokenizer.json` (full GPT-2 byte-table inverse) and `tiktoken.model` (raw base64 byte sequences map directly to primitives `0..255`). |
| 4 | `BPD1` header lacks vocab-alignment verification against GGUF special-token remaps | Bump container magic to **`NBD1`** (`0x4E424431u`, keeping backward read support for `BPD1`): reserve 256 bytes post-meta for a **16-entry sentinel table** (`{int32_t token_id; uint32_t byte_len; uint64_t utf8_fnv64;}`) checked at load via `nb_ctx_verify_vocab()`, failing safe with a diagnostic instead of drafting wrong IDs. |

---

## 3. Verified Upstream Integration Specs (4 Target Engines)

Every hook below was verified directly against current upstream `main`/`master` source code.

### 3.1 `ggml-org/llama.cpp` (`master`) — Primary Native C/C++ Target

**Verified Upstream Hooks:**
- `common/common.h`:
  - `enum common_speculative_type` (lines `181–196`) registers `COMMON_SPECULATIVE_TYPE_NGRAM_MOD`, `NGRAM_MAP_K4V`, `DRAFT_MTP`, `DRAFT_DFLASH`, etc.
  - `struct common_params_speculative` (lines `404–439`) holds per-type parameter structs and `uint32_t need_n_rs_seq() const` (lines `427–438`), which tells `llama_memory_recurrent` to allocate ring-buffer checkpoints for hybrid linear-attention models (`Qwen3.5/3.8`, `GLM-5.3`, `Ling-3.3`).
- `common/speculative.h` & `common/speculative.cpp`:
  - Polymorphic base `struct common_speculative_impl` (lines `180–219`) defines:
    - `virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;`
    - `virtual bool process(const common_batch & batch) = 0;`
    - `virtual void draft(common_speculative_draft_params_vec & dparams) = 0;`
    - `virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;`
    - Optional `get_state` / `set_state` for slot save/restore.
  - `struct common_speculative_draft_params` includes `bool drafting` — **the native chaining flag**: the first speculator producing a valid draft clears `drafting = false`, enabling comma-separated stacking such as `--spec-type nanobranch,ngram-mod` or `--spec-type draft-mtp,nanobranch`.
  - Reference model-free implementation: `struct common_speculative_impl_ngram_mod` (lines `2623+`).

**Integration Design (`integrations/llama.cpp/`):**
1. **CMake:** Opt-in `-DLLAMA_NANOBRANCH=ON` compiles `csrc/nanobranch_core.c` directly into `common` (zero Python, zero external dependencies, zero VRAM).
2. **`common/common.h`:**
   - Add `COMMON_SPECULATIVE_TYPE_NANOBRANCH` to `enum common_speculative_type`.
   - Add `struct common_params_speculative_nanobranch { std::string path; int32_t n_max = 8; int32_t n_min = 1; float min_conf = 0.65f; bool verify_vocab = true; };`.
   - Include `COMMON_SPECULATIVE_TYPE_NANOBRANCH` inside `need_n_rs_seq()` (returning `std::max(ret, (uint32_t)nanobranch.n_max)`) so hybrid GDN/KDA checkpoints allocate automatically.
3. **CLI flags:** `--spec-type nanobranch`, `--spec-nanobranch-path <file.nbdag>`, `--spec-nanobranch-max-w <int>`, `--spec-nanobranch-min-conf <float>`.
4. **Minimal C++ adapter (~220 lines in `common/speculative.cpp`):**
   ```cpp
   struct common_speculative_impl_nanobranch : public common_speculative_impl {
       nb_bpdag_t * bpdag = nullptr; // shared read-only mmap across all sequences
       std::vector<nb_ctx_t *> ctxs; // one lightweight L2 context per seq_id
       std::vector<size_t> i_last;
       std::vector<llama_tokens> last_draft;

       void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
           nb_ctx_reset_lane(ctxs[seq_id], /*keep_tage=*/1);
           nb_ingest_prompt(ctxs[seq_id], prompt.data(), (int32_t)prompt.size(), /*warm_tage=*/1);
           i_last[seq_id] = prompt.size();
       }

       bool process(const common_batch & /*batch*/) override { return true; }

       void draft(common_speculative_draft_params_vec & dparams) override {
           for (size_t s = 0; s < dparams.size(); ++s) {
               auto & dp = dparams[s];
               if (!dp.drafting) continue;
               // Sync any newly committed target tokens since last step
               const auto & prompt = *dp.prompt;
               if (i_last[s] < prompt.size()) {
                   nb_append_tokens(ctxs[s], prompt.data() + i_last[s],
                                    (int32_t)(prompt.size() - i_last[s]), 1);
                   i_last[s] = prompt.size();
               }
               int32_t cap = std::min(n_max, dp.n_max > 0 ? dp.n_max : n_max);
               std::vector<int32_t> toks(cap);
               std::vector<float> confs(cap);
               int n = nb_predict_chain(ctxs[s], toks.data(), confs.data(), cap, min_conf);
               if (n >= n_min) {
                   dp.result->assign(toks.begin(), toks.begin() + n);
                   last_draft[s] = *dp.result;
                   dp.drafting = false; // chain falls through to ngram-mod on miss!
               }
           }
       }

       void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
           if (n_accepted > 0 && !last_draft[seq_id].empty()) {
               int32_t k = std::min<int32_t>(n_accepted, (int32_t)last_draft[seq_id].size());
               nb_append_tokens(ctxs[seq_id], last_draft[seq_id].data(), k, /*update_tage=*/1);
           }
       }
   };
   ```
5. **Vocab verification:** At init inside `common_speculative_init_from_params()`, pass a callback wrapping `llama_vocab_get_text(vocab, id)` into `nb_ctx_verify_vocab(bpdag, ...)`.
6. **Two-stage upstream strategy:** Ship as `integrations/llama.cpp/` (patch + `-DLLAMA_NANOBRANCH=ON` + ABBA script comparing `off` vs `ngram-mod` vs `nanobranch` vs `nanobranch,ngram-mod`) on Day-1; open upstream PR to `ggml-org/llama.cpp` after publishing verified Metal + CUDA ABBA numbers (especially cold-start coding/JSON/reasoning where `ngram-mod` has ~0% hits vs `BP-DAG` + hybrid portals). Note conservative `n_max` (`4..6`) for hybrid GGUFs where `llama_memory_recurrent` replays accepted prefixes on partial rejection.

---

### 3.2 `ashhart/TensorFold` (`main` v1.5.1, Zig `0.17.1`) — Native Zig + Tree Target

**Verified Upstream Hooks:**
- `build.zig.zon` & `zig/build/myelin_opt.zig`: TensorFold uses `.lazy = true` optional dependencies gated by `-D<pkg>=true` and `-D<pkg>-path=<dir>` (mirroring `ashhart/tf-myelin` with `-Dmyelin=true`).
- `zig/src/core/suffix_drafter/drafter.zig`: Model-free `Drafter` defines the exact lifecycle:
  - `init(gpa, limits) !Drafter` / `deinit()`
  - `feed(tokens: []const u32) error{Full}!void` (workspace + prompt tokens)
  - `commit(tokens: []const u32) error{Full}!void` (target-committed reply tokens)
  - `propose(tail: []const u32, most: usize, price: u32) []const u32`
- `zig/src/core/spec_tree_universal/drafting.zig`: `Drafting(comptime lanes: type)` wraps `lanes.drafter.Drafter` + `lane.Trees` for branched draft trees — directly matching `NanoBranch`'s `bpdag_pipe_entry_t` top-2 junction edges (`edge_rank0`/`edge_rank1`)!
- `include/tensorfold.h`: Exposes `TensorfoldStats` (`drafts_accepted`, `drafts_proposed`) and `draft_path`.

**Integration Design (`integrations/tensorfold/`):**
1. Add optional `.nanobranch` lazy dependency in `build.zig.zon` and `zig/build/nanobranch_opt.zig` (`-Dnanobranch=true`, `-Dnanobranch-path=<dir>`, default `false` so zero impact when off).
2. `build.zig` compiles `csrc/nanobranch_core.c` via `addCSourceFile` with `-O3` and exposes `@import("nanobranch")` wrapping `zig/nanobranch.zig`.
3. `zig/nanobranch.zig` mirrors `suffix_drafter.Drafter` verbatim (`init`, `deinit`, `feed`, `commit`, `propose`) plus `proposeTree()` calling `nb_predict_tree()` for `spec_tree_universal.Drafting`!
4. `draft_path` ending in `.nbdag` selects `NanoBranch` cleanly inside TensorFold's C ABI and reports hits in existing `TensorfoldStats`.
5. **Note:** Pure-attention families (`Inkling`, `Kimi K2/K2.5`, `DeepSeek-V3`) work Day-1; hybrid GDN/KDA models rely on each backend's recurrent rollback contract.

---

### 3.3 `Blaizzy/mlx-vlm` (`main`) — Python / Apple Silicon VLM Target

**Verified Upstream Hooks:**
- `mlx_vlm/speculative/drafters/__init__.py`: `KNOWN_DRAFTER_KINDS = {"dflash", "mtp", "eagle3"}`, `validate_drafter_compatibility()`, `load_drafter()`.
- `mlx_vlm/speculative/cache_state.py` & `common.py`: Universal `SpeculativeCacheTransaction` (`start_speculative_cache`, `commit_speculative_round`, `abort_speculative_round`, `_RotatingCacheTransaction`) and `verify_forward(model, inputs, cache)`.
- `mlx_vlm/speculative/utils.py`: `get_speculative_rounds_batch(draft_kind)`, `make_speculative_batch(..., draft_kind=...)`, `run_speculative_rounds(...)`.
- `mlx_vlm/generate/ar.py`: `generate_step(..., draft_model=..., draft_kind=...)` (line `229`) and `SpeculativeGenerationBatch` (`can_extend` line `1732`).

**Integration Design (`integrations/mlx_vlm/`):**
1. Add `"nanobranch"` to `KNOWN_DRAFTER_KINDS` and `get_speculative_rounds_batch("nanobranch")`.
2. Add `mlx_vlm/speculative/nanobranch.py` returning `(NanoBranchDrafter, "nanobranch")` from `load_drafter()` when given a `.nbdag` path or HF `nanobranch-*` repo ID.
3. Implement `_nanobranch_rounds` / `_nanobranch_rounds_batch` using upstream `verify_forward()` + `SpeculativeCacheTransaction` (zero custom KV cache patching required on standard attention models!).
4. Reuse exact point-mass rejection sampling (`min(1, P(d))` accept; residual `P(x)/(1-P(d))` for `x != d` on reject) so both greedy and sampled decoding remain mathematically lossless.
5. Support optional Tier-2 pluggable backbones (`ane` / `cpu` / `gpu` / `cpu-only`) on Apple Silicon without making PyTorch/CoreML mandatory dependencies.
6. SnowBot's `mlx-vlm` fork continues using its fused `robwide` / `_GDN_SEQ` single-pass ROB verifier (`R <= 11`, `0.0`-ULP exact) backed by the same `libnanobranch` + `NBD1` pack format.

---

### 3.4 `exo-explore/exo` (`main`) & `ml-explore/mlx-lm` (`main`) — Distributed Cluster Target

**Verified Upstream Hooks:**
- `exo/src/exo/worker/engines/mlx/generator/generate.py` (`mlx_generate`, line `728`): invokes `mlx_lm.generate.stream_generate(model=..., tokenizer=..., prompt=last_token, ..., prompt_cache=caches)`.
- `exo/src/exo/worker/engines/mlx/generator/batch_generate.py`: wraps `mlx_lm.generate.BatchGenerator`.
- `ml-explore/mlx-lm/mlx_lm/generate.py` (lines `496–660`): `speculative_generate_step()` assumes an `nn.Module` `draft_model` with its own `draft_cache` and rolls back the target via `trim_prompt_cache(model_cache, num_draft - num_accept)`.

**Integration Design (`integrations/exo/` + `nanobranch.adapters.mlx_lm`):**
1. **`nanobranch.adapters.mlx_lm`:** Drop-in `nanobranch_generate_step()` / `stream_generate()` that omits `draft_cache`, feeds prompt/committed tokens into `libnanobranch`, calls `model(y[None], cache=model_cache)` for `R = 1 + W`, verifies greedily or via exact point-mass rejection, and trims rejected suffix via `trim_prompt_cache(model_cache, num_draft - num_accept)`.
2. **`nanobranch.adapters.exo`:** Runs **one identical deterministic `libnanobranch` instance on every Tensor-Parallel (TP) rank** inside `mlx_generate()`. Because `BP-DAG` + BTB + TAGE are **purely integer-deterministic** functions of committed token IDs, all ranks propose the exact same `[d_1..d_W]` in lockstep with **zero extra Thunderbolt 5 / RDMA all-gather collectives** and zero draft LLM sharding!
   - *(Optional Tier-2 note for distributed TP: keep `mode="cpu-only"` by default in multi-node TP so cross-rank floating-point rounding never diverges draft proposals; or broadcast draft IDs from rank 0 when Tier-2 is enabled.)*
3. Pure-attention models work Day-1 via `trim_prompt_cache`; hybrid GDN/KDA support follows upstream `mlx-lm` cache trimming.

---

## 4. Day-1 Clean Public-Corpus Pack Pipeline (6 Model Families)

### 4.1 Strictly Public Corpus Specification (Zero Local/Private Data)

`tools/compile_nbdag.py` mines `111.4M` chars (`~29.2–30.4M` unique tokens/model) from reproducible, permissively licensed public datasets (`tools/fetch_public_corpus.py`, v3: CPython stdlib + 27 OSS GitHub repos + 7 ungated Apache-2.0/MIT HF datasets + Project Gutenberg + Wikipedia) spanning all 12 themed experts (with explicit 12-gram deduplication against **all** held-out validation docs so `0.000%` leakage is enforced automatically):

| Expert Group | Themed Experts (`0..11`) | Public Corpus Sources |
|---|---|---|
| Software Engineering | `CODE_PY`, `CODE_C_SYS`, `CODE_WEB`, `SHELL_SQL_OPS` | Permissively licensed open-source repos (MIT/Apache-2.0/BSD): Python stdlib/scientific, C/C++/Metal/CUDA/Zig, TS/JS/HTML/CSS, shell/SQL/Dockerfile/YAML |
| Structured & Quantitative | `JSON_TOOL`, `QUANT_TABLE`, `MD_TECH_DOC` | OpenAPI / JSON-Schema tool-call traces, synthetic financial/benchmark Markdown tables, technical RFCs/docs |
| Reasoning & Math | `MATH_LATEX`, `THINK_REASON` | Open math/LaTeX derivations (e.g., arXiv CC-BY / OpenMath public splits) and open reasoning templates |
| Language & Global | `PROSE_EXPOS`, `PROSE_CREATIVE`, `MULTILINGUAL_DATA` | Wikipedia / public-domain prose / multilingual open corpora (matching each target tokenizer's coverage) |
| Always-Active Shared | `SHARED_STRUCT`, `SHARED_LANG` | Cross-domain structural syntax and language glue pooled across all 12 themes |

- **No private data:** Zero files from `snowbot-server` APC caches, `winter-mlx`, `rime`, or personal repositories may enter the compiler input. Every HF pack ships with a `MANIFEST.json` recording corpus dataset IDs, git SHAs, compiler commit hash, `tokenizer_sha256`, and held-out `0.000%`-overlap validation metrics.

### 4.2 Shipped Target Model Matrix (`v0.1.0`, 6 HF Packs Live)

| Pack Slug | Model Family | Vocab Size | Tokenizer Format | Attention / Recurrent | Native MTP? | Day-1 Verifier Readiness |
|---|---|---:|---|---|---|---|
| **`qwen38-qwen4`** | **Qwen3.8-Flash-Next / Qwen4-35B-A3B** | `248,320` | HF `tokenizer.json` | Hybrid GDN + QSA | No | SnowBot ROB (native), `llama.cpp` (`need_n_rs_seq`), `TensorFold` (backend-dep.) |
| **`glm53-flash`** | **GLM-5.3-Flash** | `154,856` | HF `tokenizer.json` | Hybrid KDA + MLA/DSA | Yes | `llama.cpp` (`need_n_rs_seq`), chained ahead of MTP; others follow KDA rollback |
| **`deepseek-v4.1-flash-1214`** | **DeepSeek-V4.1-Flash-1214** (and `1017`) | `129,283` | HF `tokenizer.json` | CED + CSA2 + Engram MoE | Yes | All 4 engines (excels on MTP-stripped GGUFs + chained `draft-mtp,nanobranch`) |
| **`mistral5`** | **Mistral 5 Nano** (`95B/7B`) & **Mistral 5 Flash** (`422B/24B`) | `262,144` | Mistral **Tekken v15** (`tekken.json`) | NemoChonk MoE | No | All 4 engines (identical `tekken.json` across Nano & Flash) |
| **`kimi-k3.1`** | **Kimi K3.1 Pro / Kimi K3** | `163,840` | **`tiktoken.model`** + XTML | Hybrid KDA + AttnRes MoE (93L, 896E) | No | `llama.cpp` (`need_n_rs_seq`); zero native MTP layers |
| **`ling-3.3-flash`** | **Ling 3.3 Flash** (`564B/24B`) | `157,184` | HF `tokenizer.json` | Hybrid 63 KDA + 9 CSA MoE | No | Drafter pack live (`91.4%` `wake_prec`); verifiers follow KDA rollback |

*(See [`MODEL_PACKS.md`](MODEL_PACKS.md) for exact hashes, sizes, and held-out validation metrics.)*

---

## 5. Phased Execution Roadmap

1. **Phase 1 (Complete):** Standalone `nanobranch` scaffold, Apache 2.0 `LICENSE`/`NOTICE`, `CITATION.cff`, `.zenodo.json`, this 4-engine architecture plan, arXiv LaTeX draft, and Zenodo Defensive Publication draft.
2. **Phase 2 (Complete):** Portable `libnanobranch` C99 core (`csrc/nanobranch_core.c` + `include/nanobranch.h`) with `nb_*` symbols, ARMv8/SSE4.2/fallback `CRC32C`, POSIX/Windows mmap, `NBD1` sentinel verification, `nb_predict_tree()`, CMake 4.5.2, Zig 0.17.1 (`10/10` steps, `3/3` test suites), and C/Python unit tests.
3. **Phase 3 (Complete):** Universal `288`-op ISA, `TokenizerAdapter` (HF `tokenizer.json`, Mistral Tekken v15, `tiktoken.model`), `tools/fetch_public_corpus.py` (v3, `111.4M` real chars), and **6 clean public HF packs** live under `WinterCharm` (`qwen38-qwen4`, `glm53-flash`, `deepseek-v4.1-flash-1214`, `mistral5` Nano & Flash, `kimi-k3.1` Pro & K3, `ling-3.3-flash`).
4. **Phase 4 (Complete — adapters & harnesses ready):** Shipped `integrations/llama.cpp/` (`-DLLAMA_NANOBRANCH=ON`), `integrations/tensorfold/` (`-Dnanobranch=true` + 2-branch tree test), `integrations/mlx_vlm/` (`draft_kind="nanobranch"`), and `integrations/exo/` (deterministic TP lockstep); cross-engine ABBA sweeps ongoing.
5. **Phase 5 (In Progress — `v0.1.0` Public Release & Permanent Prior Art):** GitHub repo `wintercharm/nanobranch` and `v0.1.0` tag pushed + 6-pack HF Collection live; next: enable Zenodo GitHub webhook, cut `v0.1.0` Release to mint permanent DOI, then submit arXiv preprint (`cs.AR` / `cs.CL`).
