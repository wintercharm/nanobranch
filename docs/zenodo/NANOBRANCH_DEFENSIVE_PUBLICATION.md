# NanoBranch: Zero-DRAM Token-Primitive Branch Prediction and Reorder-Buffer Verification for Lossless LLM Inference

**Document Type:** Technical Disclosure & Defensive Publication (Permanent Open Prior Art)  
**Author:** Fouzan Alam (`wintercharm`), Independent Researcher  
**Date:** December 30, 2026  
**Version:** `0.1.0`  
**License:** Apache License, Version 2.0 (see [`../../LICENSE`](../../LICENSE) and [`../../NOTICE`](../../NOTICE))  
**Repository Metadata:** [`../../CITATION.cff`](../../CITATION.cff) · [`../../.zenodo.json`](../../.zenodo.json)

> **Defensive Publication & Prior-Art Notice:** This document is intentionally published as an enabling, public, royalty-free technical disclosure under the **Apache License, Version 2.0** (including its Section 3 explicit patent grant and defensive litigation termination clause). Its purpose is to place the architectures, binary layouts, algorithms, hardware-contention solutions, and multi-engine/multi-hardware generalizations described herein into permanent worldwide public prior art so that the open-source community may implement, distribute, and extend them freely without threat of subsequent patent lock-in.

---

## Abstract

We disclose **NanoBranch**, a zero-DRAM-contention, CPU-microarchitecture-inspired **Token-Primitive Branch Predictor (TPBP)** co-designed with single-pass **Reorder Buffer (ROB)** verification for mathematically lossless Large Language Model (LLM) decoding. Rather than running a heavyweight speculative draft LLM that consumes VRAM/unified memory or triggers NPU-over-GPU LPDDR5X QoS preemption, NanoBranch decomposes macro-token vocabularies (e.g., `248,320` Byte-BPE tokens) into a compact byte-plus-control **RISC primitive ISA** (`289` ops for Qwen3.8, `859x` smaller output head; universal `288`-op ISA for cross-model packs), constrains neural outputs via a Myhill-Nerode **Minimized BPE DAWG** (`4.41 MiB`, `4.30x` compression, `100.000%` valid dictionary IDs), and serves multi-token bursts out of a CPU-L2-resident **12+2-expert workflow-adaptive category-piped BP-DAG** (`8.77 MiB` mmap, `2.38 us` p50) combined with a 2-way `CRC32C` suffix BTB, an 8-table geometric TAGE predictor, and an optional **`2.18–2.43 MiB` on-die NPU/ANE SRAM** primitive feature backbone (`100.42%` GPU cold-DRAM bandwidth retained, `0.00 GB/s` stolen).

This disclosure provides: (1) full system architecture and unified-memory contention proofs, (2) verified Apple M5 Max silicon benchmarks on `88.0 GiB` `Qwen3.8-Flash-Next`, (3) exact byte-level binary struct definitions (`BPD1` / `NBD1`), (4) complete enabling pseudocode for all four core algorithms, (5) formal proof of exact lossless point-mass rejection sampling, and (6) explicit generalizations across hardware families, recurrent/state-space architectures, multi-branch tree verification, distributed lockstep drafting, chained speculators, and four open-source inference runtimes (`llama.cpp`, `TensorFold`, `mlx-vlm`, and `Exo` / `mlx-lm`).

---

## 1. Problem Statement & Unified-Memory Hardware Constraints

Single-lane autoregressive decoding of sparse Mixture-of-Experts (MoE) LLMs on unified-memory accelerators is memory-bandwidth-bound. On an Apple M5 Max (`128 GB` LPDDR5X, `40` GPU cores, `16`-core ANE, `614 GB/s` theoretical / `550–603 GB/s` achievable cold-DRAM read bandwidth), decoding one token of **`Qwen3.8-Flash-Next-UD58q6d`** (`88.0 GiB` weights, `36` GatedDeltaNet recurrent layers + `12` QSA sparse-attention layers, `512` routed experts top-10, `248,320` vocab, `bf16` KV cache) reads:

- **Dense Q8 projections** (`36` GDN, `12` QSA, `48` shared experts, `96` HC mixers, PLE `kv`, `lm_head`): `4.26 GB` (`7.10 ms` @ `600 GB/s`)
- **Routed MoE** (`48` layers x `10/512` experts, W5 gate/up + W6 down `gs=64`): `2.10 GB` (`3.50 ms` @ `600 GB/s`)
- **Total unique weight read floor:** **`6.36 GB/token`** (**`10.60 ms`**, `94.3 tok/s` wire ceiling before `28,464 B/tok` KV reads or dispatch overhead)

Conventional speculative draft LLMs (`0.5B–3B`) violate three hardware constraints on this class of system:

1. **NPU/ANE Hardware QoS Preemption Over GPU:** Empirical contention probes on M5 Max (GPU streaming `512 MiB` incompressible cold DRAM past the `48–64 MB` SLC alongside a `134 MB` FP16 Core ML model on ANE) demonstrate that off-chip NPU traffic steals GPU DRAM bandwidth nearly 1-for-1: GPU solo **`481.30 GB/s`**, ANE solo **`132.60 GB/s`**, concurrent GPU **`342.40 GB/s` (`-28.86%`)** vs. ANE **`131.90 GB/s` (`99.5%`)**.
2. **Vocabulary Head SRAM Overflow:** A `D = 1024 -> V = 248,320` draft `lm_head` requires **`508.6 MB`** (FP16) or **`254.3 MB`** (`LUT-8`), exceeding M5 Max's **`24–32 MB` on-die ANE SRAM** by `8–10x`.
3. **Memory-Line Headroom & Recurrent State:** Production `3 x 128K` `bf16` KV context occupies `103.62 / 105.40 GiB` worst case (`1.78 GiB` headroom), and `36/48` layers maintain fixed `108 MiB/lane` GatedDeltaNet recurrent state that cannot be truncated via pointer rewind alone.

---

## 2. Two-Plane Shared-Node Graph & Universal RISC Primitive ISA

### 2.1 CISC-to-RISC Token-Primitive Decomposition
Byte-Level BPE vocabularies factor bijectively into a tiny micro-op alphabet:
- **Qwen3.8 reference:** `248,044` Byte-BPE tokens + `33` added specials (`248,320` padded) -> **`289` primitives** (`256 + 33`, `859x` output-head reduction; `[384 -> 289]` `LUT-8` head = **`111 KB`**).
- **Universal `288`-primitive ISA (`NanoBranch` v0.1.0):** `256` raw UTF-8 byte values (`0..255`) + `32` canonical control slots (`256..287`: BOS, EOS, PAD, THINK_OPEN, THINK_CLOSE, IM_START, IM_END, TOOL_CALL, TOOL_RESP, etc.). A single `~2.5 MiB` Tier-2 neural backbone (`safetensors`) operates across all tokenizer families (Byte-BPE `tokenizer.json`, `tiktoken.model`, Unigram/SentencePiece byte-fallback) without retraining per vocabulary size.

### 2.2 Plane 1: Myhill-Nerode Minimized BPE DAWG (`MinimizedBPEDAWG`)
A Canonical BPE Prefix Tree over Qwen3.8 requires **`591,554` nodes** (`7.33 MiB`, strictly `in-degree = 1`, duplicating all suffixes). Exact suffix minimization compresses it **`4.30x`** to **`137,729` shared nodes** (**`4.41 MiB`**, `17,832` nodes with `in-degree > 1`, max `in-degree = 41,932`). Each edge stores an `edge_rank_delta` enabling an `O(1)` path-rank bijection (`rank_to_tid[rank]`) covering **100.000%** of all `248,077` valid tokens with zero vocabulary censorship (`5,063/5,063` bijection test; `3,000/3,000` valid constrained decodes at **`p50 = 4.50 us`** per 3-token burst; `7.90–9.59 us` for 5 tok, `9.63–14.47 us` for 8 tok, `12.22–13.91 us` for 10 tok).

### 2.3 Plane 2: Workflow-Adaptive Category-Piped `BP-DAG` (`SharedNodePipedBPDAG`)
Rather than cloning separate lexical tries per domain, Plane 2 packs **`12` themed experts** (`CODE_PY`, `CODE_C_SYS`, `CODE_WEB`, `SHELL_SQL_OPS`, `JSON_TOOL`, `MATH_LATEX`, `QUANT_TABLE`, `MD_TECH_DOC`, `THINK_REASON`, `PROSE_EXPOS`, `PROSE_CREATIVE`, `MULTILINGUAL_DATA`) plus **`2` shared experts** (`SHARED_STRUCT`, `SHARED_LANG`) into one **`8.77 MiB` mmap** graph (`63,668` nodes, `7,260` suffix-shared nodes with `in-degree > 1`, `182` category-piped junctions with `out-degree > 1`, **`p50 = 2.38 us`**):
- **32 deterministic token categories** (`IDENT_SNAKE`, `IDENT_CAMEL`, `NUM_FLOAT`, `JSON_KEY`, `OP_ASSIGN`, etc.) powering **6 portal types** (`P_LEX3`, `P_HYB_MID`, `P_HYB_LEFT`, `P_HYB_RGHT`, `P_LEX2`, `P_CAT3`) in 64-byte 4-way set-associative cache lines (`27,225` calibrated portals: `P_LEX3: 18,172`, `P_HYB_MID: 2,307`, `P_HYB_LEFT: 3,158`, `P_LEX2: 3,588`).
- **Orthogonal 16-bit structural FSM:** 0-lag code-fence language expert lock (e.g., ```` ```python ````) and factorized `<think>` co-expert bit (preserving domain routing inside reasoning traces).
- **Dynamic RISC opcodes:** Live FSM registers (`cur_indent_tok`, `delim_stack[16]`, `recent_ident_tok`) resolve `OP_INDENT`, `OP_CLOSE`, and `OP_IDENT` on shared continuation edges.
- **Disjoint validation (`4,592` tok, `0.000%` 12-gram overlap):** `9.23–10.15` accepted tok/100 tok (vs. `7.43` for 7-table `15.42 MiB` `PHB1` `+36.6%` in `43%` less RAM, and `5.01` for `16 MiB` monolithic table); **`84.6%` wake precision** (`117` wakes). OOS hybrid portals outperform exact 3-grams: `P_HYB_LEFT` **`74.6%` (`1.86` acc/hit)**, `P_HYB_MID` **`73.7%` (`1.47` acc/hit)** vs. `P_LEX3` **`66.9%` (`1.41` acc/hit)**.

**Combined Plane 1 + Plane 2 footprint:** **`13.18 MiB`** — resident entirely within a `16 MB` CPU Super-core L2 cache.

---

## 3. Three-Tier Predictor, FTQ & Dual-Timescale Live Adaptation

- **Tier 0a (CPU L1/L2):** 2-way rolling context suffix BTB (`k in {16, 10, 6, 4, 3}`, up to `262,144` tokens, hardware `CRC32C`, `MAX_DRAFT = 16`).
- **Tier 0b (CPU L2 mmap):** Plane 2 `12+2`-expert `BP-DAG` (`8.77 MiB`, `2.38 us` p50).
- **Tier 1 (CPU L2):** 8-table geometric-history TAGE (`L in {1, 2, 3, 5, 8, 13, 21, 25}`, 16-bit tag, 3-bit saturating confidence, `4.00 MiB`). Combined BTB+TAGE: `0.71 ms` 16K prompt ingest, **`2.62 us` p50** predict, **`1.25 us` p50** update.
- **Tier 2 (Optional On-Die NPU/ANE SRAM + CPU-L1 Fast Head):** `1.26M`-parameter 3-block causal dilated `Conv2d` backbone (`dilation=(1,3,9)`, `53`-primitive zero-hole receptive field).
  - `LUT-8` probe (`2.18 MiB` `.mlmodelc`): **`0.166 ms` p50** (`6,039 calls/s`), retaining **`100.42%` GPU cold-DRAM BW** (`467.50 -> 469.48 GB/s`, **`0.00 GB/s` stolen** across `32,294` concurrent calls).
  - Split direct-FP16 backbone (`2.43–2.50 MiB` `.mlmodelc`): **`0.116 ms` ANE**, **`0.43–0.49 s` compile** (`20.4x` faster than `8.79 s` `LUT-8`), `cos = 0.999995`, `SQNR = 50.11 dB`, `12/12` horizon top-1 match vs. FP32 CPU.
  - `InstantPrimitiveHead` (`40,460` params, **`79.0 KiB` FP16** CPU L1): **`4.7 us`** predict, **`68.3 us`** async RMSProp-anchored online update, strictly capped at `max_w = 1` on residual single-lane misses (`36.1–38.5%` acceptance vs. `17.8%` ROB break-even).
  - Live-switchable backends: `ane` (`~0.16 ms`, `<45 MiB` child worker), `cpu` (Accelerate/AMX, `0.46 ms`), `gpu` (in-process compiled MLX FP16, `0.55 ms`, CPU mirror for off-thread safety), `cpu-only` (Tier-0/1 only), and `off`.
- **Dual-Timescale Dead-Valley Discovery:** Sweeping rolling full-backbone adaptation windows `W in [256, 50,000]` across Schedule A (`50K` tok, `20 x 2,500`) and Schedule B (`20K` tok, `25 x 800`) reveals a non-monotonic dead valley at `W = 2.5K–5K` below both the fast peak (`W = 256–512`: `60.43–60.53` / `58.99 tok/s` standalone) and slow generalist peak (`W = 10K–50K`: `59.65–59.98` / `58.91 tok/s` standalone; 3-tier combined peak `66.68–66.70` / `64.02 tok/s`). Default serving sets `DEEP_ADAPT=0` to avoid background Core ML compile stalls (`21` swaps previously cost `-5%`).

---

## 4. GPU Reorder Buffer (ROB) & Formal Lossless Verification

### 4.1 Single-Pass Verification & Recurrent Rollback
`ROB` does **not** reorder draft tokens; it verifies `R = sum(1 + W_b)` tokens in one weight pass, commits accepted prefixes in strict sequential order, and squashes mispredicted tails:
- **Register-lean wide kernels (`R = 5..16`):** Streams activations from per-core L1D (`128 KB`), stages `head2s` running state in `384 B` TG SRAM, uses `RPS = 2` for `R <= 11` and `RPS = 1` for `R = 12..16` to stay within the hardware `<= 40` live fp32 register plateau. Isolated dense cold-DRAM win: `1.77x` (`R=6`), `1.44x` (`R=8`), `1.55x` (`R=10`), `1.31x` (`R=12`).
- **GatedDeltaNet / recurrent rollback (`36` layers):** Saves token-independent projections (`p_seq ~ 4.5 MiB`) and leaves pre-burst state (`110.2 MiB`) untouched. `_GDN_SEQ` uses `6.06 KB` TG SRAM (`<< 9.0 KB` Tier-1 cliff). Full accept swaps pointers (`0.00 ms`); partial reject replays *only* the accepted prefix from saved projections (**`0.93 ms` 1-lane, `2.14–2.36 ms` 3-lane, zero weight reads**).
- **Sparse Attention (`12` QSA layers):** Causal per-row block boundary `floor((idx_offset + r + 1) / 4)`; commit/rollback resets scalar offsets in **`0.00 ms`**.
- **PLE injection (layer 2):** Batches `16 x R` gathers behind layer 0; `~120 KB` `short_conv` tap rollback (`< 0.02 ms`).
- **Zero-copy audit:** `0` hidden GPU copies across `4,907` checked inputs (`440` sites, plus `150` and `164` sites at `R=16` 1L/3L). Worst-case `3 x 128K` overhead: `+0.11 GiB` (`103.73 / 105.40 GiB`; `+172.2 MiB` peak at `R=4` 1L).

### 4.2 Theorem: Exact Point-Mass Rejection Sampling
When the target model samples stochastically from any post-truncation discrete distribution `P` (temperature, `top_k`, `top_p`, repetition penalties) and NanoBranch proposes a deterministic candidate token `d` independently of the verification random draw:
1. Accept `Y = d` with probability `alpha = P(d)`.
2. Otherwise (when `P(d) < 1`), draw `Y` from the exact residual `P_res(x) = P(x) / (1 - P(d))` for `x != d` (`P_res(d) = 0`).

**Proof:** `Pr[Y = d] = P(d)`. For `x != d`, if `P(d) = 1` then `P(x) = 0` and the residual branch has probability `0`; else `Pr[Y = x] = (1 - P(d)) * P(x) / (1 - P(d)) = P(x)`. Q.E.D.

Empirically verified across `50,000` draws with max marginal error `< 0.005`.

---

## 5. Verified Apple M5 Max Silicon Benchmarks

All runs on Apple M5 Max (`128 GB`, `40` GPU cores, `16`-core ANE, `macOS 27.3.1` Build `26C91`, `MLX 0.32.2`, `smc_fans hold` 50%), serving `88.0 GiB` `Qwen3.8-Flash-Next-UD58q6d` (`bf16` KV, zero precision loss, zero MTP):

- **Single-Pass ROB Curve (`16K`):**
  - 1-lane: `R=1` `18.29 ms` (`54.7 tok/s`), `R=4` `28.75 ms` (`139.1`), `R=8` `44.88 ms` (`178.3`), **`R=11` `54.89 ms` (`200.4 tok/s` peak, `RPS=2`)**, `R=12` `66.67 ms` (`+11.78 ms` cliff, `RPS=1`), `R=13` `66.07 ms` (`196.8`), `R=16` `81.25 ms` (`196.9`).
  - 3-lane `3 x 16K`: `[1,1,1]` `27.53 ms` (`109.0 agg`), `[2,2,2]` `34.68 ms` (`173.0`), **`[3,3,3]` `47.88 ms` (`188.0 agg` peak)**, `[4,4,4]` `67.25 ms` (`178.4`), `[5,5,5]` `91.19 ms` (`164.5`), `[6,5,5]` `103.26 ms` (`154.9`).
- **Bit-Exactness Gate:** `100.000%` `mx.array_equal` on all greedy tokens, all `48` layer caches, and post-rollback next token across all `R in {2,3,4} x keep in [1..R]` on dense (`511`) and sparse block-boundary (`16,383`) contexts.
- **12-Theme Greedy & 3-Lane Concurrent ABBA (`16K`):**
  - `05b_json_in_ctx`: `53.4 -> 110.0` (`W11=112.7`, `2.06x`; `ROB-8`: **`116.7 tok/s`, `2.12x`**; ratified gate: **`106.3`, `2.11x`**).
  - `08_md_ocr_in_ctx`: `49.5 -> 60.2` (`1.21x`). `09_think_math_oos`: `51.6 -> 59.8` (`W7=63.0`, `1.22x`; `60.6` gated, `1.24x`).
  - `05_json_tool_oos`: `50.6 -> 58.8` (`+9.5%` vs Prev12; `61.1` gated, `1.23x`). `04_shell_ops_oos`: `48.0 -> 49.7` (`+8.9%` vs Prev12). `07_quant_tbl_oos`: `49.7 -> 53.3` (`+6.7%` vs Prev12). `10_code_edit_ctx`: `48.8 -> 54.2` (`+4.0%` vs Prev12).
  - `3x_struct_deep`: `84.3 -> 99.6` (`1.18x`; `ROB-12`: **`123.9 agg tok/s`, `1.22x`**). `3x_asym_drop`: `79.5 -> 98.2` (`1.24x`; `ROB-12`: **`121.7 agg tok/s`, `1.26x`**). `3x_novel_ctrl`: `82.0 -> 81.8` (`0.0%` regression).
- **Clean 5-Mode Idle-Server Live A/B (`DEEP_ADAPT=0`, peak `89.49 GiB`):**
  - `ane` (default, `625.0 ms` switch): **`74.43 tok/s` (`+30.6%`, `81/92`)** on `T=1.0, p=0.95, k=20` JSON vs `56.99` `off`; prose `56.85` (`+0.7%`) vs `56.46`; greedy JSON `68.36` (`+20.8%`, SHA-256 exact); greedy reasoning **`67.00` (`+18.9%`, SHA-256 exact)**.
  - `cpu-only` (`0.7 ms`): **`71.47` (`+25.4%`)** sampled JSON; **`68.80` (`+21.6%`)** greedy JSON; `66.94` (`+18.8%`) reasoning.
  - `gpu` (`3.2 ms`): `66.79` (`+17.2%`) sampled JSON; `68.40` (`+20.9%`) greedy JSON; `66.80` (`+18.5%`) reasoning.
  - `cpu` (`7.3 ms`): `65.33` (`+14.6%`) sampled JSON; `68.32` (`+20.8%`) greedy JSON; `66.57` (`+18.1%`) reasoning.

---

## 6. Token Primitives vs. KV-Cache Information Theory

Token primitives compress **discrete, position-independent symbols** (`~2 B/token`), whereas KV caches memoize **continuous, context-dependent neural states** (`28,464 B/token` in `bf16` for Qwen3.8, `14,000x` larger). Losslessly encoding a `128K` KV cache reduces simply to storing the `128K` token IDs (`~250 KB`) and trading `14,000x` memory for `1,000x` recomputation latency.

---

## 7. Enabling Binary Format Specification (`BPD1` / `NBD1`)

All multi-byte fields are little-endian. Every section after token metadata begins on a **64-byte boundary** (`align64(n) = (n + 63) & ~63`).

### 7.1 Constants & Virtual RISC Opcodes
- `BPD1` magic: `0x42504431u` (prototype, version `1`); `NBD1` magic: `0x4E424431u` (open release, version `2`, adds 256-byte sentinel vocab-verification table immediately following `bpdag_tables_meta_t`).
- `BPDAG_THEMED_E = 12`, `BPDAG_NUM_EXPERTS = 14` (`0..11` themed, `12 = SHARED_STRUCT`, `13 = SHARED_LANG`), `BPDAG_NUM_CATS = 32`, `BPDAG_NUM_PIPES = 16`, `BPDAG_WAYS = 4`, `BPDAG_KEY_MASK = 0x0FFFFFFFFFFFFFFFULL`.
- Dynamic RISC opcodes: `BPDAG_OP_BASE = 0xFF0000u`, `BPDAG_OP_INDENT = 0xFF0001u`, `BPDAG_OP_CLOSE = 0xFF0002u`, `BPDAG_OP_IDENT = 0xFF0003u`.
- Structural flag bits (`struct_flags`): `NEWLINE = 0x01`, `INDENT = 0x02`, `OPEN = 0x04`, `CLOSE = 0x08`, `IDENT = 0x10`, `FENCE = 0x20`, `MDPIPE = 0x40`, `LATEX = 0x80`.
- Portal types (top 4 bits of `key_tag`): `1 = P_LEX3`, `2 = P_HYB_MID`, `3 = P_HYB_LEFT`, `4 = P_HYB_RGHT`, `5 = P_LEX2`, `6 = P_CAT3` (`0 = empty slot`).

### 7.2 Exact C Struct Layouts (Verified from Prototype `_tpbp_fast.c`)

```c
typedef struct {                        // Exactly 64 bytes
    uint32_t magic;                     // BPD1 (0x42504431) or NBD1 (0x4E424431)
    uint32_t version;                   // 1 (BPD1) or 2 (NBD1)
    int32_t  vocab_size;
    int32_t  think_open_id;
    int32_t  think_close_id;
    uint32_t portal_set_bits;           // num_sets = 1u << portal_set_bits (6..18)
    uint32_t num_nodes;
    uint32_t num_edges;
    uint32_t num_junc_pipes;
    uint32_t flags;
    uint32_t reserved[6];
} bpdag_hdr_t;

typedef struct {                        // Exactly 640 bytes
    uint8_t  pipe_lut[14][32];          // 448 B: (expert, cat) -> pipe_id (0..15)
    uint8_t  expert_max_w_1l[16];       //  16 B: calibrated 1-lane W cap per expert
    uint8_t  expert_max_w_ml[16];       //  16 B: calibrated multi-lane W cap
    uint8_t  expert_min_conf_q8[16];    //  16 B: confidence gate Q8
    int32_t  delim_close_toks[8];       //  32 B: closing delimiter token IDs
    int32_t  fence_lang_toks[16];       //  64 B: code-fence language tokens
    uint8_t  fence_lang_expert[16];     //  16 B: expert ID for 0-lag fence lock
    uint8_t  pad[32];                   //  32 B
} bpdag_tables_meta_t;

// NBD1 (v2) extension: 16 x 16 B = 256 B sentinel table for GGUF vocab check
typedef struct {                        // Exactly 16 bytes per sentinel
    int32_t  token_id;
    uint32_t byte_len;
    uint64_t utf8_fnv64;
} nb_vocab_sentinel_t;

typedef struct {                        // Exactly 16 bytes
    uint8_t  cat_id;                    // 0..31 deterministic token category
    uint8_t  struct_flags;              // BPDAG_F_*
    int8_t   expert_lo[12];             // Q4.4 log-odds for 12 themed experts
    uint8_t  delim_pair;                // 1..7 delimiter pair id (0 = none)
    uint8_t  _pad;
} bpdag_tok_meta_t;

typedef struct {                        // Exactly 16 bytes (4 ways = 64 B cache line)
    uint64_t key_tag;                   // bits 0..59: 60-bit key; bits 60..63: portal_type
    uint32_t dag_node;                  // target shared Macro-DAG node
    uint16_t expert_mask;               // 14-bit validating-expert bitmask
    uint8_t  base_conf_q8;              // calibrated step-1 confidence (0..255)
    uint8_t  pipe_override;             // 0 = pipe_lut[e][cat]; 1..15 = explicit pipe
} bpdag_portal_slot_t;

typedef struct {                        // Exactly 8 bytes
    uint32_t edge_start;
    uint16_t out_deg;
    uint16_t pipe_idx;                  // 0xFFFF = default order; else pipe_table row
} bpdag_node_t;

typedef struct {                        // Exactly 8 bytes
    uint32_t tok_or_op;                 // bits 0..23: token_id or OP_*; 24..31: conf_q8
    uint32_t dst_node;                  // next node (0xFFFFFFFFu = stop)
} bpdag_edge_t;

typedef struct {                        // Exactly 4 bytes
    uint8_t  edge_rank0;                // top-1 outgoing edge index (0xFF = none)
    uint8_t  conf0_q8;                  // conditional survival prob top-1
    uint8_t  edge_rank1;                // top-2 outgoing edge index (feeds tree ROB)
    uint8_t  conf1_q8;                  // conditional survival prob top-2
} bpdag_pipe_entry_t;
```

**Section Order:** `hdr (64 B)` -> `meta (640 B)` -> `[NBD1 sentinels (256 B)]` -> `tok_meta[vocab_size]` -> `align64` -> `portals[num_sets * 4]` -> `align64` -> `nodes[num_nodes]` -> `align64` -> `edges[num_edges]` -> `align64` -> `pipe_table[num_junc_pipes * 16]`.

**Portal Hash & 60-Bit Key Packing:**
Each 60-bit key packs three 20-bit token/category IDs (supporting vocabularies up to `1,048,576` tokens without format change): `(id0 << 40) | (id1 << 20) | id2` masked to `0x0FFFFFFFFFFFFFFFULL`, tagged with `(portal_type << 60)`. Bucket index is `(crc32c(crc32c(0x9E3779B9u, lo32), hi32)) & (num_sets - 1)`.

---

## 8. Complete Enabling Algorithms

### Algorithm 1: Minimized BPE DAWG Construction & Constrained Decoding
```text
Input: Token vocabulary V = {(tid, prim_seq[tid])}, primitive alphabet P (288 or 289)
Build:
  1. Insert all base token primitive sequences into a canonical radix/prefix trie T.
  2. Assign each terminal node its canonical token ID; compute subtree size |sub(u)|.
  3. Bottom-up Myhill-Nerode minimization: hash each node signature
     (terminal_flag, sorted list of (sym, child_canon_id)). Merge identical signatures
     into a single canonical DAG node u*, recording in-degree > 1 links.
  4. On each edge (u -> v), store edge_rank_delta equal to the sum of terminal counts
     of all earlier sibling edges + u's terminal flag (minimal perfect hash bijection).
Decode(logits[n_steps, |P|], max_tokens):
  step = 0; emitted = []
  while step < n_steps and len(emitted) < max_tokens:
      u = ROOT; rank = 0; last_tid = -1; last_step = step; conf = 1.0
      while step < n_steps:
          best_sym = argmax over valid outgoing edges of u (and special ops if u == ROOT)
          if u != ROOT and last_tid >= 0 and unconstrained_argmax(logits[step]) != best_sym:
              break  # canonical BPE token boundary
          conf *= softmax_prob(logits[step], best_sym)
          if best_sym >= 256:
              emit(special_ids[best_sym - 256], conf); step += 1; break
          rank += edge_rank_delta(u, best_sym); u = child(u, best_sym); step += 1
          if is_terminal(u): last_tid = rank_to_tid[rank]; last_step = step
          if out_deg(u) == 0: break
      if last_tid >= 0: emit(last_tid, conf); step = last_step
      else: break
```

### Algorithm 2: BP-DAG Multi-Portal Probe, Structural FSM & Dynamic Opcodes
```text
OnUpdate(token t):
  m = tok_meta[t]
  Update surprise-gated 12-expert EMA using m.expert_lo[0..11]
  If previous token opened a code fence and m.cat matches fence_lang_toks: lock fence_expert
  If t == think_open_id: set co_expert THINK bit; if t == think_close_id: clear THINK bit
  If m.struct_flags & INDENT: cur_indent_tok = t
  If m.struct_flags & OPEN:   push(delim_stack, delim_close_toks[m.delim_pair])
  If m.struct_flags & CLOSE:  pop_if_match(delim_stack, t)
  If m.struct_flags & IDENT:  recent_ident_tok = t

Probe(t[-2], t[-1], t[0], max_w, min_conf):
  e1 = active_fence_locked ? fence_expert : argmax(expert_ema)
  c2, c1, c0 = tok_meta[t[-2]].cat_id, tok_meta[t[-1]].cat_id, tok_meta[t[0]].cat_id
  Candidates = [
      (P_LEX3,     pack(t[-2], t[-1], t[0])),
      (P_HYB_LEFT, pack(c2,    t[-1], t[0])),
      (P_HYB_MID,  pack(t[-2], c1,    t[0])),
      (P_LEX2,     pack(0,     t[-1], t[0]))
  ]
  Pick highest-scoring matching portal slot whose expert_mask matches {e1, e2, 12, 13}
  cur = slot.dag_node; pipe = slot.pipe_override or pipe_lut[e1][c0]; conf = slot.base_conf_q8 / 255.0
  for step in 0 .. max_w - 1:
      node = nodes[cur]
      if node.out_deg == 0: break
      e_idx, cond_c = (pipe_table[node.pipe_idx * 16 + pipe].{edge_rank0, conf0_q8}) \
                      if node.pipe_idx != 0xFFFF else (0, edges[node.edge_start].conf_q8)
      conf *= cond_c / 255.0
      if conf < min_conf: break
      raw = edges[node.edge_start + e_idx].tok_or_op & 0x00FFFFFF
      tok = resolve_opcode(raw, cur_indent_tok, top(delim_stack), recent_ident_tok)
      if tok < 0: break
      emit(tok, conf); cur = edges[node.edge_start + e_idx].dst_node
      if cur == 0xFFFFFFFF: break
```

*(Tree mode `nb_predict_tree` additionally branches on `edge_rank1`/`conf1_q8` at piped junctions whenever `conf * cond_c1 >= min_conf`.)*

### Algorithm 3: Dynamic Issue Controller & Zero-Sync Momentum Wakeup
```text
ChooseBurst(ctx, active_lanes, T_curve, T_replay):
  if active_lanes > max_lanes_cutoff: return 0
  if ctx.cooldown > 0:
      if nb_has_momentum(ctx, wake_thresh): ctx.cooldown = 0
      else: ctx.cooldown -= 1; return 0
  probs = predict_step_confidences(ctx, max_w)
  best_w = 0; best_cost = T_curve[1]
  for W in 1 .. min(max_w, row_budget_for(active_lanes)):
      surv = prod(probs[0..W-1])
      e_tok = 1 + sum_{j=1..W} prod(probs[0..j-1])
      e_cost = (T_curve[1 + W] + (1 - surv) * T_replay) / e_tok
      if e_cost < best_cost: best_cost = e_cost; best_w = W
  return best_w
```

### Algorithm 4: Single-Pass ROB Verification with Recurrent Replay & Exact Rejection
```text
VerifyBurst(target, state, t0, drafts[0..W-1], sampler_cfg):
  saved_rec_state = snapshot_refs_only(state.recurrent)     # zero copy via immutable output buffers
  saved_kv_off    = state.kv_offsets()
  logits_or_topk, p_seq = target.forward_single_pass([t0, drafts...], state)
  accepted = 0; bonus = None
  for r in 0 .. W - 1:
      if sampler_cfg.greedy:
          y = argmax(logits_or_topk[r])
          if y == drafts[r]: accepted += 1
          else: bonus = y; break
      else:
          P = truncated_probs(logits_or_topk[r], sampler_cfg)
          if rand() < P[drafts[r]]: accepted += 1
          else: bonus = sample_residual(P, exclude=drafts[r]); break
  if bonus is None: bonus = sample_from(logits_or_topk[W], sampler_cfg)
  keep = accepted + 1
  if keep < W + 1:
      state.kv_set_offsets(saved_kv_off + keep)             # O(1), 0.00 ms
      state.recurrent = replay_core_only(saved_rec_state, p_seq[0..keep-1])  # zero weight reads
  else:
      commit_pointer_swap(state)                            # 0.00 ms
  return drafts[0..accepted-1] + [bonus]
```

---

## 9. Explicit Generalizations & Alternative Embodiments (Prior-Art Coverage)

To ensure broad permanent public prior art protecting downstream implementers across hardware platforms and model families, the techniques disclosed herein explicitly generalize to the following embodiments:

1. **Any Unified-Memory or Discrete CPU/GPU/NPU System:** Applies identically beyond Apple M5 Max to all Apple Silicon generations, Qualcomm Hexagon NPUs, AMD Ryzen AI / XDNA NPUs, Intel Core Ultra NPUs, NVIDIA Grace-Hopper / Grace-Blackwell (NVLink-C2C), and discrete GPU + host CPU systems running Metal, CUDA, ROCm, Vulkan, SYCL, or CPU-only backends. Specifically covers sizing a primitive-level neural predictor strictly within any on-die NPU/GPU/CPU SRAM scratchpad (L1/L2/SLC/on-die NPU SRAM) to prevent shared-fabric DRAM QoS preemption against a bandwidth-bound verifier.
2. **Any Linear-Attention, State-Space, or Hybrid Recurrent Architecture:** Applies to GatedDeltaNet, Kimi Delta Attention (KDA), Mamba / Mamba-2, RWKV, GLA, RetNet, and hybrid attention+recurrent models via either immutable pre-burst state references plus projection-saved zero-weight core replay, ring-buffer state checkpointing (`llama_memory_recurrent`), or fused multi-step in-register verification kernels (`_GDN_SEQ`).
3. **Multi-Branch Tree Verification:** Utilizing the dual-branch `(edge_rank0, conf0_q8, edge_rank1, conf1_q8)` junction entries of `bpdag_pipe_entry_t` to emit compact draft trees verified via tree-masked attention / universal tree-lane verifiers (e.g., TensorFold `spec_tree_universal`, `mlx-vlm` DDTree).
4. **Zero-Communication Distributed Lockstep Drafting:** Running identical integer-deterministic `libnanobranch` instances on every rank of a Tensor-Parallel (TP) or Pipeline-Parallel (PP) cluster (e.g., Exo, vLLM, SGLang) so all ranks propose identical bursts with **zero extra inter-node collectives** (Thunderbolt, RDMA, NVLink, InfiniBand) and zero draft-model sharding.
5. **Stacked / Chained Hybrid Speculators:** Composing NanoBranch sequentially ahead of or behind (a) in-context suffix automatons / rolling-hash copy drafters (`llama.cpp` `ngram-mod`, TensorFold `suffix_drafter`), (b) neural Multi-Token Prediction (MTP) heads, or (c) block-diffusion / feature-level drafters (EAGLE, DFlash), via a short-circuit `drafting` flag where cold-start and OOS patterns are handled by NanoBranch while long verbatim repetitions or model-native MTP steps run on the companion speculator.
6. **Universal Tokenization Front-Ends & Hardware Acceleration:** Byte-level primitives covering HF `tokenizer.json`, OpenAI/Moonshot `tiktoken.model`, and SentencePiece/Unigram byte-fallback tokenizers; hardware hashing via ARMv8 `CRC32C`, x86\_64 SSE4.2 `_mm_crc32_u32`, RISC-V bitmanip, or software fallbacks; optional quantization of Tier-2 weights (`LUT-8`, `FP16`, `INT8`, `BF16`).
7. **On-Device Continual Adaptation Without Blocking Inference:** Any combination of a fast CPU-L1/L2 linear/MLP primitive head updated per retired token with a double- or triple-buffered slow generalist backbone trained on rolling token windows avoiding the mid-window dead valley and atomically hot-swapped across NPU/CPU/GPU slots.
8. **Vocabulary Alignment Verification:** Embedding sampled `(token_id, byte_len, utf8_hash)` sentinel entries in a binary predictor container (`NBD1`) and verifying them against the host runtime's loaded vocabulary prior to drafting to fail safely on quantizer/GGUF special-token remaps.

---

## 10. Reference Engine Hooks & Reproducibility

Detailed line-accurate upstream integration specifications for **`llama.cpp`** (`common_speculative_impl_nanobranch`, `need_n_rs_seq()`), **`TensorFold`** (`-Dnanobranch=true`, `feed`/`commit`/`propose` + `spec_tree_universal`), **`Blaizzy/mlx-vlm`** (`draft_kind="nanobranch"`, `SpeculativeCacheTransaction`), and **`Exo` / `mlx-lm`** (cacheless stepper + TP lockstep) are maintained in [`../ARCHITECTURE_AND_INTEGRATION_PLAN.md`](../ARCHITECTURE_AND_INTEGRATION_PLAN.md).

All local empirical evaluation on Apple M5 Max used aggregate integer token-ID metrics without retaining private conversation text. All six published open-source `NBD1` v2 packs (**`qwen38-qwen4`**, **`glm53-flash`**, **`deepseek-v4.1-flash-1214`**, **`mistral5`** covering both **Mistral 5 Nano** & **Mistral 5 Flash** via identical Tekken v15 `tekken.json`, **`kimi-k3.1`** covering **Kimi K3.1 Pro** & **Kimi K3** via identical `tiktoken.model`, and **`ling-3.3-flash`**) are compiled exclusively from the reproducible `v3` public corpus (`111.4M` real characters, `29.2–30.4M` unique tokens/model, `0/all` 12-gram overlap, `16/16` sentinels, `11.34–12.94 MiB`, `2.38–2.54 us` p50, `86.1–91.4%` wake precision; `PUBLIC_v3` `1.2411x` beats private `INTERNAL_v1` `1.2294x` on 99.2K double-blind fresh tokens). While Sections 2–5 report the compact `8.77 MiB` prototype Qwen3.8 graph, the released `v3` public packs scale Plane 2 to `~11.3–12.9 MiB` inside CPU L2/SLC at matching `p50` latency. Accompanied by `manifest.json` provenance metadata and `SHA256SUMS.txt` on Hugging Face (`WinterCharm/nanobranch-*`).

---

## License

Copyright 2026 Fouzan Alam (`wintercharm`). Licensed under the **Apache License, Version 2.0** ([`../../LICENSE`](../../LICENSE)).
