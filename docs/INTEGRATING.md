# Adding NanoBranch to Your Inference Engine

This guide is a self-contained, copy-paste-ready integration sheet for engineers and coding agents adding **NanoBranch** (`libnanobranch`) to any LLM inference engine (`vLLM`, `SGLang`, `llama.cpp`, `TensorFold`, `mlx-vlm`, `mlx-lm`, `Exo`, `candle`, or a custom C/C++/Rust/Zig/Python runtime).

---

## 30-Second Mental Model

NanoBranch replaces a neural draft LLM with a **CPU-resident Token-Primitive Branch Predictor (TPBP)** that proposes `W = 1..10` candidate tokens (`NB_MAX_DRAFT = 16`) in **`~2–5 µs`** per step:

- **Zero GPU VRAM, zero draft KV cache, zero LPDDR5X bandwidth stolen** from the target model.
- **One shared read-only `nb_bpdag_t`** (`~11–13 MiB` `NBD1` v2 pack, `mmap`'d once per loaded model). Safe to share across all concurrent worker threads.
- **One lightweight `nb_ctx_t` per active lane/request** (`Tier-0a` 2-way context Suffix BTB + `Tier-0b` `BP-DAG` router/FSM state + `Tier-1` 4.00 MiB TAGE tables). Single-owner per lane; **do not** share one `nb_ctx_t` concurrently across threads without a lock.
- **Strictly lossless:** exact greedy token-for-token equality (`temp = 0`) and mathematically exact **point-mass rejection sampling** (`temp > 0`, preserving post-`top_k`/`top_p` target marginals with zero draft logits).

```text
  Host engine (1 shared read-only nb_bpdag_t per model)
       │
       ├── Lane 0 (nb_ctx_t) ──► propose [d_1..d_W] (~2-5 us CPU L2)
       │                              │
       │                              ▼
       │                     Target model forward pass on R = 1 + W tokens
       │                     [t_0, d_1..d_W] -> logits [W+1, V]
       │                              │
       │                              ▼
       │                     Accept prefix (0..W) + emit 1 verified token y
       │                     Rollback KV (+ recurrent state on hybrid models)
       │                     Commit ONLY verified tokens via nb_ctx_append_tokens()
       └── Lane k (nb_ctx_t) ──► ...
```

---

## Step 0 — Pick Your Integration Path

If you are targeting one of the 4 engines with pre-built integrations, start in its directory:

| Target Engine | Starting Point | Build / Wiring Flag |
|---|---|---|
| **`llama.cpp`** (`ggml-org/llama.cpp`) | [`integrations/llama.cpp/README.md`](../integrations/llama.cpp/README.md) | `-DLLAMA_NANOBRANCH=ON -DNANOBRANCH_DIR=/path/to/nanobranch` |
| **`TensorFold`** (`ashhart/TensorFold`) | [`integrations/tensorfold/README.md`](../integrations/tensorfold/README.md) | `-Dnanobranch=true -Dnanobranch-path=/path/to/nanobranch` |
| **`mlx-vlm`** (`Blaizzy/mlx-vlm`) | [`integrations/mlx_vlm/README.md`](../integrations/mlx_vlm/README.md) | `pip install -e .[hf,mlx]` (`draft_kind="nanobranch"`) |
| **`exo` / `mlx-lm`** (`exo-explore/exo`) | [`integrations/exo/README.md`](../integrations/exo/README.md) | Lockstep integer-deterministic `ExoLockstepNanoBranch` |

For **any other engine**:

| Host Language | How to Link `libnanobranch` |
|---|---|
| **C / C++ (CMake)** | `add_subdirectory(/path/to/nanobranch)` and link `nanobranch_static` (or `nanobranch_shared`, built via `-DNANOBRANCH_BUILD_SHARED=ON`, optional `-DNANOBRANCH_BUILD_TESTS=ON`). |
| **C / C++ (vendored)** | Compile the single portable C99 file [`csrc/nanobranch_core.c`](../csrc/nanobranch_core.c) with `-O3 -std=c99 -Iinclude` (link `-lm` on Unix). Zero external dependencies. |
| **Zig (`0.17.1`)** | Import [`zig/nanobranch.zig`](../zig/nanobranch.zig) via `build.zig` / `build.zig.zon`. |
| **Rust / Go / Other FFI** | Compile `nanobranch_static` or `nanobranch_shared` via CMake and bind the `extern "C"` ABI in [`include/nanobranch.h`](../include/nanobranch.h). |
| **Python** | `pip install -e ".[hf]"` — [`python/nanobranch/core.py`](../python/nanobranch/core.py) auto-compiles `libnanobranch` via `ctypes` on first load (`NANOBRANCH_LIB` overrides). |

---

## Step 1 — Obtain & Validate a `.nbdag` Pack

### 1.1 Download a Pre-Built `NBD1` v2 Pack

Packs are keyed strictly by **tokenizer byte identity** (not weight quantization — the same pack works for FP16, BF16, FP8, INT4, GGUF Q4/Q5/Q6/Q8, or MLX affine/MXFP4).

| Slug | Target Model Family | Hugging Face Pack Repo |
|---|---|---|
| `qwen38-qwen4` | `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` | [`WinterCharm/nanobranch-qwen38-qwen4`](https://huggingface.co/WinterCharm/nanobranch-qwen38-qwen4) |
| `glm53-flash` | `GLM-5.3-Flash` | [`WinterCharm/nanobranch-glm53-flash`](https://huggingface.co/WinterCharm/nanobranch-glm53-flash) |
| `deepseek-v4.1-flash-1214` | `DeepSeek-V4.1-Flash-1214` (`1017`) | [`WinterCharm/nanobranch-deepseek-v4.1-flash-1214`](https://huggingface.co/WinterCharm/nanobranch-deepseek-v4.1-flash-1214) |
| `mistral5` | Mistral 5 Nano (`95B-A7B`) & Flash (`422B-A24B`) | [`WinterCharm/nanobranch-mistral5`](https://huggingface.co/WinterCharm/nanobranch-mistral5) |
| `kimi-k3.1` | Kimi K3.1 Pro & Kimi K3 (`tiktoken.model`) | [`WinterCharm/nanobranch-kimi-k3.1`](https://huggingface.co/WinterCharm/nanobranch-kimi-k3.1) |
| `ling-3.3-flash` | Ling 3.3 Flash | [`WinterCharm/nanobranch-ling-3.3-flash`](https://huggingface.co/WinterCharm/nanobranch-ling-3.3-flash) |

In Python:

```python
from nanobranch import download_pack

nbdag_path = download_pack("qwen38-qwen4")  # optional: cache_dir=..., include_dawg=False, revision=...
```

### 1.2 Mandatory `16/16` Sentinel Verification (`NB_NUM_SENTINELS = 16`)

**Always** call `nb_bpdag_verify_vocab()` (C) / `bpdag.verify_vocab()` (Python) / `pack.verifyVocab()` (Zig) at model load before proposing a single token. Every `NBD1` v2 header (`NB_MAGIC_NBD1 = 0x4E424431u`) embeds 16 `(token_id, byte_len, utf8_fnv64)` sentinels hashed with `nb_fnv1a_64`.

- Your lookup callback must return the **raw canonical token bytes** (UTF-8 / byte-level representation stored by the tokenizer for `token_id`), returning `>= 0` on success or `< 0` if `token_id` is out of range.
- If verification returns `0`, **fail safe**: log a diagnostic and disable NanoBranch drafting for that model instead of emitting misaligned token IDs (this catches GGUF special-token remaps and wrong-family packs immediately).
- Legacy `NB_MAGIC_BPD1` v1 files carry no sentinel table, so `nb_bpdag_verify_vocab()` returns `1` for backward compatibility.

### 1.3 Compiling a Pack for an Unlisted Tokenizer

```bash
# 1. Fetch the clean public corpus (~111M chars, zero private data)
python tools/fetch_public_corpus.py

# 2. Add a ModelSpec entry to python/nanobranch/models.py
#    (supports tokenizer_format: "hf_tokenizer_json", "mistral_tekken", or "tiktoken_model")

# 3. Compile & validate (.nbdag + .dawg.npz + .manifest.json with 16/16 sentinels)
python tools/compile_nbdag.py --models your-new-slug
```

---

## Step 2 — Exact Runtime Lifecycle Contract (7 Stages)

Every engine integration follows the same 7-stage state machine:

| Stage | When | C99 (`include/nanobranch.h`) | Python (`nanobranch`) | Zig (`zig/nanobranch.zig`) |
|---|---|---|---|---|
| **1. Model Load** | Once per model | `nb_bpdag_open_mmap(path)` (or `nb_bpdag_create_mem`) + `nb_bpdag_verify_vocab(bd, fn, user)` | `NanoBranchBPDAG.open_mmap(path)` (or `.from_buffer`) + `.verify_vocab(fn)` | `Pack.openMmap(path_z)` (or `Pack.createMem`) + `pack.verifyVocab(lookup)` |
| **2. Lane Create** | Once per slot/worker | `nb_ctx_create(max_context)` + `nb_ctx_set_bpdag(ctx, bd, -1)` | `NanoBranchPredictor(bpdag=bd, max_context=...)` | `Drafter.init(gpa, pack, limits)` |
| **3. Request Start** | New prompt | `nb_ctx_reset_lane(ctx, 1)` + `nb_ctx_ingest_prompt(ctx, toks, n, 1)` | `pred.reset_lane(keep_tage=True)` + `pred.ingest_prompt(toks, warm_tage=True)` | `drafter.resetLane(true)` + `drafter.feed(toks)` |
| **4. Pre-Sync Wakeup** | Before D2H sync | `nb_ctx_has_momentum(ctx, 0.68f)` | `pred.has_momentum(min_conf=0.68)` | `drafter.hasMomentum(0.68)` |
| **5. Propose** | On eligible step | `nb_ctx_recommended_max_w` + `nb_ctx_predict` *(or `nb_ctx_predict_tree`)* | `pred.recommended_max_w` + `pred.predict` + `IssueProfile.choose_w` *(or `pred.predict_tree`)* | `drafter.propose(tail, most, price)` *(or `drafter.proposeTree`)* |
| **6. Verify (`R = 1 + W`)** | One target pass | Target forward `[t_0, d_1..d_W]` → logits `[W+1, V]` | `verify_burst_exact(...)` (greedy or exact rejection) | Target forward + engine verifier |
| **7. Rollback & Commit** | Every burst | Rewind KV/recurrent state + `nb_ctx_append_tokens(ctx, committed, k, 1)` | Rewind KV/recurrent state + `pred.observe_retired(committed, update_tage=True)` | Rewind KV/recurrent state + `drafter.commit(committed)` |

### Critical Details for Stages 4–7

- **Stage 4 — Avoid GPU sync bubbles on high-entropy prose:** On async/pipelined engines, call `nb_ctx_has_momentum(ctx, 0.68f)` **before** synchronizing the latest target token `t_0` to CPU. When momentum is `0` and you are in cooldown (recommended exponential backoff `2 -> 4 -> 8`, capped at `<= 8` single-lane / `<= 16` multi-lane), skip drafting and run the normal 1-token step without stalling the GPU pipeline.
- **Stage 5 — Understand `extra_tok` so `t_0` is never double-appended:**
  - `nb_ctx_predict(ctx, extra_tok, ...)` **peeks** `extra_tok` (`>= 0`) into a stack-local window and local router copy **without mutating** `ctx`.
  - **Pattern A (recommended — matches reference loops below):** Keep the pending token `t_0` uncommitted in `ctx`, pass `extra_tok = t_0` to `nb_ctx_predict`, then after verification call `nb_ctx_append_tokens` with **`[t_0, d_1..d_accepted]`** (length `1 + accepted`), and set the next iteration's `t_0 = bonus` (the mismatch correction token, or position `W` bonus token when all `W` drafts accepted).
  - **Pattern B:** Call `nb_ctx_append_tokens(ctx, &t_0, 1, 1)` *before* predicting, pass `extra_tok = -1`, then after verification call `nb_ctx_append_tokens` with **only `[d_1..d_accepted]`**.
  - **Tree verification (`nb_ctx_predict_tree`):** Returns up to `max_nodes` `nb_tree_node_t` entries (`{token_id, parent_idx, conf, tier}`) where `parent_idx == -1` denotes a direct child of `t_0`. Useful for tree-capable verifiers (`TensorFold`, `DDTree`).
- **Stage 6 — Exact sampled verification (point-mass rejection):**
  - Compute `P` **after** applying `temperature`, `top_k`, and `top_p` truncation (`nanobranch.rejection.truncated_probs`).
  - For each draft position `r = 0..W-1` with candidate `d = drafts[r]`:
    1. Accept `y = d` with probability `P(d)` (no draft logits exist because the candidate is a deterministic point mass).
    2. Otherwise (`P(d) < 1`), sample `y` strictly from the residual distribution `P(x) / (1 - P(d))` over `x != d`, emit `y`, and stop immediately (returning `accepted = r`, `bonus = y`).
  - If all `W` drafts are accepted, sample `bonus` from `P` at position `W` and return `accepted = W`.
  - Empirically recommended sampling guardrails: require `confs[0] >= 0.65` before drafting when `temp > 0`, and apply a `0.90x` confidence damper to `confs` when `temp >= 0.7`.
- **Stage 7 — Rollback & commit-only feedback:**
  - Suppose `base_pos` was the KV length immediately before verifying `[t_0, d_1..d_W]`. After accepting `accepted` drafts (`0 <= accepted <= W`), **`1 + accepted`** verified positions (`t_0` plus `d_1..d_accepted`) belong in the target cache — **rewind KV length to `base_pos + 1 + accepted`** (discarding the `W - accepted` rejected positions).
  - **Hybrid linear-attention / SSM models (`GDN`, `KDA`, `Mamba`, `GDP`):** Recurrent state cannot simply decrement an offset pointer. Either:
    1. Snapshot the fixed recurrent state before verifying `[t_0, d_1..d_W]`, save the per-row projections computed during the `R = 1 + W` pass, and on partial miss **replay only the `1 + accepted` accepted rows with zero weight reads** (~1 ms), or
    2. Maintain a ring buffer of `W + 1` per-step recurrent states (like `llama.cpp`'s `llama_memory_recurrent` / `need_n_rs_seq()`).
  - **Always stop bursts** on EOS, stop sequences, or `max_tokens` (and do not feed rejected drafts or post-EOS tokens into `nb_ctx_append_tokens`).
  - Use `keep_tage = 1` in `nb_ctx_reset_lane(ctx, 1)` so session-warm TAGE context persists across turns on the same lane (or `keep_tage = 0` when isolating unrelated tenants/benchmarks).

---

## Step 3 — Copy-Paste Reference Loops

### 3.1 C99 / C++ Reference Loop (`include/nanobranch.h`)

```c
#include "nanobranch.h"
#include <math.h>
#include <stddef.h>
#include <stdint.h>

/* Implement these 4 hooks for your engine: */
extern int    host_vocab_lookup(int32_t tid, const char **out_bytes, size_t *out_len, void *ud);
extern void   host_forward_verify(const int32_t *tokens, int n_tokens, float *out_logits_nxv, void *ud);
extern void   host_rollback_cache(size_t target_len, void *ud);
extern int32_t host_argmax(const float *logits_v, void *ud); /* or point-mass rejection for temp > 0 */
extern int    host_is_stop(int32_t tid, void *ud);

/* Simple cost-optimal W selector (calibrate t1_ms / t_extra_ms / t_replay_ms to your GPU). */
static int choose_burst_w(const float *confs, int n, float t1_ms, float t_extra_ms,
                          float t_replay_ms, float min_conf_w1) {
    if (n <= 0 || confs[0] < min_conf_w1) return 0;
    int best_w = 0;
    float best_cost = t1_ms, surv = 1.0f, e_tok = 1.0f;
    for (int w = 1; w <= n; ++w) {
        float p = confs[w - 1] < 0.0f ? 0.0f : (confs[w - 1] > 1.0f ? 1.0f : confs[w - 1]);
        surv *= p;
        e_tok += surv;
        float t_ver = t1_ms + (float)w * t_extra_ms;
        float e_cost = (t_ver + (1.0f - surv) * t_replay_ms) / e_tok;
        if (e_cost < best_cost) { best_cost = e_cost; best_w = w; }
    }
    return best_w;
}

int run_nanobranch_greedy_request(
    const char *nbdag_path,
    const int32_t *prompt, int32_t prompt_len,
    int32_t max_new_tokens, int32_t first_tok, /* token emitted right after prompt prefill */
    void *ud
) {
    /* Load once per model in production and share read-only across lanes: */
    nb_bpdag_t *bd = nb_bpdag_open_mmap(nbdag_path);
    if (!bd || nb_bpdag_verify_vocab(bd, host_vocab_lookup, ud) != 1) {
        if (bd) nb_bpdag_destroy(bd);
        return -1; /* fail safe: disable NanoBranch */
    }

    /* Allocate once per lane/slot in production: */
    nb_ctx_t *ctx = nb_ctx_create(262144);
    nb_ctx_set_bpdag(ctx, bd, /*forced_expert=*/-1);
    nb_ctx_reset_lane(ctx, /*keep_tage=*/1);
    nb_ctx_ingest_prompt(ctx, prompt, prompt_len, /*warm_tage=*/1);

    int32_t t0 = first_tok;          /* pending (NOT yet committed to ctx) */
    size_t kv_len = (size_t)prompt_len;
    int32_t emitted = 0;

    while (emitted < max_new_tokens && !host_is_stop(t0, ud)) {
        int32_t rem = max_new_tokens - emitted;
        int cap = nb_ctx_recommended_max_w(ctx, /*n_lanes=*/1, /*fallback=*/10);
        if (cap > rem - 1) cap = rem - 1;

        int32_t drafts[NB_MAX_DRAFT];
        float   confs[NB_MAX_DRAFT];
        int32_t tiers[NB_MAX_DRAFT];
        int n = (cap > 0) ? nb_ctx_predict(ctx, t0, cap, drafts, confs, tiers) : 0;
        int w = choose_burst_w(confs, n, /*t1=*/18.29f, /*t_extra=*/3.66f, /*t_replay=*/0.93f, 0.55f);

        /* Verify R = 1 + w tokens in ONE target forward pass: [t0, drafts[0..w-1]] */
        int32_t burst[1 + NB_MAX_DRAFT];
        burst[0] = t0;
        for (int i = 0; i < w; ++i) burst[1 + i] = drafts[i];

        /* logits[(1 + w) * vocab_size] written by host_forward_verify */
        float *logits = /* preallocated buffer for (1 + w) * V */;
        host_forward_verify(burst, 1 + w, logits, ud);

        /* Check accepted prefix */
        int accepted = 0;
        int32_t next_t0 = -1;
        for (int i = 0; i < w; ++i) {
            int32_t y = host_argmax(logits + (size_t)i * V, ud);
            if (y == drafts[i]) {
                accepted++;
                if (host_is_stop(y, ud)) { next_t0 = y; break; }
            } else {
                next_t0 = y;
                break;
            }
        }
        if (next_t0 < 0) next_t0 = host_argmax(logits + (size_t)w * V, ud);

        /* Rewind KV (+ recurrent state on hybrid models) to keep [t0, d_0..d_{accepted-1}] */
        host_rollback_cache(kv_len + (size_t)(1 + accepted), ud);
        kv_len += (size_t)(1 + accepted);

        /* Commit ONLY verified tokens: burst[0 .. accepted] (length = 1 + accepted) */
        nb_ctx_append_tokens(ctx, burst, 1 + accepted, /*update_tage=*/1);
        emitted += 1 + accepted;
        t0 = next_t0;
    }

    nb_ctx_destroy(ctx);
    nb_bpdag_destroy(bd);
    return 0;
}
```

*(For sampled decoding `temp > 0`, replace `host_argmax` with exact point-mass rejection on post-`top_k`/`top_p` probabilities — see `verify_burst_exact` below — and pass `confs[i] * 0.90f` to `choose_burst_w` when `temp >= 0.7f` with `confs[0] >= 0.65f`.)*

### 3.2 Python Reference Loop (`nanobranch`)

```python
from nanobranch import (
    IssueProfile,
    NanoBranchBPDAG,
    NanoBranchPredictor,
    download_pack,
    verify_burst_exact,
)

# 1. Load & verify once per model
bpdag = NanoBranchBPDAG.open_mmap(download_pack("qwen38-qwen4"))
assert bpdag.verify_vocab(host_token_bytes_fn), "Tokenizer mismatch — disable NanoBranch!"

# 2. One predictor per active lane; calibrate IssueProfile to your GPU/model
profile = IssueProfile(
    t1_ms=18.29,
    t_per_extra_ms=3.66,
    t_replay_ms=0.93,
    max_w_1l=10,
    max_w_ml=4,
    min_conf_w1=0.55,
)
pred = NanoBranchPredictor(bpdag=bpdag, max_context=262144, profile=profile)
pred.reset_lane(keep_tage=True)
pred.ingest_prompt(prompt_ids, warm_tage=True)

t0 = first_tok                     # pending (NOT yet committed to pred)
kv_len = len(prompt_ids)
emitted = []
cooldown = 0
miss_streak = 0

while len(emitted) < max_new_tokens and not is_stop(t0):
    if cooldown > 0 and not pred.has_momentum(0.68):
        cooldown -= 1
        w = 0
    else:
        cap = min(pred.recommended_max_w(active_lanes=1, fallback_max_w=10),
                  max_new_tokens - len(emitted) - 1)
        toks, confs, _tiers = pred.predict(extra_tok=t0, max_w=cap) if cap > 0 else ([], [], [])
        if temperature > 0.0:
            if not confs or confs[0] < 0.65:
                confs_eff = []
            elif temperature >= 0.7:
                confs_eff = [c * 0.90 for c in confs]
            else:
                confs_eff = confs
        else:
            confs_eff = confs
        w = profile.choose_w(confs_eff, active_lanes=1, max_w=cap)
        drafts = toks[:w]

    burst = [t0] + (drafts if w > 0 else [])
    step_logits = host_forward_verify(burst)  # shape [1 + w, vocab_size]

    if w > 0:
        accepted, bonus, chunk = verify_burst_exact(
            step_logits, drafts,
            temperature=temperature, top_k=top_k, top_p=top_p, rng=rng,
        )
        # Stop cleanly if an accepted draft hit EOS/stop token
        stop_pos = next((i for i, tok in enumerate(chunk[:-1]) if is_stop(tok)), None)
        if stop_pos is not None:
            accepted = stop_pos + 1
            bonus = chunk[stop_pos]
        committed = burst[:1 + accepted]
        host_rollback_cache(kv_len + len(committed))
        kv_len += len(committed)
        pred.observe_retired(committed, update_tage=True)
        emitted.extend(committed)
        miss_streak = 0 if accepted > 0 else miss_streak + 1
        cooldown = min(8, 1 << miss_streak) if miss_streak >= 2 else 0
        t0 = bonus
    else:
        next_t0 = sample_one(step_logits[0])
        kv_len += 1
        pred.observe_retired([t0], update_tage=True)
        emitted.append(t0)
        t0 = next_t0
```

*(For single-step loops or custom kernels, `point_mass_rejection_step(probs, draft_tok, rng)` and `truncated_probs(logits, temperature=..., top_k=..., top_p=...)` are also exported directly from `nanobranch`.)*

### 3.3 Zig Reference Snippet (`zig/nanobranch.zig`)

```zig
const nb = @import("nanobranch");

var pack = try nb.Pack.openMmap("/path/to/nanobranch-qwen38-qwen4.nbdag");
defer pack.deinit();
if (!pack.verifyVocab(.{ .ctx = &vocab, .func = vocabLookup })) return error.VocabMismatch;

var drafter = try nb.Drafter.init(allocator, pack, .{ .tokens = 65536, .drafts = 8, .min_conf = 0.55 });
defer drafter.deinit();

drafter.feed(prompt_tokens);
// Pattern A: pass tail slice containing pending t0 (not yet committed)
const drafts = drafter.propose(&.{t0}, 8, 0.55);
// After target forward pass verifies [t0, drafts...] with `accepted` matches:
drafter.commit(&.{t0});
if (accepted > 0) drafter.commit(drafts[0..accepted]);

// Optional: 2-branch tree proposal for tree-capable verifiers (`spec_tree_universal`):
const tree_nodes = drafter.proposeTree(&.{t0}, 16, 0.50);
```

---

## Step 4 — Calibrating `IssueProfile` & Multi-Lane / Distributed Rules

The default `IssueProfile` numbers (`t1_ms=18.29`, `t_per_extra_ms=3.66`, `t_replay_ms=0.93`) were measured on an **Apple M5 Max** running **`Qwen3.8-Flash-Next-UD58q6d`** (`88.0 GiB`). **Re-measure them on your hardware/model** — it takes 30 seconds:

1. Time `T(1), T(2), ..., T(R_max)` (median wall ms for a single forward pass of `R` tokens at a representative context length, e.g., `16K`).
2. Fit `t1_ms = T(1)` and `t_per_extra_ms = (T(R_sweet) - T(1)) / (R_sweet - 1)`.
   - On sparse MoEs or wide verify kernels, watch for a register/tile cliff where `T(R) - T(R-1)` jumps sharply (e.g., `R = 11 -> 12` on M5 Max); set `max_w_1l = R_sweet - 1`.
3. Time `t_replay_ms` (median rollback/replay cost on a partial mismatch; `~0.0 ms` on pure-attention KV offset rewind, `~1 ms` on hybrid GDN/KDA zero-weight replay).
4. **Multi-lane batching (`L` concurrent active lanes):**
   - Budget total verified rows across the batch: `R_total = sum(1 + W_b) <= R_sweet`.
   - Allocate draft slots **asymmetrically** to whichever lane yields the highest marginal expected tokens/ms (`E[accepted_b]`), leaving uncertain prose lanes at `W_b = 0`.
   - On sparse MoEs, cap `MAX_LANES` (e.g., `3` on Qwen3.8 88 GiB M5 Max): once enough concurrent streams saturate DRAM and union dozens of experts per layer, step aside and re-engage automatically as waves drain back down to `<= MAX_LANES`.
5. **Distributed Tensor-Parallel (`Exo` / multi-GPU):**
   - Because `libnanobranch` Tier-0a/0b/1 are **100% integer-deterministic** functions of committed token IDs, run one identical `nb_ctx_t` on every TP rank with **zero extra all-gather/broadcast collectives** and zero draft-model sharding. Keep floating-point Tier-2 disabled (`cpu-only`) in multi-node TP so ranks never diverge.

---

## Step 5 — The 7 Classic Footguns (Quick Debugging Checklist)

1. **Double-appending `t_0`:** Passing `extra_tok = t_0` to `nb_ctx_predict` *and* also calling `nb_ctx_append_tokens(ctx, &t_0, 1, 1)` beforehand shifts history by a duplicate token and ruins acceptance. Follow Pattern A or Pattern B strictly.
2. **Committing rejected drafts:** Only call `nb_ctx_append_tokens()` on `burst[0..accepted]` (verified accepted tokens). Feeding rejected drafts poisons BTB, TAGE, and the 16-bit structural FSM.
3. **Skipping `nb_bpdag_verify_vocab()`:** Silently drafting against a shifted special-token ID (common across GGUF conversions) collapses acceptance or emits garbage. Always verify `16/16` sentinels and fail safe to serial.
4. **GPU sync stalls on prose misses:** Calling device-to-host sync every step to read `t_0` before checking `nb_ctx_has_momentum()` breaks CPU/GPU double-buffering and regresses novel prose by several percent.
5. **Forgetting recurrent-state rollback on hybrid models:** Rolling back only KV positions on `GDN`/`KDA`/`Mamba`/`GDP` layers leaves corrupted hidden state from rejected tokens — always snapshot+replay or use a ring buffer (`need_n_rs_seq()`).
6. **Copy-on-Write KV buffer duplication:** On functional array frameworks (MLX/JAX), retaining a second live reference to a lane's KV cache during verification triggers a full buffer copy on the next append. Commit/clear transaction references immediately.
7. **Applying `top_k`/`top_p` *after* rejection sampling:** Exact point-mass rejection requires `P(d)` from the **final truncated** distribution after `temperature`, `top_k`, and `top_p`. Filtering afterward biases the output distribution.

---

## Step 6 — Mandatory Verification Gates Before Shipping

Before enabling NanoBranch by default in any engine, pass all five checks:

1. **Sentinel check:** `nb_bpdag_verify_vocab()` returns `1` on the target tokenizer and `0` on a mismatched tokenizer.
2. **Greedy parity (`temp = 0`):** `100%` SHA-256 token-for-token equality vs. serial decode across structured JSON, code, math/reasoning, and multi-turn prose prompts (including EOS/stop-token boundaries).
3. **Sampled distribution check (`temp > 0`):** Over `50,000` draws comparing `verify_burst_exact` against direct sampling from `truncated_probs` (e.g. `temp=1.0, top_p=0.95, top_k=20`), max TV/bin error `< 0.005`.
4. **Zero prose regression:** High-entropy novel prose stays within noise (`>= 0.995x` serial tok/s) with cooldown + `nb_ctx_has_momentum` enabled.
5. **Structured speedup & thread safety:** Measurable positive speedup on structured JSON/code/in-context editing (ABBA-timed against serial, plus against `ngram-mod` if your engine has one), and clean concurrent execution under ThreadSanitizer/Helgrind with 1 shared `nb_bpdag_t` + N per-lane `nb_ctx_t` instances.

---

## Tier-2 Neural Micro-Adapter & Multi-Lane Asymmetric ROB (`R <= 32`)

For teams wiring NanoBranch's optional **Tier-2 neural residual drafter** or scaling **multi-lane single-pass verification past `R = 16`**, this repo ships complete, standalone, runnable reference modules and examples (zero dependency on `snowbot-server`):

| Component | Path | What It Shows |
|---|---|---|
| **Standalone Tier-2 Stack** | [`python/nanobranch/tier2/`](../python/nanobranch/tier2/__init__.py) | Zero-PyTorch `AccelerateCPUBackbone` (pure NumPy/BLAS 4-block dilated causal Conv1d), optional thread-safe `MLXGPUBackbone` (main-thread-only Metal + CPU mirror for background threads), L2-anchored 79 KiB `InstantPrimitiveHead`, and `DualTimescaleTier2Adapter` (strict `>= 12`-primitive causal maturity queue + Plane-1 `MinimizedBPEDAWG` decode + FTQ + live `switch_backbone()`). |
| **Multi-Lane Asymmetric ROB** | [`python/nanobranch/rob.py`](../python/nanobranch/rob.py) | `MultiLaneIssueProfile` (`1..64` lanes, `R_total <= 128`, calibrated AC-Power M5 Max `robwide + robnax` presets for `Qwen3.8` & `Qwen4-35B` + `for_m5_ultra_robnax()` + `for_linear_cost()`), `LaneROBState`, and `MultiLaneROBScheduler` (mixed greedy + exact point-mass rejection, enforcing `commit_fn(keeps)` BEFORE `observe_retired()`). |
| **Tier-2 + ROB Example** | [`examples/tier2_rob_example.py`](../examples/tier2_rob_example.py) | Runnable `--demo` (and `--backend mlx`) wiring Plane-1 DAWG + `DualTimescaleTier2Adapter` + greedy & exact sampled point-mass rejection + live backbone unload. |
| **12-Lane + NAX `0SRAM-B` Example** | [`examples/multilane_nax_rob_example.py`](../examples/multilane_nax_rob_example.py) | `--demo`: 12-lane mixed greedy/sampled asymmetric ROB with hybrid KV + recurrent rollback parity. `--bench-mlx`: standalone `< 100`-line Metal 4 / M5 NAX **`0SRAM-B`** `Q8 gs=64` single-pass `R <= 32` kernel (zero TG SRAM, zero barriers) eliminating both the `R = 11 -> 12` scalar register cliff and the `R = 16 -> 17` two-pass split. |

```bash
# Zero-download walkthroughs
python examples/tier2_rob_example.py --demo
python examples/multilane_nax_rob_example.py --demo

# Apple Silicon Metal 4 / M5 NAX R <= 32 reference kernel
python examples/multilane_nax_rob_example.py --bench-mlx
```

**Why asymmetric ROB + single-pass `R <= 32` matters at high lane counts:** On independent M5 Ultra multi-lane benchmarks (`docs/independent_tests/`), fixed-width drafters waste batch rows on uncertain prose streams and hit a sharp two-pass wall at `R = 16 -> 17`. Sharing spare rows asymmetrically (`MultiLaneIssueProfile.choose_multi_lane_w`) keeps high-entropy lanes at `W = 0` while giving structured/code lanes the cheap extra rows, and a single-pass `0SRAM-B` NAX verifier keeps `R = 12..32` in one weight pass (`1.50x–1.94x` faster at `R = 32` on M5 Max AC Power, `583.5 tok/s` `12L json` & `466.1 tok/s` `12L mixed` on `Qwen4-35B-A3B-Q8`, `0%` prose regression).

---

## See Also

- [`README.md`](../README.md) — Overview, verified M5 Max results, and build quick start
- [`docs/MODEL_PACKS.md`](MODEL_PACKS.md) — Exact tokenizer hashes, DAWG/NBD1 stats, and rebuild commands for all 6 packs
- [`docs/ARCHITECTURE_AND_INTEGRATION_PLAN.md`](ARCHITECTURE_AND_INTEGRATION_PLAN.md) — Repo layout, `NBD1` format rationale, and verified upstream hook line numbers
- [`docs/zenodo/NANOBRANCH_DEFENSIVE_PUBLICATION.md`](zenodo/NANOBRANCH_DEFENSIVE_PUBLICATION.md) — Complete binary struct layouts and formal algorithms
