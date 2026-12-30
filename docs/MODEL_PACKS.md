# NanoBranch Model Packs (`NBD1` v2 + Plane-1 DAWG)

All six open-source model packs below were compiled on CPU with **zero private/local conversation data** from our reproducible 12-theme real public corpus (**v3**, `tools/fetch_public_corpus.py`, **`111,431,689` chars** across `34,945` documents, **zero synthetic toy templates**):

- **Code & Technical Docs (Domains 0, 1, 2, 7):** CPython stdlib (PSF) + **27 permissive OSS GitHub codeload tarballs** (MIT / Apache-2.0 / BSD-3: `flask`, `requests`, `fastapi`, `pydantic`, `pytest`, `httpx`, `rich`, `mlx-examples`, `nanoGPT`, `minbpe`, `tinygrad`, `llama.cpp`, `mlx`, `TensorFold`, `libuv`, `ripgrep`, `tokio`, `vite`, `preact`, `svelte`, `hono`, `zod`, `sqlfluff`, `OpenAPI-Specification`, `KaTeX`, `mlx-vlm`, `mlx-lm`).
- **SQL, JSON/Tool-Calling, Math/LaTeX, Finance & Reasoning (Domains 3, 4, 5, 6, 8, 9):** **7 ungated Apache-2.0 / MIT Hugging Face datasets**:
  - `simplescaling/s1K-1.1` (MIT) — DeepSeek & Gemini reasoning traces + LaTeX math
  - `bespokelabs/Bespoke-Stratos-17k` (Apache-2.0) — long CoT traces, LaTeX math, tabular & expository prose
  - `interstellarninja/hermes_reasoning_tool_use` (Apache-2.0) — reasoning + `<tool_call>` traces & schemas
  - `NousResearch/hermes-function-calling-v1` (Apache-2.0) — single/multi-turn function calling & JSON mode
  - `AI-MO/NuminaMath-CoT` (Apache-2.0, shard 0) — competition LaTeX math proofs
  - `gretelai/synthetic_text_to_sql` (Apache-2.0) — SQL schemas, queries & explanations
  - `gbharti/finance-alpaca` (MIT) — financial/quantitative QA (plus real Markdown benchmark tables from all 27 OSS repos)
- **Prose & Multilingual (Domains 9, 10, 11):** Public-domain Project Gutenberg classics (normalized CRLF, paragraph-split into 16 KB docs covering EN/FR/DE/ES/IT/PT/ZH) + polite throttled Wikipedia CC-BY-SA extracts.

After strict disjoint train/held-out splitting (trailing ~12% of docs per domain) and deduplicating every 12-gram overlap against **all** validation docs (`0 / all` leakage verified), each model retains **`29.2–30.4M` unique real tokens** (`24.9–25.8M` train + `4.3–4.6M` held-out; `288` capped evaluation episodes spanning all 12 domains).

---

## Verified Tokenizer Equivalence

Before compiling, we verified exact byte-for-byte tokenizer equivalence for shared model pairs:

| Pack Slug | Models Covered | Format | Verified Equivalence Proof |
|---|---|---|---|
| **`qwen38-qwen4`** | `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` | HF `tokenizer.json` (GPT-2 ByteLevel) | **`0` raw-byte diffs** across all `248,044` base tokens and **identical `33` added specials** (`sha256: 06b95093…`) |
| **`glm53-flash`** | `zai-org/GLM-5.3-Flash` | HF `tokenizer.json` (GPT-2 ByteLevel) | Exact HF LFS `sha256: 19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d` (`20.2 MB`) |
| **`deepseek-v4.1-flash-1214`** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (and `1017`) | HF `tokenizer.json` (GPT-2 ByteLevel) | Exact git blob SHA-1 `6a15814dd25c934028034531da744c689f87ff21` (`127,997` base + `1,283` specials; `sha256: c90dfa01…`) |
| **`mistral5`** | **Mistral 5 Nano** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) & **Mistral 5 Flash** (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) | Mistral **Tekken v15** (`tekken.json`, `+1000` ID offset) | Exact HF LFS `sha256: 27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c` (`33.5 MB`, identical across Nano & Flash!) |
| **`kimi-k3.1`** | **Kimi K3.1 Pro** (`moonshotai/Kimi-K3.1-Pro`) & **Kimi K3** (`moonshotai/Kimi-K3`) | **`tiktoken.model`** + XTML tags | Exact HF LFS `sha256: b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103` (`2.80 MiB`, identical `tiktoken.model` + 16 named specials across K3.1 Pro & K3!) |
| **`ling-3.3-flash`** | **Ling 3.3 Flash** (`inclusionAI/Ling-3.3-flash`) | HF `tokenizer.json` (GPT-2 ByteLevel) | Exact `sha256: e4089d45b9ad65634649f4d15733bd7c50cff78b8e2b42dbc150f2d60bebe050` / git blob SHA-1 `22f1a611e80b48a604e489775be6dbedd7cfde60` (`7.67 MiB`) |

---

## Compiled Pack Metrics (`~/.cache/nanobranch/packs/`, v3 Real Public Corpus)

All packs enforce **`0 / all` 12-gram overlap** against the full held-out split (`4.3–4.6M` tokens/model) and pass **`16/16` `NBD1` sentinel verification** (plus reject mismatched tokenizers, verified in `tests/test_compiled_packs.py`).

| Pack Slug | Vocab (`base` / `special`) | Think IDs | Plane-1 DAWG (Compression · Size · Bijection) | Plane-2 `.nbdag` (`NBD1` v2) | Train / Held-Out Tok | Held-Out `hit` · `s1_prec` · `acc/hit` · `acc/100` (`wake_prec`) | Lookup `p50` / `p95` |
|---|---|---|---|---|---:|---|---:|
| **`qwen38-qwen4`** | `248,320` (`248,044` / `33`) | `248068, 248069` | `591,554 → 137,729` (`4.30×` · `4.41 MiB` · `5063/5063`) | **`12.61 MiB`** (`116,987` portals · `3,575` ovf · `298,689` nodes · `27,363` shared · `3,723` piped) | `25,117,964` / `4,504,427` | `6.12%` · **`69.2%`** · `1.08` · `6.63` (**`90.3%`**) | `2.38 / 2.71 µs` |
| **`glm53-flash`** | `154,856` (`154,820` / `36`) | `154841, 154842` | `344,491 → 75,209` (`4.58×` · `2.58 MiB` · `5161/5161`) | **`11.34 MiB`** (`124,032` portals · `4,582` ovf · `312,400` nodes · `29,876` shared · `3,077` piped) | `25,126,061` / `4,293,941` | `5.63%` · `66.9%` · `1.03` · `5.81` (`86.1%`) | `2.54 / 3.17 µs` |
| **`deepseek-v4.1-flash-1214`** | `129,283` (`127,997` / `1,283`) | `128821, 128822` | `274,130 → 62,729` (`4.37×` · `2.16 MiB` · `5120/5120`) | **`11.42 MiB`** (`131,168` portals · `5,809` ovf · `342,094` nodes · `32,174` shared · `3,293` piped) | `25,144,238` / `4,396,929` | `5.92%` · `68.1%` · `1.05` · `6.22` (`86.6%`) | `2.46 / 3.00 µs` |
| **`mistral5`** | `262,144` (`261,144` / `1,000`) | `34, 35` | `630,365 → 172,516` (`3.65×` · `5.00 MiB` · `5022/5022`) | **`12.94 MiB`** (`123,141` portals · `4,445` ovf · `310,318` nodes · `29,431` shared · `3,002` piped) | `24,914,021` / `4,278,135` | `5.81%` · `68.1%` · `1.06` · `6.16` (`86.8%`) | `2.46 / 4.17 µs` |
| **`kimi-k3.1`** | `163,840` (`163,584` / `256`) | XTML (`-1, -1`) | `383,731 → 80,915` (`4.74×` · `2.80 MiB` · `5112/5112`) | **`11.34 MiB`** (`126,632` portals · `4,932` ovf · `304,485` nodes · `30,520` shared · `2,809` piped) | `25,195,213` / `4,315,396` | `5.81%` · `66.2%` · `1.01` · `5.89` (`87.2%`) | `2.50 / 3.00 µs` |
| **`ling-3.3-flash`** | `157,184` (`156,891` / `288`) | `156903, 156904` | `346,173 → 74,235` (`4.66×` · `2.62 MiB` · `5061/5061`) | **`11.36 MiB`** (`128,152` portals · `5,275` ovf · `306,010` nodes · `30,317` shared · `4,210` piped) | `25,799,547` / `4,611,715` | **`7.25%`** · **`71.7%`** · **`1.10`** · **`8.01`** (**`91.4%`**) | `2.38 / 4.12 µs` |

### Portal Breakdown (Held-Out `0.000%`-Overlap Fold, Post-Prune)

- **`qwen38-qwen4`:** `P_LEX3` `70.6%` (`8,084` hits, `1.13` acc) · `P_HYB_MID` `72.7%` (`593` hits, `1.09` acc) · `P_HYB_LEFT` `66.4%` (`1,667` hits, `0.97` acc) · `P_LEX2` `65.0%` (`2,088` hits, `0.99` acc)
- **`glm53-flash`:** `P_LEX3` `67.7%` (`6,832` hits, `1.10` acc) · `P_HYB_MID` `50.2%` (`814` hits, `0.75` acc) · `P_HYB_LEFT` `61.7%` (`1,092` hits, `0.93` acc) · `P_LEX2` `72.6%` (`2,473` hits, `0.99` acc)
- **`deepseek-v4.1-flash-1214`:** `P_LEX3` `67.8%` (`7,444` hits, `1.11` acc) · `P_HYB_MID` `53.3%` (`527` hits, `0.81` acc) · `P_HYB_LEFT` `68.2%` (`1,367` hits, `0.92` acc) · `P_LEX2` `71.9%` (`2,560` hits, `0.99` acc)
- **`mistral5`:** `P_LEX3` `68.1%` (`7,334` hits, `1.13` acc) · `P_HYB_MID` `55.1%` (`508` hits, `0.79` acc) · `P_HYB_LEFT` `58.5%` (`1,135` hits, `0.82` acc) · `P_LEX2` `74.4%` (`2,656` hits, `1.01` acc)
- **`kimi-k3.1`:** `P_LEX3` `65.7%` (`7,088` hits, `1.06` acc) · `P_HYB_MID` `53.4%` (`816` hits, `0.75` acc) · `P_HYB_LEFT` `64.5%` (`1,243` hits, `0.93` acc) · `P_LEX2` `72.7%` (`2,440` hits, `1.00` acc)
- **`ling-3.3-flash`:** `P_LEX3` `73.4%` (`8,042` hits, `1.19` acc) · `P_HYB_MID` `68.8%` (`1,122` hits, `0.99` acc) · `P_HYB_LEFT` `66.0%` (`2,984` hits, `0.92` acc) · `P_LEX2` `74.1%` (`2,640` hits, `1.08` acc)

> **Why real HF datasets matter (`v2` procedural → `v3` real HF+OSS):** Earlier `v2` packs looked higher on their *own* held-out fold (`11–19` acc/100) only because synthetic procedural templates repeated boilerplate (which also caused `72–79K` train chunks to be dropped by 12-gram leak filtering). Switching to real Apache-2.0/MIT HF datasets dropped leak rejections by `~10×` (`6.1–10.6K` vs `72–79K`), retained `~29.5M` real unique tokens/model, doubled piped junctions (`1.8–2.0K → 3.0–3.7K`), and produced massive real-world LLM generalization gains below.

---

## Real-World Qwen3.8 Head-to-Head Evaluation (`libnanobranch` CPU Simulation, 1-Lane ROB)

Comparing the open-source **`PUBLIC_v2`** (procedural filler), open-source **`PUBLIC_v3`** (100% real HF+OSS, zero private data), and a private in-house baseline trained on internal Qwen3.8 traces (`INTERNAL_v1`, `8.77 MiB`):

| Evaluation Suite | Pack | BP-DAG `hit` | `s1_prec` | `acc/100` | `wake_prec` | Full-Stack `tok/step` (`sim_speedup`) |
|---|---|---:|---:|---:|---:|---:|
| **Real Qwen3.8 Disjoint Generations** (`4.7K` tok)* | `NO-DAG` | — | — | — | — | `1.207` (`1.1579×`) |
| | `PUBLIC_v2` (procedural) | `5.77%` | `49.8%` | `4.38` | `50.0%` | `1.233` (`1.1682×`) |
| | **`PUBLIC_v3` (real HF+OSS)** | `6.21%` | **`61.8%`** | **`6.03`** | **`79.1%`** | **`1.252` (`1.1900×`)** |
| | `INTERNAL_v1` (baseline)* | `6.42%` | `67.8%` | `9.43` | `83.7%` | `1.259` (`1.1937×`) |
| **Double-Blind Fresh Code/Docs/LaTeX/JSON** (`99.2K` tok, unseen by all) | `NO-DAG` | — | — | — | — | `1.287` (`1.2165×`) |
| | `INTERNAL_v1` | `4.24%` | `59.8%` | `4.22` | `69.6%` | `1.310` (`1.2294×`) |
| | `PUBLIC_v2` (procedural) | `5.03%` | `58.9%` | `4.82` | `81.0%` | `1.313` (`1.2327×`) |
| | **`PUBLIC_v3` (real HF+OSS)** | **`5.87%`** | **`64.3%`** | **`6.17`** | **`83.5%`** | **`1.324` (`1.2411×`)** |
| **5-Domain Mixed Streams** (`41.0K` tok: Metal/C, Py, Math, JSON, Prose) | `NO-DAG` | — | — | — | — | `1.264` (`1.1963×`) |
| | `INTERNAL_v1` | `5.32%` | `61.9%` | `5.23` | `68.1%` | `1.297` (`1.2162×`) |
| | `PUBLIC_v2` (procedural) | `5.31%` | `59.6%` | `5.23` | `90.0%` | `1.301` (`1.2223×`) |
| | **`PUBLIC_v3` (real HF+OSS)** | **`6.36%`** | **`62.4%`** | **`6.60`** | `87.2%` | **`1.312` (`1.2300×`)** |
| **Public v3 12-Domain Held-Out** (`53.4K` tok) | `NO-DAG` | — | — | — | — | `1.192` (`1.1475×`) |
| | `INTERNAL_v1` | `3.24%` | `54.6%` | `2.65` | `60.2%` | `1.204` (`1.1526×`) |
| | **`PUBLIC_v3` (real HF+OSS)** | **`6.41%`** | **`67.5%`** | **`6.84`** | **`89.1%`** | **`1.237` (`1.1799×`)** |

*(\*`INTERNAL_v1` used the real Qwen3.8 validation split in its Pass-3 calibration fold, whereas `PUBLIC_v3` is strictly blind to it and still jumped `+38%` `acc/100` and `+29.1 pp` `wake_prec` over `PUBLIC_v2`.)*

---

## Rebuilding

```bash
python3 tools/fetch_public_corpus.py --target-chars 114000000 --workers 6
python3 tools/compile_nbdag.py --workers 2 --models qwen38-qwen4 glm53-flash deepseek-v4.1-flash-1214 mistral5 kimi-k3.1 ling-3.3-flash
```
