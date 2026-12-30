# NanoBranch Model Packs (`NBD1` v2 + Plane-1 DAWG)

All four model packs below were compiled on CPU with **zero private/local conversation data** from our reproducible 12-theme public corpus (`tools/fetch_public_corpus.py`, **`102,995,326` chars** across `97,727` documents: CPython stdlib PSF, 23 public MIT/Apache-2.0/BSD-3 OSS GitHub codeload tarballs, public-domain Project Gutenberg texts split cleanly at paragraph boundaries, polite Wikipedia CC-BY-SA extracts, and diverse multi-archetype procedural JSON/SQL/Ops/LaTeX/table/reasoning generators).

After strict disjoint train/held-out splitting (trailing ~12% of docs per domain) and deduplicating every 12-gram overlap against **all** validation docs (`0 / all` leakage verified), each model retains **`21.1–22.6M` unique post-filter tokens** (`17.7–18.9M` train + `3.4–3.7M` held-out; `288` capped evaluation episodes spanning all 12 domains).

---

## Verified Tokenizer Equivalence

Before compiling, we verified exact byte-for-byte tokenizer equivalence for shared model pairs:

| Pack Slug | Models Covered | Format | Verified Equivalence Proof |
|---|---|---|---|
| **`qwen38-qwen4`** | `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` | HF `tokenizer.json` (GPT-2 ByteLevel) | **`0` raw-byte diffs** across all `248,044` base tokens and **identical `33` added specials** (`sha256: 06b95093…`) |
| **`glm53-flash`** | `zai-org/GLM-5.3-Flash` | HF `tokenizer.json` (GPT-2 ByteLevel) | Exact HF LFS `sha256: 19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d` (`20.2 MB`) |
| **`deepseek-v4.1-flash-1214`** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (and `1017`) | HF `tokenizer.json` (GPT-2 ByteLevel) | Exact git blob SHA-1 `6a15814dd25c934028034531da744c689f87ff21` (`127,997` base + `1,283` specials; `sha256: c90dfa01…`) |
| **`mistral5`** | `NemoChonk-Nano-95B-A7B-Preview` & `NemoChonk-Flash-422B-A24B-Preview` | Mistral **Tekken v15** (`tekken.json`, `+1000` ID offset) | Exact HF LFS `sha256: 27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c` (`33.5 MB`, identical across Nano & Flash!) |

---

## Compiled Pack Metrics (`~/.cache/nanobranch/packs/`, Scaled Public Corpus)

All packs enforce **`0 / all` 12-gram overlap** against the full held-out split (`3.4–3.7M` tokens/model) and pass **`16/16` `NBD1` sentinel verification** (plus reject mismatched tokenizers, verified in `tests/test_compiled_packs.py`).

| Pack Slug | Vocab (`base` / `special`) | Think IDs | Plane-1 DAWG (Compression · Size · Bijection) | Plane-2 `.nbdag` (`NBD1` v2) | Train / Held-Out Tok | Held-Out `hit` · `s1_prec` · `acc/hit` · `acc/100` (`wake_prec`) | Lookup `p50` / `p95` |
|---|---|---|---|---|---:|---|---:|
| **`qwen38-qwen4`** | `248,320` (`248,044` / `33`) | `248068, 248069` | `591,554 → 137,729` (`4.30×` · `4.41 MiB` · `5063/5063`) | **`11.61 MiB`** (`86,818` portals · `994` ovf · `242,434` nodes · `22,115` shared · `1,785` piped) | `18,854,692` / `3,706,577` | `6.18%` · `67.1%` · `1.83` · **`11.30`** (`89.5%`) | `2.50 / 3.88 µs` |
| **`glm53-flash`** | `154,856` (`154,820` / `36`) | `154841, 154842` | `344,491 → 75,209` (`4.58×` · `2.58 MiB` · `5161/5161`) | **`11.09 MiB`** (`107,507` portals · `2,457` ovf · `301,145` nodes · `27,176` shared · `1,827` piped) | `17,737,284` / `3,406,895` | `6.75%` · `73.4%` · `1.88` · **`12.70`** (`94.2%`) | `2.50 / 3.00 µs` |
| **`deepseek-v4.1-flash-1214`** | `129,283` (`127,997` / `1,283`) | `128821, 128822` | `274,130 → 62,729` (`4.37×` · `2.16 MiB` · `5120/5120`) | **`10.66 MiB`** (`106,238` portals · `2,372` ovf · `298,185` nodes · `27,001` shared · `2,007` piped) | `17,968,079` / `3,488,256` | `7.75%` · `74.9%` · `2.32` · **`17.97`** (`95.2%`) | `2.38 / 3.04 µs` |
| **`mistral5`** | `262,144` (`261,144` / `1,000`) | `34, 35` | `630,365 → 172,516` (`3.65×` · `5.00 MiB` · `5022/5022`) | **`12.79 MiB`** (`111,956` portals · `2,941` ovf · `304,479` nodes · `29,100` shared · `2,041` piped) | `17,814,356` / `3,368,265` | `8.34%` · `74.4%` · `2.33` · **`19.43`** (`95.7%`) | `2.50 / 4.75 µs` |

### Scaling Uplift (`~500K`-Token Pilot → `~21–22.6M`-Token Public Corpus)

| Pack Slug | Train Tok | Portals Stored | Pack Size | Held-Out `hit` | `acc/hit` | `acc/100 tok` | Lookup `p50` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`qwen38-qwen4`** | `520K → 18.85M` (`36.3×`) | `3,440 → 86,818` (`25.2×`) | `7.93 → 11.61 MiB` | `4.79% → 6.18%` | `1.23 → 1.83` | `5.87 → 11.30` (**`1.93×`**) | `3.54 → 2.50 µs` |
| **`glm53-flash`** | `494K → 17.74M` (`35.9×`) | `2,167 → 107,507` (`49.6×`) | `6.46 → 11.09 MiB` | `2.51% → 6.75%` | `1.50 → 1.88` | `3.77 → 12.70` (**`3.37×`**) | `3.46 → 2.50 µs` |
| **`deepseek-v4.1-flash-1214`** | `520K → 17.97M` (`34.5×`) | `3,470 → 106,238` (`30.6×`) | `6.12 → 10.66 MiB` | `2.57% → 7.75%` | `1.62 → 2.32` | `4.17 → 17.97` (**`4.31×`**) | `4.04 → 2.38 µs` |
| **`mistral5`** | `502K → 17.81M` (`35.5×`) | `2,951 → 111,956` (`37.9×`) | `8.12 → 12.79 MiB` | `2.53% → 8.34%` | `1.67 → 2.33` | `4.21 → 19.43` (**`4.62×`**) | `3.67 → 2.50 µs` |

### Portal Breakdown (Held-Out `0.000%`-Overlap Fold, Post-Prune)

- **`qwen38-qwen4`:** `P_LEX3` `68.1%` (`7,360` hits, `2.16` acc) · `P_HYB_MID` `67.1%` (`519` hits, `0.97` acc) · `P_HYB_LEFT` `71.4%` (`531` hits, `0.99` acc) · `P_LEX2` `61.2%` (`1,600` hits, `0.85` acc)
- **`glm53-flash`:** `P_LEX3` `77.0%` (`8,356` hits, `2.19` acc) · `P_HYB_MID` `77.6%` (`410` hits, `1.01` acc) · `P_HYB_LEFT` `56.5%` (`798` hits, `0.69` acc) · `P_LEX2` `56.8%` (`1,095` hits, `0.76` acc)
- **`deepseek-v4.1-flash-1214`:** `P_LEX3` `79.0%` (`9,544` hits, `2.74` acc) · `P_HYB_MID` `72.2%` (`522` hits, `1.17` acc) · `P_HYB_LEFT` `57.6%` (`816` hits, `0.85` acc) · `P_LEX2` `58.8%` (`1,486` hits, `0.81` acc)
- **`mistral5`:** `P_LEX3` `77.8%` (`10,060` hits, `2.78` acc) · `P_HYB_MID` `56.9%` (`785` hits, `0.79` acc) · `P_HYB_LEFT` `53.2%` (`802` hits, `0.88` acc) · `P_LEX2` `72.0%` (`1,566` hits, `0.97` acc)

> **Leak-filter note:** On procedural structured domains (`MATH_LATEX`, `THINK_REASON`, `QUANT_TABLE`), strict 12-gram overlap filtering against the full validation split drops `72,434–78,887` train chunks whose boilerplate overlaps validation episodes (keeping `0 / all` 12-gram overlap strictly verified). Those domains are still well-represented in evaluation, while OSS code/docs and Project Gutenberg books contribute `~1.7–3.8M` unique tokens per domain.

---

## Rebuilding

```bash
python3 tools/fetch_public_corpus.py --target-chars 103500000 --workers 6
python3 tools/compile_nbdag.py --workers 4 --models qwen38-qwen4 glm53-flash deepseek-v4.1-flash-1214 mistral5
```
