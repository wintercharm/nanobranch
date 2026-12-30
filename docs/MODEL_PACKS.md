# NanoBranch Model Packs (`NBD1` v2 + Plane-1 DAWG)

All four model packs below were compiled on CPU with **zero private/local conversation data** from our reproducible 12-theme public corpus (`tools/fetch_public_corpus.py`, `3,880,473` chars: CPython stdlib PSF, public MIT/Apache-2.0 OSS files, public-domain Project Gutenberg, Wikipedia CC-BY-SA extracts, and deterministic procedural JSON/SQL/LaTeX/table/reasoning generators).

---

## Verified Tokenizer Equivalence

Before compiling, we verified exact byte-for-byte tokenizer equivalence for shared model pairs:

| Pack Slug | Models Covered | Format | Verified Equivalence Proof |
|---|---|---|---|
| **`qwen38-qwen4`** | `Qwen3.8-Flash-Next`, `Qwen4-35B-A3B` | HF `tokenizer.json` (GPT-2 ByteLevel) | **`0` raw-byte diffs** across all `248,044` base tokens and **identical `33` added specials** (`sha256: 06b95093…`) |
| **`glm53-flash`** | `zai-org/GLM-5.3-Flash` | HF `tokenizer.json` (GPT-2 ByteLevel) | Exact HF LFS `sha256: 19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d` (`20.2 MB`) |
| **`deepseek-v4.1-flash-1214`** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (and `1017`) | HF `tokenizer.json` (GPT-2 ByteLevel) | Exact git blob SHA-1 `6a15814dd25c934028034531da744c689f87ff21` (`128,000` base + `1,283` specials; `sha256: c90dfa01…`) |
| **`mistral5`** | `NemoChonk-Nano-95B-A7B-Preview` & `NemoChonk-Flash-422B-A24B-Preview` | Mistral **Tekken v15** (`tekken.json`, `+1000` ID offset) | Exact HF LFS `sha256: 27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c` (`33.5 MB`, identical across Nano & Flash!) |

---

## Compiled Pack Metrics (`~/.cache/nanobranch/packs/`)

All packs enforce **`0 / all` 12-gram overlap** against the `120` held-out calibration/evaluation episodes and pass **`16/16` `NBD1` sentinel verification** (plus reject mismatched tokenizers, verified in `tests/test_compiled_packs.py`).

| Pack Slug | Vocab (`base` / `special`) | Think IDs | Plane-1 DAWG (Compression · Size · Bijection) | Plane-2 `.nbdag` (`NBD1` v2) | Train Tok | Held-Out `s1_prec` / `acc/hit` / `acc/100` | Lookup `p50` / `p95` |
|---|---|---|---|---|---:|---|---:|
| **`qwen38-qwen4`** | `248,320` (`248,044` / `33`) | `248068, 248069` | `591,554 → 137,729` (`4.30×` · `4.41 MiB` · `5063/5063`) | **`7.93 MiB`** (`3,440` portals · `8,931` nodes · `888` shared · `41` piped) | `520,044` | **`76.5%`** · `1.23` · `5.87` (`hit 4.79%`) | `3.54 / 4.42 µs` |
| **`glm53-flash`** | `154,856` (`154,820` / `36`) | `154841, 154842` | `344,491 → 75,209` (`4.58×` · `2.58 MiB` · `5161/5161`) | **`6.46 MiB`** (`2,167` portals · `6,141` nodes · `489` shared · `11` piped) | `494,441` | **`89.3%`** · `1.50` · `3.77` (`hit 2.51%`) | `3.46 / 4.12 µs` |
| **`deepseek-v4.1-flash-1214`** | `129,283` (`127,997` / `1,283`) | `128821, 128822` | `274,130 → 62,729` (`4.37×` · `2.16 MiB` · `5120/5120`) | **`6.12 MiB`** (`3,470` portals · `9,424` nodes · `846` shared · `14` piped) | `520,262` | **`90.3%`** · `1.62` · `4.17` (`hit 2.57%`) | `4.04 / 4.58 µs` |
| **`mistral5`** | `262,144` (`261,144` / `1,000`) | `34, 35` | `630,365 → 172,516` (`3.65×` · `5.00 MiB` · `5022/5022`) | **`8.12 MiB`** (`2,951` portals · `8,009` nodes · `720` shared · `18` piped) | `502,077` | **`91.5%`** · `1.67` · `4.21` (`hit 2.53%`) | `3.67 / 4.38 µs` |

### Portal Breakdown (Held-Out `0.000%`-Overlap Fold, Post-Prune)

- **`qwen38-qwen4`:** `P_LEX3` `81.5%` (`1,474` hits, `1.02` acc) · `P_HYB_MID` `71.2%` (`153` hits, `1.39` acc) · `P_LEX2` `73.1%` (`1,246` hits, `1.48` acc) · `P_HYB_LEFT` `38.7%` (`62` hits)
- **`glm53-flash`:** `P_HYB_MID` **`97.9%`** (`875` hits, `1.77` acc) · `P_LEX2` `87.4%` (`366` hits, `1.29` acc) · `P_LEX3` `57.7%` (`220` hits, `0.75` acc)
- **`deepseek-v4.1-flash-1214`:** `P_HYB_MID` **`97.1%`** (`765` hits, `1.76` acc) · `P_LEX2` `89.2%` (`435` hits, `1.52` acc) · `P_LEX3` `74.4%` (`297` hits, `1.41` acc)
- **`mistral5`:** `P_HYB_MID` **`98.0%`** (`856` hits, `1.81` acc) · `P_LEX2` `89.1%` (`384` hits, `1.57` acc) · `P_LEX3` `70.6%` (`214` hits, `1.29` acc)

---

## Rebuilding & Scaling Up Corpus Size

```bash
python3 tools/fetch_public_corpus.py
python3 tools/compile_nbdag.py --models qwen38-qwen4 glm53-flash deepseek-v4.1-flash-1214 mistral5
```

> **Note:** These initial `v0.1.0` public packs use a compact `~500K`-token/model clean corpus to prove cross-tokenizer compilation, `NBD1` sentinel safety, and `~3.5–4.0 µs` C lookup speed across all 4 engines. Note that `CODE_C_SYS` had high variance on the 14-file sample (correctly pruned automatically by Pass-3 calibration when `emp < 0.52`). Scaling the public corpus to `15–25M` tokens (adding larger MIT/Apache-2.0 C/C++/Rust/Python/TS repos and Wikipedia dumps without rate-limiting) is expected to lift raw hit rates substantially before uploading packs to Hugging Face.
