# `llama.cpp` Integration (`-DLLAMA_NANOBRANCH=ON`)

Zero-Python, zero-VRAM integration for **`ggml-org/llama.cpp`** across Metal, CUDA, Vulkan, ROCm, and CPU.

## Build

```bash
cd /path/to/llama.cpp
git apply /path/to/nanobranch/integrations/llama.cpp/llama_cpp_nanobranch.patch
cmake -B build \
  -DLLAMA_NANOBRANCH=ON \
  -DNANOBRANCH_DIR=/path/to/nanobranch
cmake --build build --config Release -j
```

*(Hybrid GDN/KDA models — Qwen3.8, Qwen4, GLM-5.3, Kimi K3.1, Ling 3.3 — automatically allocate `llama_memory_recurrent` rollback checkpoints via `need_n_rs_seq()`.)*

## Usage Across All 6 Model Families

```bash
# Qwen3.8-Flash-Next / Qwen4 (chained with ngram-mod for long prompt copies)
./build/bin/llama-server -m Qwen3.8-Flash-Next-Q5.gguf \
  --spec-type nanobranch,ngram-mod \
  --spec-nanobranch-path ~/.cache/nanobranch/packs/nanobranch-qwen38-qwen4.nbdag \
  --spec-nanobranch-max-w 8

# GLM-5.3-Flash (hybrid KDA + DSA; chain ahead of native MTP or standalone)
./build/bin/llama-server -m GLM-5.3-Flash.gguf \
  --spec-type nanobranch,ngram-mod \
  --spec-nanobranch-path ~/.cache/nanobranch/packs/nanobranch-glm53-flash.nbdag \
  --spec-nanobranch-max-w 6

# DeepSeek-V4.1-Flash-1214 (MTP-stripped GGUF or chained with draft-mtp)
./build/bin/llama-server -m DeepSeek-V4.1-Flash-1214.gguf \
  --spec-type nanobranch,ngram-mod \
  --spec-nanobranch-path ~/.cache/nanobranch/packs/nanobranch-deepseek-v4.1-flash-1214.nbdag

# Mistral 5 Nano / Mistral 5 Flash (identical Tekken v15 dictionary)
./build/bin/llama-server -m NemoChonk-Nano-95B-A7B.gguf \
  --spec-type nanobranch,ngram-mod \
  --spec-nanobranch-path ~/.cache/nanobranch/packs/nanobranch-mistral5.nbdag

# Kimi K3.1 Pro / Kimi K3 (identical tiktoken.model; zero native MTP)
./build/bin/llama-server -m Kimi-K3.1-Pro.gguf \
  --spec-type nanobranch,ngram-mod \
  --spec-nanobranch-path ~/.cache/nanobranch/packs/nanobranch-kimi-k3.1.nbdag \
  --spec-nanobranch-max-w 6

# Ling 3.3 Flash (hybrid 63 KDA + 9 CSA; zero native MTP)
./build/bin/llama-server -m Ling-3.3-flash.gguf \
  --spec-type nanobranch,ngram-mod \
  --spec-nanobranch-path ~/.cache/nanobranch/packs/nanobranch-ling-3.3-flash.nbdag \
  --spec-nanobranch-max-w 6
```

## Head-to-Head ABBA Protocol (vs. `ngram-mod`)
Compare four arms identically: (1) `--spec-type none`, (2) `--spec-type ngram-mod`, (3) `--spec-type nanobranch`, (4) `--spec-type nanobranch,ngram-mod`, across cold-start coding/JSON/reasoning prompts (where `ngram-mod` starts near 0% hit rate) and iterative editing prompts.
