# TensorFold Integration (`-Dnanobranch=true`)

Optional Zig `0.17.1` package mirroring `ashhart/tf-myelin` (`-Dmyelin=true`), defaulting to `false`.

## Wiring in `TensorFold`

1. Add `.nanobranch` as a `.lazy = true` entry in `build.zig.zon`.
2. Copy `nanobranch_opt.zig` into `zig/build/nanobranch_opt.zig` and call `nb_opt.attachToModule(...)` from `build.zig`.
3. Select `tensorfold_nanobranch_drafter.Drafter` when `draft_path` in `include/tensorfold.h` ends with `.nbdag`.
4. Call `drafter.verifyVocab(...)` once at model load; report proposals/accepts via existing `TensorfoldStats.drafts_proposed` and `TensorfoldStats.drafts_accepted`.

## Build Command

```bash
zig build -Dnanobranch=true -Dnanobranch-path=/path/to/nanobranch -Doptimize=ReleaseFast
```

## Pack Mapping (All 6 Model Families)
- Qwen3.8-Flash-Next / Qwen4: `nanobranch-qwen38-qwen4.nbdag`
- GLM-5.3-Flash: `nanobranch-glm53-flash.nbdag`
- DeepSeek-V4.1-Flash-1214: `nanobranch-deepseek-v4.1-flash-1214.nbdag`
- Mistral 5 Nano / Mistral 5 Flash: `nanobranch-mistral5.nbdag`
- Kimi K3.1 Pro / Kimi K3: `nanobranch-kimi-k3.1.nbdag`
- Ling 3.3 Flash: `nanobranch-ling-3.3-flash.nbdag`
