# `mlx-vlm` Integration (`draft_kind="nanobranch"`)

Uses `Blaizzy/mlx-vlm`'s existing `verify_forward()` + `SpeculativeCacheTransaction` hooks with greedy and exact point-mass rejection sampling.

```bash
pip install -e /path/to/nanobranch[hf,mlx]
```

```python
from nanobranch.adapters.mlx_vlm import load_nanobranch_drafter

drafter, draft_kind = load_nanobranch_drafter(
    "~/.cache/nanobranch/packs/nanobranch-qwen38-qwen4.nbdag"
)
```

Supported packs: `qwen38-qwen4`, `glm53-flash`, `deepseek-v4.1-flash-1214`, `mistral5` (Nano & Flash), `kimi-k3.1` (Pro & K3), `ling-3.3-flash`.
*(For hybrid GDN/KDA models in SnowBot's fork, SnowBot continues using its fused `robwide` + `_GDN_SEQ` single-pass ROB verifier backed by the same `libnanobranch` + `NBD1` format.)*
