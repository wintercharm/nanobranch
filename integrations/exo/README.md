# `exo` / `mlx-lm` Integration (Zero-Collective Lockstep TP Drafting)

Because `NanoBranch` Tier-0a BTB + Tier-0b BP-DAG + Tier-1 TAGE are **100% integer-deterministic** functions of committed token IDs, every Tensor-Parallel rank in an `exo` cluster proposes the exact same burst `[d_1..d_W]` in lockstep with **zero extra Thunderbolt 5 / RDMA all-gather collectives** and zero draft-model sharding.

```python
from nanobranch.adapters.exo import ExoLockstepNanoBranch

nb = ExoLockstepNanoBranch(
    "~/.cache/nanobranch/packs/nanobranch-mistral5.nbdag",
    rank=tp_rank,
    world_size=tp_size,
)
```

*(Keep Tier-2 disabled (`cpu-only` integer core) in multi-node TP so cross-rank floating-point rounding never diverges proposals.)*
