#!/usr/bin/env python3
"""Runnable example: Tier-2 Dual-Timescale NanoBranch + Plane-1 DAWG + Greedy/Sampled ROB.

Demonstrates how to wire NanoBranch's complete Tier-2 stack into any inference engine:
  1. Plane-1 ``MinimizedBPEDAWG`` (100% valid dictionary token IDs, zero OOV hallucinations)
  2. ``AccelerateCPUBackbone`` (default pure NumPy/BLAS) or ``MLXGPUBackbone`` (``--backend mlx``)
  3. 79 KiB ``InstantPrimitiveHead`` with L2-anchored causal RMSProp updates
  4. ``DualTimescaleTier2Adapter`` enforcing >= 12 future primitives before any online update
  5. Exact greedy AND lossless point-mass rejection ROB verification (``verify_burst_exact``)

Usage:
    python examples/tier2_rob_example.py --demo
    python examples/tier2_rob_example.py --demo --backend mlx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from nanobranch import (
    AccelerateCPUBackbone,
    DualTimescaleTier2Adapter,
    InstantPrimitiveHead,
    MLXGPUBackbone,
    MinimizedBPEDAWG,
    TokenizerAdapter,
    verify_burst_exact,
)


def _build_toy_adapter() -> tuple[TokenizerAdapter, MinimizedBPEDAWG, dict[int, list[int]]]:
    """Build a tiny self-contained TokenizerAdapter + Plane-1 DAWG with zero downloads."""
    vocab = {
        "a": 0, "b": 1, "c": 2, "d": 3, "e": 4, " ": 5,
        "def": 6, "return": 7, "json": 8, "status": 9, "true": 10,
        "alpha": 11, "beta": 12, "delta": 13, "omega": 14, "\n": 15,
    }
    base_id_to_bytes = {tid: s.encode("utf-8") for s, tid in vocab.items()}
    id_to_str = {tid: s for s, tid in vocab.items()}
    tok_adapter = TokenizerAdapter(
        source_path=Path("toy_vocab.json"),
        fmt="toy",
        vocab_size=len(vocab),
        base_id_to_bytes=base_id_to_bytes,
        special_id_to_str={15: "\n"},
        id_to_str=id_to_str,
        str_to_id=vocab,
        think_open_id=-1,
        think_close_id=-1,
        backend=None,
        file_sha256="toy-demo",
    )
    dawg = MinimizedBPEDAWG.from_adapter(tok_adapter)
    tok_to_prims = {tid: list(raw) for tid, raw in base_id_to_bytes.items()}
    return tok_adapter, dawg, tok_to_prims


def _mock_target_logits(last_tok: int, vocab_size: int, *, pattern: list[int]) -> np.ndarray:
    """Deterministic toy target model favoring the pattern continuation."""
    logits = np.full(vocab_size, -2.0, dtype=np.float32)
    try:
        idx = pattern.index(last_tok)
        nxt = pattern[(idx + 1) % len(pattern)]
    except ValueError:
        nxt = pattern[0]
    logits[nxt] = 6.0
    logits[(nxt + 1) % vocab_size] = 3.2
    return logits


def main() -> None:
    ap = argparse.ArgumentParser(description="Tier-2 Dual-Timescale NanoBranch + ROB example")
    ap.add_argument("--demo", action="store_true", help="Run zero-download self-contained demo")
    ap.add_argument("--backend", choices=("cpu", "mlx"), default="cpu", help="Tier-2 feature backbone")
    ap.add_argument("--steps", type=int, default=16, help="Number of decode steps to simulate")
    args = ap.parse_args()

    if not args.demo:
        ap.error("Pass --demo to run the self-contained Tier-2 + ROB walkthrough.")

    tok_adapter, dawg, tok_to_prims = _build_toy_adapter()
    backbone = MLXGPUBackbone(seed=7) if args.backend == "mlx" else AccelerateCPUBackbone(seed=7)
    init_w, init_b = backbone.initial_head_weights()
    head = InstantPrimitiveHead(init_w=init_w, init_b=init_b)
    tier2 = DualTimescaleTier2Adapter(
        dawg,
        backbone,
        head,
        token_to_prims_fn=lambda tid: tok_to_prims.get(int(tid), [0]),
    )

    try:
        pattern = [6, 5, 11, 5, 7, 5, 10, 15]
        prompt = pattern * 2
        tier2.ingest_prompt(prompt)
        print(f"DAWG ready: {dawg.num_nodes} shared nodes ({dawg.tree_nodes_before} before minimization)")
        print(f"Backend: {backbone.backend_kind} | Causal maturity horizon: 12 primitives")

        # 1. Greedy verification loop
        t0 = prompt[0]
        emitted_g: list[int] = []
        recent = list(prompt)
        for _ in range(args.steps):
            drafts, confs, z = tier2.predict_tokens(recent + [t0], max_w=2)
            assert all(0 <= d < tok_adapter.vocab_size for d in drafts), "DAWG emitted invalid token ID!"
            burst = [t0] + drafts
            step_logits = np.stack(
                [_mock_target_logits(tok, tok_adapter.vocab_size, pattern=pattern) for tok in burst],
                axis=0,
            )
            n_acc, bonus, _chunk = verify_burst_exact(step_logits, drafts, temperature=0.0)
            committed = burst[: 1 + n_acc]
            emitted_g.extend(committed)
            recent.extend(committed)
            tier2.observe_retired(committed, ftq_features={t0: z} if z is not None else None)
            t0 = bonus

        tier2.flush_pending_updates()
        print(
            f"Greedy run: emitted {len(emitted_g)} tokens | "
            f"matured causal updates={tier2.matured_updates} | applied={tier2.applied_updates}"
        )

        # 2. Sampled exact point-mass rejection check (lossless post-top_k/top_p)
        rng = np.random.default_rng(42)
        drafts_s, _confs_s, _z_s = tier2.predict_tokens(recent + [t0], max_w=2)
        burst_s = [t0] + drafts_s
        step_logits_s = np.stack(
            [_mock_target_logits(tok, tok_adapter.vocab_size, pattern=pattern) for tok in burst_s],
            axis=0,
        )
        n_acc_s, bonus_s, chunk_s = verify_burst_exact(
            step_logits_s, drafts_s, temperature=0.8, top_k=4, top_p=0.95, rng=rng
        )
        print(f"Sampled point-mass rejection: drafts={drafts_s}, accepted={n_acc_s}, emitted={chunk_s}, bonus={bonus_s}")

        # 3. Live backbone swap -> unload cleanly
        tier2.switch_backbone(None)
        assert tier2.predict_tokens(recent + [t0], max_w=2) == ([], [], None)
        print("Live switch_backbone(None): Tier-2 unloaded cleanly.")
    finally:
        tier2.close()
        dawg.close()


if __name__ == "__main__":
    main()
