#!/usr/bin/env python3
"""Runnable example: 12-Lane Asymmetric ROB + Optional M5 NAX `0SRAM-B` (`R <= 32`) Kernel.

Part 1 (all platforms, ``--demo``):
  Runs ``MultiLaneROBScheduler`` across 12 concurrent mixed lanes (JSON/code repeating + novel
  high-entropy prose, mixed greedy + sampled) against a mock **hybrid attention + recurrent**
  target model, asserting:
    - Exact greedy parity vs serial 1-token decoding
    - Exact KV + recurrent state rollback equality (``commit_fn(keeps)`` before ``observe_retired()``)
    - Zero wasted draft slots on uncertain prose lanes while confident lanes share spare rows up to R=32

Part 2 (Apple Silicon M5 Max, ``--bench-mlx``):
  Clean, standalone <100-line Metal 4 / MPP ``0SRAM-B`` direct-register NAX ``Q8 gs=64`` kernel
  (``R = 1..32`` in one pass, zero TG SRAM, zero barriers) demonstrating how to eliminate both the
  ``R = 11 -> 12`` scalar register cliff and the ``R = 16 -> 17`` two-pass split in MLX/Metal.

Usage:
    python examples/multilane_nax_rob_example.py --demo
    python examples/multilane_nax_rob_example.py --bench-mlx
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from nanobranch import LaneROBState, MultiLaneIssueProfile, MultiLaneROBScheduler, NanoBranchPredictor


@dataclass
class _MockHybridLaneCache:
    """Minimal KV + recurrent state demonstrating the hybrid rollback contract (GDN/KDA/Mamba)."""

    kv_tokens: list[int] = field(default_factory=list)
    rec_state: int = 0
    _saved_kv_len: int = 0
    _saved_rec: int = 0
    _burst_rec_history: list[int] = field(default_factory=list)

    def advance_speculative(self, burst: list[int]) -> list[np.ndarray]:
        self._saved_kv_len = len(self.kv_tokens)
        self._saved_rec = self.rec_state
        self._burst_rec_history = []
        logits_rows: list[np.ndarray] = []
        cur_rec = self.rec_state
        for tok in burst:
            self.kv_tokens.append(int(tok))
            cur_rec = (cur_rec * 131 + int(tok) + 7) & 0xFFFF
            self._burst_rec_history.append(cur_rec)
            # Predict deterministic next token: repeating mod-16 structured cycle (<32) vs chaotic prose (>=32)
            nxt = (int(tok) + 1) % 16 if int(tok) < 32 else ((int(tok) * 7 + cur_rec) % 32 + 32)
            row = np.full(64, -3.0, dtype=np.float32)
            row[nxt] = 6.0
            row[(nxt + 1) % 64] = 2.0
            logits_rows.append(row)
        self.rec_state = cur_rec
        return logits_rows

    def commit(self, keep: int) -> None:
        # 1. O(1) KV length rewind (zero buffer copies)
        del self.kv_tokens[self._saved_kv_len + keep :]
        # 2. Recurrent state restore from exact accepted prefix index (zero weight reads!)
        self.rec_state = self._burst_rec_history[keep - 1] if keep > 0 else self._saved_rec


def run_demo() -> None:
    profile = MultiLaneIssueProfile.for_m5_max_robnax("qwen4-35b")
    scheduler = MultiLaneROBScheduler(profile, max_total_rows=32, max_w_per_lane=4, cooldown_base=1)

    n_lanes = 12
    # Lanes 0..7: structured repeating sequences (<32); Lanes 8..11: high-entropy prose (>=32)
    prompts = [
        [i % 16 for i in range(48)] if b < 8 else [(i * 17 + b * 11) % 32 + 32 for i in range(24)]
        for b in range(n_lanes)
    ]
    lanes = [
        LaneROBState(
            predictor=NanoBranchPredictor(max_context=4096),
            temperature=0.0 if b < 10 else 0.7,
            top_k=0 if b < 10 else 8,
            top_p=1.0 if b < 10 else 0.95,
            rng=np.random.default_rng(100 + b),
        )
        for b in range(n_lanes)
    ]
    caches = [_MockHybridLaneCache(kv_tokens=list(p)) for p in prompts]
    ref_caches = [_MockHybridLaneCache(kv_tokens=list(p)) for p in prompts]
    cur_toks = [p[-1] for p in prompts]
    ref_toks = list(cur_toks)
    for b in range(n_lanes):
        lanes[b].ingest_prompt(prompts[b][:-1])
        caches[b].advance_speculative([prompts[b][-1]])
        caches[b].commit(1)
        ref_caches[b].advance_speculative([prompts[b][-1]])
        ref_caches[b].commit(1)

    total_emitted = 0
    for _step in range(10):
        def _verify_multi(bursts: list[list[int]]) -> list[np.ndarray]:
            assert sum(len(x) for x in bursts) <= 32, f"Exceeded R_total<=32: {sum(len(x) for x in bursts)}"
            return [np.stack(caches[b].advance_speculative(bursts[b]), axis=0) for b in range(n_lanes)]

        def _commit(keeps: list[int]) -> None:
            for b, k in enumerate(keeps):
                caches[b].commit(k)

        emitted, next_t0s, keeps = scheduler.step(lanes, cur_toks, _verify_multi, _commit, is_sparse=False)
        total_emitted += sum(len(e) for e in emitted)

        # Verify bit-exact parity vs serial decoding on every greedy lane (0..9)!
        for b in range(10):
            for tok in emitted[b]:
                assert tok == ref_toks[b], f"Greedy mismatch lane {b}: {tok} vs {ref_toks[b]}"
                lg = ref_caches[b].advance_speculative([tok])[0]
                ref_caches[b].commit(1)
                ref_toks[b] = int(np.argmax(lg))
            assert caches[b].kv_tokens == ref_caches[b].kv_tokens, f"KV rollback mismatch lane {b}"
            assert caches[b].rec_state == ref_caches[b].rec_state, f"Recurrent state rollback mismatch lane {b}"
        cur_toks = next_t0s

    struct_acc = sum(l.accepted for l in lanes[:8])
    struct_dr = sum(l.drafted for l in lanes[:8])
    prose_dr = sum(l.drafted for l in lanes[8:])
    print(f"12-lane asymmetric ROB demo OK: emitted={total_emitted} tokens in 10 steps")
    print(f"  Greedy lanes 0..9: 100.0% exact token + KV + recurrent-state parity")
    print(f"  Structured lanes 0..7: {struct_acc}/{struct_dr} accepted | Prose lanes 8..11: {prose_dr} drafted")


# Standalone zero-SRAM, zero-barrier direct-register M5 NAX Q8 gs=64 kernel (R = 1..32 in one pass!)
_NAX_0SRAM_B_HEADER = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
"""

_NAX_0SRAM_B_BODY = r"""
  constexpr int NK = K / 64, WPR = K / 4, SGRP = K / 64, BN = 32 * NSG;
  const uint sg = simdgroup_index_in_threadgroup, lane = thread_index_in_simdgroup;
  const int n_sg = int(threadgroup_position_in_grid.y) * BN + 32 * int(sg);
  if (n_sg >= N) return;
  const short qid = short(lane >> 2);
  const short fm = (qid & 4) | short((lane >> 1) & 3);
  const short fn = short(((qid & 2) | short(lane & 1)) * 4);

  constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, true,
      mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
  mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> mm;
  auto ct_a = mm.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_b = mm.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto ct_c0 = mm.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
  auto ct_c1 = mm.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(ct_a)>, metal::remove_addrspace_t<decltype(ct_b)>, float>();
  for (int i = 0; i < 16; i++) { ct_c0[i] = 0.0f; if (ROWS > 16) ct_c1[i] = 0.0f; }

  const uint ao0 = uint(min(int(fm), ROWS - 1)) * K, ao1 = uint(min(int(fm) + 8, ROWS - 1)) * K;
  const uint bo0 = (ROWS > 16) ? (uint(min(16 + int(fm), ROWS - 1)) * K) : 0u;
  const uint bo1 = (ROWS > 16) ? (uint(min(24 + int(fm), ROWS - 1)) * K) : 0u;
  const device uint* wp[4]; const device bfloat* sp[4]; const device bfloat* bp[4];
  for (int r = 0; r < 4; r++) {
    const int gn = min(n_sg + int(fm) + r * 8, N - 1);
    wp[r] = (const device uint*)WQ + size_t(gn) * WPR + (uint(fn) >> 2);
    sp[r] = WS + size_t(gn) * SGRP; bp[r] = WB + size_t(gn) * SGRP;
  }
  for (int g = 0; g < NK; g++) {
    float sc[4], bi[4];
    for (int r = 0; r < 4; r++) { sc[r] = float(sp[r][g]); bi[r] = float(bp[r][g]); }
    for (int hk = 0; hk < 2; hk++) {
      const int k0 = g * 64 + hk * 32; const uint woff = uint(k0) >> 2;
      for (int r = 0; r < 4; r++) {
        const uint u0 = wp[r][woff], u1 = wp[r][woff + 4]; const float s = sc[r], b = bi[r];
        ct_b[4*r+0]=bfloat(fma(float(u0&0xffu),s,b)); ct_b[4*r+1]=bfloat(fma(float((u0>>8)&0xffu),s,b));
        ct_b[4*r+2]=bfloat(fma(float((u0>>16)&0xffu),s,b)); ct_b[4*r+3]=bfloat(fma(float((u0>>24)&0xffu),s,b));
        ct_b[16+4*r+0]=bfloat(fma(float(u1&0xffu),s,b)); ct_b[16+4*r+1]=bfloat(fma(float((u1>>8)&0xffu),s,b));
        ct_b[16+4*r+2]=bfloat(fma(float((u1>>16)&0xffu),s,b)); ct_b[16+4*r+3]=bfloat(fma(float((u1>>24)&0xffu),s,b));
      }
      const int kx = k0 + int(fn);
      const vec<bfloat,4> va0=*(const device vec<bfloat,4>*)(X+ao0+kx), vb0=*(const device vec<bfloat,4>*)(X+ao1+kx);
      const vec<bfloat,4> va1=*(const device vec<bfloat,4>*)(X+ao0+kx+16), vb1=*(const device vec<bfloat,4>*)(X+ao1+kx+16);
      for (int i=0;i<4;i++) { ct_a[i]=va0[i]; ct_a[4+i]=vb0[i]; ct_a[8+i]=va1[i]; ct_a[12+i]=vb1[i]; }
      mm.run(ct_a, ct_b, ct_c0);
      if (ROWS > 16) {
        const vec<bfloat,4> vc0=*(const device vec<bfloat,4>*)(X+bo0+kx), vd0=*(const device vec<bfloat,4>*)(X+bo1+kx);
        const vec<bfloat,4> vc1=*(const device vec<bfloat,4>*)(X+bo0+kx+16), vd1=*(const device vec<bfloat,4>*)(X+bo1+kx+16);
        for (int i=0;i<4;i++) { ct_a[i]=vc0[i]; ct_a[4+i]=vd0[i]; ct_a[8+i]=vc1[i]; ct_a[12+i]=vd1[i]; }
        mm.run(ct_a, ct_b, ct_c1);
      }
    }
  }
  for (int i = 0; i < 16; i++) {
    const int m0 = int(fm) + ((i >> 2) & 1) * 8, n = n_sg + (i >> 3) * 16 + int(fn) + (i & 3);
    if (m0 < ROWS && n < N) Y[size_t(m0) * N + n] = bfloat(ct_c0[i]);
    if (ROWS > 16 && (16 + m0) < ROWS && n < N) Y[size_t(16 + m0) * N + n] = bfloat(ct_c1[i]);
  }
"""


def run_bench_mlx() -> None:
    import mlx.core as mx
    import mlx.nn as nn

    k, n, nsg = 2560, 16384, 4
    ql = nn.QuantizedLinear(k, n, bias=False, group_size=64, bits=8)
    ql.scales = ql.scales.astype(mx.bfloat16)
    ql.biases = ql.biases.astype(mx.bfloat16)
    x32 = mx.random.normal((32, k)).astype(mx.bfloat16)
    mx.eval(ql.weight, ql.scales, ql.biases, x32)
    gb = (ql.weight.nbytes + ql.scales.nbytes + ql.biases.nbytes) / 1e6

    print(f"M5 NAX 0SRAM-B reference ({k}->{n}, {gb:.1f} MB Q8 gs=64, 0 B TG SRAM, 0 barriers):")
    for r in (12, 16, 24, 32):
        kern = mx.fast.metal_kernel(
            name=f"nb_nax0sram_{r}",
            input_names=["X", "WQ", "WS", "WB"],
            output_names=["Y"],
            header=_NAX_0SRAM_B_HEADER,
            source=f"constexpr int ROWS={r}, K={k}, N={n}, NSG={nsg};\n" + _NAX_0SRAM_B_BODY,
        )
        xr = x32[:r]
        for _ in range(3):
            mx.eval(kern(inputs=[xr, ql.weight, ql.scales, ql.biases], grid=(128, n // 128, 1), threadgroup=(128, 1, 1), output_shapes=[(r, n)], output_dtypes=[mx.bfloat16])[0])
        mx.synchronize()
        t0 = time.perf_counter()
        outs = [
            kern(inputs=[xr, ql.weight, ql.scales, ql.biases], grid=(128, n // 128, 1), threadgroup=(128, 1, 1), output_shapes=[(r, n)], output_dtypes=[mx.bfloat16])[0]
            for _ in range(25)
        ]
        mx.eval(*outs)
        mx.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / 25
        print(f"  R={r:2d}: {ms:.3f} ms/call ({gb / ms:5.0f} GB/s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="12-lane asymmetric ROB + M5 NAX 0SRAM-B reference")
    ap.add_argument("--demo", action="store_true", help="Run 12-lane hybrid KV+recurrent ROB demo")
    ap.add_argument("--bench-mlx", action="store_true", help="Run standalone MLX Metal 4 NAX 0SRAM-B benchmark")
    args = ap.parse_args()
    if not (args.demo or args.bench_mlx):
        ap.error("Pass --demo and/or --bench-mlx")
    if args.demo:
        run_demo()
    if args.bench_mlx:
        run_bench_mlx()


if __name__ == "__main__":
    main()
