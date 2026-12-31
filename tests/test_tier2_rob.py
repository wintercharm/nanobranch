"""Unit tests for standalone Tier-2 Dual-Timescale adapter and Multi-Lane Asymmetric ROB."""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from nanobranch import (
    AccelerateCPUBackbone,
    DualTimescaleTier2Adapter,
    InstantPrimitiveHead,
    LaneROBState,
    MLXGPUBackbone,
    MinimizedBPEDAWG,
    MultiLaneIssueProfile,
    MultiLaneROBScheduler,
    NanoBranchPredictor,
    TokenizerAdapter,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_toy_dawg():
    vocab = {chr(ord("a") + i): i for i in range(16)}
    vocab[" "] = 16
    vocab["\n"] = 17
    base = {tid: s.encode("utf-8") for s, tid in vocab.items()}
    adapter = TokenizerAdapter(
        source_path=Path("toy_vocab.json"),
        fmt="toy",
        vocab_size=len(vocab),
        base_id_to_bytes=base,
        special_id_to_str={17: "\n"},
        id_to_str={tid: s for s, tid in vocab.items()},
        str_to_id=vocab,
        think_open_id=-1,
        think_close_id=-1,
        backend=None,
        file_sha256="tier2-test",
    )
    dawg = MinimizedBPEDAWG.from_adapter(adapter)
    tok_to_prims = {tid: list(raw) for tid, raw in base.items()}
    return adapter, dawg, tok_to_prims


def test_instant_primitive_head_anchor_and_swap():
    head = InstantPrimitiveHead(hidden_dim=128, horizon=12, seed=3)
    z = np.random.default_rng(1).standard_normal((12, 128)).astype(np.float32) * 0.1
    tgts = np.arange(12, dtype=np.int32) % 16
    before = head.predict(z)
    for _ in range(10):
        head.update(z, tgts, lr=0.05, anchor_l2=0.01)
    after = head.predict(z)
    assert np.all(np.isfinite(after))
    assert not np.allclose(before, after)

    w_new = np.zeros_like(head.w)
    b_new = np.zeros_like(head.b)
    head.atomic_swap_base(w_new, b_new, catchup_samples=[(z, tgts)])
    assert head.predict(z).shape == (12, head.num_prims)
    head.reset()
    assert np.allclose(head.predict(z), 0.0)


def test_accelerate_cpu_backbone_determinism():
    bb = AccelerateCPUBackbone(seed=11)
    prims = np.arange(64, dtype=np.int32) % 288
    z1 = bb.extract_features(prims)
    z2 = bb.extract_features(prims)
    assert z1.shape == (12, 128)
    assert z1.dtype == np.float32
    assert np.all(np.isfinite(z1))
    assert np.array_equal(z1, z2)


def test_mlx_gpu_backbone_parity_and_thread_safety():
    mlx = pytest.importorskip("mlx.core")
    try:
        _ = mlx.array([1.0])
    except Exception:
        pytest.skip("Metal/MLX unavailable")
    cpu = AccelerateCPUBackbone(seed=5)
    gpu = MLXGPUBackbone(seed=5)
    try:
        prims = (np.arange(64, dtype=np.int32) * 3) % 288
        zc = cpu.extract_features(prims)
        zg = gpu.extract_features(prims)
        assert zg.shape == (12, 128)
        assert np.max(np.abs(zc - zg)) < 0.05

        # Background thread named nb-tier2-* routes cleanly through CPU mirror
        res: list[np.ndarray] = []
        def _bg():
            res.append(gpu.extract_features(prims))
        t = threading.Thread(target=_bg, name="nb-tier2-worker")
        t.start()
        t.join()
        assert len(res) == 1 and np.allclose(res[0], zc)
    finally:
        gpu.close()


def test_dual_timescale_adapter_strict_causality_and_dawg():
    adapter, dawg, tok_to_prims = _make_toy_dawg()
    bb = AccelerateCPUBackbone(seed=2)
    init_w, init_b = bb.initial_head_weights()
    head = InstantPrimitiveHead(init_w=init_w, init_b=init_b)
    t2 = DualTimescaleTier2Adapter(
        dawg, bb, head, token_to_prims_fn=lambda tid: tok_to_prims.get(int(tid), [0])
    )
    try:
        # 12 single-byte tokens -> ZERO matured updates until token #13 retires (12 future prims!)
        m0 = t2.observe_retired([0] * 12)
        assert m0 == 0
        assert t2.matured_updates == 0

        # Token #13 matures token #1 (exactly 12 future primitives observed!)
        m1 = t2.observe_retired([1])
        assert m1 == 1
        assert t2.matured_updates == 1
        t2.flush_pending_updates()
        assert t2.applied_updates == 1

        # DAWG decoding yields strictly valid token IDs
        toks, confs, z = t2.predict_tokens([0, 1, 2, 3], max_w=3)
        assert toks and all(0 <= t < adapter.vocab_size for t in toks)
        assert len(confs) == len(toks) and z is not None

        # Live switch_backbone(None) disables drafting cleanly
        t2.switch_backbone(None)
        assert t2.predict_tokens([0, 1, 2], max_w=2) == ([], [], None)
    finally:
        t2.close()
        dawg.close()


def test_multilane_issue_profile_up_to_64_lanes_and_128_rows():
    prof38 = MultiLaneIssueProfile.for_m5_max_robnax("qwen38")
    assert len(prof38.t_curve_ms) == 32
    prof35 = MultiLaneIssueProfile.for_m5_max_robnax("qwen4-35b")
    assert prof35.verify_ms(32) < prof38.verify_ms(32)

    # 12 lanes: 8 confident, 4 uncertain -> uncertain lanes get 0 slots
    confs12 = [[0.95, 0.92, 0.90] if i < 8 else [0.20, 0.15, 0.10] for i in range(12)]
    ws12 = prof35.choose_multi_lane_w(confs12, max_total_rows=32, max_w_per_lane=4, is_sparse=False)
    assert 12 + sum(ws12) <= 32
    assert all(ws12[i] == 0 for i in range(8, 12))
    assert sum(ws12[:8]) > 0

    # 64 lanes, R_total <= 128 on linear cost model
    prof64 = MultiLaneIssueProfile.for_linear_cost(t_base_ms=25.0, t_per_row_ms=0.12, t_replay_ms=0.05, max_rows=128)
    confs64 = [[0.90, 0.85] if i < 32 else [0.10, 0.10] for i in range(64)]
    ws64 = prof64.choose_multi_lane_w(confs64, max_total_rows=128, max_w_per_lane=2, is_sparse=False)
    assert len(ws64) == 64
    assert 64 + sum(ws64) <= 128
    assert all(ws64[i] == 0 for i in range(32, 64))
    assert sum(ws64[:32]) > 0


def test_multilane_rob_scheduler_commit_order_and_mixed_batch():
    events: list[str] = []
    prof = MultiLaneIssueProfile.for_m5_max_robnax("qwen4-35b")
    sched = MultiLaneROBScheduler(prof, max_total_rows=32, max_w_per_lane=4)
    lanes = [
        LaneROBState(predictor=NanoBranchPredictor(max_context=1024), temperature=0.0)
        for _ in range(4)
    ]
    for b, st in enumerate(lanes):
        if b == 3:
            st.temperature = 0.8
            st.top_k = 4
            st.top_p = 0.95
            st.rng = np.random.default_rng(7)
        st.ingest_prompt([i % 8 for i in range(32)])

    def _verify(bursts):
        events.append("verify")
        out = []
        for bp in bursts:
            rows = []
            for t in bp:
                r = np.full(16, -2.0, dtype=np.float32)
                r[(t + 1) % 8] = 5.0
                rows.append(r)
            out.append(np.stack(rows, axis=0))
        return out

    def _commit(keeps):
        assert len(keeps) == 4 and all(k >= 1 for k in keeps)
        events.append("commit")

    emitted, next_t0s, keeps = sched.step(lanes, [0, 0, 0, 0], _verify, _commit, is_sparse=False)
    assert events == ["verify", "commit"]
    assert all(len(emitted[b]) == keeps[b] for b in range(4))
    assert len(next_t0s) == 4
    # Greedy repeating lanes should have accepted speculative drafts
    assert sum(l.accepted for l in lanes[:3]) > 0


def test_runnable_examples_smoke():
    for script in ("examples/tier2_rob_example.py", "examples/multilane_nax_rob_example.py"):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / script), "--demo"],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0 and proc.stdout.strip()
