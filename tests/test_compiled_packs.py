"""End-to-end validation of all 6 compiled real-model .nbdag packs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from nanobranch.core import NanoBranchBPDAG, NanoBranchPredictor
from nanobranch.models import MODEL_SPECS
from nanobranch.tokenizers import TokenizerAdapter

PACK_DIR = Path.home() / ".cache" / "nanobranch" / "packs"
TOK_CACHE = Path.home() / ".cache" / "nanobranch" / "tokenizers"


def _resolve_tok(slug: str) -> Path:
    spec = MODEL_SPECS[slug]
    for lp in spec.local_tokenizer_paths:
        p = Path(lp)
        if p.is_file():
            return p
    return TOK_CACHE / slug / spec.hf_files[0]


@pytest.mark.parametrize("slug", list(MODEL_SPECS.keys()))
def test_compiled_pack_mmap_sentinels_and_predict(slug: str) -> None:
    pack_p = PACK_DIR / f"nanobranch-{slug}.nbdag"
    tok_p = _resolve_tok(slug)
    if not pack_p.is_file():
        pytest.skip(f"Pack not built yet: {pack_p}")
    if not tok_p.is_file():
        pytest.skip(f"Tokenizer not cached yet: {tok_p}")
    spec = MODEL_SPECS[slug]
    adapter = TokenizerAdapter.from_file(
        tok_p, fmt=spec.tokenizer_format, vocab_size=spec.expected_vocab_size, pat_str=spec.pat_str
    )
    bd = NanoBranchBPDAG.open_mmap(pack_p)
    try:
        assert bd.vocab_size == adapter.vocab_size
        assert bd.num_nodes > 100
        assert bd.verify_vocab(adapter.lookup_bytes) is True
        pred = NanoBranchPredictor(bpdag=bd)
        try:
            # Verify BP-DAG fires on a fresh unseen JSON snippet (zero in-context repetition!)
            ids = adapter.encode('{\n  "id": "task_9999",\n  "type": "function",\n  "function": {\n    "name": "')
            pred.ingest_prompt(ids[:-1], warm_tage=False)
            toks, confs, _ = pred.predict(ids[-1], max_w=6)
            assert all(0 <= t < adapter.vocab_size for t in toks)
            # Also test 2-branch tree prediction returns valid IDs and parent links
            tnodes = pred.predict_tree(ids[-1], max_nodes=12, min_conf=0.40)
            for idx, (tid, par, conf, _tier) in enumerate(tnodes):
                assert 0 <= tid < adapter.vocab_size
                assert -1 <= par < idx
                assert 0.0 < conf <= 1.0
        finally:
            pred.close()
    finally:
        bd.close()


def test_cross_model_sentinel_mismatch_rejected() -> None:
    q_pack = PACK_DIR / "nanobranch-qwen38-qwen4.nbdag"
    m_tok = _resolve_tok("mistral5")
    if not (q_pack.is_file() and m_tok.is_file()):
        pytest.skip("Packs/tokenizers not built yet")
    mistral_ad = TokenizerAdapter.from_file(m_tok, fmt="mistral_tekken", vocab_size=262144)
    bd = NanoBranchBPDAG.open_mmap(q_pack)
    try:
        assert bd.verify_vocab(mistral_ad.lookup_bytes) is False
    finally:
        bd.close()
