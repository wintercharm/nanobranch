"""Tests for TokenizerAdapter across all 6 supported model families."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))

from nanobranch.models import MODEL_SPECS
from nanobranch.tokenizers import TokenizerAdapter

TOK_CACHE = Path.home() / ".cache" / "nanobranch" / "tokenizers"


def _resolve_tok(slug: str) -> Path:
    spec = MODEL_SPECS[slug]
    for lp in spec.local_tokenizer_paths:
        p = Path(lp)
        if p.is_file():
            return p
    return TOK_CACHE / slug / spec.hf_files[0]


@pytest.mark.parametrize("slug", list(MODEL_SPECS.keys()))
def test_tokenizer_roundtrip_and_sentinels(slug: str) -> None:
    spec = MODEL_SPECS[slug]
    p = _resolve_tok(slug)
    if not p.is_file():
        pytest.skip(f"Tokenizer not downloaded yet: {p}")
    ad = TokenizerAdapter.from_file(
        p, fmt=spec.tokenizer_format, vocab_size=spec.expected_vocab_size, pat_str=spec.pat_str
    )
    assert ad.vocab_size > 100_000
    assert len(ad.base_id_to_bytes) > 100_000

    sample = "def fib(n: int) -> int:\n    return n if n < 2 else fib(n-1) + fib(n-2)\n{\"status\": \"ok\", \"x\": 3.14}\n"
    ids = ad.encode(sample)
    assert len(ids) >= 10
    dec = ad.decode(ids, skip_special_tokens=False)
    assert dec.strip() == sample.strip()

    sents = ad.compute_sentinels(16)
    assert len(sents) == 16
    for tid, blen, _h in sents:
        b = ad.lookup_bytes(tid)
        assert b is not None and len(b) == blen


def test_qwen38_and_qwen4_share_identical_dictionary() -> None:
    q38_env = os.environ.get("NANOBRANCH_TEST_QWEN38_TOK")
    q4c_env = os.environ.get("NANOBRANCH_TEST_QWEN4_TOK")
    if not (q38_env and q4c_env):
        pytest.skip("Set NANOBRANCH_TEST_QWEN38_TOK and NANOBRANCH_TEST_QWEN4_TOK to run")
    q38, q4c = Path(q38_env), Path(q4c_env)
    if not (q38.is_file() and q4c.is_file()):
        pytest.skip("Local Qwen3.8/Qwen4 tokenizers not present")
    a1 = TokenizerAdapter.from_file(q38, fmt="hf_tokenizer_json", vocab_size=248320)
    a2 = TokenizerAdapter.from_file(q4c, fmt="hf_tokenizer_json", vocab_size=248320)
    assert a1.base_id_to_bytes == a2.base_id_to_bytes
    assert a1.special_id_to_str == a2.special_id_to_str


def test_deepseek_1017_matches_1214_blob_sha() -> None:
    ds_env = os.environ.get("NANOBRANCH_TEST_DS1017_TOK")
    if not ds_env:
        pytest.skip("Set NANOBRANCH_TEST_DS1017_TOK to run")
    p = Path(ds_env)
    if not p.is_file():
        pytest.skip("Local DeepSeek tokenizer not present")
    data = p.read_bytes()
    sha1 = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
    assert sha1 == MODEL_SPECS["deepseek-v4.1-flash-1214"].expected_blob_sha1
