"""Authoritative registry of supported NanoBranch target model families."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class ModelSpec:
    slug: str
    display_name: str
    hf_repos: tuple[str, ...]
    tokenizer_format: str          # "hf_tokenizer_json" | "mistral_tekken" | "tiktoken_model"
    hf_files: tuple[str, ...]
    local_tokenizer_paths: tuple[str, ...] = ()
    hf_pack_repo: str = ""
    expected_vocab_size: Optional[int] = None
    expected_special_count: Optional[int] = None
    expected_blob_sha1: Optional[str] = None
    expected_sha256: Optional[str] = None
    architecture: str = ""
    native_mtp: bool = False
    think_open_candidates: tuple[str, ...] = ("<think>", "[THINK]", "<|thought|>")
    think_close_candidates: tuple[str, ...] = ("</think>", "[/THINK]", "<|/thought|>")
    notes: str = ""


MODEL_SPECS: dict[str, ModelSpec] = {
    "qwen38-qwen4": ModelSpec(
        slug="qwen38-qwen4",
        display_name="Qwen3.8-Flash-Next / Qwen4",
        hf_repos=("Qwen/Qwen3.8-Flash-Next", "Qwen/Qwen4-35B-A3B"),
        tokenizer_format="hf_tokenizer_json",
        hf_files=("tokenizer.json", "tokenizer_config.json", "config.json"),
        hf_pack_repo="WinterCharm/nanobranch-qwen38-qwen4",
        expected_vocab_size=248320,
        expected_special_count=33,
        architecture="Hybrid GDN + QSA Sparse MoE",
        native_mtp=False,
        notes=(
            "Verified 0 raw-byte diffs across all 248,044 base tokens and identical "
            "33 added special tokens between Qwen3.8-Flash-Next and Qwen4-35B-A3B."
        ),
    ),
    "glm53-flash": ModelSpec(
        slug="glm53-flash",
        display_name="GLM-5.3-Flash",
        hf_repos=("zai-org/GLM-5.3-Flash",),
        tokenizer_format="hf_tokenizer_json",
        hf_files=("tokenizer.json", "tokenizer_config.json", "config.json"),
        hf_pack_repo="WinterCharm/nanobranch-glm53-flash",
        expected_vocab_size=None,
        expected_sha256="19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d",
        architecture="Hybrid KDA + MLA/DSA MoE (320B/18B)",
        native_mtp=True,
        notes="Ungated HF tokenizer.json (20.2 MiB); chain ahead of native MTP or use on MTP-stripped quants.",
    ),
    "deepseek-v4.1-flash-1214": ModelSpec(
        slug="deepseek-v4.1-flash-1214",
        display_name="DeepSeek-V4.1-Flash-1214",
        hf_repos=("deepseek-ai/DeepSeek-V4.1-Flash-1214",),
        tokenizer_format="hf_tokenizer_json",
        hf_files=("tokenizer.json", "tokenizer_config.json", "config.json"),
        hf_pack_repo="WinterCharm/nanobranch-deepseek-v4.1-flash-1214",
        expected_vocab_size=129283,
        expected_special_count=1283,
        expected_blob_sha1="6a15814dd25c934028034531da744c689f87ff21",
        architecture="CED + CSA2 + Engram MoE",
        native_mtp=True,
        notes=(
            "Verified byte-for-byte identical git blob SHA-1 (6a15814dd25c934028034531da744c689f87ff21) "
            "between DeepSeek-V4.1-Flash-1017 and DeepSeek-V4.1-Flash-1214."
        ),
    ),
    "mistral5": ModelSpec(
        slug="mistral5",
        display_name="Mistral 5 Nano / Mistral 5 Flash",
        hf_repos=(
            "mistralai/NemoChonk-Nano-95B-A7B-Preview",
            "mistralai/NemoChonk-Flash-422B-A24B-Preview",
        ),
        tokenizer_format="mistral_tekken",
        hf_files=("tekken.json",),
        hf_pack_repo="WinterCharm/nanobranch-mistral5",
        expected_vocab_size=262144,
        expected_special_count=1000,
        expected_sha256="27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c",
        architecture="Mistral 5 NemoChonk MoE (95B/7B Nano, 422B/24B Flash)",
        native_mtp=False,
        notes=(
            "Verified byte-for-byte identical Tekken v15 tekken.json LFS SHA-256 "
            "(27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c, 33.5 MiB) across Nano and Flash."
        ),
    ),
}


def get_model_spec(slug: str) -> ModelSpec:
    if slug not in MODEL_SPECS:
        raise KeyError(f"Unknown model slug {slug!r}. Known: {sorted(MODEL_SPECS)}")
    return MODEL_SPECS[slug]


def download_pack(
    slug: str,
    *,
    cache_dir: Optional[Path] = None,
    include_dawg: bool = False,
    revision: Optional[str] = None,
) -> Path:
    """Download a pre-compiled NanoBranch NBD1 v2 pack from Hugging Face Hub."""
    from huggingface_hub import hf_hub_download

    spec = get_model_spec(slug)
    if not spec.hf_pack_repo:
        raise ValueError(f"No Hugging Face pack repo configured for {slug!r}")
    kwargs = {"repo_id": spec.hf_pack_repo, "repo_type": "model"}
    if cache_dir is not None:
        kwargs["local_dir"] = str(cache_dir)
    if revision is not None:
        kwargs["revision"] = revision
    nbdag_path = Path(hf_hub_download(filename=f"nanobranch-{slug}.nbdag", **kwargs))
    if include_dawg:
        hf_hub_download(filename=f"nanobranch-{slug}.dawg.npz", **kwargs)
    return nbdag_path
