"""NanoBranch — Zero-DRAM Token-Primitive Branch Predictor."""

from .core import (
    EXPERT_NAMES,
    NB_MAGIC_BPD1,
    NB_MAGIC_NBD1,
    NB_MAX_DRAFT,
    NB_NUM_EXPERTS,
    NB_THEMED_E,
    PORTAL_TYPE_NAMES,
    IssueProfile,
    NanoBranchBPDAG,
    NanoBranchPredictor,
)
from .dawg import MinimizedBPEDAWG
from .models import MODEL_SPECS, ModelSpec, download_pack, get_model_spec
from .rejection import point_mass_rejection_step, truncated_probs, verify_burst_exact
from .tokenizers import NB_UNIVERSAL_PRIMS, TokenizerAdapter

__version__ = "0.1.0"

__all__ = [
    "EXPERT_NAMES",
    "IssueProfile",
    "MODEL_SPECS",
    "MinimizedBPEDAWG",
    "ModelSpec",
    "NB_MAGIC_BPD1",
    "NB_MAGIC_NBD1",
    "NB_MAX_DRAFT",
    "NB_NUM_EXPERTS",
    "NB_THEMED_E",
    "NB_UNIVERSAL_PRIMS",
    "NanoBranchBPDAG",
    "NanoBranchPredictor",
    "PORTAL_TYPE_NAMES",
    "TokenizerAdapter",
    "download_pack",
    "get_model_spec",
    "point_mass_rejection_step",
    "truncated_probs",
    "verify_burst_exact",
]
