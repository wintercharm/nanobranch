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
from .rob import LaneROBState, MultiLaneIssueProfile, MultiLaneROBScheduler
from .tier2 import (
    AccelerateCPUBackbone,
    DualTimescaleTier2Adapter,
    InstantPrimitiveHead,
    MLXGPUBackbone,
)
from .tokenizers import NB_UNIVERSAL_PRIMS, TokenizerAdapter

__version__ = "0.1.0"

__all__ = [
    "AccelerateCPUBackbone",
    "DualTimescaleTier2Adapter",
    "EXPERT_NAMES",
    "InstantPrimitiveHead",
    "IssueProfile",
    "LaneROBState",
    "MLXGPUBackbone",
    "MODEL_SPECS",
    "MinimizedBPEDAWG",
    "ModelSpec",
    "MultiLaneIssueProfile",
    "MultiLaneROBScheduler",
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
