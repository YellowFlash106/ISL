"""
CanonSign — Stage 3: Learnable Spatial Canonicalization
=======================================================

Signer-Invariant Geometric Motion Normalization for Sign Language Recognition.

This package implements a complete pipeline that transforms signer-specific
skeletal motion into a canonical signer-invariant latent geometry representation,
combining deterministic geometric normalization with learnable graph-based
canonicalization.

Pipeline:
    3D Skeletal Graph
        -> Root-Centered Transformation
        -> Scale Normalization
        -> Orientation Alignment
        -> Handedness Canonicalization
        -> Graph Canonicalization Encoder
        -> Canonical Latent Geometry Space
        -> Canonical Consistency Learning
        -> Contrastive Canonicalization Learning
        -> Canonical Skeletal Representation

Author: CanonSign Research Team
"""

__version__ = "1.0.0"

from .config import CanonSignConfig, load_config
from .normalization import (
    RootCenteredTransform,
    ScaleNormalization,
    OrientationAlignment,
    HandednessCanonicalization,
    DeterministicNormalizationPipeline,
)
from .graph_encoder import (
    GraphCanonicalizationEncoder,
    SpatialTemporalGraphConv,
    TemporalConv,
    STGCNBlock,
)
from .losses import (
    CanonicalConsistencyLoss,
    NTXentLoss,
    TripletCanonLoss,
    CanonSignTotalLoss,
)
from .dataset import CanonSignDataset, create_dataloader, collate_variable_length
from .utils import (
    set_reproducibility,
    get_device,
    count_parameters,
    print_model_summary,
    estimate_flops,
)

__all__ = [
    "CanonSignConfig",
    "load_config",
    "RootCenteredTransform",
    "ScaleNormalization",
    "OrientationAlignment",
    "HandednessCanonicalization",
    "DeterministicNormalizationPipeline",
    "GraphCanonicalizationEncoder",
    "SpatialTemporalGraphConv",
    "TemporalConv",
    "STGCNBlock",
    "CanonicalConsistencyLoss",
    "NTXentLoss",
    "TripletCanonLoss",
    "CanonSignTotalLoss",
    "CanonSignDataset",
    "create_dataloader",
    "collate_variable_length",
    "set_reproducibility",
    "get_device",
    "count_parameters",
    "print_model_summary",
    "estimate_flops",
]
