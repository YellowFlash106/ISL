"""
CanonSign Configuration Module
==============================

Centralized configuration for all pipeline components using dataclasses
with YAML serialization support. Every hyperparameter, architectural
constant, and training setting is defined here for full reproducibility.
"""

from __future__ import annotations

import os
import yaml
from dataclasses import dataclass, field, asdict
from typing import List, Optional, Tuple


# ──────────────────────────────────────────────────────────────────────────────
# MediaPipe Holistic Skeleton Topology
# ──────────────────────────────────────────────────────────────────────────────

# Body (33 landmarks) — subset of most relevant for sign language
MEDIAPIPE_BODY_JOINTS: int = 33
MEDIAPIPE_HAND_JOINTS: int = 21  # per hand
MEDIAPIPE_FACE_JOINTS: int = 468

# Default joint indices (body-only mode)
# Shoulder indices in MediaPipe Holistic body model
LEFT_SHOULDER_IDX: int = 11
RIGHT_SHOULDER_IDX: int = 12
LEFT_HIP_IDX: int = 23
RIGHT_HIP_IDX: int = 24
LEFT_WRIST_IDX: int = 15
RIGHT_WRIST_IDX: int = 16

# MediaPipe body skeleton edges (0-indexed, 33 body joints)
MEDIAPIPE_BODY_EDGES: List[Tuple[int, int]] = [
    # Head
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    # Torso
    (11, 12), (11, 23), (12, 24), (23, 24),
    # Left arm
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    # Right arm
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    # Left leg
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    # Right leg
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]

# MediaPipe hand skeleton edges (21 joints per hand)
MEDIAPIPE_HAND_EDGES: List[Tuple[int, int]] = [
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm connections
    (5, 9), (9, 13), (13, 17),
]


# ──────────────────────────────────────────────────────────────────────────────
# Configuration Dataclasses
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class SkeletonConfig:
    """Configuration for skeleton topology."""
    num_body_joints: int = MEDIAPIPE_BODY_JOINTS         # 33
    num_hand_joints: int = MEDIAPIPE_HAND_JOINTS         # 21 per hand
    num_face_joints: int = 0                              # disabled by default
    use_hands: bool = True
    use_face: bool = False
    left_shoulder_idx: int = LEFT_SHOULDER_IDX
    right_shoulder_idx: int = RIGHT_SHOULDER_IDX
    left_hip_idx: int = LEFT_HIP_IDX
    right_hip_idx: int = RIGHT_HIP_IDX
    left_wrist_idx: int = LEFT_WRIST_IDX
    right_wrist_idx: int = RIGHT_WRIST_IDX
    spatial_dims: int = 3

    @property
    def total_joints(self) -> int:
        """Total number of joints based on active skeleton components."""
        total = self.num_body_joints
        if self.use_hands:
            total += 2 * self.num_hand_joints  # left + right hand
        if self.use_face:
            total += self.num_face_joints
        return total


@dataclass
class NormalizationConfig:
    """Configuration for deterministic geometric normalization."""
    # Root centering
    root_joint_mode: str = "shoulder_center"  # "shoulder_center" | "hip_center" | "custom"
    custom_root_joints: Optional[List[int]] = None

    # Scale normalization
    scale_eps: float = 1e-8                    # numerical stability
    scale_joint_pair: Tuple[int, int] = (LEFT_SHOULDER_IDX, RIGHT_SHOULDER_IDX)

    # Orientation alignment
    enable_yaw_alignment: bool = True
    enable_pitch_alignment: bool = False
    orientation_reference_axis: str = "z"      # canonical frontal direction

    # Handedness canonicalization
    enable_handedness_canon: bool = True
    handedness_mode: str = "auto"              # "auto" | "force_right" | "force_left" | "none"
    motion_energy_window: int = 5              # frames for motion energy computation


@dataclass
class EncoderConfig:
    """Configuration for Graph Canonicalization Encoder."""
    # Input
    in_channels: int = 3                       # (x, y, z)

    # ST-GCN architecture
    num_stgcn_blocks: int = 4
    hidden_channels: List[int] = field(default_factory=lambda: [64, 128, 256, 256])
    temporal_kernel_size: int = 9
    temporal_stride: int = 1
    temporal_padding: int = 4                  # (kernel_size - 1) // 2

    # Projection head
    embedding_dim: int = 256
    projection_hidden_dim: int = 512

    # Regularization
    dropout: float = 0.3
    use_residual: bool = True
    use_batch_norm: bool = True

    # Graph construction
    graph_strategy: str = "spatial"            # "spatial" | "uniform" | "distance"
    learnable_adjacency: bool = True
    adjacency_init: str = "skeleton"           # "skeleton" | "identity" | "random"


@dataclass
class LossConfig:
    """Configuration for loss functions."""
    # Total loss weights
    lambda_cls: float = 1.0
    lambda_canon: float = 0.5
    lambda_contrast: float = 0.3

    # Canonical consistency
    canon_norm: str = "l2"                     # "l1" | "l2"

    # NT-Xent contrastive
    temperature: float = 0.07
    ntxent_weight: float = 1.0

    # Triplet loss
    triplet_margin: float = 1.0
    triplet_weight: float = 0.5
    hard_negative_mining: bool = True

    # Label smoothing for classification
    label_smoothing: float = 0.1


@dataclass
class DatasetConfig:
    """Configuration for dataset and data loading."""
    data_root: str = "./dataset"
    max_seq_length: int = 300                  # max frames for padding
    min_seq_length: int = 10                   # discard very short sequences
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1

    # DataLoader
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    prefetch_factor: int = 2

    # Augmentation
    enable_augmentation: bool = True
    temporal_crop_ratio: float = 0.9
    spatial_noise_std: float = 0.01
    random_rotation_deg: float = 5.0


@dataclass
class TrainingConfig:
    """Configuration for training pipeline."""
    # Optimization
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"                   # "adam" | "adamw" | "sgd"
    momentum: float = 0.9                      # for SGD

    # Scheduler
    scheduler: str = "cosine"                  # "cosine" | "step" | "plateau"
    warmup_epochs: int = 5
    min_lr: float = 1e-6
    step_size: int = 30
    gamma: float = 0.1

    # Training loop
    num_epochs: int = 200
    gradient_clip_norm: float = 1.0
    use_mixed_precision: bool = True
    accumulation_steps: int = 1

    # Checkpointing
    checkpoint_dir: str = "./checkpoints"
    save_every_n_epochs: int = 10
    keep_top_k: int = 3

    # Early stopping
    early_stopping_patience: int = 20
    early_stopping_metric: str = "val_loss"
    early_stopping_mode: str = "min"

    # Logging
    log_dir: str = "./runs"
    log_every_n_steps: int = 50

    # Reproducibility
    seed: int = 42

    # Device
    device: str = "auto"                       # "auto" | "cuda" | "cpu"
    multi_gpu: bool = False

    # Number of classes (set per dataset)
    num_classes: int = 100


@dataclass
class VisualizationConfig:
    """Configuration for visualization utilities."""
    output_dir: str = "./visualizations"
    tsne_perplexity: float = 30.0
    tsne_n_iter: int = 1000
    figure_dpi: int = 150
    animation_fps: int = 30
    colormap: str = "tab20"


@dataclass
class CanonSignConfig:
    """Master configuration for the entire CanonSign pipeline."""
    skeleton: SkeletonConfig = field(default_factory=SkeletonConfig)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)


# ──────────────────────────────────────────────────────────────────────────────
# YAML Serialization
# ──────────────────────────────────────────────────────────────────────────────

def save_config(config: CanonSignConfig, path: str) -> None:
    """Save configuration to YAML file."""
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(asdict(config), f, default_flow_style=False, sort_keys=False)


def load_config(path: str) -> CanonSignConfig:
    """Load configuration from YAML file with defaults for missing keys."""
    with open(path, "r") as f:
        data = yaml.safe_load(f) or {}

    config = CanonSignConfig()

    # Populate nested dataclasses
    field_map = {
        "skeleton": (SkeletonConfig, config.skeleton),
        "normalization": (NormalizationConfig, config.normalization),
        "encoder": (EncoderConfig, config.encoder),
        "loss": (LossConfig, config.loss),
        "dataset": (DatasetConfig, config.dataset),
        "training": (TrainingConfig, config.training),
        "visualization": (VisualizationConfig, config.visualization),
    }

    for section_name, (cls, default_obj) in field_map.items():
        section_data = data.get(section_name, {})
        if section_data:
            # Merge with defaults
            merged = asdict(default_obj)
            merged.update(section_data)
            setattr(config, section_name, cls(**merged))

    return config


def get_default_config() -> CanonSignConfig:
    """Return a fresh default configuration instance."""
    return CanonSignConfig()
