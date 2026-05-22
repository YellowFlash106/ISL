"""
CanonSign — Graph Canonicalization Encoder
==========================================

The core learnable module of Stage 3. Implements a Spatial-Temporal Graph
Convolutional Network (ST-GCN) that learns to project signer-specific
skeletal motion into a signer-invariant canonical latent geometry space.

Architecture:
    Input Skeleton [B, T, J, 3]
        -> Spatial-Temporal Graph Convolution
        -> Temporal Convolution
        -> Residual ST-GCN Blocks (×N)
        -> Global Temporal Pooling
        -> Projection Head (MLP)
        -> Canonical Latent Embedding z [B, D]

Key features:
    - ST-GCN style message passing over skeleton graph
    - Learnable adjacency refinement
    - Residual connections with batch normalization
    - Multi-scale temporal convolutions
    - MediaPipe Holistic topology support
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple

from .config import (
    CanonSignConfig,
    EncoderConfig,
    SkeletonConfig,
    MEDIAPIPE_BODY_EDGES,
    MEDIAPIPE_HAND_EDGES,
)


# ──────────────────────────────────────────────────────────────────────────────
# Graph Construction Utilities
# ──────────────────────────────────────────────────────────────────────────────

def build_mediapipe_adjacency(
    skeleton_cfg: SkeletonConfig,
) -> torch.Tensor:
    """
    Build the adjacency matrix for the MediaPipe Holistic skeleton.

    Constructs a symmetric binary adjacency matrix with self-loops
    based on the skeleton topology (body + optional hands + optional face).

    Args:
        skeleton_cfg: Skeleton configuration

    Returns:
        A: Adjacency matrix [J, J] (float32)
    """
    J = skeleton_cfg.total_joints
    A = torch.zeros(J, J, dtype=torch.float32)

    # --- Body edges ---
    for (i, j) in MEDIAPIPE_BODY_EDGES:
        if i < skeleton_cfg.num_body_joints and j < skeleton_cfg.num_body_joints:
            A[i, j] = 1.0
            A[j, i] = 1.0

    # --- Hand edges (offset by body joint count) ---
    if skeleton_cfg.use_hands:
        body_j = skeleton_cfg.num_body_joints
        hand_j = skeleton_cfg.num_hand_joints

        for hand_offset_idx, hand_start in enumerate([body_j, body_j + hand_j]):
            for (i, j) in MEDIAPIPE_HAND_EDGES:
                src = hand_start + i
                dst = hand_start + j
                if src < J and dst < J:
                    A[src, dst] = 1.0
                    A[dst, src] = 1.0

            # Connect hand root (wrist) to body wrist
            if hand_offset_idx == 0:
                # Left hand -> left wrist (body joint 15)
                body_wrist = skeleton_cfg.left_wrist_idx
            else:
                # Right hand -> right wrist (body joint 16)
                body_wrist = skeleton_cfg.right_wrist_idx

            if body_wrist < skeleton_cfg.num_body_joints and hand_start < J:
                A[body_wrist, hand_start] = 1.0
                A[hand_start, body_wrist] = 1.0

    # --- Self-loops ---
    A += torch.eye(J, dtype=torch.float32)

    return A


def normalize_adjacency(A: torch.Tensor) -> torch.Tensor:
    """
    Symmetric normalization of the adjacency matrix.

    Formula: Â = D^(-1/2) · A · D^(-1/2)
    where D is the degree matrix.

    Args:
        A: Adjacency matrix [J, J]

    Returns:
        A_norm: Normalized adjacency matrix [J, J]
    """
    D = A.sum(dim=1)                                        # [J]
    D_inv_sqrt = torch.pow(D.clamp(min=1e-8), -0.5)        # [J]
    D_inv_sqrt = torch.diag(D_inv_sqrt)                     # [J, J]
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt                    # [J, J]
    return A_norm


def compute_graph_laplacian(A: torch.Tensor) -> torch.Tensor:
    """
    Compute the normalized graph Laplacian.

    L = I - D^(-1/2) · A · D^(-1/2)

    Args:
        A: Adjacency matrix [J, J]

    Returns:
        L: Normalized Laplacian [J, J]
    """
    A_norm = normalize_adjacency(A)
    L = torch.eye(A.size(0), device=A.device, dtype=A.dtype) - A_norm
    return L


def adjacency_to_edge_index(A: torch.Tensor) -> torch.Tensor:
    """
    Convert adjacency matrix to COO edge index format (for PyG compatibility).

    Args:
        A: Adjacency matrix [J, J]

    Returns:
        edge_index: Edge index tensor [2, E]
    """
    src, dst = torch.nonzero(A, as_tuple=True)
    edge_index = torch.stack([src, dst], dim=0)  # [2, E]
    return edge_index


# ──────────────────────────────────────────────────────────────────────────────
# Spatial Graph Convolution
# ──────────────────────────────────────────────────────────────────────────────

class SpatialGraphConv(nn.Module):
    """
    Spatial Graph Convolution Layer.

    Performs graph convolution over the spatial skeleton structure
    at each time step independently.

    Formula:
        H' = σ( Â · H · W )

    where Â is the normalized adjacency and W is a learnable weight.

    Input:  [B, C_in, T, J]
    Output: [B, C_out, T, J]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: torch.Tensor,
        learnable: bool = True,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Number of partitions (spatial config) — using single adjacency here
        num_joints = A.size(0)

        # Normalized adjacency as buffer (not a parameter, moves with model)
        A_norm = normalize_adjacency(A)
        self.register_buffer("A_fixed", A_norm)  # [J, J]

        # Learnable adjacency residual
        self.learnable = learnable
        if learnable:
            self.A_learnable = nn.Parameter(
                torch.zeros_like(A_norm) + 1e-6
            )  # [J, J]

        # Convolution implemented as 1×1 conv over the channel dimension
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input features [B, C_in, T, J]

        Returns:
            out: Output features [B, C_out, T, J]
        """
        # Effective adjacency
        A_eff = self.A_fixed  # [J, J]
        if self.learnable:
            A_eff = A_eff + self.A_learnable  # [J, J]

        # Graph convolution: multiply features with adjacency
        # x: [B, C, T, J] -> aggregate neighbor info
        # A_eff: [J, J] -> x @ A_eff^T = neighbor aggregation
        x = torch.einsum("bctj,jk->bctk", x, A_eff)  # [B, C_in, T, J]

        # Channel projection
        x = self.conv(x)  # [B, C_out, T, J]
        return x


# ──────────────────────────────────────────────────────────────────────────────
# Temporal Convolution
# ──────────────────────────────────────────────────────────────────────────────

class TemporalConv(nn.Module):
    """
    Temporal Convolution Block.

    Applies 1D temporal convolution along the time axis for each joint
    independently, enabling the model to capture motion dynamics.

    Architecture:
        Conv2d (kernel: [K, 1]) -> BatchNorm -> ReLU -> Dropout

    Input:  [B, C_in, T, J]
    Output: [B, C_out, T, J]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 9,
        stride: int = 1,
        padding: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(kernel_size, 1),
            stride=(stride, 1),
            padding=(padding, 0),
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C_in, T, J]

        Returns:
            out: [B, C_out, T, J]
        """
        x = self.conv(x)       # [B, C_out, T, J]
        x = self.bn(x)         # [B, C_out, T, J]
        x = F.relu(x, inplace=True)
        x = self.dropout(x)
        return x


# ──────────────────────────────────────────────────────────────────────────────
# Spatial-Temporal Graph Convolution Block
# ──────────────────────────────────────────────────────────────────────────────

class SpatialTemporalGraphConv(nn.Module):
    """
    Spatial-Temporal Graph Convolution (ST-GCN) Layer.

    Combines spatial graph convolution with temporal convolution
    in a single block with residual connection.

    Architecture:
        Input
          ├-> SpatialGraphConv -> BN -> ReLU
          │                         ↓
          │                  TemporalConv -> BN -> Dropout
          │                         ↓
          └────── Residual ────-> (+) -> ReLU
                                  ↓
                                Output

    Input:  [B, C_in, T, J]
    Output: [B, C_out, T, J]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: torch.Tensor,
        temporal_kernel_size: int = 9,
        stride: int = 1,
        dropout: float = 0.0,
        use_residual: bool = True,
        learnable_adjacency: bool = True,
    ):
        super().__init__()

        # Spatial graph convolution
        self.gcn = SpatialGraphConv(
            in_channels, out_channels, A,
            learnable=learnable_adjacency,
        )
        self.gcn_bn = nn.BatchNorm2d(out_channels)

        # Temporal convolution
        padding = (temporal_kernel_size - 1) // 2
        self.tcn = TemporalConv(
            out_channels, out_channels,
            kernel_size=temporal_kernel_size,
            stride=stride,
            padding=padding,
            dropout=dropout,
        )

        # Residual connection
        self.use_residual = use_residual
        if use_residual:
            if in_channels != out_channels or stride != 1:
                self.residual = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=1,
                              stride=(stride, 1), bias=False),
                    nn.BatchNorm2d(out_channels),
                )
            else:
                self.residual = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C_in, T, J]

        Returns:
            out: [B, C_out, T, J]
        """
        # Residual path
        res = self.residual(x) if self.use_residual else 0

        # Spatial graph convolution
        x = self.gcn(x)         # [B, C_out, T, J]
        x = self.gcn_bn(x)      # [B, C_out, T, J]
        x = F.relu(x, inplace=True)

        # Temporal convolution
        x = self.tcn(x)         # [B, C_out, T, J]

        # Residual addition
        x = x + res             # [B, C_out, T, J]
        x = self.relu(x)

        return x


# ──────────────────────────────────────────────────────────────────────────────
# ST-GCN Block (stacked layers)
# ──────────────────────────────────────────────────────────────────────────────

class STGCNBlock(nn.Module):
    """
    A sequence of Spatial-Temporal Graph Convolution layers forming
    a single residual block with consistent channel dimensions.

    Input:  [B, C_in, T, J]
    Output: [B, C_out, T, J]
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: torch.Tensor,
        num_layers: int = 2,
        temporal_kernel_size: int = 9,
        dropout: float = 0.0,
        learnable_adjacency: bool = True,
    ):
        super().__init__()
        layers = []
        for i in range(num_layers):
            c_in = in_channels if i == 0 else out_channels
            layers.append(
                SpatialTemporalGraphConv(
                    c_in, out_channels, A,
                    temporal_kernel_size=temporal_kernel_size,
                    dropout=dropout,
                    use_residual=True,
                    learnable_adjacency=learnable_adjacency,
                )
            )
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


# ──────────────────────────────────────────────────────────────────────────────
# Projection Head
# ──────────────────────────────────────────────────────────────────────────────

class ProjectionHead(nn.Module):
    """
    MLP Projection Head for mapping pooled features into the
    canonical latent embedding space.

    Architecture:
        Linear -> BN -> ReLU -> Dropout -> Linear

    Input:  [B, C_in]
    Output: [B, embedding_dim]
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 512,
        embedding_dim: int = 256,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Pooled features [B, C_in]

        Returns:
            z: Canonical embedding [B, embedding_dim]
        """
        return self.net(x)


# ──────────────────────────────────────────────────────────────────────────────
# Classification Head
# ──────────────────────────────────────────────────────────────────────────────

class ClassificationHead(nn.Module):
    """
    Linear classification head on top of canonical embeddings.

    Input:  [B, embedding_dim]
    Output: [B, num_classes]
    """

    def __init__(self, embedding_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, num_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.head(z)


# ──────────────────────────────────────────────────────────────────────────────
# Graph Canonicalization Encoder (Main Module)
# ──────────────────────────────────────────────────────────────────────────────

class GraphCanonicalizationEncoder(nn.Module):
    """
    Graph Canonicalization Encoder — The core learnable module.

    Learns to project signer-specific normalized skeleton sequences
    into a shared signer-invariant canonical latent geometry space.

    Full Architecture:
        Input [B, T, J, 3]
          -> Reshape to [B, 3, T, J]
          -> Input BatchNorm
          -> ST-GCN Block 1 (3 -> 64)
          -> ST-GCN Block 2 (64 -> 128)
          -> ST-GCN Block 3 (128 -> 256)
          -> ST-GCN Block 4 (256 -> 256)
          -> Global Average Pooling (temporal + spatial)
          -> Projection Head (256 -> 512 -> 256)
          -> z_canonical [B, 256]

    Also provides a classification head for supervised training.

    Args:
        config: CanonSignConfig with encoder, skeleton, and training settings

    Returns:
        z_canonical: Signer-invariant latent embedding [B, D]
        logits: Class predictions [B, num_classes] (if classify=True)
    """

    def __init__(self, config: CanonSignConfig):
        super().__init__()

        enc = config.encoder
        skel = config.skeleton
        num_joints = skel.total_joints
        self.num_joints = num_joints

        # ── Build adjacency matrix ──
        A = build_mediapipe_adjacency(skel)  # [J, J]
        self.register_buffer("adjacency", A)

        # Store edge index for potential PyG interop
        edge_index = adjacency_to_edge_index(A)
        self.register_buffer("edge_index", edge_index)

        # Store Laplacian for spectral analysis
        L = compute_graph_laplacian(A)
        self.register_buffer("laplacian", L)

        # ── Input batch normalization ──
        self.input_bn = nn.BatchNorm1d(enc.in_channels * num_joints)

        # ── ST-GCN backbone ──
        channels = [enc.in_channels] + enc.hidden_channels  # e.g. [3, 64, 128, 256, 256]
        self.stgcn_blocks = nn.ModuleList()
        for i in range(enc.num_stgcn_blocks):
            self.stgcn_blocks.append(
                STGCNBlock(
                    in_channels=channels[i],
                    out_channels=channels[i + 1],
                    A=A,
                    num_layers=2,
                    temporal_kernel_size=enc.temporal_kernel_size,
                    dropout=enc.dropout,
                    learnable_adjacency=enc.learnable_adjacency,
                )
            )

        # ── Projection head -> canonical embedding ──
        final_channels = channels[-1]
        self.projection_head = ProjectionHead(
            in_features=final_channels,
            hidden_dim=enc.projection_hidden_dim,
            embedding_dim=enc.embedding_dim,
            dropout=enc.dropout,
        )

        # ── Classification head ──
        self.classifier = ClassificationHead(
            embedding_dim=enc.embedding_dim,
            num_classes=config.training.num_classes,
            dropout=enc.dropout,
        )

        # ── Weight initialization ──
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize weights using Kaiming uniform for conv layers."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(
        self,
        x: torch.Tensor,
        return_logits: bool = True,
        mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Forward pass through the Graph Canonicalization Encoder.

        Args:
            x: Normalized skeleton sequence [B, T, J, 3]
            return_logits: If True, also compute class logits
            mask: Optional temporal mask [B, T] — 1 for valid, 0 for padded

        Returns:
            Dictionary with:
                - "z_canonical": Canonical embedding [B, D]
                - "logits": Class logits [B, num_classes] (if return_logits)
                - "features": Final feature map [B, C, T, J] (for analysis)
        """
        B, T, J, C = x.shape

        # ── Reshape: [B, T, J, C] -> [B, C, T, J] ──
        x = x.permute(0, 3, 1, 2).contiguous()  # [B, 3, T, J]

        # ── Input batch normalization ──
        # Flatten spatial dims for BN: [B, C*J, T]
        x_flat = x.reshape(B, C * J, T)          # [B, C*J, T]
        x_flat = self.input_bn(x_flat)            # [B, C*J, T]
        x = x_flat.reshape(B, C, T, J)           # [B, C, T, J]

        # ── ST-GCN blocks ──
        for block in self.stgcn_blocks:
            x = block(x)  # [B, C_i, T, J]

        features = x  # save for analysis

        # ── Global Average Pooling ──
        if mask is not None:
            # Masked temporal average pooling
            # mask: [B, T] -> [B, 1, T, 1]
            mask_expanded = mask.unsqueeze(1).unsqueeze(-1).float()  # [B, 1, T, 1]
            x = (x * mask_expanded).sum(dim=2) / mask_expanded.sum(dim=2).clamp(min=1)  # [B, C, J]
        else:
            x = x.mean(dim=2)  # [B, C, J] — temporal pooling

        x = x.mean(dim=2)  # [B, C] — spatial pooling

        # ── Projection head -> canonical embedding ──
        z_canonical = self.projection_head(x)  # [B, D]

        # ── L2 normalize the embedding ──
        z_canonical = F.normalize(z_canonical, p=2, dim=-1)  # [B, D]

        result = {"z_canonical": z_canonical, "features": features}

        if return_logits:
            logits = self.classifier(z_canonical)  # [B, num_classes]
            result["logits"] = logits

        return result


# ──────────────────────────────────────────────────────────────────────────────
# Full CanonSign Model (Normalization + Encoder)
# ──────────────────────────────────────────────────────────────────────────────

class CanonSignModel(nn.Module):
    """
    Complete CanonSign Pipeline Model.

    Integrates deterministic normalization with the learnable
    Graph Canonicalization Encoder into a single end-to-end module.

    Input:  Raw 3D skeletal graph [B, T, J, 3]
    Output: Canonical embedding z [B, D] + logits [B, num_classes]
    """

    def __init__(self, config: CanonSignConfig):
        super().__init__()
        self.normalization = DeterministicNormalizationPipeline(config)
        self.encoder = GraphCanonicalizationEncoder(config)

    def forward(
        self,
        x: torch.Tensor,
        return_logits: bool = True,
        mask: Optional[torch.Tensor] = None,
        force_mirror: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        End-to-end forward pass.

        Args:
            x: Raw skeleton [B, T, J, 3]
            return_logits: Whether to compute classification logits
            mask: Temporal mask [B, T]
            force_mirror: Handedness override [B]

        Returns:
            Dict with z_canonical, logits, features
        """
        x_norm = self.normalization(x, force_mirror=force_mirror)
        return self.encoder(x_norm, return_logits=return_logits, mask=mask)


# Import here to avoid circular imports
from .normalization import DeterministicNormalizationPipeline
