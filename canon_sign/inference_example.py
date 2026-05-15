"""
CanonSign — Inference Example
==============================

Demonstrates end-to-end inference with the CanonSign pipeline:

1. Load or create a model with default config
2. Generate dummy skeleton data
3. Run deterministic normalization
4. Extract canonical embeddings
5. Make sign predictions
6. Visualize before/after canonicalization

Usage:
    python -m canon_sign.inference_example
"""

import os
import sys
import torch
import numpy as np

# Add parent directory to path if running as script
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from canon_sign.config import get_default_config, save_config
from canon_sign.graph_encoder import (
    CanonSignModel,
    GraphCanonicalizationEncoder,
    build_mediapipe_adjacency,
    normalize_adjacency,
    compute_graph_laplacian,
    adjacency_to_edge_index,
)
from canon_sign.normalization import (
    RootCenteredTransform,
    ScaleNormalization,
    OrientationAlignment,
    HandednessCanonicalization,
    DeterministicNormalizationPipeline,
)
from canon_sign.losses import (
    CanonicalConsistencyLoss,
    NTXentLoss,
    TripletCanonLoss,
    CanonSignTotalLoss,
)
from canon_sign.utils import (
    set_reproducibility,
    get_device,
    count_parameters,
    print_model_summary,
    estimate_flops,
    visualize_canonicalization,
    visualize_similarity_heatmap,
)


def create_dummy_skeleton_batch(
    batch_size: int = 4,
    num_frames: int = 60,
    num_joints: int = 75,
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Create a dummy skeleton batch for testing.

    Generates synthetic 3D skeleton data that roughly resembles
    a human body with some variation.

    Args:
        batch_size: Number of samples
        num_frames: Temporal frames
        num_joints: Number of joints
        device: Compute device

    Returns:
        skeleton: [B, T, J, 3]
    """
    # Create base skeleton with body-like structure
    base = torch.randn(1, 1, num_joints, 3, device=device) * 0.3

    # Add temporal variation (motion)
    temporal_motion = torch.randn(1, num_frames, num_joints, 3, device=device) * 0.05

    # Add signer variation
    signer_offsets = torch.randn(batch_size, 1, num_joints, 3, device=device) * 0.1

    # Combine: base body + temporal motion + signer variation
    skeleton = base + temporal_motion + signer_offsets

    # Set specific joint positions for shoulders
    # Joint 11 = left shoulder, Joint 12 = right shoulder
    skeleton[:, :, 11, :] = torch.tensor([-0.2, 0.5, 0.0], device=device)
    skeleton[:, :, 12, :] = torch.tensor([0.2, 0.5, 0.0], device=device)

    # Add small per-frame noise to shoulders for realism
    skeleton[:, :, 11, :] += torch.randn(batch_size, num_frames, 3, device=device) * 0.01
    skeleton[:, :, 12, :] += torch.randn(batch_size, num_frames, 3, device=device) * 0.01

    return skeleton


def demo_normalization_pipeline():
    """Demonstrate the deterministic normalization pipeline."""
    print("\n" + "=" * 70)
    print("  DEMO: Deterministic Normalization Pipeline")
    print("=" * 70)

    config = get_default_config()
    device = get_device("cpu")

    B, T, J = 4, 60, config.skeleton.total_joints
    skeleton = create_dummy_skeleton_batch(B, T, J, device)
    print(f"\n  Input shape:  {skeleton.shape}  (B={B}, T={T}, J={J}, C=3)")

    # ── Step 1: Root-Centered Transform ──
    root_transform = RootCenteredTransform(config.skeleton, config.normalization)
    x_centered = root_transform(skeleton)
    print(f"  After root centering:     {x_centered.shape}")
    print(f"    Root joint value (should be approx 0): {x_centered[:, 0, 11, :].mean().item():.6f}")

    # ── Step 2: Scale Normalization ──
    scale_norm = ScaleNormalization(config.skeleton, config.normalization)
    x_scaled = scale_norm(x_centered)
    print(f"  After scale norm:         {x_scaled.shape}")

    # ── Step 3: Orientation Alignment ──
    orient = OrientationAlignment(config.skeleton, config.normalization)
    x_oriented = orient(x_scaled)
    print(f"  After orientation align:  {x_oriented.shape}")

    # ── Step 4: Handedness Canonicalization ──
    handed = HandednessCanonicalization(config.skeleton, config.normalization)
    x_canon = handed(x_oriented)
    print(f"  After handedness canon:   {x_canon.shape}")

    # ── Full pipeline ──
    pipeline = DeterministicNormalizationPipeline(config)
    x_full = pipeline(skeleton)
    print(f"\n  Full pipeline output:     {x_full.shape}")
    print(f"  Values range: [{x_full.min().item():.3f}, {x_full.max().item():.3f}]")


def demo_graph_construction():
    """Demonstrate graph construction utilities."""
    print("\n" + "=" * 70)
    print("  DEMO: Graph Construction")
    print("=" * 70)

    config = get_default_config()
    J = config.skeleton.total_joints

    # Adjacency matrix
    A = build_mediapipe_adjacency(config.skeleton)
    print(f"\n  Adjacency matrix shape:     {A.shape}")
    print(f"  Non-zero entries:           {A.nonzero().shape[0]}")
    print(f"  Sparsity:                   {1.0 - A.sum().item() / (J * J):.4f}")

    # Normalized adjacency
    A_norm = normalize_adjacency(A)
    print(f"  Normalized adjacency range: [{A_norm.min().item():.4f}, {A_norm.max().item():.4f}]")

    # Laplacian
    L = compute_graph_laplacian(A)
    print(f"  Laplacian shape:            {L.shape}")
    print(f"  Laplacian trace:            {L.trace().item():.4f}")

    # Edge index
    edge_index = adjacency_to_edge_index(A)
    print(f"  Edge index shape:           {edge_index.shape}")
    print(f"  Number of edges:            {edge_index.shape[1]}")


def demo_encoder():
    """Demonstrate the Graph Canonicalization Encoder."""
    print("\n" + "=" * 70)
    print("  DEMO: Graph Canonicalization Encoder")
    print("=" * 70)

    config = get_default_config()
    config.training.num_classes = 10
    device = get_device("cpu")

    B, T, J = 4, 60, config.skeleton.total_joints

    # Build full model
    model = CanonSignModel(config).to(device)
    model.eval()

    # Count parameters
    total_params = count_parameters(model)
    print(f"\n  Total trainable parameters: {total_params:,}")

    # Create input
    skeleton = create_dummy_skeleton_batch(B, T, J, device)
    mask = torch.ones(B, T, device=device)
    mask[:, -10:] = 0  # simulate padding

    print(f"\n  Input:  skeleton={skeleton.shape}, mask={mask.shape}")

    # Forward pass
    with torch.no_grad():
        outputs = model(skeleton, return_logits=True, mask=mask)

    z = outputs["z_canonical"]
    logits = outputs["logits"]
    features = outputs["features"]

    print(f"  Output: z_canonical={z.shape}, logits={logits.shape}")
    print(f"          features={features.shape}")
    print(f"  Embedding L2 norm: {torch.norm(z, dim=-1).mean().item():.4f} (should be ~1.0)")

    # Predicted classes
    preds = logits.argmax(dim=-1)
    print(f"  Predicted classes: {preds.tolist()}")


def demo_losses():
    """Demonstrate loss computation."""
    print("\n" + "=" * 70)
    print("  DEMO: Loss Functions")
    print("=" * 70)

    config = get_default_config()
    config.training.num_classes = 5

    B, D = 8, 256
    num_classes = 5

    # Simulated data
    z = torch.randn(B, D)
    z = torch.nn.functional.normalize(z, dim=-1)
    logits = torch.randn(B, num_classes)
    sign_labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    signer_labels = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1])

    # Individual losses
    canon_loss = CanonicalConsistencyLoss(norm="l2")
    l_canon = canon_loss(z, sign_labels, signer_labels)
    print(f"\n  Canonical Consistency Loss: {l_canon.item():.4f}")

    ntxent_loss = NTXentLoss(temperature=0.07)
    l_ntxent = ntxent_loss(z, sign_labels, signer_labels)
    print(f"  NT-Xent Loss:              {l_ntxent.item():.4f}")

    triplet_loss = TripletCanonLoss(margin=1.0, hard_mining=True)
    l_triplet = triplet_loss(z, sign_labels, signer_labels)
    print(f"  Triplet Loss:              {l_triplet.item():.4f}")

    # Total loss
    total_loss = CanonSignTotalLoss(config.loss)
    loss_dict = total_loss(logits, z, sign_labels, signer_labels)
    print(f"\n  Total Loss Breakdown:")
    for key, val in loss_dict.items():
        print(f"    {key:>10s}: {val.item():.4f}")


def demo_full_pipeline():
    """Demonstrate the full end-to-end pipeline."""
    print("\n" + "=" * 70)
    print("  DEMO: Full End-to-End Pipeline")
    print("=" * 70)

    config = get_default_config()
    config.training.num_classes = 10
    device = get_device("cpu")

    B, T, J = 2, 50, config.skeleton.total_joints
    skeleton = create_dummy_skeleton_batch(B, T, J, device)

    print(f"\n  +-- Input: raw skeleton {skeleton.shape}")
    print(f"  |")

    # Normalization
    norm = DeterministicNormalizationPipeline(config)
    x_norm = norm(skeleton)
    print(f"  +-- After normalization: {x_norm.shape}")
    print(f"  |    range: [{x_norm.min():.3f}, {x_norm.max():.3f}]")

    # Encoder
    encoder = GraphCanonicalizationEncoder(config).to(device)
    encoder.eval()
    with torch.no_grad():
        out = encoder(x_norm, return_logits=True)

    z = out["z_canonical"]
    logits = out["logits"]
    print(f"  |")
    print(f"  +-- Canonical embedding: {z.shape}")
    print(f"  |    L2 norm: {torch.norm(z, dim=-1)}")
    print(f"  |")
    print(f"  +-- Classification logits: {logits.shape}")
    print(f"       Predictions: {logits.argmax(dim=-1).tolist()}")

    # Shape flow summary
    print(f"\n  === Tensor Shape Flow ===")
    print(f"  Raw input:          [B={B}, T={T}, J={J}, C=3]")
    print(f"  After norm:         [B={B}, T={T}, J={J}, C=3]")
    print(f"  Encoder internal:   [B={B}, C=256, T={T}, J={J}]")
    print(f"  After pooling:      [B={B}, C=256]")
    print(f"  Canonical z:        [B={B}, D=256]")
    print(f"  Class logits:       [B={B}, K={config.training.num_classes}]")


def main():
    print("+" + "=" * 68 + "+")
    print("|" + " CanonSign -- Stage 3 Inference Demo".center(68) + "|")
    print("|" + " Learnable Spatial Canonicalization".center(68) + "|")
    print("+" + "=" * 68 + "+")

    set_reproducibility(42)

    demo_normalization_pipeline()
    demo_graph_construction()
    demo_encoder()
    demo_losses()
    demo_full_pipeline()

    print("\n" + "=" * 70)
    print("  All demos completed successfully!")
    print("=" * 70)


if __name__ == "__main__":
    main()
