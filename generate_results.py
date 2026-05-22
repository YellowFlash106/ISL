"""
CanonSign — Generate Result Graphs
===================================
Trains a lightweight model on dummy data (CPU-friendly) and produces graphs:
  1. Training & Validation Loss curves
  2. Training & Validation Accuracy curves
  3. Learning Rate schedule
  4. Combined training dashboard (2x2)
  5. t-SNE embeddings by sign class
  6. t-SNE embeddings by signer
  7. Cosine similarity heatmap
  8. Before vs After canonicalization skeleton plot

Usage:
    python generate_results.py
"""

import os, sys, numpy as np, torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

from canon_sign.config import get_default_config, save_config
from canon_sign.dataset import (
    CanonSignDataset, create_dataloader, split_dataset, generate_dummy_dataset,
)
from canon_sign.train import CanonSignTrainer
from canon_sign.normalization import DeterministicNormalizationPipeline
from canon_sign.utils import (
    set_reproducibility, visualize_tsne,
    visualize_similarity_heatmap, visualize_canonicalization,
)


def plot_loss_curves(history, save_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.plot(epochs, history["train_loss"], "o-", color="#2196F3", label="Train Loss", lw=2, ms=5)
    if history["val_loss"]:
        ax.plot(epochs, history["val_loss"], "s-", color="#F44336", label="Val Loss", lw=2, ms=5)
    ax.set_title("CanonSign — Training & Validation Loss", fontsize=16, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=13); ax.set_ylabel("Loss", fontsize=13)
    ax.legend(fontsize=12); ax.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[Graph] Loss curves -> {save_path}")


def plot_accuracy_curves(history, save_path):
    epochs = range(1, len(history["train_acc"]) + 1)
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    ax.plot(epochs, [a*100 for a in history["train_acc"]], "o-", color="#4CAF50", label="Train Acc", lw=2, ms=5)
    if history["val_acc"]:
        ax.plot(epochs, [a*100 for a in history["val_acc"]], "s-", color="#FF9800", label="Val Acc", lw=2, ms=5)
    ax.set_title("CanonSign — Training & Validation Accuracy", fontsize=16, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=13); ax.set_ylabel("Accuracy (%)", fontsize=13)
    ax.legend(fontsize=12); ax.grid(True, alpha=0.3); ax.set_ylim(0, 105)
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[Graph] Accuracy curves -> {save_path}")


def plot_lr_schedule(history, save_path):
    epochs = range(1, len(history["lr"]) + 1)
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    ax.plot(epochs, history["lr"], "D-", color="#9C27B0", lw=2, ms=5)
    ax.set_title("CanonSign — Learning Rate Schedule", fontsize=16, fontweight="bold")
    ax.set_xlabel("Epoch", fontsize=13); ax.set_ylabel("Learning Rate", fontsize=13)
    ax.grid(True, alpha=0.3); ax.ticklabel_format(style="sci", axis="y", scilimits=(0,0))
    plt.tight_layout(); plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[Graph] LR schedule -> {save_path}")


def plot_combined_dashboard(history, save_path):
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), dpi=150)
    fig.suptitle("CanonSign — Training Dashboard", fontsize=20, fontweight="bold", y=0.98)

    ax = axes[0, 0]
    ax.plot(epochs, history["train_loss"], "o-", color="#2196F3", label="Train", lw=2)
    if history["val_loss"]:
        ax.plot(epochs, history["val_loss"], "s-", color="#F44336", label="Val", lw=2)
    ax.set_title("Loss", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(epochs, [a*100 for a in history["train_acc"]], "o-", color="#4CAF50", label="Train", lw=2)
    if history["val_acc"]:
        ax.plot(epochs, [a*100 for a in history["val_acc"]], "s-", color="#FF9800", label="Val", lw=2)
    ax.set_title("Accuracy", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)"); ax.legend(); ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 105)

    ax = axes[1, 0]
    ax.plot(epochs, history["lr"], "D-", color="#9C27B0", lw=2)
    ax.set_title("Learning Rate", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("LR"); ax.grid(True, alpha=0.3)
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0,0))

    ax = axes[1, 1]
    ax.plot(epochs, history["train_loss"], "o-", color="#2196F3", label="Total Loss", lw=2)
    ax.fill_between(epochs, 0, history["train_loss"], alpha=0.15, color="#2196F3")
    ax.set_title("Train Loss (Area)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss"); ax.legend(); ax.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(save_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"[Graph] Dashboard -> {save_path}")


def main():
    print("=" * 70)
    print("  CanonSign — Result Generation (lightweight CPU mode)")
    print("=" * 70)

    config = get_default_config()
    set_reproducibility(config.training.seed)

    # ── SHRINK model for CPU speed ──
    # hidden_channels list length must == num_stgcn_blocks
    config.encoder.hidden_channels = [16, 32]
    config.encoder.num_stgcn_blocks = 2
    config.encoder.embedding_dim = 64
    config.encoder.projection_hidden_dim = 128
    config.encoder.dropout = 0.1

    # Use body-only skeleton (33 joints, no hands) for speed
    config.skeleton.use_hands = False
    config.skeleton.use_face = False
    # total_joints is a computed property: 33 (body only)

    config.dataset.max_seq_length = 30
    config.dataset.min_seq_length = 5

    # ── Small dummy dataset ──
    num_joints = config.skeleton.total_joints  # 33
    dummy_root = os.path.join(PROJECT_ROOT, "dataset_dummy")
    generate_dummy_dataset(
        root=dummy_root, num_signs=5, num_signers=2,
        samples_per_signer=8, num_joints=num_joints,
    )
    config.dataset.data_root = dummy_root
    config.training.num_classes = 5
    config.training.num_epochs = 10
    config.training.warmup_epochs = 2
    config.dataset.batch_size = 8
    config.dataset.pin_memory = False
    config.dataset.num_workers = 0
    config.training.use_mixed_precision = False
    config.training.log_every_n_steps = 1

    # ── Dataset ──
    full_dataset = CanonSignDataset(
        data_root=config.dataset.data_root,
        max_seq_length=config.dataset.max_seq_length,
        min_seq_length=config.dataset.min_seq_length,
        augment=False, augment_cfg=config.dataset,
    )
    config.training.num_classes = full_dataset.num_signs
    train_set, val_set, test_set = split_dataset(
        full_dataset, train_ratio=0.7, val_ratio=0.15, seed=config.training.seed,
    )
    print(f"[Dataset] Train: {len(train_set)} | Val: {len(val_set)} | Test: {len(test_set)}")

    train_loader = create_dataloader(train_set, batch_size=8, shuffle=True, num_workers=0, drop_last=True, pin_memory=False)
    val_loader = create_dataloader(val_set, batch_size=8, shuffle=False, num_workers=0, pin_memory=False)

    # ── Train ──
    trainer = CanonSignTrainer(config)
    history = trainer.fit(train_loader, val_loader)

    # ── GRAPHS ──
    print("\n[Generating graphs...]")
    plot_loss_curves(history, os.path.join(RESULTS_DIR, "loss_curves.png"))
    plot_accuracy_curves(history, os.path.join(RESULTS_DIR, "accuracy_curves.png"))
    plot_lr_schedule(history, os.path.join(RESULTS_DIR, "lr_schedule.png"))
    plot_combined_dashboard(history, os.path.join(RESULTS_DIR, "training_dashboard.png"))

    # ── Embeddings ──
    print("[Extracting embeddings...]")
    all_loader = create_dataloader(full_dataset, batch_size=8, shuffle=False, num_workers=0, pin_memory=False)
    embeddings, sign_labels, signer_labels = trainer.extract_embeddings(all_loader)

    perp = min(10, max(2, len(embeddings) // 4))
    visualize_tsne(embeddings, sign_labels,
        output_path=os.path.join(RESULTS_DIR, "tsne_by_sign.png"),
        perplexity=perp, title="Canonical Embeddings by Sign Class",
        label_names=full_dataset.idx_to_sign)
    visualize_tsne(embeddings, signer_labels,
        output_path=os.path.join(RESULTS_DIR, "tsne_by_signer.png"),
        perplexity=perp, title="Canonical Embeddings by Signer",
        label_names=full_dataset.idx_to_signer)

    visualize_similarity_heatmap(embeddings, sign_labels,
        output_path=os.path.join(RESULTS_DIR, "similarity_heatmap.png"))

    sample = full_dataset[0]
    raw_skel = sample["skeleton"].unsqueeze(0)
    norm_pipeline = DeterministicNormalizationPipeline(config)
    canon_skel = norm_pipeline(raw_skel)
    visualize_canonicalization(raw_skel[0].numpy(), canon_skel[0].numpy(), frame_idx=0,
        output_path=os.path.join(RESULTS_DIR, "canonicalization_comparison.png"))

    print("\n" + "=" * 70)
    print("  ALL RESULT GRAPHS GENERATED!")
    print("=" * 70)
    print(f"  Output: {RESULTS_DIR}")
    for f in sorted(os.listdir(RESULTS_DIR)):
        sz = os.path.getsize(os.path.join(RESULTS_DIR, f)) / 1024
        print(f"    . {f}  ({sz:.1f} KB)")


if __name__ == "__main__":
    main()
