"""
CanonSign — Utility Functions
==============================

General-purpose utilities for the CanonSign pipeline:

1. Reproducibility & Device Management
2. Model Analysis (parameter count, FLOPs estimation, summary)
3. Checkpoint Management
4. Visualization (t-SNE, skeleton plots, heatmaps, animation export)
5. Metrics and Logging Helpers
"""

from __future__ import annotations

import os
import random
import time
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple

# Conditional imports for visualization (graceful fallback)
try:
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    from mpl_toolkits.mplot3d import Axes3D
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    from sklearn.manifold import TSNE
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False


# ──────────────────────────────────────────────────────────────────────────────
# 1. Reproducibility & Device
# ──────────────────────────────────────────────────────────────────────────────

def set_reproducibility(seed: int = 42) -> None:
    """
    Set all random seeds for reproducibility.

    Configures Python, NumPy, PyTorch (CPU + CUDA), and cuDNN.

    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)
    print(f"[Reproducibility] All seeds set to {seed}")


def get_device(preference: str = "auto") -> torch.device:
    """
    Get the compute device.

    Args:
        preference: "auto", "cuda", "cpu", or "cuda:N"

    Returns:
        torch.device
    """
    if preference == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(preference)

    if device.type == "cuda":
        print(f"[Device] Using GPU: {torch.cuda.get_device_name(device)}")
        print(f"  Memory: {torch.cuda.get_device_properties(device).total_mem / 1e9:.1f} GB")
    else:
        print("[Device] Using CPU")

    return device


# ──────────────────────────────────────────────────────────────────────────────
# 2. Model Analysis
# ──────────────────────────────────────────────────────────────────────────────

def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """
    Count model parameters.

    Args:
        model: PyTorch module
        trainable_only: If True, count only trainable parameters

    Returns:
        Total parameter count
    """
    if trainable_only:
        total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        total = sum(p.numel() for p in model.parameters())
    return total


def print_model_summary(model: nn.Module, input_shape: Optional[Tuple] = None) -> None:
    """
    Print a comprehensive model summary including layer names,
    parameter counts, and shapes.

    Args:
        model: PyTorch module
        input_shape: Optional input shape for forward pass tracing
    """
    trainable = count_parameters(model, trainable_only=True)
    total = count_parameters(model, trainable_only=False)

    print("=" * 80)
    print(f"  CanonSign Model Summary")
    print("=" * 80)

    # Print layer-by-layer info
    max_name_len = max(len(name) for name, _ in model.named_parameters()) if list(model.named_parameters()) else 20
    header_fmt = f"  {{:<{max_name_len + 5}}} {{:<25}} {{:<15}}"
    print(header_fmt.format("Parameter", "Shape", "Count"))
    print("-" * 80)

    for name, param in model.named_parameters():
        shape_str = str(list(param.shape))
        count_str = f"{param.numel():,}"
        trainable_str = "Y" if param.requires_grad else "N"
        line_fmt = f"  {{:<{max_name_len + 5}}} {{:<25}} {{:<15}} {{}}"
        print(line_fmt.format(name, shape_str, count_str, trainable_str))

    print("-" * 80)
    print(f"  Total Parameters:     {total:>12,}")
    print(f"  Trainable Parameters: {trainable:>12,}")
    print(f"  Non-trainable:        {total - trainable:>12,}")
    print(f"  Model Size (MB):      {total * 4 / (1024**2):>12.2f}")
    print("=" * 80)


def estimate_flops(
    model: nn.Module,
    input_shape: Tuple[int, ...] = (1, 100, 75, 3),
    device: torch.device = torch.device("cpu"),
) -> int:
    """
    Estimate FLOPs (floating point operations) for the model.

    Uses a simple heuristic based on layer types:
        - Conv2d: 2 * K * K * C_in * C_out * H_out * W_out
        - Linear: 2 * in_features * out_features
        - BatchNorm: 2 * num_features

    Args:
        model: PyTorch module
        input_shape: Input tensor shape (B, T, J, C)
        device: Compute device

    Returns:
        Estimated total FLOPs
    """
    total_flops = 0

    # Hook-based FLOPs counting
    flop_counts = {}

    def hook_fn(name):
        def hook(module, input, output):
            if isinstance(module, nn.Conv2d):
                batch = input[0].shape[0]
                out_h, out_w = output.shape[2], output.shape[3]
                kernel_ops = module.kernel_size[0] * module.kernel_size[1] * module.in_channels
                flops = 2 * kernel_ops * module.out_channels * out_h * out_w * batch
                flop_counts[name] = flops
            elif isinstance(module, nn.Linear):
                batch = input[0].shape[0]
                flops = 2 * module.in_features * module.out_features * batch
                flop_counts[name] = flops
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                flops = 2 * input[0].numel()
                flop_counts[name] = flops
        return hook

    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.BatchNorm1d)):
            hooks.append(module.register_forward_hook(hook_fn(name)))

    # Forward pass
    model.eval()
    with torch.no_grad():
        dummy_input = torch.randn(*input_shape, device=device)
        try:
            model(dummy_input)
        except Exception:
            pass  # Some models may fail with dummy input shape

    # Remove hooks
    for h in hooks:
        h.remove()

    total_flops = sum(flop_counts.values())

    print(f"[FLOPs] Estimated: {total_flops:,.0f} ({total_flops / 1e9:.2f} GFLOPs)")
    return total_flops


# ──────────────────────────────────────────────────────────────────────────────
# 3. Checkpoint Management
# ──────────────────────────────────────────────────────────────────────────────

def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict,
    path: str,
    scheduler=None,
    scaler=None,
) -> None:
    """
    Save a training checkpoint.

    Args:
        model: Model state
        optimizer: Optimizer state
        epoch: Current epoch
        metrics: Dictionary of metric values
        path: Save path
        scheduler: Optional LR scheduler state
        scaler: Optional GradScaler state (for AMP)
    """
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "metrics": metrics,
    }
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        checkpoint["scaler_state_dict"] = scaler.state_dict()

    torch.save(checkpoint, path)
    print(f"[Checkpoint] Saved epoch {epoch} -> {path}")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    scaler=None,
    device: torch.device = torch.device("cpu"),
) -> Dict:
    """
    Load a training checkpoint.

    Args:
        path: Checkpoint path
        model: Model to load state into
        optimizer: Optional optimizer to restore
        scheduler: Optional scheduler to restore
        scaler: Optional GradScaler to restore
        device: Device to map tensors to

    Returns:
        Checkpoint metadata dict (epoch, metrics)
    """
    checkpoint = torch.load(path, map_location=device, weights_only=False)

    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    print(f"[Checkpoint] Loaded from {path} (epoch {checkpoint.get('epoch', '?')})")
    return checkpoint


class EarlyStopping:
    """
    Early stopping monitor.

    Tracks a metric and signals when training should stop
    if no improvement is observed for `patience` epochs.
    """

    def __init__(self, patience: int = 20, mode: str = "min", min_delta: float = 1e-4):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_value = None
        self.should_stop = False

    def __call__(self, value: float) -> bool:
        """
        Update with new metric value.

        Args:
            value: Current metric value

        Returns:
            True if training should stop
        """
        if self.best_value is None:
            self.best_value = value
            return False

        if self.mode == "min":
            improved = value < self.best_value - self.min_delta
        else:
            improved = value > self.best_value + self.min_delta

        if improved:
            self.best_value = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"[EarlyStopping] No improvement for {self.patience} epochs. Stopping.")
                return True

        return False


class TopKCheckpointManager:
    """
    Keeps only the top-K best checkpoints by a tracked metric.
    """

    def __init__(self, checkpoint_dir: str, k: int = 3, mode: str = "min"):
        self.checkpoint_dir = checkpoint_dir
        self.k = k
        self.mode = mode
        self.checkpoints: List[Tuple[float, str]] = []
        os.makedirs(checkpoint_dir, exist_ok=True)

    def save_if_best(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metric_value: float,
        metrics: Dict,
        scheduler=None,
        scaler=None,
    ) -> bool:
        """
        Save checkpoint if it belongs in the top-K.

        Returns True if saved.
        """
        path = os.path.join(self.checkpoint_dir, f"checkpoint_epoch{epoch:04d}.pt")

        if len(self.checkpoints) < self.k:
            save_checkpoint(model, optimizer, epoch, metrics, path, scheduler, scaler)
            self.checkpoints.append((metric_value, path))
            self.checkpoints.sort(key=lambda x: x[0], reverse=(self.mode == "max"))
            return True

        # Check if better than worst in top-K
        if self.mode == "min":
            worst_val = max(c[0] for c in self.checkpoints)
            is_better = metric_value < worst_val
        else:
            worst_val = min(c[0] for c in self.checkpoints)
            is_better = metric_value > worst_val

        if is_better:
            save_checkpoint(model, optimizer, epoch, metrics, path, scheduler, scaler)
            self.checkpoints.append((metric_value, path))
            self.checkpoints.sort(key=lambda x: x[0], reverse=(self.mode == "max"))

            # Remove worst checkpoint file
            _, worst_path = self.checkpoints.pop()
            if os.path.exists(worst_path):
                os.remove(worst_path)
                print(f"[Checkpoint] Removed {worst_path}")
            return True

        return False


# ──────────────────────────────────────────────────────────────────────────────
# 4. Visualization
# ──────────────────────────────────────────────────────────────────────────────

def visualize_tsne(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_path: str = "tsne_embeddings.png",
    perplexity: float = 30.0,
    n_iter: int = 1000,
    title: str = "Canonical Embedding Space (t-SNE)",
    figsize: Tuple[int, int] = (12, 10),
    dpi: int = 150,
    label_names: Optional[Dict[int, str]] = None,
) -> None:
    """
    Visualize latent embeddings using t-SNE.

    Args:
        embeddings: Feature vectors [N, D]
        labels: Class labels [N]
        output_path: Path to save the figure
        perplexity: t-SNE perplexity
        n_iter: Number of t-SNE iterations
        title: Plot title
        figsize: Figure size
        dpi: Resolution
        label_names: Optional mapping from label index to name
    """
    if not HAS_SKLEARN or not HAS_MATPLOTLIB:
        print("[Visualization] sklearn or matplotlib not available. Skipping t-SNE.")
        return

    print(f"[t-SNE] Computing with perplexity={perplexity}, n_iter={n_iter}...")
    try:
        tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=n_iter, random_state=42)
    except TypeError:
        tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter, random_state=42)
    coords = tsne.fit_transform(embeddings)  # [N, 2]

    unique_labels = np.unique(labels)
    cmap = plt.cm.get_cmap("tab20", len(unique_labels))

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    for i, label in enumerate(unique_labels):
        mask = labels == label
        name = label_names.get(int(label), f"Class {label}") if label_names else f"Class {label}"
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=[cmap(i)], label=name, s=20, alpha=0.7, edgecolors="none",
        )

    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("t-SNE Dimension 1", fontsize=12)
    ax.set_ylabel("t-SNE Dimension 2", fontsize=12)
    ax.legend(
        loc="center left", bbox_to_anchor=(1, 0.5),
        fontsize=8, markerscale=2, ncol=1,
    )
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[t-SNE] Saved -> {output_path}")


def visualize_canonicalization(
    raw: np.ndarray,
    canonical: np.ndarray,
    frame_idx: int = 0,
    output_path: str = "canonicalization_comparison.png",
    title: str = "Before vs After Canonicalization",
    figsize: Tuple[int, int] = (16, 7),
    dpi: int = 150,
) -> None:
    """
    Plot skeleton before and after canonicalization side by side.

    Args:
        raw: Raw skeleton [T, J, 3]
        canonical: Canonicalized skeleton [T, J, 3]
        frame_idx: Which frame to visualize
        output_path: Save path
        title: Plot title
        figsize: Figure size
        dpi: Resolution
    """
    if not HAS_MATPLOTLIB:
        print("[Visualization] matplotlib not available. Skipping.")
        return

    fig = plt.figure(figsize=figsize, dpi=dpi)

    for i, (data, subtitle) in enumerate([(raw, "Before"), (canonical, "After")]):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        frame = data[frame_idx]  # [J, 3]
        ax.scatter(frame[:, 0], frame[:, 1], frame[:, 2], c="steelblue", s=30, alpha=0.8)
        ax.set_title(subtitle, fontsize=14, fontweight="bold")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_xlim(-2, 2)
        ax.set_ylim(-2, 2)
        ax.set_zlim(-2, 2)

    fig.suptitle(title, fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[Visualization] Saved -> {output_path}")


def visualize_similarity_heatmap(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_path: str = "similarity_heatmap.png",
    title: str = "Embedding Cosine Similarity",
    figsize: Tuple[int, int] = (10, 8),
    dpi: int = 150,
    max_samples: int = 100,
) -> None:
    """
    Plot pairwise cosine similarity heatmap of embeddings.

    Args:
        embeddings: Feature vectors [N, D]
        labels: Class labels [N]
        output_path: Save path
        title: Plot title
        figsize: Figure size
        dpi: Resolution
        max_samples: Max samples to include (for readability)
    """
    if not HAS_MATPLOTLIB:
        print("[Visualization] matplotlib not available. Skipping.")
        return

    # Subsample if needed
    if len(embeddings) > max_samples:
        indices = np.random.choice(len(embeddings), max_samples, replace=False)
        indices.sort()
        embeddings = embeddings[indices]
        labels = labels[indices]

    # Sort by label for block diagonal structure
    sort_idx = np.argsort(labels)
    embeddings = embeddings[sort_idx]
    labels = labels[sort_idx]

    # Compute cosine similarity
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
    embeddings_norm = embeddings / norms
    sim_matrix = embeddings_norm @ embeddings_norm.T  # [N, N]

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    im = ax.imshow(sim_matrix, cmap="RdYlBu_r", vmin=-1, vmax=1, aspect="equal")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("Sample Index", fontsize=12)
    ax.set_ylabel("Sample Index", fontsize=12)
    plt.colorbar(im, ax=ax, label="Cosine Similarity")
    plt.tight_layout()
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print(f"[Heatmap] Saved -> {output_path}")


def export_skeleton_animation(
    skeleton: np.ndarray,
    output_path: str = "skeleton_animation.mp4",
    edges: Optional[List[Tuple[int, int]]] = None,
    fps: int = 30,
    figsize: Tuple[int, int] = (8, 8),
    dpi: int = 100,
    title: str = "Skeleton Animation",
) -> None:
    """
    Export a 3D skeleton sequence as an MP4 animation.

    Args:
        skeleton: Skeleton sequence [T, J, 3]
        output_path: Output video path
        edges: List of (i, j) bone connections
        fps: Frames per second
        figsize: Figure size
        dpi: Resolution
        title: Animation title
    """
    if not HAS_MATPLOTLIB:
        print("[Visualization] matplotlib not available. Skipping animation.")
        return

    T, J, _ = skeleton.shape

    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111, projection="3d")

    # Compute axis limits
    mins = skeleton.min(axis=(0, 1))
    maxs = skeleton.max(axis=(0, 1))
    padding = 0.2
    ranges = maxs - mins + padding

    def update(frame_idx):
        ax.cla()
        frame = skeleton[frame_idx]  # [J, 3]
        ax.scatter(frame[:, 0], frame[:, 1], frame[:, 2], c="steelblue", s=20)

        if edges is not None:
            for (i, j) in edges:
                if i < J and j < J:
                    ax.plot(
                        [frame[i, 0], frame[j, 0]],
                        [frame[i, 1], frame[j, 1]],
                        [frame[i, 2], frame[j, 2]],
                        c="gray", linewidth=1, alpha=0.6,
                    )

        ax.set_xlim(mins[0] - padding, maxs[0] + padding)
        ax.set_ylim(mins[1] - padding, maxs[1] + padding)
        ax.set_zlim(mins[2] - padding, maxs[2] + padding)
        ax.set_title(f"{title} (Frame {frame_idx}/{T})", fontsize=12)

    anim = animation.FuncAnimation(fig, update, frames=T, interval=1000 // fps)
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)

    try:
        anim.save(output_path, writer="ffmpeg", fps=fps, dpi=dpi)
        print(f"[Animation] Saved -> {output_path}")
    except Exception as e:
        print(f"[Animation] Failed to save (ffmpeg needed): {e}")
        # Fallback: save as GIF
        gif_path = output_path.replace(".mp4", ".gif")
        try:
            anim.save(gif_path, writer="pillow", fps=fps, dpi=dpi)
            print(f"[Animation] Saved as GIF -> {gif_path}")
        except Exception as e2:
            print(f"[Animation] GIF fallback also failed: {e2}")

    plt.close()


# ──────────────────────────────────────────────────────────────────────────────
# 5. Metrics Helpers
# ──────────────────────────────────────────────────────────────────────────────

class AverageMeter:
    """
    Tracks the running average and current value of a metric.
    """

    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)

    def __repr__(self) -> str:
        return f"{self.name}: {self.avg:.4f}"


class Timer:
    """Simple wall-clock timer."""

    def __init__(self):
        self.start_time = None

    def start(self) -> None:
        self.start_time = time.time()

    def elapsed(self) -> float:
        if self.start_time is None:
            return 0.0
        return time.time() - self.start_time

    def elapsed_str(self) -> str:
        elapsed = self.elapsed()
        hours = int(elapsed // 3600)
        minutes = int((elapsed % 3600) // 60)
        seconds = int(elapsed % 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def compute_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    Compute top-1 accuracy.

    Args:
        logits: Model predictions [B, C]
        targets: Ground truth labels [B]

    Returns:
        Accuracy as a float between 0 and 1
    """
    preds = logits.argmax(dim=1)
    correct = (preds == targets).float().sum()
    return (correct / targets.size(0)).item()
