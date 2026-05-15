"""
CanonSign — Training Pipeline
==============================

Complete training script for the CanonSign Stage 3 pipeline.

Features:
    - Mixed precision training (AMP)
    - Gradient clipping
    - Cosine LR scheduler with warmup
    - TensorBoard logging
    - Top-K checkpoint management
    - Early stopping
    - Validation loop with metrics
    - Multi-GPU (DataParallel) support
    - Embedding extraction for visualization
    - Full inference pipeline

Usage:
    python -m canon_sign.train --config config.yaml
    python -m canon_sign.train --dummy   # run with dummy data
"""

from __future__ import annotations

import os
import sys
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple

# TensorBoard (optional)
try:
    from torch.utils.tensorboard import SummaryWriter
    HAS_TENSORBOARD = True
except ImportError:
    HAS_TENSORBOARD = False

from .config import CanonSignConfig, load_config, save_config, get_default_config
from .graph_encoder import CanonSignModel, GraphCanonicalizationEncoder
from .normalization import DeterministicNormalizationPipeline
from .losses import CanonSignTotalLoss
from .dataset import (
    CanonSignDataset,
    create_dataloader,
    split_dataset,
    generate_dummy_dataset,
    collate_variable_length,
)
from .utils import (
    set_reproducibility,
    get_device,
    count_parameters,
    print_model_summary,
    estimate_flops,
    save_checkpoint,
    load_checkpoint,
    EarlyStopping,
    TopKCheckpointManager,
    AverageMeter,
    Timer,
    compute_accuracy,
    visualize_tsne,
    visualize_canonicalization,
    visualize_similarity_heatmap,
)


# ──────────────────────────────────────────────────────────────────────────────
# Learning Rate Scheduler with Warmup
# ──────────────────────────────────────────────────────────────────────────────

class CosineWarmupScheduler(torch.optim.lr_scheduler._LRScheduler):
    """
    Cosine annealing scheduler with linear warmup.

    During warmup (first `warmup_epochs` epochs), LR linearly increases
    from 0 to base_lr. After warmup, LR follows a cosine decay to min_lr.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        total_epochs: int,
        min_lr: float = 1e-6,
        last_epoch: int = -1,
    ):
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        if self.last_epoch < self.warmup_epochs:
            # Linear warmup
            factor = (self.last_epoch + 1) / max(self.warmup_epochs, 1)
            return [base_lr * factor for base_lr in self.base_lrs]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_epochs) / max(
                self.total_epochs - self.warmup_epochs, 1
            )
            factor = 0.5 * (1 + np.cos(np.pi * progress))
            return [
                self.min_lr + (base_lr - self.min_lr) * factor
                for base_lr in self.base_lrs
            ]


# ──────────────────────────────────────────────────────────────────────────────
# Trainer Class
# ──────────────────────────────────────────────────────────────────────────────

class CanonSignTrainer:
    """
    Complete training pipeline for CanonSign.

    Handles:
        - Model creation and initialization
        - Optimizer and scheduler setup
        - Mixed precision training
        - Training and validation loops
        - Logging and checkpointing
        - Embedding extraction for analysis
    """

    def __init__(self, config: CanonSignConfig):
        self.config = config
        self.tcfg = config.training

        # ── Device setup ──
        self.device = get_device(self.tcfg.device)

        # ── Model ──
        self.model = CanonSignModel(config).to(self.device)

        # Multi-GPU
        if self.tcfg.multi_gpu and torch.cuda.device_count() > 1:
            print(f"[Multi-GPU] Using {torch.cuda.device_count()} GPUs")
            self.model = nn.DataParallel(self.model)

        # Print model summary
        print_model_summary(self.model)

        # ── Loss ──
        self.criterion = CanonSignTotalLoss(config.loss).to(self.device)

        # ── Optimizer ──
        self.optimizer = self._create_optimizer()

        # ── Scheduler ──
        self.scheduler = CosineWarmupScheduler(
            self.optimizer,
            warmup_epochs=self.tcfg.warmup_epochs,
            total_epochs=self.tcfg.num_epochs,
            min_lr=self.tcfg.min_lr,
        )

        # ── Mixed precision ──
        self.scaler = torch.amp.GradScaler("cuda") if (
            self.tcfg.use_mixed_precision and self.device.type == "cuda"
        ) else None

        # ── Checkpointing ──
        self.checkpoint_mgr = TopKCheckpointManager(
            checkpoint_dir=self.tcfg.checkpoint_dir,
            k=self.tcfg.keep_top_k,
            mode="min",
        )

        # ── Early stopping ──
        self.early_stopper = EarlyStopping(
            patience=self.tcfg.early_stopping_patience,
            mode=self.tcfg.early_stopping_mode,
        )

        # ── TensorBoard ──
        self.writer = None
        if HAS_TENSORBOARD:
            self.writer = SummaryWriter(log_dir=self.tcfg.log_dir)
            print(f"[TensorBoard] Logging to {self.tcfg.log_dir}")

        # ── Metrics ──
        self.global_step = 0
        self.best_val_loss = float("inf")

    def _create_optimizer(self) -> torch.optim.Optimizer:
        """Create the optimizer based on config."""
        params = self.model.parameters()
        if self.tcfg.optimizer == "adamw":
            return torch.optim.AdamW(
                params,
                lr=self.tcfg.learning_rate,
                weight_decay=self.tcfg.weight_decay,
            )
        elif self.tcfg.optimizer == "adam":
            return torch.optim.Adam(
                params,
                lr=self.tcfg.learning_rate,
                weight_decay=self.tcfg.weight_decay,
            )
        elif self.tcfg.optimizer == "sgd":
            return torch.optim.SGD(
                params,
                lr=self.tcfg.learning_rate,
                momentum=self.tcfg.momentum,
                weight_decay=self.tcfg.weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.tcfg.optimizer}")

    # ─────────────────────────── Training Loop ───────────────────────────

    def train_epoch(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            dataloader: Training DataLoader
            epoch: Current epoch number

        Returns:
            Dictionary of average metrics for the epoch
        """
        self.model.train()

        meters = {
            "loss": AverageMeter("loss"),
            "cls": AverageMeter("cls"),
            "canon": AverageMeter("canon"),
            "ntxent": AverageMeter("ntxent"),
            "triplet": AverageMeter("triplet"),
            "acc": AverageMeter("acc"),
        }
        timer = Timer()
        timer.start()

        for batch_idx, batch in enumerate(dataloader):
            skeleton = batch["skeleton"].to(self.device, non_blocking=True)     # [B, T, J, 3]
            mask = batch["mask"].to(self.device, non_blocking=True)             # [B, T]
            sign_labels = batch["sign_label"].to(self.device, non_blocking=True)  # [B]
            signer_labels = batch["signer_label"].to(self.device, non_blocking=True)  # [B]

            B = skeleton.size(0)

            # ── Forward pass (with optional AMP) ──
            if self.scaler is not None:
                with torch.amp.autocast("cuda"):
                    outputs = self.model(skeleton, return_logits=True, mask=mask)
                    loss_dict = self.criterion(
                        outputs["logits"], outputs["z_canonical"],
                        sign_labels, signer_labels,
                    )
                    loss = loss_dict["total"] / self.tcfg.accumulation_steps
            else:
                outputs = self.model(skeleton, return_logits=True, mask=mask)
                loss_dict = self.criterion(
                    outputs["logits"], outputs["z_canonical"],
                    sign_labels, signer_labels,
                )
                loss = loss_dict["total"] / self.tcfg.accumulation_steps

            # ── Backward pass ──
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()

            # ── Optimizer step (with gradient accumulation) ──
            if (batch_idx + 1) % self.tcfg.accumulation_steps == 0:
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.tcfg.gradient_clip_norm,
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.tcfg.gradient_clip_norm,
                    )
                    self.optimizer.step()

                self.optimizer.zero_grad(set_to_none=True)

            # ── Metrics ──
            acc = compute_accuracy(outputs["logits"], sign_labels)

            meters["loss"].update(loss_dict["total"].item(), B)
            meters["cls"].update(loss_dict["cls"].item(), B)
            meters["canon"].update(loss_dict["canon"].item(), B)
            meters["ntxent"].update(loss_dict["ntxent"].item(), B)
            meters["triplet"].update(loss_dict["triplet"].item(), B)
            meters["acc"].update(acc, B)

            # ── TensorBoard step logging ──
            self.global_step += 1
            if self.writer and self.global_step % self.tcfg.log_every_n_steps == 0:
                self.writer.add_scalar("train/loss", loss_dict["total"].item(), self.global_step)
                self.writer.add_scalar("train/cls_loss", loss_dict["cls"].item(), self.global_step)
                self.writer.add_scalar("train/canon_loss", loss_dict["canon"].item(), self.global_step)
                self.writer.add_scalar("train/acc", acc, self.global_step)
                self.writer.add_scalar("train/lr", self.optimizer.param_groups[0]["lr"], self.global_step)

        results = {k: v.avg for k, v in meters.items()}
        results["time"] = timer.elapsed()
        return results

    # ─────────────────────────── Validation Loop ──────────────────────────

    @torch.no_grad()
    def validate(self, dataloader: DataLoader, epoch: int) -> Dict[str, float]:
        """
        Validate on the validation set.

        Args:
            dataloader: Validation DataLoader
            epoch: Current epoch

        Returns:
            Dictionary of average metrics
        """
        self.model.eval()

        meters = {
            "loss": AverageMeter("val_loss"),
            "cls": AverageMeter("val_cls"),
            "canon": AverageMeter("val_canon"),
            "acc": AverageMeter("val_acc"),
        }

        for batch in dataloader:
            skeleton = batch["skeleton"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)
            sign_labels = batch["sign_label"].to(self.device, non_blocking=True)
            signer_labels = batch["signer_label"].to(self.device, non_blocking=True)

            B = skeleton.size(0)

            if self.scaler is not None:
                with torch.amp.autocast("cuda"):
                    outputs = self.model(skeleton, return_logits=True, mask=mask)
                    loss_dict = self.criterion(
                        outputs["logits"], outputs["z_canonical"],
                        sign_labels, signer_labels,
                    )
            else:
                outputs = self.model(skeleton, return_logits=True, mask=mask)
                loss_dict = self.criterion(
                    outputs["logits"], outputs["z_canonical"],
                    sign_labels, signer_labels,
                )

            acc = compute_accuracy(outputs["logits"], sign_labels)

            meters["loss"].update(loss_dict["total"].item(), B)
            meters["cls"].update(loss_dict["cls"].item(), B)
            meters["canon"].update(loss_dict["canon"].item(), B)
            meters["acc"].update(acc, B)

        results = {k: v.avg for k, v in meters.items()}

        # TensorBoard epoch logging
        if self.writer:
            self.writer.add_scalar("val/loss", results["loss"], epoch)
            self.writer.add_scalar("val/cls_loss", results["cls"], epoch)
            self.writer.add_scalar("val/canon_loss", results["canon"], epoch)
            self.writer.add_scalar("val/acc", results["acc"], epoch)

        return results

    # ─────────────────────────── Main Training ────────────────────────────

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> Dict[str, list]:
        """
        Full training loop.

        Args:
            train_loader: Training DataLoader
            val_loader: Optional validation DataLoader

        Returns:
            History dictionary with lists of per-epoch metrics
        """
        history = {
            "train_loss": [], "train_acc": [],
            "val_loss": [], "val_acc": [],
            "lr": [],
        }

        total_timer = Timer()
        total_timer.start()

        print("\n" + "=" * 80)
        print(f"  CanonSign Training — {self.tcfg.num_epochs} epochs")
        print(f"  Parameters: {count_parameters(self.model):,}")
        print(f"  Device: {self.device}")
        print("=" * 80 + "\n")

        for epoch in range(1, self.tcfg.num_epochs + 1):
            # ── Train ──
            train_metrics = self.train_epoch(train_loader, epoch)
            history["train_loss"].append(train_metrics["loss"])
            history["train_acc"].append(train_metrics["acc"])
            history["lr"].append(self.optimizer.param_groups[0]["lr"])

            # ── Validate ──
            val_metrics = {}
            if val_loader is not None:
                val_metrics = self.validate(val_loader, epoch)
                history["val_loss"].append(val_metrics["loss"])
                history["val_acc"].append(val_metrics["acc"])

            # ── Scheduler step ──
            self.scheduler.step()

            # ── Logging ──
            lr = self.optimizer.param_groups[0]["lr"]
            val_str = ""
            if val_metrics:
                val_str = (
                    f" | val_loss: {val_metrics['loss']:.4f}"
                    f" | val_acc: {val_metrics['acc']:.4f}"
                )

            print(
                f"Epoch [{epoch:3d}/{self.tcfg.num_epochs}]"
                f" | loss: {train_metrics['loss']:.4f}"
                f" | acc: {train_metrics['acc']:.4f}"
                f" | lr: {lr:.2e}"
                f" | time: {train_metrics['time']:.1f}s"
                f"{val_str}"
            )

            # ── Checkpointing ──
            metric_for_ckpt = val_metrics.get("loss", train_metrics["loss"])
            all_metrics = {**train_metrics, **{f"val_{k}": v for k, v in val_metrics.items()}}
            self.checkpoint_mgr.save_if_best(
                self.model, self.optimizer, epoch,
                metric_for_ckpt, all_metrics,
                scheduler=self.scheduler, scaler=self.scaler,
            )

            # ── Early stopping ──
            if val_metrics:
                if self.early_stopper(val_metrics["loss"]):
                    print(f"\n[EarlyStopping] Stopped at epoch {epoch}")
                    break

        elapsed = total_timer.elapsed_str()
        print(f"\n[Training Complete] Total time: {elapsed}")

        if self.writer:
            self.writer.close()

        return history

    # ─────────────────────────── Inference ────────────────────────────────

    @torch.no_grad()
    def extract_embeddings(
        self, dataloader: DataLoader,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract canonical embeddings from the entire dataset.

        Args:
            dataloader: DataLoader to extract from

        Returns:
            embeddings: [N, D] numpy array
            sign_labels: [N] numpy array
            signer_labels: [N] numpy array
        """
        self.model.eval()

        all_embeddings = []
        all_sign_labels = []
        all_signer_labels = []

        for batch in dataloader:
            skeleton = batch["skeleton"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)

            outputs = self.model(skeleton, return_logits=False, mask=mask)
            z = outputs["z_canonical"].cpu().numpy()  # [B, D]

            all_embeddings.append(z)
            all_sign_labels.append(batch["sign_label"].numpy())
            all_signer_labels.append(batch["signer_label"].numpy())

        embeddings = np.concatenate(all_embeddings, axis=0)
        sign_labels = np.concatenate(all_sign_labels, axis=0)
        signer_labels = np.concatenate(all_signer_labels, axis=0)

        return embeddings, sign_labels, signer_labels

    @torch.no_grad()
    def inference(self, skeleton: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict:
        """
        Run inference on a single skeleton or batch.

        Args:
            skeleton: Input [B, T, J, 3] or [T, J, 3]
            mask: Optional temporal mask [B, T] or [T]

        Returns:
            Dictionary with z_canonical, logits, predicted_class
        """
        self.model.eval()

        # Handle unbatched input
        if skeleton.dim() == 3:
            skeleton = skeleton.unsqueeze(0)
        if mask is not None and mask.dim() == 1:
            mask = mask.unsqueeze(0)

        skeleton = skeleton.to(self.device)
        if mask is not None:
            mask = mask.to(self.device)

        outputs = self.model(skeleton, return_logits=True, mask=mask)

        predicted_class = outputs["logits"].argmax(dim=-1)  # [B]

        return {
            "z_canonical": outputs["z_canonical"].cpu(),
            "logits": outputs["logits"].cpu(),
            "predicted_class": predicted_class.cpu(),
        }


# ──────────────────────────────────────────────────────────────────────────────
# Main Entry Point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="CanonSign Stage 3 — Learnable Spatial Canonicalization Training"
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--dummy", action="store_true",
        help="Run with dummy dataset for testing",
    )
    parser.add_argument(
        "--visualize", action="store_true",
        help="Generate visualizations after training",
    )
    parser.add_argument(
        "--resume", type=str, default=None,
        help="Path to checkpoint to resume from",
    )
    args = parser.parse_args()

    # ── Load config ──
    if args.config and os.path.exists(args.config):
        config = load_config(args.config)
        print(f"[Config] Loaded from {args.config}")
    else:
        config = get_default_config()
        print("[Config] Using defaults")

    # ── Reproducibility ──
    set_reproducibility(config.training.seed)

    # ── Dataset ──
    if args.dummy:
        # Generate and use dummy data
        dummy_root = os.path.join(os.path.dirname(__file__), "..", "dataset_dummy")
        dummy_root = os.path.abspath(dummy_root)
        generate_dummy_dataset(
            root=dummy_root,
            num_signs=10,
            num_signers=3,
            samples_per_signer=5,
            num_joints=config.skeleton.total_joints,
        )
        config.dataset.data_root = dummy_root
        config.training.num_classes = 10
        config.training.num_epochs = 10  # quick test
        config.dataset.batch_size = 8

    # Create dataset
    full_dataset = CanonSignDataset(
        data_root=config.dataset.data_root,
        max_seq_length=config.dataset.max_seq_length,
        min_seq_length=config.dataset.min_seq_length,
        augment=config.dataset.enable_augmentation,
        augment_cfg=config.dataset,
    )

    if len(full_dataset) == 0:
        print("[Error] No data found. Use --dummy flag to generate test data.")
        sys.exit(1)

    # Update num_classes from dataset
    config.training.num_classes = full_dataset.num_signs

    # Split
    train_set, val_set, test_set = split_dataset(
        full_dataset,
        train_ratio=config.dataset.train_split,
        val_ratio=config.dataset.val_split,
        seed=config.training.seed,
    )

    print(f"[Dataset] Train: {len(train_set)} | Val: {len(val_set)} | Test: {len(test_set)}")

    # DataLoaders
    train_loader = create_dataloader(
        train_set,
        batch_size=config.dataset.batch_size,
        shuffle=True,
        num_workers=config.dataset.num_workers,
        pin_memory=config.dataset.pin_memory,
        drop_last=True,
    )
    val_loader = create_dataloader(
        val_set,
        batch_size=config.dataset.batch_size,
        shuffle=False,
        num_workers=config.dataset.num_workers,
        pin_memory=config.dataset.pin_memory,
    )

    # ── Save config ──
    config_save_path = os.path.join(config.training.checkpoint_dir, "config.yaml")
    save_config(config, config_save_path)

    # ── Trainer ──
    trainer = CanonSignTrainer(config)

    # Resume from checkpoint
    if args.resume and os.path.exists(args.resume):
        load_checkpoint(
            args.resume, trainer.model, trainer.optimizer,
            trainer.scheduler, trainer.scaler, trainer.device,
        )

    # ── FLOPs estimation ──
    T = min(config.dataset.max_seq_length, 100)
    J = config.skeleton.total_joints
    estimate_flops(trainer.model, input_shape=(1, T, J, 3), device=trainer.device)

    # ── Train ──
    history = trainer.fit(train_loader, val_loader)

    # ── Visualization ──
    if args.visualize:
        print("\n[Visualization] Generating plots...")
        vis_dir = config.visualization.output_dir
        os.makedirs(vis_dir, exist_ok=True)

        # Extract embeddings
        all_loader = create_dataloader(
            full_dataset,
            batch_size=config.dataset.batch_size,
            shuffle=False,
            num_workers=0,
        )
        embeddings, sign_labels, signer_labels = trainer.extract_embeddings(all_loader)

        # t-SNE
        visualize_tsne(
            embeddings, sign_labels,
            output_path=os.path.join(vis_dir, "tsne_by_sign.png"),
            perplexity=config.visualization.tsne_perplexity,
            title="Canonical Embeddings by Sign Class",
            label_names=full_dataset.idx_to_sign,
        )

        visualize_tsne(
            embeddings, signer_labels,
            output_path=os.path.join(vis_dir, "tsne_by_signer.png"),
            perplexity=min(config.visualization.tsne_perplexity, len(embeddings) / 3),
            title="Canonical Embeddings by Signer",
            label_names=full_dataset.idx_to_signer,
        )

        # Similarity heatmap
        visualize_similarity_heatmap(
            embeddings, sign_labels,
            output_path=os.path.join(vis_dir, "similarity_heatmap.png"),
        )

        # Before/after canonicalization
        sample = full_dataset[0]
        raw_skel = sample["skeleton"].unsqueeze(0)  # [1, T, J, 3]

        norm_pipeline = DeterministicNormalizationPipeline(config)
        canon_skel = norm_pipeline(raw_skel)

        visualize_canonicalization(
            raw_skel[0].numpy(),
            canon_skel[0].numpy(),
            frame_idx=0,
            output_path=os.path.join(vis_dir, "canonicalization_comparison.png"),
        )

    print("\n[Done] CanonSign Stage 3 training complete.")


if __name__ == "__main__":
    main()
