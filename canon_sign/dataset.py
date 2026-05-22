"""
CanonSign — Dataset Module
==========================

PyTorch Dataset and DataLoader utilities for sign language skeletal
sequences organized in the hierarchical directory format:

    dataset/
        sign_1/
            signer_1/
                sample_001.npy
            signer_2/
                sample_001.npy
        sign_2/
            ...

Each .npy file contains a skeleton sequence of shape [T, J, 3].

Features:
    - Variable-length sequence support with padding and masking
    - Automatic sign/signer label encoding
    - Data augmentation hooks (temporal crop, spatial noise, rotation)
    - Custom collation for batching
    - Train/val/test splitting
    - Dummy dataset generation for testing
"""

from __future__ import annotations

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from typing import Dict, List, Optional, Tuple, Callable

from .config import CanonSignConfig, DatasetConfig


# ──────────────────────────────────────────────────────────────────────────────
# Augmentation Functions
# ──────────────────────────────────────────────────────────────────────────────

def temporal_crop(x: np.ndarray, ratio: float = 0.9) -> np.ndarray:
    """
    Randomly crop a contiguous temporal subsequence.

    Args:
        x: Skeleton sequence [T, J, 3]
        ratio: Fraction of frames to keep

    Returns:
        x_cropped: Cropped sequence [T', J, 3]
    """
    T = x.shape[0]
    crop_len = max(int(T * ratio), 1)
    start = np.random.randint(0, max(T - crop_len, 0) + 1)
    return x[start: start + crop_len]


def add_spatial_noise(x: np.ndarray, std: float = 0.01) -> np.ndarray:
    """
    Add Gaussian noise to joint coordinates.

    Args:
        x: Skeleton sequence [T, J, 3]
        std: Standard deviation of noise

    Returns:
        x_noisy: Noisy sequence [T, J, 3]
    """
    noise = np.random.randn(*x.shape).astype(np.float32) * std
    return x + noise


def random_rotation_augmentation(x: np.ndarray, max_deg: float = 5.0) -> np.ndarray:
    """
    Apply a small random rotation around the Y-axis.

    Args:
        x: Skeleton sequence [T, J, 3]
        max_deg: Maximum rotation in degrees

    Returns:
        x_rotated: Rotated sequence [T, J, 3]
    """
    angle = np.radians(np.random.uniform(-max_deg, max_deg))
    cos_a, sin_a = np.cos(angle), np.sin(angle)
    R = np.array([
        [cos_a, 0, sin_a],
        [0, 1, 0],
        [-sin_a, 0, cos_a],
    ], dtype=np.float32)
    # x: [T, J, 3] -> [T*J, 3] @ R^T -> [T, J, 3]
    T_frames, J, C = x.shape
    x_flat = x.reshape(-1, 3)
    x_rot = x_flat @ R.T
    return x_rot.reshape(T_frames, J, C)


# ──────────────────────────────────────────────────────────────────────────────
# Dataset Class
# ──────────────────────────────────────────────────────────────────────────────

class CanonSignDataset(Dataset):
    """
    PyTorch Dataset for CanonSign skeleton sequences.

    Directory structure:
        data_root/
            <sign_label>/
                <signer_id>/
                    <sample>.npy

    Each .npy file: [T, J, 3] float32 array.

    The dataset provides:
        - skeleton: Padded skeleton tensor [max_T, J, 3]
        - mask: Temporal validity mask [max_T]
        - sign_label: Integer sign class label
        - signer_label: Integer signer ID
        - length: Original sequence length
    """

    def __init__(
        self,
        data_root: str,
        max_seq_length: int = 300,
        min_seq_length: int = 10,
        augment: bool = False,
        augment_cfg: Optional[DatasetConfig] = None,
        transform: Optional[Callable] = None,
    ):
        super().__init__()
        self.data_root = data_root
        self.max_seq_length = max_seq_length
        self.min_seq_length = min_seq_length
        self.augment = augment
        self.augment_cfg = augment_cfg
        self.transform = transform

        # Scan directory structure
        self.samples: List[Dict] = []
        self.sign_to_idx: Dict[str, int] = {}
        self.signer_to_idx: Dict[str, int] = {}
        self.idx_to_sign: Dict[int, str] = {}
        self.idx_to_signer: Dict[int, str] = {}

        self._scan_dataset()

    def _scan_dataset(self) -> None:
        """Scan the data directory and build sample list with labels."""
        if not os.path.isdir(self.data_root):
            print(f"[CanonSignDataset] Warning: data_root '{self.data_root}' does not exist.")
            return

        sign_dirs = sorted([
            d for d in os.listdir(self.data_root)
            if os.path.isdir(os.path.join(self.data_root, d))
        ])

        for sign_idx, sign_name in enumerate(sign_dirs):
            self.sign_to_idx[sign_name] = sign_idx
            self.idx_to_sign[sign_idx] = sign_name

            sign_path = os.path.join(self.data_root, sign_name)
            signer_dirs = sorted([
                d for d in os.listdir(sign_path)
                if os.path.isdir(os.path.join(sign_path, d))
            ])

            for signer_name in signer_dirs:
                if signer_name not in self.signer_to_idx:
                    signer_idx = len(self.signer_to_idx)
                    self.signer_to_idx[signer_name] = signer_idx
                    self.idx_to_signer[signer_idx] = signer_name

                signer_path = os.path.join(sign_path, signer_name)
                npy_files = sorted([
                    f for f in os.listdir(signer_path) if f.endswith(".npy")
                ])

                for npy_file in npy_files:
                    file_path = os.path.join(signer_path, npy_file)
                    self.samples.append({
                        "path": file_path,
                        "sign_label": sign_idx,
                        "signer_label": self.signer_to_idx[signer_name],
                        "sign_name": sign_name,
                        "signer_name": signer_name,
                    })

        print(f"[CanonSignDataset] Found {len(self.samples)} samples, "
              f"{len(self.sign_to_idx)} signs, {len(self.signer_to_idx)} signers")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Load and preprocess a single sample.

        Returns:
            Dictionary with:
                - skeleton: [max_T, J, 3]
                - mask: [max_T]
                - sign_label: scalar
                - signer_label: scalar
                - length: scalar (original sequence length)
        """
        sample = self.samples[idx]

        # Load numpy array
        skeleton = np.load(sample["path"]).astype(np.float32)  # [T, J, 3]

        # Apply augmentations
        if self.augment and self.augment_cfg is not None:
            skeleton = temporal_crop(skeleton, self.augment_cfg.temporal_crop_ratio)
            skeleton = add_spatial_noise(skeleton, self.augment_cfg.spatial_noise_std)
            skeleton = random_rotation_augmentation(skeleton, self.augment_cfg.random_rotation_deg)

        # Apply custom transform
        if self.transform is not None:
            skeleton = self.transform(skeleton)

        # Clamp sequence length
        T = skeleton.shape[0]
        if T > self.max_seq_length:
            # Uniform temporal subsampling
            indices = np.linspace(0, T - 1, self.max_seq_length, dtype=int)
            skeleton = skeleton[indices]
            T = self.max_seq_length

        # Filter very short sequences
        if T < self.min_seq_length:
            # Repeat pad to minimum length
            repeats = int(np.ceil(self.min_seq_length / max(T, 1)))
            skeleton = np.tile(skeleton, (repeats, 1, 1))[:self.min_seq_length]
            T = self.min_seq_length

        # Pad to max_seq_length
        J, C = skeleton.shape[1], skeleton.shape[2]
        padded = np.zeros((self.max_seq_length, J, C), dtype=np.float32)
        padded[:T] = skeleton

        # Create mask
        mask = np.zeros(self.max_seq_length, dtype=np.float32)
        mask[:T] = 1.0

        return {
            "skeleton": torch.from_numpy(padded),                         # [max_T, J, 3]
            "mask": torch.from_numpy(mask),                                # [max_T]
            "sign_label": torch.tensor(sample["sign_label"], dtype=torch.long),
            "signer_label": torch.tensor(sample["signer_label"], dtype=torch.long),
            "length": torch.tensor(T, dtype=torch.long),
        }

    @property
    def num_signs(self) -> int:
        return len(self.sign_to_idx)

    @property
    def num_signers(self) -> int:
        return len(self.signer_to_idx)


# ──────────────────────────────────────────────────────────────────────────────
# Collation
# ──────────────────────────────────────────────────────────────────────────────

def collate_variable_length(
    batch: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    """
    Custom collation function for variable-length skeleton sequences.

    Stacks pre-padded tensors into batched tensors.

    Args:
        batch: List of sample dictionaries

    Returns:
        Batched dictionary with all tensors stacked along dim=0
    """
    return {
        "skeleton": torch.stack([s["skeleton"] for s in batch]),       # [B, T, J, 3]
        "mask": torch.stack([s["mask"] for s in batch]),               # [B, T]
        "sign_label": torch.stack([s["sign_label"] for s in batch]),   # [B]
        "signer_label": torch.stack([s["signer_label"] for s in batch]),  # [B]
        "length": torch.stack([s["length"] for s in batch]),           # [B]
    }


# ──────────────────────────────────────────────────────────────────────────────
# DataLoader Factory
# ──────────────────────────────────────────────────────────────────────────────

def create_dataloader(
    dataset: CanonSignDataset,
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 4,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
    drop_last: bool = False,
) -> DataLoader:
    """
    Create a DataLoader with custom collation.

    Args:
        dataset: CanonSignDataset instance
        batch_size: Batch size
        shuffle: Whether to shuffle
        num_workers: Number of data loading workers
        pin_memory: Pin memory for faster GPU transfer
        prefetch_factor: Number of batches to prefetch per worker
        drop_last: Drop the last incomplete batch

    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        collate_fn=collate_variable_length,
        drop_last=drop_last,
        persistent_workers=num_workers > 0,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Train / Val / Test Split
# ──────────────────────────────────────────────────────────────────────────────

def split_dataset(
    dataset: CanonSignDataset,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[Subset, Subset, Subset]:
    """
    Split dataset into train/val/test subsets with reproducible shuffling.

    Args:
        dataset: Full dataset
        train_ratio: Fraction for training
        val_ratio: Fraction for validation (remainder is test)
        seed: Random seed for reproducibility

    Returns:
        (train_subset, val_subset, test_subset)
    """
    N = len(dataset)
    indices = np.arange(N)
    rng = np.random.RandomState(seed)
    rng.shuffle(indices)

    n_train = int(N * train_ratio)
    n_val = int(N * val_ratio)

    train_indices = indices[:n_train]
    val_indices = indices[n_train: n_train + n_val]
    test_indices = indices[n_train + n_val:]

    return (
        Subset(dataset, train_indices.tolist()),
        Subset(dataset, val_indices.tolist()),
        Subset(dataset, test_indices.tolist()),
    )


# ──────────────────────────────────────────────────────────────────────────────
# Dummy Dataset Generator
# ──────────────────────────────────────────────────────────────────────────────

def generate_dummy_dataset(
    root: str = "./dataset_dummy",
    num_signs: int = 10,
    num_signers: int = 3,
    samples_per_signer: int = 5,
    num_joints: int = 75,
    min_frames: int = 30,
    max_frames: int = 120,
    seed: int = 42,
) -> str:
    """
    Generate a dummy skeleton dataset for testing.

    Creates the hierarchical directory structure with random .npy files.

    Args:
        root: Output directory
        num_signs: Number of sign classes
        num_signers: Number of signers
        samples_per_signer: Samples per signer per sign
        num_joints: Number of skeleton joints
        min_frames: Minimum temporal frames
        max_frames: Maximum temporal frames
        seed: Random seed

    Returns:
        root: Path to generated dataset
    """
    rng = np.random.RandomState(seed)

    for sign_idx in range(num_signs):
        sign_name = f"sign_{sign_idx:03d}"
        for signer_idx in range(num_signers):
            signer_name = f"signer_{signer_idx:02d}"
            out_dir = os.path.join(root, sign_name, signer_name)
            os.makedirs(out_dir, exist_ok=True)

            for sample_idx in range(samples_per_signer):
                T = rng.randint(min_frames, max_frames + 1)
                # Generate a base motion + signer-specific variation
                base_motion = rng.randn(T, num_joints, 3).astype(np.float32) * 0.1
                signer_offset = rng.randn(1, num_joints, 3).astype(np.float32) * 0.05
                skeleton = base_motion + signer_offset

                filename = f"sample_{sample_idx:03d}.npy"
                np.save(os.path.join(out_dir, filename), skeleton)

    total = num_signs * num_signers * samples_per_signer
    print(f"[DummyDataset] Generated {total} samples at '{root}'")
    print(f"  Signs: {num_signs}, Signers: {num_signers}, "
          f"Samples/signer: {samples_per_signer}")
    return root
