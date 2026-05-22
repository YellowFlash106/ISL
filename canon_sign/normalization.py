"""
CanonSign — Deterministic Geometric Normalization Module
========================================================

Implements the first four stages of the canonicalization pipeline:

1. Root-Centered Coordinate Transformation
   - Removes global body translation by centering on shoulder midpoint

2. Scale Normalization
   - Eliminates anatomical scale variation using shoulder distance

3. Orientation Alignment
   - Aligns body into canonical frontal direction via rotation matrices

4. Handedness Canonicalization
   - Detects dominant hand and mirrors left-handed signers

All transforms operate on tensors of shape [B, T, J, 3] and are
fully differentiable, GPU-compatible, and numerically stable.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Tuple

from .config import CanonSignConfig, NormalizationConfig, SkeletonConfig


class RootCenteredTransform(nn.Module):
    """
    Root-Centered Coordinate Transformation.

    Translates all joints relative to a root reference joint computed
    as the midpoint of the left and right shoulders.

    Formula:
        x̂_i = x_i − x_root
        where x_root = (x_left_shoulder + x_right_shoulder) / 2

    Input:  [B, T, J, 3]
    Output: [B, T, J, 3]
    """

    def __init__(self, skeleton_cfg: SkeletonConfig, norm_cfg: NormalizationConfig):
        super().__init__()
        self.left_shoulder_idx = skeleton_cfg.left_shoulder_idx
        self.right_shoulder_idx = skeleton_cfg.right_shoulder_idx
        self.left_hip_idx = skeleton_cfg.left_hip_idx
        self.right_hip_idx = skeleton_cfg.right_hip_idx
        self.root_mode = norm_cfg.root_joint_mode
        self.custom_root_joints = norm_cfg.custom_root_joints

    def _compute_root(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute the root joint position.

        Args:
            x: Skeleton tensor [B, T, J, 3]

        Returns:
            root: Root position [B, T, 1, 3]
        """
        if self.root_mode == "shoulder_center":
            # root = (left_shoulder + right_shoulder) / 2
            left = x[:, :, self.left_shoulder_idx: self.left_shoulder_idx + 1, :]   # [B, T, 1, 3]
            right = x[:, :, self.right_shoulder_idx: self.right_shoulder_idx + 1, :]  # [B, T, 1, 3]
            root = (left + right) / 2.0  # [B, T, 1, 3]
        elif self.root_mode == "hip_center":
            left = x[:, :, self.left_hip_idx: self.left_hip_idx + 1, :]
            right = x[:, :, self.right_hip_idx: self.right_hip_idx + 1, :]
            root = (left + right) / 2.0
        elif self.root_mode == "custom" and self.custom_root_joints is not None:
            root = x[:, :, self.custom_root_joints, :].mean(dim=2, keepdim=True)
        else:
            raise ValueError(f"Unknown root_joint_mode: {self.root_mode}")
        return root

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply root-centered transformation.

        Args:
            x: Input skeleton [B, T, J, 3]

        Returns:
            x_centered: Root-centered skeleton [B, T, J, 3]
        """
        root = self._compute_root(x)  # [B, T, 1, 3]
        x_centered = x - root          # [B, T, J, 3] — broadcast subtraction
        return x_centered


class ScaleNormalization(nn.Module):
    """
    Scale Normalization.

    Normalizes body size using the distance between configurable
    reference joints (default: left and right shoulders).

    Formula:
        x_norm = x / s
        s = ||x_left_shoulder − x_right_shoulder||₂

    Input:  [B, T, J, 3]
    Output: [B, T, J, 3]
    """

    def __init__(self, skeleton_cfg: SkeletonConfig, norm_cfg: NormalizationConfig):
        super().__init__()
        self.joint_a_idx, self.joint_b_idx = norm_cfg.scale_joint_pair
        self.eps = norm_cfg.scale_eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply scale normalization.

        Args:
            x: Input skeleton [B, T, J, 3]

        Returns:
            x_scaled: Scale-normalized skeleton [B, T, J, 3]
        """
        # Extract reference joints
        joint_a = x[:, :, self.joint_a_idx, :]  # [B, T, 3]
        joint_b = x[:, :, self.joint_b_idx, :]  # [B, T, 3]

        # Compute scale factor per frame
        diff = joint_a - joint_b                             # [B, T, 3]
        scale = torch.norm(diff, dim=-1, keepdim=True)       # [B, T, 1]
        scale = scale.unsqueeze(2)                            # [B, T, 1, 1]

        # Clamp for numerical stability (avoid divide-by-zero)
        scale = torch.clamp(scale, min=self.eps)

        # Normalize
        x_scaled = x / scale  # [B, T, J, 3] — broadcast division
        return x_scaled


class OrientationAlignment(nn.Module):
    """
    Orientation Alignment.

    Aligns the signer's body into a canonical frontal direction by
    computing a rotation matrix from the shoulder axis and applying
    it to all joints.

    Supports:
        - Yaw alignment (rotation around vertical Y-axis)
        - Optional pitch alignment (rotation around lateral X-axis)

    Input:  [B, T, J, 3]
    Output: [B, T, J, 3]
    """

    def __init__(self, skeleton_cfg: SkeletonConfig, norm_cfg: NormalizationConfig):
        super().__init__()
        self.left_shoulder_idx = skeleton_cfg.left_shoulder_idx
        self.right_shoulder_idx = skeleton_cfg.right_shoulder_idx
        self.enable_yaw = norm_cfg.enable_yaw_alignment
        self.enable_pitch = norm_cfg.enable_pitch_alignment

    @staticmethod
    def _rotation_matrix_y(theta: torch.Tensor) -> torch.Tensor:
        """
        Build a batch of 3×3 rotation matrices around the Y-axis (yaw).

        Args:
            theta: Rotation angles [B, T] in radians

        Returns:
            R: Rotation matrices [B, T, 3, 3]
        """
        cos_t = torch.cos(theta)  # [B, T]
        sin_t = torch.sin(theta)  # [B, T]
        zeros = torch.zeros_like(theta)
        ones = torch.ones_like(theta)

        # Rotation matrix around Y-axis
        # [ cos  0  sin]
        # [  0   1   0 ]
        # [-sin  0  cos]
        R = torch.stack([
            torch.stack([cos_t, zeros, sin_t], dim=-1),
            torch.stack([zeros, ones, zeros], dim=-1),
            torch.stack([-sin_t, zeros, cos_t], dim=-1),
        ], dim=-2)  # [B, T, 3, 3]
        return R

    @staticmethod
    def _rotation_matrix_x(theta: torch.Tensor) -> torch.Tensor:
        """
        Build a batch of 3×3 rotation matrices around the X-axis (pitch).

        Args:
            theta: Rotation angles [B, T] in radians

        Returns:
            R: Rotation matrices [B, T, 3, 3]
        """
        cos_t = torch.cos(theta)
        sin_t = torch.sin(theta)
        zeros = torch.zeros_like(theta)
        ones = torch.ones_like(theta)

        # Rotation matrix around X-axis
        # [1    0     0  ]
        # [0   cos  -sin ]
        # [0   sin   cos ]
        R = torch.stack([
            torch.stack([ones, zeros, zeros], dim=-1),
            torch.stack([zeros, cos_t, -sin_t], dim=-1),
            torch.stack([zeros, sin_t, cos_t], dim=-1),
        ], dim=-2)  # [B, T, 3, 3]
        return R

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply orientation alignment.

        Args:
            x: Input skeleton [B, T, J, 3]

        Returns:
            x_aligned: Orientation-aligned skeleton [B, T, J, 3]
        """
        B, T, J, C = x.shape

        if self.enable_yaw:
            # Compute shoulder axis vector
            left_sh = x[:, :, self.left_shoulder_idx, :]    # [B, T, 3]
            right_sh = x[:, :, self.right_shoulder_idx, :]  # [B, T, 3]
            shoulder_vec = right_sh - left_sh                # [B, T, 3]

            # Compute yaw angle from shoulder axis projected onto XZ-plane
            # atan2(z_component, x_component)
            yaw = torch.atan2(shoulder_vec[:, :, 2], shoulder_vec[:, :, 0])  # [B, T]

            # Build rotation matrix to align shoulder axis to canonical X-axis
            R_yaw = self._rotation_matrix_y(-yaw)  # [B, T, 3, 3]

            # Apply rotation: x_rot = x @ R^T  (equivalent to R @ x for row vectors)
            # x: [B, T, J, 3] -> [B*T, J, 3]  R: [B, T, 3, 3] -> [B*T, 3, 3]
            x_flat = x.reshape(B * T, J, C)                            # [B*T, J, 3]
            R_flat = R_yaw.reshape(B * T, 3, 3)                        # [B*T, 3, 3]
            x_flat = torch.bmm(x_flat, R_flat.transpose(1, 2))         # [B*T, J, 3]
            x = x_flat.reshape(B, T, J, C)                             # [B, T, J, 3]

        if self.enable_pitch:
            # Compute spine vector for pitch alignment
            left_sh = x[:, :, self.left_shoulder_idx, :]
            right_sh = x[:, :, self.right_shoulder_idx, :]
            shoulder_mid = (left_sh + right_sh) / 2.0  # [B, T, 3]

            # Use shoulder midpoint Y and Z for pitch
            pitch = torch.atan2(shoulder_mid[:, :, 2], shoulder_mid[:, :, 1])  # [B, T]
            R_pitch = self._rotation_matrix_x(-pitch)  # [B, T, 3, 3]

            x_flat = x.reshape(B * T, J, C)
            R_flat = R_pitch.reshape(B * T, 3, 3)
            x_flat = torch.bmm(x_flat, R_flat.transpose(1, 2))
            x = x_flat.reshape(B, T, J, C)

        return x


class HandednessCanonicalization(nn.Module):
    """
    Handedness Canonicalization.

    Detects the dominant hand using motion energy and mirrors
    left-handed signing sequences so that the dominant hand
    is always on the right side.

    Input:  [B, T, J, 3]
    Output: [B, T, J, 3]
    """

    def __init__(self, skeleton_cfg: SkeletonConfig, norm_cfg: NormalizationConfig):
        super().__init__()
        self.left_wrist_idx = skeleton_cfg.left_wrist_idx
        self.right_wrist_idx = skeleton_cfg.right_wrist_idx
        self.mode = norm_cfg.handedness_mode
        self.window = norm_cfg.motion_energy_window

    def _compute_motion_energy(self, joint_traj: torch.Tensor) -> torch.Tensor:
        """
        Compute motion energy of a joint trajectory.

        Motion energy = sum of squared frame-to-frame displacements.

        Args:
            joint_traj: Joint trajectory [B, T, 3]

        Returns:
            energy: Motion energy scalar per sample [B]
        """
        # Frame-to-frame velocity
        velocity = joint_traj[:, 1:, :] - joint_traj[:, :-1, :]  # [B, T-1, 3]
        # Squared speed magnitude summed over time
        energy = (velocity ** 2).sum(dim=(-1, -2))  # [B]
        return energy

    def _detect_dominant_hand(self, x: torch.Tensor) -> torch.Tensor:
        """
        Detect which hand is dominant using motion energy.

        Args:
            x: Input skeleton [B, T, J, 3]

        Returns:
            is_left_dominant: Boolean mask [B] — True if left hand is dominant
        """
        left_traj = x[:, :, self.left_wrist_idx, :]    # [B, T, 3]
        right_traj = x[:, :, self.right_wrist_idx, :]   # [B, T, 3]

        left_energy = self._compute_motion_energy(left_traj)   # [B]
        right_energy = self._compute_motion_energy(right_traj)  # [B]

        is_left_dominant = left_energy > right_energy  # [B]
        return is_left_dominant

    @staticmethod
    def _mirror_x(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Mirror the X-coordinate for samples indicated by mask.

        Args:
            x: Input skeleton [B, T, J, 3]
            mask: Boolean mask [B] — which samples to mirror

        Returns:
            x_mirrored: Mirrored skeleton [B, T, J, 3]
        """
        x_out = x.clone()
        if mask.any():
            # Flip the x-coordinate (index 0) for masked samples
            x_out[mask, :, :, 0] = -x_out[mask, :, :, 0]
        return x_out

    def forward(
        self,
        x: torch.Tensor,
        force_mirror: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply handedness canonicalization.

        Args:
            x: Input skeleton [B, T, J, 3]
            force_mirror: Optional boolean mask [B] to manually override
                          automatic detection. True = force mirror.

        Returns:
            x_canon: Handedness-canonicalized skeleton [B, T, J, 3]
        """
        if self.mode == "none":
            return x

        if self.mode == "force_right":
            # Assume all are already right-handed
            return x

        if self.mode == "force_left":
            # Mirror everything
            return self._mirror_x(x, torch.ones(x.size(0), dtype=torch.bool, device=x.device))

        # mode == "auto"
        if force_mirror is not None:
            mirror_mask = force_mirror
        else:
            mirror_mask = self._detect_dominant_hand(x)

        return self._mirror_x(x, mirror_mask)


class DeterministicNormalizationPipeline(nn.Module):
    """
    Full Deterministic Geometric Normalization Pipeline.

    Sequentially applies:
        1. Root-centered transformation
        2. Scale normalization
        3. Orientation alignment
        4. Handedness canonicalization

    Input:  [B, T, J, 3]
    Output: [B, T, J, 3]

    This module wraps all four deterministic transforms into a single
    callable module for clean integration with the learnable encoder.
    """

    def __init__(self, config: CanonSignConfig):
        super().__init__()
        skel = config.skeleton
        norm = config.normalization

        self.root_center = RootCenteredTransform(skel, norm)
        self.scale_norm = ScaleNormalization(skel, norm)
        self.orient_align = OrientationAlignment(skel, norm)
        self.handedness = HandednessCanonicalization(skel, norm)

    def forward(
        self,
        x: torch.Tensor,
        force_mirror: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Apply the full deterministic normalization pipeline.

        Args:
            x: Raw 3D skeleton [B, T, J, 3]
            force_mirror: Optional handedness override [B]

        Returns:
            x_norm: Fully normalized skeleton [B, T, J, 3]
        """
        x = self.root_center(x)                          # Step 1: Root centering
        x = self.scale_norm(x)                            # Step 2: Scale normalization
        x = self.orient_align(x)                          # Step 3: Orientation alignment
        x = self.handedness(x, force_mirror=force_mirror) # Step 4: Handedness canonicalization
        return x
