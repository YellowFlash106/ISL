"""
CanonSign — Loss Functions
==========================

Implements the three loss components for canonical representation learning:

1. Canonical Consistency Loss (L_canon)
   - Enforces that same-sign different-signer embeddings converge

2. NT-Xent Contrastive Loss (L_ntxent)
   - InfoNCE-style contrastive objective with temperature scaling

3. Triplet Canonicalization Loss (L_triplet)
   - Margin-based triplet loss with hard negative mining

4. Total Loss (L_total)
   - Weighted combination: L_cls + λ₁·L_canon + λ₂·L_contrast

All losses are batch-efficient, GPU-compatible, and support masking.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .config import LossConfig


# ──────────────────────────────────────────────────────────────────────────────
# 1. Canonical Consistency Loss
# ──────────────────────────────────────────────────────────────────────────────

class CanonicalConsistencyLoss(nn.Module):
    """
    Canonical Consistency Loss.

    Enforces that embeddings of the same sign performed by different
    signers should converge to the same point in latent space.

    Formula:
        L_canon = (1/N_pairs) · Σ_{i,j ∈ positive pairs} ||z_i − z_j||²

    Positive pairs are mined from batch using sign labels: samples with
    the same sign label but different signer IDs form positive pairs.

    Args:
        norm: Distance norm — "l1" or "l2"
    """

    def __init__(self, norm: str = "l2"):
        super().__init__()
        self.norm = norm

    def forward(
        self,
        z: torch.Tensor,
        sign_labels: torch.Tensor,
        signer_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute canonical consistency loss.

        Args:
            z: Canonical embeddings [B, D]
            sign_labels: Sign class labels [B]
            signer_labels: Optional signer IDs [B] — if provided, only
                           pairs with different signers are used

        Returns:
            loss: Scalar consistency loss
        """
        B = z.size(0)

        # Build positive pair mask: same sign
        sign_eq = sign_labels.unsqueeze(0) == sign_labels.unsqueeze(1)  # [B, B]

        if signer_labels is not None:
            # Require different signers
            signer_neq = signer_labels.unsqueeze(0) != signer_labels.unsqueeze(1)  # [B, B]
            pair_mask = sign_eq & signer_neq  # [B, B]
        else:
            pair_mask = sign_eq  # [B, B]

        # Remove self-pairs
        diag_mask = ~torch.eye(B, dtype=torch.bool, device=z.device)
        pair_mask = pair_mask & diag_mask  # [B, B]

        # Use upper triangle to avoid double counting
        pair_mask = torch.triu(pair_mask, diagonal=1)  # [B, B]

        num_pairs = pair_mask.sum().float()
        if num_pairs < 1:
            return torch.tensor(0.0, device=z.device, requires_grad=True)

        # Compute pairwise distances
        if self.norm == "l2":
            # ||z_i - z_j||² via expansion
            dist_sq = torch.cdist(z, z, p=2.0).pow(2)  # [B, B]
        else:
            dist_sq = torch.cdist(z, z, p=1.0)  # [B, B]

        # Masked mean
        loss = (dist_sq * pair_mask.float()).sum() / num_pairs
        return loss


# ──────────────────────────────────────────────────────────────────────────────
# 2. NT-Xent (Normalized Temperature-scaled Cross-Entropy) Loss
# ──────────────────────────────────────────────────────────────────────────────

class NTXentLoss(nn.Module):
    """
    NT-Xent Contrastive Loss (InfoNCE variant).

    For each anchor in the batch, positive pairs share the same sign label
    (different signers), and all other samples are negatives.

    Formula:
        L = -log( exp(sim(z_i, z_j)/τ) / Σ_k exp(sim(z_i, z_k)/τ) )

    where sim(·,·) is cosine similarity and τ is temperature.

    Args:
        temperature: Temperature scaling factor (default: 0.07)
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        z: torch.Tensor,
        sign_labels: torch.Tensor,
        signer_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute NT-Xent contrastive loss.

        Args:
            z: L2-normalized embeddings [B, D]
            sign_labels: Sign class labels [B]
            signer_labels: Optional signer IDs [B]

        Returns:
            loss: Scalar NT-Xent loss
        """
        B = z.size(0)
        device = z.device

        # Cosine similarity matrix (z is already L2-normalized from encoder)
        sim_matrix = torch.mm(z, z.t()) / self.temperature  # [B, B]

        # Positive mask: same sign
        pos_mask = sign_labels.unsqueeze(0) == sign_labels.unsqueeze(1)  # [B, B]

        if signer_labels is not None:
            signer_neq = signer_labels.unsqueeze(0) != signer_labels.unsqueeze(1)
            pos_mask = pos_mask & signer_neq

        # Remove self-similarities
        self_mask = torch.eye(B, dtype=torch.bool, device=device)
        pos_mask = pos_mask & ~self_mask

        # Check if any positives exist
        pos_count = pos_mask.sum(dim=1)  # [B]
        valid_anchors = pos_count > 0     # [B]

        if not valid_anchors.any():
            return torch.tensor(0.0, device=device, requires_grad=True)

        # For numerical stability, subtract max
        sim_matrix = sim_matrix - sim_matrix.max(dim=1, keepdim=True)[0].detach()

        # Denominator: sum over all non-self entries
        neg_mask = ~self_mask  # [B, B]
        exp_sim = torch.exp(sim_matrix) * neg_mask.float()  # [B, B]
        log_denom = torch.log(exp_sim.sum(dim=1) + 1e-8)    # [B]

        # Numerator: mean log-sum of positive similarities
        # For each anchor, average over its positive pairs
        pos_sim = sim_matrix * pos_mask.float()  # [B, B]

        # Per-anchor loss: -mean of (sim_pos - log_denom)
        loss_per_anchor = -(pos_sim.sum(dim=1) / pos_count.clamp(min=1) - log_denom)

        # Average over valid anchors only
        loss = loss_per_anchor[valid_anchors].mean()
        return loss


# ──────────────────────────────────────────────────────────────────────────────
# 3. Triplet Canonicalization Loss
# ──────────────────────────────────────────────────────────────────────────────

class TripletCanonLoss(nn.Module):
    """
    Triplet Loss with Hard Negative Mining for Canonicalization.

    For each anchor:
        - Positive: same sign, different signer (hardest positive)
        - Negative: different sign (hardest negative)

    Formula:
        L = max(0, ||z_a − z_p||² − ||z_a − z_n||² + margin)

    Args:
        margin: Triplet margin (default: 1.0)
        hard_mining: If True, use hardest positive and hardest negative
    """

    def __init__(self, margin: float = 1.0, hard_mining: bool = True):
        super().__init__()
        self.margin = margin
        self.hard_mining = hard_mining

    def forward(
        self,
        z: torch.Tensor,
        sign_labels: torch.Tensor,
        signer_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute triplet loss with optional hard mining.

        Args:
            z: Embeddings [B, D]
            sign_labels: Sign labels [B]
            signer_labels: Optional signer IDs [B]

        Returns:
            loss: Scalar triplet loss
        """
        B = z.size(0)
        device = z.device

        # Pairwise squared L2 distance matrix
        dist_sq = torch.cdist(z, z, p=2.0).pow(2)  # [B, B]

        # Positive mask: same sign
        pos_mask = sign_labels.unsqueeze(0) == sign_labels.unsqueeze(1)  # [B, B]
        if signer_labels is not None:
            signer_neq = signer_labels.unsqueeze(0) != signer_labels.unsqueeze(1)
            pos_mask = pos_mask & signer_neq

        # Remove self
        self_mask = torch.eye(B, dtype=torch.bool, device=device)
        pos_mask = pos_mask & ~self_mask

        # Negative mask: different sign
        neg_mask = sign_labels.unsqueeze(0) != sign_labels.unsqueeze(1)  # [B, B]

        if self.hard_mining:
            # Hardest positive: max distance among positives
            pos_dist = dist_sq.clone()
            pos_dist[~pos_mask] = 0.0
            hardest_pos, _ = pos_dist.max(dim=1)  # [B]

            # Hardest negative: min distance among negatives
            neg_dist = dist_sq.clone()
            neg_dist[~neg_mask] = float("inf")
            hardest_neg, _ = neg_dist.min(dim=1)  # [B]
        else:
            # Random sampling (simplified — use mean for semi-hard)
            pos_dist = dist_sq.clone()
            pos_dist[~pos_mask] = 0.0
            pos_count = pos_mask.float().sum(dim=1).clamp(min=1)
            hardest_pos = pos_dist.sum(dim=1) / pos_count

            neg_dist = dist_sq.clone()
            neg_dist[~neg_mask] = 0.0
            neg_count = neg_mask.float().sum(dim=1).clamp(min=1)
            hardest_neg = neg_dist.sum(dim=1) / neg_count

        # Valid anchors: must have both positive and negative pairs
        has_pos = pos_mask.any(dim=1)
        has_neg = neg_mask.any(dim=1)
        valid = has_pos & has_neg

        if not valid.any():
            return torch.tensor(0.0, device=device, requires_grad=True)

        # Triplet loss: max(0, d_pos - d_neg + margin)
        triplet_loss = F.relu(hardest_pos - hardest_neg + self.margin)
        loss = triplet_loss[valid].mean()
        return loss


# ──────────────────────────────────────────────────────────────────────────────
# 4. Combined Total Loss
# ──────────────────────────────────────────────────────────────────────────────

class CanonSignTotalLoss(nn.Module):
    """
    Total Loss for CanonSign Training.

    L_total = L_cls + λ₁·L_canon + λ₂·(w_ntxent·L_ntxent + w_triplet·L_triplet)

    Combines:
        1. Cross-entropy classification loss (with label smoothing)
        2. Canonical consistency loss
        3. Contrastive losses (NT-Xent + Triplet)

    All weights are configurable via LossConfig.
    """

    def __init__(self, loss_cfg: LossConfig):
        super().__init__()

        self.lambda_cls = loss_cfg.lambda_cls
        self.lambda_canon = loss_cfg.lambda_canon
        self.lambda_contrast = loss_cfg.lambda_contrast

        # Classification loss
        self.cls_loss = nn.CrossEntropyLoss(label_smoothing=loss_cfg.label_smoothing)

        # Canonical consistency loss
        self.canon_loss = CanonicalConsistencyLoss(norm=loss_cfg.canon_norm)

        # Contrastive losses
        self.ntxent_loss = NTXentLoss(temperature=loss_cfg.temperature)
        self.ntxent_weight = loss_cfg.ntxent_weight

        self.triplet_loss = TripletCanonLoss(
            margin=loss_cfg.triplet_margin,
            hard_mining=loss_cfg.hard_negative_mining,
        )
        self.triplet_weight = loss_cfg.triplet_weight

    def forward(
        self,
        logits: torch.Tensor,
        z: torch.Tensor,
        sign_labels: torch.Tensor,
        signer_labels: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        Compute total loss with component breakdown.

        Args:
            logits: Class predictions [B, num_classes]
            z: Canonical embeddings [B, D]
            sign_labels: Sign class labels [B]
            signer_labels: Optional signer IDs [B]

        Returns:
            Dictionary with:
                - "total": Total weighted loss (scalar)
                - "cls": Classification loss
                - "canon": Canonical consistency loss
                - "ntxent": NT-Xent contrastive loss
                - "triplet": Triplet loss
        """
        # Classification loss
        l_cls = self.cls_loss(logits, sign_labels)

        # Canonical consistency loss
        l_canon = self.canon_loss(z, sign_labels, signer_labels)

        # Contrastive losses
        l_ntxent = self.ntxent_loss(z, sign_labels, signer_labels)
        l_triplet = self.triplet_loss(z, sign_labels, signer_labels)

        l_contrast = (
            self.ntxent_weight * l_ntxent +
            self.triplet_weight * l_triplet
        )

        # Total loss
        l_total = (
            self.lambda_cls * l_cls +
            self.lambda_canon * l_canon +
            self.lambda_contrast * l_contrast
        )

        return {
            "total": l_total,
            "cls": l_cls,
            "canon": l_canon,
            "ntxent": l_ntxent,
            "triplet": l_triplet,
        }
