"""Prototype-augmented fusion (Section 3.5).

Extends transformer fusion with learnable prototypes:
- K=16 prototypes per class
- Cosine similarity with temperature tau=0.3 (Eq. 9)
- Loss = L_cls + lambda_proto * L_proto + lambda_div * L_div (Eq. 10)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from leya.config import FusionConfig
from leya.fusion.transformer_fusion import TransformerFusion


class PrototypeAugmentedFusion(nn.Module):
    """Prototype-augmented multimodal fusion.

    Adds learnable class prototypes to the transformer fusion model.
    Prototypes serve as class-representative anchors in the shared space.
    """

    def __init__(
        self,
        modality_dims: list[int],
        config: FusionConfig | None = None,
    ) -> None:
        super().__init__()
        cfg = config or FusionConfig()
        self.config = cfg

        self.fusion = TransformerFusion(modality_dims, cfg)

        # Learnable prototypes: (num_classes, K, d)
        K = cfg.num_prototypes_per_class
        d = cfg.shared_dim
        C = cfg.num_classes
        self.prototypes = nn.Parameter(torch.randn(C, K, d) * 0.02)
        self.tau = cfg.prototype_temperature

    def compute_prototype_logits(self, fused: torch.Tensor) -> torch.Tensor:
        """Compute prototype-based classification (Eq. 9).

        Cosine similarity between fused representation and class prototypes,
        max over K prototypes per class, scaled by temperature.

        Args:
            fused: (B, d) fused representation.

        Returns:
            (B, C) prototype logits.
        """
        B, d = fused.shape
        C, K, _ = self.prototypes.shape

        # Normalize
        fused_norm = F.normalize(fused, dim=-1)  # (B, d)
        proto_norm = F.normalize(self.prototypes, dim=-1)  # (C, K, d)

        # Cosine similarity: (B, C, K)
        fused_expanded = fused_norm.unsqueeze(1).unsqueeze(2)  # (B, 1, 1, d)
        proto_expanded = proto_norm.unsqueeze(0)  # (1, C, K, d)
        sim = (fused_expanded * proto_expanded).sum(dim=-1)  # (B, C, K)

        # Max over prototypes per class
        max_sim, _ = sim.max(dim=-1)  # (B, C)

        return max_sim / self.tau

    def compute_diversity_loss(self) -> torch.Tensor:
        """Compute diversity regularization to prevent prototype collapse.

        Encourages prototypes within each class to be diverse.
        """
        C, K, d = self.prototypes.shape
        proto_norm = F.normalize(self.prototypes, dim=-1)  # (C, K, d)

        # Pairwise cosine sim within each class
        total_div = torch.tensor(0.0, device=self.prototypes.device)
        for c in range(C):
            sim_matrix = torch.mm(proto_norm[c], proto_norm[c].t())  # (K, K)
            # Exclude diagonal
            mask = ~torch.eye(K, dtype=torch.bool, device=sim_matrix.device)
            total_div = total_div + sim_matrix[mask].mean()

        return total_div / C

    def forward(
        self,
        features: list[torch.Tensor],
        mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass with prototype augmentation.

        Args:
            features: List of (B, D_m) per-modality features.
            mask: (B, M) modality availability mask.

        Returns:
            Dict with 'logits', 'proto_logits', 'fused', 'diversity_loss'.
        """
        logits, fused = self.fusion(features, mask)
        proto_logits = self.compute_prototype_logits(fused)
        div_loss = self.compute_diversity_loss()

        return {
            "logits": logits,
            "proto_logits": proto_logits,
            "fused": fused,
            "diversity_loss": div_loss,
        }


def compute_combined_loss(
    outputs: dict[str, torch.Tensor],
    targets: torch.Tensor,
    config: FusionConfig,
    label_smoothing: float = 0.02,
) -> torch.Tensor:
    """Compute combined loss (Eq. 10).

    L = L_cls + lambda_proto * L_proto + lambda_div * L_div

    Args:
        outputs: Dict from PrototypeAugmentedFusion.forward().
        targets: (B,) integer class labels.
        config: Fusion config with lambda weights.
        label_smoothing: Label smoothing factor.

    Returns:
        Scalar combined loss.
    """
    ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    l_cls = ce(outputs["logits"], targets)
    l_proto = ce(outputs["proto_logits"], targets)
    l_div = outputs["diversity_loss"]

    return l_cls + config.lambda_proto * l_proto + config.lambda_div * l_div
