"""Transformer-based multimodal fusion (Section 3.5).

Projects M modality features to shared latent space (d=128),
adds modality embeddings, processes through L=6 transformer layers,
masked mean pooling handles missing modalities.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from leya.config import FusionConfig


class ModalityProjector(nn.Module):
    """Project modality features to shared latent space (Eq. 4)."""

    def __init__(self, input_dim: int, output_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerFusion(nn.Module):
    """Transformer-based multimodal fusion.

    Each modality token = projected feature + modality embedding (Eq. 6).
    L=6 transformer layers with masked mean pooling (Eq. 8).
    """

    def __init__(
        self,
        modality_dims: list[int],
        config: FusionConfig | None = None,
    ) -> None:
        super().__init__()
        cfg = config or FusionConfig()
        self.config = cfg
        d = cfg.shared_dim

        # Modality-specific projectors
        self.projectors = nn.ModuleList([
            ModalityProjector(dim, d, cfg.dropout) for dim in modality_dims
        ])

        # Learnable modality embeddings (Eq. 6)
        self.modality_embeddings = nn.Parameter(
            torch.randn(len(modality_dims), d) * 0.02
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.num_heads,
            dim_feedforward=d * cfg.ffn_expansion,
            dropout=cfg.dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=cfg.num_layers)

        # Classification head
        self.classifier = nn.Linear(d, cfg.num_classes)

    def forward(
        self,
        features: list[torch.Tensor],
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse multimodal features.

        Args:
            features: List of (B, D_m) tensors, one per modality.
            mask: (B, M) boolean mask, True = modality available.

        Returns:
            logits: (B, num_classes) classification logits.
            fused: (B, d) fused representation.
        """
        # Project each modality and add modality embedding
        tokens = []
        for i, (feat, proj) in enumerate(zip(features, self.projectors)):
            projected = proj(feat)  # (B, d)
            projected = projected + self.modality_embeddings[i]  # (Eq. 6)
            tokens.append(projected)

        # Stack into sequence: (B, M, d)
        tokens = torch.stack(tokens, dim=1)

        # Transformer
        if mask is not None:
            # Convert to attention mask (True = ignore)
            src_key_padding_mask = ~mask
        else:
            src_key_padding_mask = None

        encoded = self.transformer(tokens, src_key_padding_mask=src_key_padding_mask)

        # Masked mean pooling (Eq. 8)
        if mask is not None:
            mask_expanded = mask.unsqueeze(-1).float()  # (B, M, 1)
            fused = (encoded * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        else:
            fused = encoded.mean(dim=1)

        logits = self.classifier(fused)
        return logits, fused
