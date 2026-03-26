"""Face feature extractor with statistical pooling.

EfficientNetB0 fine-tuned on AffectNet+ extracts per-frame features.
30 frames uniformly sampled. Statistical pooling (Eq. 2): concatenate
mean and std over frames -> MLP head.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from leya.config import FaceConfig


class StatisticalPooling(nn.Module):
    """Statistical pooling: concatenate mean and std over time dimension."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) -> (B, 2*D)"""
        mean = x.mean(dim=1)
        std = x.std(dim=1)
        return torch.cat([mean, std], dim=-1)


class FaceExtractor(nn.Module):
    """Face feature extractor with statistical pooling (Eq. 2).

    Simplified — real model uses EfficientNetB0 pretrained on AffectNet+.
    """

    def __init__(self, config: FaceConfig | None = None) -> None:
        super().__init__()
        cfg = config or FaceConfig()
        # Simplified per-frame encoder (replaces EfficientNetB0)
        self.frame_encoder = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.hidden_dim),
            nn.ReLU(),
        )
        self.pool = StatisticalPooling()
        self.head = nn.Sequential(
            nn.Linear(cfg.hidden_dim * 2, cfg.output_dim),
            nn.ReLU(),
        )
        self.output_dim = cfg.output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract face features.

        Args:
            x: (B, T, D) per-frame face features.

        Returns:
            (B, output_dim) face embedding.
        """
        frame_feats = self.frame_encoder(x)  # (B, T, hidden)
        pooled = self.pool(frame_feats)  # (B, 2*hidden)
        return self.head(pooled)  # (B, output_dim)
