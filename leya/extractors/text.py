"""Text feature extractor (DistilRoBERTa-based).

Fine-tuned EmotionDistilRoBERTa with MLP head.
Best unimodal: 68.54% MF1 on dev set.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from leya.config import TextConfig


class TextExtractor(nn.Module):
    """Text feature extractor.

    Simplified — real model uses DistilRoBERTa fine-tuned on emotion data.
    """

    def __init__(self, config: TextConfig | None = None) -> None:
        super().__init__()
        cfg = config or TextConfig()
        self.encoder = nn.Sequential(
            nn.Linear(cfg.embed_dim, cfg.hidden_dim),
            nn.ReLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        self.output_dim = cfg.hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, D) text embedding -> (B, hidden_dim)."""
        return self.encoder(x)
