"""Scene feature extractor (VideoMAE-style).

VideoMAE-based model for spatial-temporal scene features.
Input: 16 uniformly sampled frames (224x224).
Tubelet embedding: 2x16x16 patches -> D=768 latent space.
Output: Global average pooling -> h_s embedding (Eq. 1).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from leya.config import SceneConfig


class TubeletEmbedding(nn.Module):
    """3D patch embedding for video (tubelet embedding)."""

    def __init__(self, config: SceneConfig) -> None:
        super().__init__()
        self.proj = nn.Conv3d(
            3, config.embed_dim,
            kernel_size=(config.tubelet_depth, config.patch_size, config.patch_size),
            stride=(config.tubelet_depth, config.patch_size, config.patch_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T, H, W) -> (B, N, D)"""
        x = self.proj(x)  # (B, D, T', H', W')
        return x.flatten(2).transpose(1, 2)  # (B, N, D)


class SceneExtractor(nn.Module):
    """VideoMAE-style scene feature extractor.

    Simplified version — real model uses full ViT with masked autoencoding
    pre-training on Kinetics-400.
    """

    def __init__(self, config: SceneConfig | None = None) -> None:
        super().__init__()
        cfg = config or SceneConfig()
        self.embed = TubeletEmbedding(cfg)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.embed_dim, nhead=12, dim_feedforward=cfg.embed_dim * 4,
            dropout=0.1, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=4)
        self.output_dim = cfg.embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extract scene features.

        Args:
            x: (B, C, T, H, W) video tensor.

        Returns:
            (B, D) scene embedding (global average pooling, Eq. 1).
        """
        tokens = self.embed(x)  # (B, N, D)
        tokens = self.encoder(tokens)  # (B, N, D)
        return tokens.mean(dim=1)  # (B, D) — global average pooling
