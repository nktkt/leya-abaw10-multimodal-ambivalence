"""Audio feature extractor: Wav2Vec2.0 + Mamba temporal encoder.

EmotionWav2Vec2.0 produces Ta x 1024 sequence, processed by
Mamba-based temporal encoder (hidden=256, FFN=512, state=8, conv=4).
Mean pooling -> linear -> audio embedding (Eq. 3).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from leya.config import AudioConfig


class SimplifiedMambaBlock(nn.Module):
    """Simplified Mamba-like block.

    Real Mamba uses selective state spaces with CUDA kernels.
    This implements the core idea: conv + gated MLP with state.
    """

    def __init__(self, dim: int, state_size: int = 8, conv_kernel: int = 4, expansion: int = 2) -> None:
        super().__init__()
        inner = dim * expansion
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, inner * 2)
        self.conv = nn.Conv1d(inner, inner, conv_kernel, padding=conv_kernel - 1, groups=inner)
        self.out_proj = nn.Linear(inner, dim)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D) -> (B, T, D)"""
        residual = x
        x = self.norm(x)
        xz = self.in_proj(x)
        x_branch, z = xz.chunk(2, dim=-1)

        # Conv branch
        x_conv = x_branch.transpose(1, 2)  # (B, inner, T)
        x_conv = self.conv(x_conv)[:, :, : x_branch.shape[1]]  # Causal trim
        x_conv = x_conv.transpose(1, 2)  # (B, T, inner)
        x_conv = self.act(x_conv)

        # Gate
        out = x_conv * self.act(z)
        return residual + self.out_proj(out)


class MambaTemporalEncoder(nn.Module):
    """Mamba-based temporal encoder for audio sequences."""

    def __init__(self, config: AudioConfig) -> None:
        super().__init__()
        self.proj = nn.Linear(config.wav2vec_dim, config.mamba_hidden)
        self.blocks = nn.ModuleList([
            SimplifiedMambaBlock(
                config.mamba_hidden,
                config.mamba_state_size,
                config.mamba_conv_kernel,
                config.mamba_expansion,
            )
            for _ in range(2)
        ])
        self.norm = nn.LayerNorm(config.mamba_hidden)
        self.dropout = nn.Dropout(config.mamba_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, wav2vec_dim) -> (B, mamba_hidden)"""
        x = self.proj(x)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        x = self.dropout(x)
        return x.mean(dim=1)  # Mean pooling (Eq. 3)


class AudioExtractor(nn.Module):
    """Audio extractor: Wav2Vec2.0 features + Mamba encoder."""

    def __init__(self, config: AudioConfig | None = None) -> None:
        super().__init__()
        cfg = config or AudioConfig()
        self.temporal = MambaTemporalEncoder(cfg)
        self.head = nn.Linear(cfg.mamba_hidden, cfg.mamba_hidden)
        self.output_dim = cfg.mamba_hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 1024) wav2vec features -> (B, D) audio embedding."""
        return self.head(self.temporal(x))
