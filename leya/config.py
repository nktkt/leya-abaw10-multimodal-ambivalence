"""All hyperparameters from the paper."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FusionConfig:
    """Transformer fusion hyperparameters."""

    shared_dim: int = 128
    num_layers: int = 6
    num_heads: int = 4
    ffn_expansion: int = 6
    dropout: float = 0.45
    num_classes: int = 2
    num_modalities: int = 4
    # Prototype
    num_prototypes_per_class: int = 16
    prototype_temperature: float = 0.3
    lambda_proto: float = 0.2
    lambda_div: float = 0.0
    # Training
    lr: float = 9.44e-5
    weight_decay: float = 5.55e-4
    label_smoothing: float = 0.02
    grad_clip: float = 0.5


@dataclass
class SceneConfig:
    """VideoMAE scene extractor config."""

    num_frames: int = 16
    image_size: int = 224
    patch_size: int = 16
    tubelet_depth: int = 2
    embed_dim: int = 768


@dataclass
class FaceConfig:
    """Face extractor config."""

    num_frames: int = 30
    image_size: int = 224
    embed_dim: int = 1280  # EfficientNetB0 final feature dim
    hidden_dim: int = 16
    output_dim: int = 256


@dataclass
class AudioConfig:
    """Audio extractor config (Wav2Vec2.0 + Mamba)."""

    wav2vec_dim: int = 1024
    mamba_hidden: int = 256
    mamba_ffn: int = 512
    mamba_dropout: float = 0.1
    mamba_state_size: int = 8
    mamba_conv_kernel: int = 4
    mamba_expansion: int = 2


@dataclass
class TextConfig:
    """Text extractor config."""

    embed_dim: int = 768  # DistilRoBERTa hidden
    hidden_dim: int = 128
    dropout: float = 0.1


SEEDS: list[int] = [42, 2025, 7777, 12345, 31415]
