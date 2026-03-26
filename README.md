# Team LEYA ABAW10-BAH: Multimodal Ambivalence/Hesitancy Recognition

An unofficial implementation of "Team LEYA in 10th ABAW Competition:
Multimodal Ambivalence/Hesitancy Recognition Approach" (arXiv: 2603.12848)
by Ryumina et al. (St. Petersburg FRC RAS, HSE University).

## What This Project Implements

A multimodal system for detecting ambivalence/hesitancy in videos, using
four complementary modalities fused with prototype-augmented transformers:

1. **Scene** (VideoMAE-style): Tubelet embedding + ViT for spatial-temporal features
2. **Face** (EfficientNet + Statistical Pooling): Per-frame features with mean+std aggregation
3. **Audio** (Wav2Vec2.0 + Mamba): Temporal encoding with simplified selective state space
4. **Text** (DistilRoBERTa-style): Transformer encoder for linguistic cues
5. **Fusion**: Transformer (L=6, 4 heads, d=128) with modality embeddings and masked mean pooling
6. **Prototype-Augmented**: K=16 learnable prototypes per class, cosine similarity, temperature tau=0.3
7. **Ensemble**: 5 models (seeds 42/2025/7777/12345/31415), averaged probabilities
8. **Evaluation**: Macro F1-score

**Paper results:** 83.25% dev MF1 (single model), 71.43% test MF1 (ensemble).

**Included:** All architecture definitions, fusion model, prototype augmentation,
combined loss (Eq. 10), ensemble strategy, evaluation metrics, demo.

**Omitted:** Pre-trained weights, BAH dataset, YOLO face detection, real Mamba CUDA kernels.

## Project Structure

```
leya/
├── config.py                    # All hyperparameters
├── extractors/
│   ├── scene.py                 # VideoMAE-style (tubelet + ViT)
│   ├── face.py                  # EfficientNet + statistical pooling
│   ├── audio.py                 # Wav2Vec2.0 + Mamba temporal encoder
│   └── text.py                  # DistilRoBERTa-style
├── fusion/
│   ├── transformer_fusion.py    # Transformer fusion with modality embeddings
│   └── prototype.py             # Prototype-augmented variant
├── ensemble.py                  # 5-model ensemble
└── evaluation.py                # Macro F1

tests/  (21 tests)    examples/demo.py    docs/
```

## Requirements

- Python >= 3.10, PyTorch >= 2.0.0

## Installation

```bash
python -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
```

## Usage

```bash
python examples/demo.py
python -m pytest tests/ -v
```

## Disclaimer

Unofficial implementation. Official code: https://github.com/LEYA-HSE/ABAW10-BAH
