# Team LEYA ABAW10-BAH: Implementation Plan

## Summary

**Paper:** Team LEYA in 10th ABAW Competition: Multimodal Ambivalence/Hesitancy
Recognition Approach (arXiv: 2603.12848)
**Authors:** Ryumina et al. (St. Petersburg FRC RAS, HSE University)
**Task:** Binary classification of ambivalence/hesitancy in videos
**Dataset:** BAH corpus (1,427 videos, 10.6 hours)

4-modality fusion: scene (VideoMAE) + face (EfficientNetB0) + audio
(Wav2Vec2.0 + Mamba) + text (DistilRoBERTa), with prototype-augmented
transformer fusion and 5-model ensemble. Best: 71.43% MF1.

## MVP Scope

### In Scope
1. **Feature extractors** (architecture definitions):
   - Scene: VideoMAE-style ViT with tubelet embedding
   - Face: EfficientNet + statistical pooling (mean+std)
   - Audio: Wav2Vec2.0 encoder + Mamba temporal encoder
   - Text: Transformer encoder with MLP head
2. **Fusion model**: Transformer-based with modality embeddings
3. **Prototype-augmented fusion** with learnable prototypes, cosine similarity
4. **Combined loss**: L_cls + lambda_proto * L_proto + lambda_div * L_div
5. **Ensemble**: Average probabilities across 5 seed runs
6. **Evaluation**: Macro F1-score (MF1)
7. **Demo** with synthetic multimodal features

### Intentionally Omitted
- Pre-trained model weights (VideoMAE, Wav2Vec2.0, etc.)
- BAH dataset
- YOLO face detection
- Real video/audio processing

## File Plan

```
leya/
├── __init__.py
├── config.py                # All hyperparameters from paper
├── extractors/
│   ├── __init__.py
│   ├── scene.py             # VideoMAE-style feature extractor
│   ├── face.py              # EfficientNet + statistical pooling
│   ├── audio.py             # Wav2Vec2.0 + Mamba temporal encoder
│   └── text.py              # Transformer text encoder
├── fusion/
│   ├── __init__.py
│   ├── transformer_fusion.py  # Transformer-based multimodal fusion
│   └── prototype.py           # Prototype-augmented variant
├── ensemble.py              # 5-model ensemble
├── evaluation.py            # Macro F1 computation
└── training.py              # Training loop

tests/
├── test_extractors.py
├── test_fusion.py
├── test_prototype.py
├── test_ensemble.py
└── test_integration.py
```
