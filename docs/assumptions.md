# ABAW10-BAH: Assumptions and Limitations

## Assumptions

1. **Fusion transformer**: L=6 layers, 4 heads, FFN expansion=6, dropout=0.45,
   shared latent dim d=128.
2. **Prototype-augmented**: K=16 prototypes per class, temperature tau=0.3,
   lambda_proto=0.2, lambda_div=0 (disabled).
3. **Mamba encoder**: hidden=256, FFN=512, dropout=0.1, state_size=8,
   conv_kernel=4, expansion=2.
4. **Statistical pooling**: Concatenate mean and std over frame dimension.
5. **Ensemble**: Average class probabilities from 5 seed-specific models.

## Limitations

1. No pre-trained weights (VideoMAE, Wav2Vec2.0, EfficientNet, DistilRoBERTa).
2. No BAH dataset access.
3. No real video/audio/face processing.
4. Mamba layer implemented as a simplified SSM (real Mamba uses CUDA kernels).
