"""Tests for transformer fusion."""

import torch

from leya.fusion.transformer_fusion import TransformerFusion


class TestTransformerFusion:
    def _make_features(self, B=4):
        return [torch.randn(B, 768), torch.randn(B, 256), torch.randn(B, 256), torch.randn(B, 128)]

    def test_output_shapes(self):
        model = TransformerFusion([768, 256, 256, 128])
        feats = self._make_features()
        logits, fused = model(feats)
        assert logits.shape == (4, 2)
        assert fused.shape == (4, 128)

    def test_with_mask(self):
        model = TransformerFusion([768, 256, 256, 128])
        feats = self._make_features()
        mask = torch.tensor([[True, True, False, True]] * 4)
        logits, fused = model(feats, mask)
        assert logits.shape == (4, 2)

    def test_gradients(self):
        model = TransformerFusion([768, 256, 256, 128])
        feats = [f.requires_grad_(True) for f in self._make_features()]
        logits, _ = model(feats)
        logits.sum().backward()
        assert feats[0].grad is not None
