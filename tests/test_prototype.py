"""Tests for prototype-augmented fusion."""

import torch

from leya.config import FusionConfig
from leya.fusion.prototype import PrototypeAugmentedFusion, compute_combined_loss


class TestPrototype:
    def _make_features(self, B=4):
        return [torch.randn(B, 768), torch.randn(B, 256), torch.randn(B, 256), torch.randn(B, 128)]

    def test_output_keys(self):
        model = PrototypeAugmentedFusion([768, 256, 256, 128])
        feats = self._make_features()
        out = model(feats)
        assert "logits" in out
        assert "proto_logits" in out
        assert "fused" in out
        assert "diversity_loss" in out

    def test_shapes(self):
        model = PrototypeAugmentedFusion([768, 256, 256, 128])
        feats = self._make_features()
        out = model(feats)
        assert out["logits"].shape == (4, 2)
        assert out["proto_logits"].shape == (4, 2)
        assert out["fused"].shape == (4, 128)

    def test_combined_loss(self):
        cfg = FusionConfig()
        model = PrototypeAugmentedFusion([768, 256, 256, 128], cfg)
        feats = self._make_features()
        out = model(feats)
        targets = torch.tensor([0, 1, 0, 1])
        loss = compute_combined_loss(out, targets, cfg)
        assert torch.isfinite(loss)
        assert loss.item() > 0

    def test_prototype_shapes(self):
        cfg = FusionConfig(num_prototypes_per_class=8)
        model = PrototypeAugmentedFusion([768, 256, 256, 128], cfg)
        assert model.prototypes.shape == (2, 8, 128)
