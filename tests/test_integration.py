"""Integration tests: full pipeline."""

import torch

from leya.config import FusionConfig
from leya.ensemble import ensemble_predictions
from leya.evaluation import macro_f1
from leya.fusion.prototype import PrototypeAugmentedFusion, compute_combined_loss


class TestFullPipeline:
    def test_train_and_evaluate(self):
        """Full: features -> fusion -> loss -> ensemble -> MF1."""
        cfg = FusionConfig()
        dims = [768, 256, 256, 128]
        B = 8

        # Train one step
        model = PrototypeAugmentedFusion(dims, cfg)
        features = [torch.randn(B, d) for d in dims]
        targets = torch.randint(0, 2, (B,))

        out = model(features)
        loss = compute_combined_loss(out, targets, cfg)
        loss.backward()

        # Ensemble from 3 models
        all_logits = []
        for _ in range(3):
            m = PrototypeAugmentedFusion(dims, cfg)
            with torch.no_grad():
                o = m(features)
            all_logits.append(o["logits"])

        preds, probs = ensemble_predictions(all_logits)
        mf1 = macro_f1(preds, targets)
        assert 0 <= mf1 <= 1

    def test_missing_modality(self):
        """Test with one modality missing."""
        cfg = FusionConfig()
        dims = [768, 256, 256, 128]
        B = 4
        model = PrototypeAugmentedFusion(dims, cfg)

        features = [torch.randn(B, d) for d in dims]
        mask = torch.ones(B, 4, dtype=torch.bool)
        mask[:, 2] = False  # Audio missing

        out = model(features, mask)
        assert torch.isfinite(out["logits"]).all()
