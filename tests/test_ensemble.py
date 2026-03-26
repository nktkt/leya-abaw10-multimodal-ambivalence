"""Tests for ensemble and evaluation."""

import torch

from leya.ensemble import ensemble_predictions
from leya.evaluation import macro_f1


class TestEnsemble:
    def test_single_model(self):
        logits = [torch.tensor([[2.0, 0.0], [0.0, 2.0]])]
        preds, probs = ensemble_predictions(logits)
        assert preds.tolist() == [0, 1]
        assert probs.shape == (2, 2)

    def test_multiple_models(self):
        logits1 = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        logits2 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        logits3 = torch.tensor([[0.5, -0.5], [-0.5, 0.5]])
        preds, probs = ensemble_predictions([logits1, logits2, logits3])
        assert preds.tolist() == [0, 1]

    def test_five_models(self):
        logits_list = [torch.randn(10, 2) for _ in range(5)]
        preds, probs = ensemble_predictions(logits_list)
        assert preds.shape == (10,)
        assert probs.shape == (10, 2)


class TestMacroF1:
    def test_perfect(self):
        preds = torch.tensor([0, 1, 0, 1])
        targets = torch.tensor([0, 1, 0, 1])
        assert macro_f1(preds, targets) == 1.0

    def test_all_wrong(self):
        preds = torch.tensor([1, 0, 1, 0])
        targets = torch.tensor([0, 1, 0, 1])
        assert macro_f1(preds, targets) == 0.0

    def test_partial(self):
        preds = torch.tensor([0, 1, 0, 0])
        targets = torch.tensor([0, 1, 1, 0])
        f1 = macro_f1(preds, targets)
        assert 0 < f1 < 1
