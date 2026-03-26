"""Evaluation: Macro F1-score (MF1)."""

from __future__ import annotations

import torch


def macro_f1(predictions: torch.Tensor, targets: torch.Tensor, num_classes: int = 2) -> float:
    """Compute Macro F1-score.

    Args:
        predictions: (N,) predicted labels.
        targets: (N,) ground truth labels.
        num_classes: Number of classes.

    Returns:
        Macro F1-score.
    """
    f1_scores = []
    for c in range(num_classes):
        tp = ((predictions == c) & (targets == c)).sum().float()
        fp = ((predictions == c) & (targets != c)).sum().float()
        fn = ((predictions != c) & (targets == c)).sum().float()

        precision = tp / (tp + fp) if (tp + fp) > 0 else torch.tensor(0.0)
        recall = tp / (tp + fn) if (tp + fn) > 0 else torch.tensor(0.0)

        if (precision + recall) > 0:
            f1 = 2 * precision * recall / (precision + recall)
        else:
            f1 = torch.tensor(0.0)
        f1_scores.append(f1.item())

    return sum(f1_scores) / len(f1_scores)
