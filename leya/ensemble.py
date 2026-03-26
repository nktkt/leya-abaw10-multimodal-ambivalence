"""Ensemble of 5 prototype-augmented fusion models.

Average class probabilities across 5 seed-specific models.
Seeds: [42, 2025, 7777, 12345, 31415].
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ensemble_predictions(
    all_logits: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ensemble by averaging class probabilities.

    Args:
        all_logits: List of (B, C) logits from each model.

    Returns:
        predictions: (B,) predicted class indices.
        avg_probs: (B, C) averaged probabilities.
    """
    probs = [F.softmax(logits, dim=-1) for logits in all_logits]
    avg_probs = torch.stack(probs).mean(dim=0)  # (B, C)
    predictions = avg_probs.argmax(dim=-1)  # (B,)
    return predictions, avg_probs
