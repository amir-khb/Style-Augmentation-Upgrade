"""
Loss for multi-label remote sensing classification: binary cross-entropy on logits (all methods).
"""
import torch.nn as nn


class BCEWithLogitsLoss(nn.Module):
    """Standard BCE for multi-label classification."""

    def __init__(self, pos_weight=None):
        super().__init__()
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, logits, targets):
        return self.criterion(logits, targets.float())


def build_loss(loss_type: str, cfg: dict):
    """Only 'bce' is supported."""
    if loss_type == 'bce':
        return BCEWithLogitsLoss()
    raise ValueError(f"Unknown loss type: {loss_type}. Use 'bce'.")
