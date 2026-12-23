import torch
import torch.nn as nn
import torch.nn.functional as F


class DualObjectiveLoss(nn.Module):
    def __init__(self, alpha: float = 0.1):
        super().__init__()
        self.alpha = alpha

    def forward(self, logits, targets, pooled, reconstructed, mixup_lam=None, targets_b=None):
        if mixup_lam is not None and targets_b is not None:
            ce = mixup_lam * F.cross_entropy(logits, targets) + (1.0 - mixup_lam) * F.cross_entropy(logits, targets_b)
        else:
            ce = F.cross_entropy(logits, targets)

        mse = F.mse_loss(reconstructed, pooled.detach())
        total = ce + self.alpha * mse
        return total, ce.detach(), mse.detach()
