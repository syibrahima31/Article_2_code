from __future__ import annotations

import torch
from torch import nn


class HybridEDLBNNLoss(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.num_classes = num_classes

    def forward(
        self,
        alpha: torch.Tensor,
        targets: torch.Tensor,
        kl: torch.Tensor,
        beta: float,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        y = torch.nn.functional.one_hot(targets, num_classes=self.num_classes).float()
        s = alpha.sum(dim=1, keepdim=True)
        probs = alpha / s

        # EDL data-fit term
        err = ((y - probs) ** 2).sum(dim=1)
        # EDL variance regularizer
        var = (alpha * (s - alpha) / (s * s * (s + 1.0))).sum(dim=1)
        edl_loss = (err + var).mean()

        total = edl_loss + beta * kl
        parts = {"total": float(total.detach()), "edl": float(edl_loss.detach()), "kl": float(kl.detach())}
        return total, parts
