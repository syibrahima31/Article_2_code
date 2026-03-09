from __future__ import annotations

import torch
from torch import nn


class EDLHead(nn.Module):
    def __init__(self, in_features: int, num_classes: int, evidence_cap: float | None = None) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)
        self.softplus = nn.Softplus()
        self.evidence_cap = evidence_cap

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        evidence = self.softplus(self.fc(x))
        if self.evidence_cap is not None and self.evidence_cap > 0:
            evidence = torch.clamp(evidence, max=self.evidence_cap)
        alpha = evidence + 1.0
        return evidence, alpha
