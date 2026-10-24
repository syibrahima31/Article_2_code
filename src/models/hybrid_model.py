from __future__ import annotations

import torch
from torch import nn

from src.models.backbone_registry import build_backbone
from src.models.bayesian_layers import BayesianLinear
from src.models.edl_head import EDLHead


class HybridBNNEDLModel(nn.Module):
    def __init__(
        self,
        input_length: int,
        hidden_dim: int,
        bayes_hidden_dim: int,
        num_classes: int,
        evidence_cap: float | None = None,
        backbone_type: str = "mlp",
    ) -> None:
        super().__init__()
        self.backbone: nn.Module = build_backbone(backbone_type, input_length, hidden_dim)
        self.bayes = BayesianLinear(hidden_dim, bayes_hidden_dim)
        self.act = nn.ReLU()
        self.edl_head = EDLHead(bayes_hidden_dim, num_classes, evidence_cap=evidence_cap)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        bayes_out, kl = self.bayes(features)
        h = self.act(bayes_out)
        evidence, alpha = self.edl_head(h)
        probs = alpha / alpha.sum(dim=1, keepdim=True)
        return {"evidence": evidence, "alpha": alpha, "probs": probs, "kl": kl}
