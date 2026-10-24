from __future__ import annotations

import torch
from torch import nn

from src.models.backbone_registry import build_backbone
from src.models.bayesian_layers import BayesianLinear
from src.models.edl_head import EDLHead


class DeterministicSoftmaxModel(nn.Module):
    def __init__(self, input_length: int, hidden_dim: int, num_classes: int, backbone_type: str = "mlp") -> None:
        super().__init__()
        self.backbone = build_backbone(backbone_type, input_length, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        logits = self.head(features)
        probs = torch.softmax(logits, dim=1)
        return {"logits": logits, "probs": probs}


class MCDropoutModel(nn.Module):
    def __init__(
        self,
        input_length: int,
        hidden_dim: int,
        num_classes: int,
        p: float = 0.2,
        backbone_type: str = "mlp",
    ) -> None:
        super().__init__()
        self.backbone = build_backbone(backbone_type, input_length, hidden_dim)
        self.dropout = nn.Dropout(p=p)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.dropout(self.backbone(x))
        logits = self.head(features)
        probs = torch.softmax(logits, dim=1)
        return {"logits": logits, "probs": probs}


class EDLOnlyModel(nn.Module):
    def __init__(
        self,
        input_length: int,
        hidden_dim: int,
        num_classes: int,
        evidence_cap: float | None = None,
        backbone_type: str = "mlp",
    ) -> None:
        super().__init__()
        self.backbone = build_backbone(backbone_type, input_length, hidden_dim)
        self.edl_head = EDLHead(hidden_dim, num_classes, evidence_cap=evidence_cap)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        evidence, alpha = self.edl_head(features)
        probs = alpha / alpha.sum(dim=1, keepdim=True)
        return {"evidence": evidence, "alpha": alpha, "probs": probs}


class BNNOnlyModel(nn.Module):
    def __init__(self, input_length: int, hidden_dim: int, num_classes: int, backbone_type: str = "mlp") -> None:
        super().__init__()
        self.backbone = build_backbone(backbone_type, input_length, hidden_dim)
        self.bayes = BayesianLinear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        logits, kl = self.bayes(features)
        probs = torch.softmax(logits, dim=1)
        return {"logits": logits, "probs": probs, "kl": kl}
