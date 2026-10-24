"""Generic 1-D CNN backbone + Evidential head for ECG classification.

The backbone is intentionally a standard, unremarkable 1-D CNN: it is NOT a
contribution of this work, only a neutral base classifier on which the
conformal-evidential framework is demonstrated. Conformal prediction is
backbone-agnostic, so a generic CNN is the appropriate, fair choice.
"""
from __future__ import annotations

import torch
from torch import nn


class SimpleCNN1D(nn.Module):
    """Standard 4-block 1-D CNN: (B, L) -> (B, hidden_dim).

    A conventional Conv-BN-ReLU feature extractor (32-64-128-256) with dropout,
    deliberately unremarkable: the neutral, well-trained base on which the
    conformal framework is demonstrated, not a contribution. Four blocks give a
    strong-but-standard classifier so prediction sets are as compact as the base
    accuracy allows.
    """

    def __init__(self, input_length: int = 500, hidden_dim: int = 128,
                 dropout: float = 0.2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(32), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.drop = nn.Dropout(dropout)
        self.proj = nn.Linear(256, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x.unsqueeze(1)).squeeze(-1)   # (B, 256)
        return self.proj(self.drop(x))                   # (B, hidden_dim)


class CNNEvidential(nn.Module):
    """Generic CNN backbone + Evidential Deep Learning head.

        feature -> Linear -> Softplus -> evidence e_k >= 0
        alpha_k = e_k + 1 ; p_k = alpha_k / S ; U = C / S   (single forward pass)

    forward() returns probs (used by both the EDL loss and the conformal layer).
    """

    def __init__(self, input_length: int = 500, hidden_dim: int = 128,
                 num_classes: int = 5, evidence_cap: float = 20.0) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.evidence_cap = evidence_cap
        self.backbone = SimpleCNN1D(input_length, hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.backbone(x)
        evidence = self.softplus(self.fc(feat))
        if self.evidence_cap > 0:
            evidence = evidence.clamp(max=self.evidence_cap)
        alpha = evidence + 1.0
        S = alpha.sum(dim=1, keepdim=True)
        return {
            "evidence": evidence,
            "alpha": alpha,
            "probs": alpha / S,
            "uncertainty": self.num_classes / S,
        }


class CNNSoftmax(nn.Module):
    """Same generic CNN backbone + standard softmax head (ablation baseline).

    Used to test whether the evidential head actually improves the conformal
    prediction sets, versus a plain softmax classifier under identical training.
    forward() returns {"probs": softmax} so it is interchangeable with CNNEvidential
    at the conformal layer.
    """

    def __init__(self, input_length: int = 500, hidden_dim: int = 128,
                 num_classes: int = 5) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.backbone = SimpleCNN1D(input_length, hidden_dim)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        logits = self.fc(self.backbone(x))
        return {"logits": logits, "probs": torch.softmax(logits, dim=1)}
