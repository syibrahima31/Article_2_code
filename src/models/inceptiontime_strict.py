"""InceptionTime models for ECG arrhythmia classification (MIT-BIH).

Classes:
  InceptionBlock1DStrict  — single Inception block (4 branches + bottleneck)
  ResidualProjection      — Conv1d(k=1) skip-connection projection
  InceptionTimeBackbone   — shared 6-block feature extractor → (B, 512)
  InceptionTimeStrict     — backbone + Dense head → logits  (standard CE)
  InceptionTimeEDL        — backbone + EDL head  → evidence/alpha/probs/uncertainty
  InceptionTimeEnsemble   — ensemble wrapper for InceptionTimeStrict

Reference: Fawaz et al., "InceptionTime: Finding AlexNet for Time Series
Classification", Data Mining and Knowledge Discovery, 2020.
"""
from __future__ import annotations

import torch
from torch import nn


# ──────────────────────────────────────────────────────────────────
#  Building blocks
# ──────────────────────────────────────────────────────────────────

class InceptionBlock1DStrict(nn.Module):
    """Single Inception block — 4 branches, bottleneck, BN+ReLU fusion.

    Branches:
        1. Bottleneck(k=1) → Conv1d(k=10)
        2. Bottleneck(k=1) → Conv1d(k=20)
        3. Bottleneck(k=1) → Conv1d(k=40)
        4. MaxPool1d(k=3)  → Conv1d(k=1)   (bypasses bottleneck)

    Output channels = nb_filters × 4.
    """

    def __init__(self, in_channels: int, nb_filters: int = 32, bottleneck_size: int = 32) -> None:
        super().__init__()
        self.bottleneck = nn.Conv1d(in_channels, bottleneck_size, kernel_size=1, bias=False)
        self.conv10 = nn.Conv1d(bottleneck_size, nb_filters, kernel_size=10, padding='same', bias=False)
        self.conv20 = nn.Conv1d(bottleneck_size, nb_filters, kernel_size=20, padding='same', bias=False)
        self.conv40 = nn.Conv1d(bottleneck_size, nb_filters, kernel_size=40, padding='same', bias=False)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.conv_mp = nn.Conv1d(in_channels, nb_filters, kernel_size=1, bias=False)
        self.bn   = nn.BatchNorm1d(nb_filters * 4)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.bottleneck(x)
        out = torch.cat([self.conv10(b), self.conv20(b), self.conv40(b),
                         self.conv_mp(self.maxpool(x))], dim=1)
        return self.relu(self.bn(out))


class ResidualProjection(nn.Module):
    """Conv1d(k=1) + BN — aligns channels for residual skip connections."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


# ──────────────────────────────────────────────────────────────────
#  Shared backbone
# ──────────────────────────────────────────────────────────────────

class InceptionTimeBackbone(nn.Module):
    """Shared 6-block InceptionTime feature extractor.

    Progressive filters: 32 / 32 / 64 / 64 / 128 / 128
    Residual skip every 3 blocks with projection when channels differ.

    Input : (B, L)
    Output: (B, 512)  — GAP over temporal dimension
    """

    def __init__(self, input_length: int = 500, bottleneck_size: int = 32) -> None:
        super().__init__()
        self.block1 = InceptionBlock1DStrict(1,   32,  bottleneck_size)   # → 128
        self.block2 = InceptionBlock1DStrict(128, 32,  bottleneck_size)   # → 128
        self.block3 = InceptionBlock1DStrict(128, 64,  bottleneck_size)   # → 256
        self.res1   = ResidualProjection(1, 256)
        self.relu1  = nn.ReLU(inplace=True)

        self.block4 = InceptionBlock1DStrict(256, 64,  bottleneck_size)   # → 256
        self.block5 = InceptionBlock1DStrict(256, 128, bottleneck_size)   # → 512
        self.block6 = InceptionBlock1DStrict(512, 128, bottleneck_size)   # → 512
        self.res2   = ResidualProjection(256, 512)
        self.relu2  = nn.ReLU(inplace=True)

        self.gap = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)                              # (B,1,L)

        skip1 = x
        x = self.block3(self.block2(self.block1(x)))    # (B,256,L)
        x = self.relu1(x + self.res1(skip1))

        skip2 = x
        x = self.block6(self.block5(self.block4(x)))    # (B,512,L)
        x = self.relu2(x + self.res2(skip2))

        return self.gap(x).squeeze(-1)                  # (B,512)


# ──────────────────────────────────────────────────────────────────
#  Model 1 — InceptionTimeStrict  (standard CE head)
# ──────────────────────────────────────────────────────────────────

class InceptionTimeStrict(nn.Module):
    """InceptionTime + Dense head → logits.

    Training loss : CrossEntropy (+ FocalLoss, Mixup — see training script).
    forward() returns raw logits — apply softmax externally.
    """

    def __init__(self, input_length: int = 500, num_classes: int = 5,
                 bottleneck_size: int = 32, dropout: float = 0.0) -> None:
        super().__init__()
        self.backbone = InceptionTimeBackbone(input_length, bottleneck_size)
        self.dropout  = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.head     = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns logits (B, C).

        With ``dropout > 0`` the module doubles as the MC-Dropout baseline:
        keep the dropout layer in train mode at inference and average the
        softmax over several stochastic passes.
        """
        return self.head(self.dropout(self.backbone(x)))


# ──────────────────────────────────────────────────────────────────
#  Model 2 — InceptionTimeEDL  (Evidential Deep Learning head)
# ──────────────────────────────────────────────────────────────────

class InceptionTimeEDL(nn.Module):
    """InceptionTime + EDL head → Dirichlet evidence.

    Replaces the Dense+Softmax head with an Evidential head:

        features (512) → Linear(512, K) → Softplus → evidence e_k ≥ 0
        α_k = e_k + 1          (Dirichlet parameters)
        p_k = α_k / Σα         (mean class probabilities)
        U   = K / Σα           (total uncertainty — high when evidence is low)

    This provides:
      - Class probabilities  p   (like standard model)
      - Aleatoric uncertainty U  (evidence-based, single forward pass)

    No Bayesian layers → no KL term, no MC sampling required.

    Training loss: EDL loss = MSE fit + variance regulariser
        L_edl = mean[ (y - p)² + p*(1-p)/(Σα+1) ]  + λ * KL[Dir(α̃)||Dir(1)]

    Reference:
        Sensoy et al., "Evidential Deep Learning to Quantify Classification
        Uncertainty", NeurIPS 2018.
    """

    def __init__(self, input_length: int = 500, num_classes: int = 5,
                 bottleneck_size: int = 32, evidence_cap: float = 20.0) -> None:
        super().__init__()
        self.num_classes  = num_classes
        self.evidence_cap = evidence_cap

        self.backbone = InceptionTimeBackbone(input_length, bottleneck_size)
        self.fc       = nn.Linear(512, num_classes)
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Returns:
            evidence   : (B, C) — raw evidence e_k ≥ 0
            alpha      : (B, C) — Dirichlet params α_k = e_k + 1
            probs      : (B, C) — mean class probs p_k = α_k / Σα
            uncertainty: (B, 1) — total uncertainty U = K / Σα
        """
        features = self.backbone(x)                          # (B, 512)
        evidence = self.softplus(self.fc(features))          # (B, C) ≥ 0
        if self.evidence_cap > 0:
            evidence = evidence.clamp(max=self.evidence_cap)
        alpha       = evidence + 1.0                         # (B, C)
        S           = alpha.sum(dim=1, keepdim=True)         # (B, 1)
        probs       = alpha / S                              # (B, C)
        uncertainty = self.num_classes / S                   # (B, 1)
        return {
            "evidence":    evidence,
            "alpha":       alpha,
            "probs":       probs,
            "uncertainty": uncertainty,
        }


# ──────────────────────────────────────────────────────────────────
#  Ensemble wrapper (for InceptionTimeStrict)
# ──────────────────────────────────────────────────────────────────

class InceptionTimeEnsemble(nn.Module):
    """Ensemble of N InceptionTimeStrict — final pred = mean softmax."""

    def __init__(self, models: list[InceptionTimeStrict]) -> None:
        super().__init__()
        self.members = nn.ModuleList(models)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        probs_list = [torch.softmax(m(x), dim=-1) for m in self.members]
        probs = torch.stack(probs_list).mean(dim=0)
        return {"probs": probs, "probs_all": torch.stack(probs_list)}
