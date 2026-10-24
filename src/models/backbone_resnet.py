from __future__ import annotations

import torch
from torch import nn


class ResBlock1D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


def _make_stage(in_ch: int, out_ch: int, num_blocks: int, stride: int = 1) -> nn.Sequential:
    layers = [ResBlock1D(in_ch, out_ch, kernel_size=7, stride=stride)]
    for _ in range(1, num_blocks):
        layers.append(ResBlock1D(out_ch, out_ch, kernel_size=7, stride=1))
    return nn.Sequential(*layers)


class ECGResNet1D(nn.Module):
    """1-D ResNet backbone for ECG signals — 2 blocks per stage (6 blocks total).

    Stage depths: 64(×2) → 128(×2) → 256(×2).
    Accepts (batch, L) tensors; emits (batch, hidden_dim) feature vectors.
    """

    def __init__(self, input_length: int, hidden_dim: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = _make_stage(64,  64,  num_blocks=2, stride=1)
        self.layer2 = _make_stage(64,  128, num_blocks=2, stride=2)
        self.layer3 = _make_stage(128, 256, num_blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(256, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)            # (B, L) → (B, 1, L)
        x = self.stem(x)              # (B, 64,  L//4)
        x = self.layer1(x)            # (B, 64,  L//4)
        x = self.layer2(x)            # (B, 128, L//8)
        x = self.layer3(x)            # (B, 256, L//16)
        x = self.pool(x).squeeze(-1)  # (B, 256)
        return self.proj(x)           # (B, hidden_dim)
