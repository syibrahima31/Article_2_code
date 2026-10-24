from __future__ import annotations

import torch
from torch import nn


class InceptionBlock1D(nn.Module):
    """Inception block with 3 parallel convolutions + MaxPool branch.

    Kernel sizes [11, 21, 41] (odd) give exact same-length output without trimming.
    Captures QRS (~31ms), T-wave (~58ms), and ST-segment (~114ms) at 360 Hz.
    Reference: Fawaz et al., InceptionTime, DMKD 2020.
    """

    def __init__(self, in_channels: int, nb_filters: int = 32, bottleneck_size: int = 32) -> None:
        super().__init__()
        self.bottleneck = nn.Conv1d(in_channels, bottleneck_size, kernel_size=1, bias=False)

        self.conv11 = nn.Conv1d(bottleneck_size, nb_filters, kernel_size=11, padding=5,  bias=False)
        self.conv21 = nn.Conv1d(bottleneck_size, nb_filters, kernel_size=21, padding=10, bias=False)
        self.conv41 = nn.Conv1d(bottleneck_size, nb_filters, kernel_size=41, padding=20, bias=False)

        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=1, padding=1)
        self.conv_mp = nn.Conv1d(in_channels, nb_filters, kernel_size=1, bias=False)

        self.bn   = nn.BatchNorm1d(nb_filters * 4)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b   = self.bottleneck(x)
        c11 = self.conv11(b)
        c21 = self.conv21(b)
        c41 = self.conv41(b)
        cmp = self.conv_mp(self.maxpool(x))
        out = torch.cat([c11, c21, c41, cmp], dim=1)
        return self.relu(self.bn(out))


class InceptionResidualBlock(nn.Module):
    """Three InceptionBlocks with a residual shortcut."""

    def __init__(self, in_channels: int, nb_filters: int = 32) -> None:
        super().__init__()
        mid = nb_filters * 4

        self.block1 = InceptionBlock1D(in_channels, nb_filters)
        self.block2 = InceptionBlock1D(mid, nb_filters)
        self.block3 = InceptionBlock1D(mid, nb_filters)

        self.shortcut: nn.Module = (
            nn.Sequential(
                nn.Conv1d(in_channels, mid, kernel_size=1, bias=False),
                nn.BatchNorm1d(mid),
            )
            if in_channels != mid
            else nn.Identity()
        )
        self.bn_res = nn.BatchNorm1d(mid)
        self.relu   = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.block3(self.block2(self.block1(x)))
        return self.relu(self.bn_res(out + residual))


class ECGInceptionTime(nn.Module):
    """InceptionTime backbone for ECG signals — 2 residual blocks (6 Inception units).

    Accepts (batch, L) tensors; emits (batch, hidden_dim) feature vectors.
    """

    def __init__(self, input_length: int, hidden_dim: int, nb_filters: int = 32) -> None:
        super().__init__()
        mid = nb_filters * 4

        self.irb1 = InceptionResidualBlock(in_channels=1,   nb_filters=nb_filters)
        self.irb2 = InceptionResidualBlock(in_channels=mid, nb_filters=nb_filters)

        self.gap  = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(mid, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)
        x = self.irb2(self.irb1(x))
        return self.proj(self.gap(x).squeeze(-1))
