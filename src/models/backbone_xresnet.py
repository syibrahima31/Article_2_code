from __future__ import annotations

import torch
from torch import nn


class XResBlock1D(nn.Module):
    """Pre-activation residual block with Mish activation (xResNet style).

    Reference: He et al., "Bag of Tricks for Image Classification", CVPR 2019.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.bn1   = nn.BatchNorm1d(in_ch)
        self.act1  = nn.Mish(inplace=True)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2   = nn.BatchNorm1d(out_ch)
        self.act2  = nn.Mish(inplace=True)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)

        self.downsample: nn.Module = (
            nn.Sequential(
                nn.AvgPool1d(stride, ceil_mode=True),
                nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(self.act1(self.bn1(x)))
        out = self.conv2(self.act2(self.bn2(out)))
        return out + self.downsample(x)


def _make_layer(in_ch: int, out_ch: int, n_blocks: int, stride: int = 1) -> nn.Sequential:
    layers = [XResBlock1D(in_ch, out_ch, stride=stride)]
    for _ in range(1, n_blocks):
        layers.append(XResBlock1D(out_ch, out_ch))
    return nn.Sequential(*layers)


class ECGXResNet1D(nn.Module):
    """XResNet1D for ECG signals.

    Deep stem (3 conv layers) instead of the single large conv in standard ResNet.
    Pre-activation residual blocks with Mish activation.
    Anti-aliased downsampling (AvgPool before strided conv in shortcuts).

    Architecture:
        Stem  : 3× Conv(k=3) → [1→32→32→64]
        Stage1: 2× XResBlock(64→64,  s=1)
        Stage2: 2× XResBlock(64→128, s=2)
        Stage3: 2× XResBlock(128→256,s=2)
        GAP + Linear → hidden_dim

    Accepts (batch, L) tensors; emits (batch, hidden_dim) feature vectors.
    """

    def __init__(self, input_length: int, hidden_dim: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1,  32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(32), nn.Mish(inplace=True),
            nn.Conv1d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(32), nn.Mish(inplace=True),
            nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm1d(64), nn.Mish(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = _make_layer(64,  64,  n_blocks=2, stride=1)
        self.layer2 = _make_layer(64,  128, n_blocks=2, stride=2)
        self.layer3 = _make_layer(128, 256, n_blocks=2, stride=2)

        self.bn_final = nn.BatchNorm1d(256)
        self.act_final = nn.Mish(inplace=True)
        self.gap  = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(256, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x.unsqueeze(1))
        x = self.layer3(self.layer2(self.layer1(x)))
        x = self.act_final(self.bn_final(x))
        return self.proj(self.gap(x).squeeze(-1))
