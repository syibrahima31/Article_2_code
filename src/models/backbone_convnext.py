from __future__ import annotations

import torch
from torch import nn


class LayerNorm1d(nn.Module):
    """Channel-first LayerNorm for (B, C, L) tensors."""

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 1)).permute(0, 2, 1)


class ConvNeXtBlock1D(nn.Module):
    """1-D ConvNeXt block.

    Structure: DWConv(k=7) → LN → Linear(4×) → GELU → Linear → skip.
    Reference: Liu et al., "A ConvNet for the 2020s", CVPR 2022.
    """

    def __init__(self, dim: int, layer_scale: float = 1e-6) -> None:
        super().__init__()
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim, bias=True)
        self.norm    = nn.LayerNorm(dim)
        self.pw1     = nn.Linear(dim, dim * 4)
        self.act     = nn.GELU()
        self.pw2     = nn.Linear(dim * 4, dim)
        self.gamma   = nn.Parameter(torch.full((dim,), layer_scale))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dw_conv(x).permute(0, 2, 1)   # (B,C,L) → (B,L,C)
        x = self.norm(x)
        x = self.pw2(self.act(self.pw1(x)))
        x = x * self.gamma
        return residual + x.permute(0, 2, 1)    # (B,C,L)


def _make_stage(in_ch: int, out_ch: int, depth: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    if in_ch != out_ch:
        layers += [LayerNorm1d(in_ch),
                   nn.Conv1d(in_ch, out_ch, kernel_size=2, stride=2)]
    layers += [ConvNeXtBlock1D(out_ch) for _ in range(depth)]
    return nn.Sequential(*layers)


class ECGConvNeXt1D(nn.Module):
    """1-D ConvNeXt for ECG signals.

    Architecture (dims=[64,128,256,256], depths=[2,2,6,2]):
        Stem  : Conv(k=4,s=4) + LN  — non-overlapping patch embedding
        Stage1: 2× ConvNeXtBlock(64)
        Stage2: downsample → 128 → 2× ConvNeXtBlock(128)
        Stage3: downsample → 256 → 6× ConvNeXtBlock(256)
        Stage4: downsample → 256 → 2× ConvNeXtBlock(256)
        GAP + LN + Linear → hidden_dim

    Accepts (batch, L) tensors; emits (batch, hidden_dim) feature vectors.
    """

    DIMS   = [64, 128, 256, 256]
    DEPTHS = [2, 2, 6, 2]

    def __init__(self, input_length: int, hidden_dim: int) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, self.DIMS[0], kernel_size=4, stride=4, bias=True),
            LayerNorm1d(self.DIMS[0]),
        )
        self.stage1 = _make_stage(self.DIMS[0], self.DIMS[0], self.DEPTHS[0])
        self.stage2 = _make_stage(self.DIMS[0], self.DIMS[1], self.DEPTHS[1])
        self.stage3 = _make_stage(self.DIMS[1], self.DIMS[2], self.DEPTHS[2])
        self.stage4 = _make_stage(self.DIMS[2], self.DIMS[3], self.DEPTHS[3])

        self.norm = nn.LayerNorm(self.DIMS[-1])
        self.gap  = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(self.DIMS[-1], hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x.unsqueeze(1))
        x = self.stage4(self.stage3(self.stage2(self.stage1(x))))
        x = self.norm(self.gap(x).squeeze(-1))
        return self.proj(x)
