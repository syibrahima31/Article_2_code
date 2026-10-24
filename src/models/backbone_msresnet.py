from __future__ import annotations

import torch
from torch import nn


class ResBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 7) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size, padding=pad, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.net(x) + x)


class MSBranch(nn.Module):
    """Single scale branch: stem conv + 2 residual blocks."""

    def __init__(self, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.stem = nn.Sequential(
            nn.Conv1d(1, out_channels, kernel_size=kernel_size, stride=2, padding=pad, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ResBlock1D(out_channels, kernel_size=7),
            ResBlock1D(out_channels, kernel_size=7),
        )
        self.pool = nn.AdaptiveAvgPool1d(64)  # align all branches to same length

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.blocks(self.stem(x)))


class ECGMSResNet1D(nn.Module):
    """Multi-Scale ResNet for ECG — 3 parallel branches with different receptive fields.

    Branch kernels: 7 (local, ~19ms), 15 (medium, ~42ms), 31 (global, ~86ms) at 360 Hz.
    Each branch produces 64 channels; branches are concatenated then projected.

    Accepts (batch, L) tensors; emits (batch, hidden_dim) feature vectors.
    """

    def __init__(self, input_length: int, hidden_dim: int) -> None:
        super().__init__()
        branch_ch = 64
        self.branch_local  = MSBranch(branch_ch, kernel_size=7)
        self.branch_medium = MSBranch(branch_ch, kernel_size=15)
        self.branch_global = MSBranch(branch_ch, kernel_size=31)

        # Fusion: concat 3 branches → refine → pool → project
        fused = branch_ch * 3
        self.fusion = nn.Sequential(
            nn.Conv1d(fused, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            ResBlock1D(256, kernel_size=7),
        )
        self.gap  = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(256, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(1)                                        # (B,1,L)
        bl = self.branch_local(x)                                  # (B,64,64)
        bm = self.branch_medium(x)
        bg = self.branch_global(x)
        out = self.fusion(torch.cat([bl, bm, bg], dim=1))         # (B,256,64)
        return self.proj(self.gap(out).squeeze(-1))                # (B,hidden_dim)
