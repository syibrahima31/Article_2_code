from __future__ import annotations

import math

import torch
from torch import nn


class PatchEmbedding1D(nn.Module):
    """Convolutional patch embedding for 1-D ECG signals.

    Splits the signal into non-overlapping patches using a strided Conv1d,
    analogous to ViT patch projection but for temporal signals.
    """

    def __init__(self, patch_size: int, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Conv1d(1, d_model, kernel_size=patch_size, stride=patch_size, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L) → (B, d_model, N_patches) → (B, N_patches, d_model)
        x = self.proj(x.unsqueeze(1)).permute(0, 2, 1)
        return self.norm(x)


class TransformerEncoderLayer1D(nn.Module):
    """Standard pre-norm Transformer encoder layer."""

    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff    = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)[0]
        return x + self.ff(self.norm2(x))


class ECGTransformer(nn.Module):
    """CNN patch embedding + Transformer encoder for ECG classification.

    Architecture:
        PatchEmbed : Conv1d(k=4,s=4) → 125 patches of d_model=128
        Pos. embed : learnable (N_patches, d_model)
        Encoder    : 4× TransformerEncoderLayer (4 heads, ff_dim=512)
        Pooling    : mean over patches
        Projection : Linear → hidden_dim

    Accepts (batch, L) tensors; emits (batch, hidden_dim) feature vectors.
    Reference: Vaswani et al. (2017); CAT-Net (2024).
    """

    def __init__(
        self,
        input_length: int,
        hidden_dim: int,
        patch_size: int = 4,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        ff_dim: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        n_patches = input_length // patch_size

        self.patch_embed = PatchEmbedding1D(patch_size, d_model)
        self.pos_embed   = nn.Parameter(torch.zeros(1, n_patches, d_model))
        self.pos_drop    = nn.Dropout(dropout)

        self.encoder = nn.Sequential(*[
            TransformerEncoderLayer1D(d_model, n_heads, ff_dim, dropout)
            for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.proj = nn.Linear(d_model, hidden_dim)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pos_drop(self.patch_embed(x) + self.pos_embed)  # (B, N, d_model)
        x = self.encoder(x)
        x = self.norm(x.mean(dim=1))   # mean pooling over patches
        return self.proj(x)
