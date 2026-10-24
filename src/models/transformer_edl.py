"""Transformer models for ECG arrhythmia classification (MIT-BIH).

Classes:
  PatchEmbedding1D          — conv patch embedding for 1-D signals
  TransformerEncoderLayer1D — pre-norm self-attention encoder layer
  ECGTransformerBackbone    — patch embed + [CLS] token + N encoder layers -> (B, d_model)
  TransformerStrict         — backbone + Dense head -> logits   (standard CE / Focal)
  TransformerEDL            — backbone + EDL head  -> evidence / alpha / probs / uncertainty

The EDL head is identical in spirit to InceptionTimeEDL: it converts a feature
vector into Dirichlet evidence, yielding class probabilities and a calibrated
total uncertainty U = C / sum(alpha) in a single forward pass.

References:
  Vaswani et al., "Attention Is All You Need", NeurIPS 2017.
  Sensoy et al., "Evidential Deep Learning to Quantify Classification
  Uncertainty", NeurIPS 2018.
"""
from __future__ import annotations

import torch
from torch import nn


# ──────────────────────────────────────────────────────────────────
#  Building blocks
# ──────────────────────────────────────────────────────────────────

class PatchEmbedding1D(nn.Module):
    """Non-overlapping conv patch embedding: (B, L) -> (B, N_patches, d_model)."""

    def __init__(self, patch_size: int, d_model: int) -> None:
        super().__init__()
        self.proj = nn.Conv1d(1, d_model, kernel_size=patch_size, stride=patch_size, bias=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x.unsqueeze(1)).permute(0, 2, 1)   # (B, N, d_model)
        return self.norm(x)


class TransformerEncoderLayer1D(nn.Module):
    """Pre-norm Transformer encoder layer (MHSA + MLP)."""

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
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.ff(self.norm2(x))


# ──────────────────────────────────────────────────────────────────
#  CAT-Net-style backbone (Convolution + Attention + Transformer)
# ──────────────────────────────────────────────────────────────────

class ConvStem(nn.Module):
    """Convolutional feature extractor placed before the Transformer encoder.

    A pure patch-embedding ViT lacks local inductive bias and collapses to the
    majority class on imbalanced ECG data. A convolutional stem provides that
    bias and produces a short, information-dense token sequence for attention.

    (B, L) -> (B, T, d_model) with T = L / 8.
    """

    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64), nn.GELU(),
            nn.Conv1d(64, 128, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(128), nn.GELU(),
            nn.Conv1d(128, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm1d(d_model), nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.net(x.unsqueeze(1))   # (B, d_model, T)
        return x.permute(0, 2, 1)      # (B, T, d_model)


class ConvTransformerBackbone(nn.Module):
    """CAT-Net-style backbone: conv stem + [CLS] token + N encoder layers.

    Local convolutional features feed a Transformer encoder whose self-attention
    models long-range temporal dependencies. The final [CLS] representation is
    the segment-level feature.

    Input : (B, L)   Output: (B, d_model)
    Reference: CAT-Net (Convolution, Attention, Transformer), 2024.
    """

    def __init__(
        self,
        input_length: int = 500,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        n_tokens = input_length // 8   # conv stem downsamples by 8

        self.stem      = ConvStem(d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens + 1, d_model))
        self.pos_drop  = nn.Dropout(dropout)
        self.encoder   = nn.Sequential(*[
            TransformerEncoderLayer1D(d_model, n_heads, ff_dim, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        tok = self.stem(x)                                   # (B, T, d_model)
        cls = self.cls_token.expand(b, -1, -1)
        tok = torch.cat([cls, tok], dim=1)                   # (B, T+1, d_model)
        # interpolate pos-embed if conv length differs slightly from estimate
        if tok.size(1) != self.pos_embed.size(1):
            pe = self.pos_embed.transpose(1, 2)
            pe = nn.functional.interpolate(pe, size=tok.size(1), mode="linear", align_corners=False)
            pe = pe.transpose(1, 2)
        else:
            pe = self.pos_embed
        tok = self.pos_drop(tok + pe)
        tok = self.encoder(tok)
        return self.norm(tok[:, 0])                          # (B, d_model) — CLS


class ConvTransformerEDL(nn.Module):
    """CAT-Net-style hybrid backbone + Evidential head (single-pass uncertainty)."""

    def __init__(self, input_length: int = 500, num_classes: int = 5,
                 d_model: int = 128, n_heads: int = 4, n_layers: int = 4,
                 ff_dim: int = 256, dropout: float = 0.1,
                 evidence_cap: float = 20.0) -> None:
        super().__init__()
        self.num_classes  = num_classes
        self.evidence_cap = evidence_cap
        self.backbone = ConvTransformerBackbone(
            input_length, d_model, n_heads, n_layers, ff_dim, dropout)
        self.fc       = nn.Linear(d_model, num_classes)
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.backbone(x)
        evidence = self.softplus(self.fc(features))
        if self.evidence_cap > 0:
            evidence = evidence.clamp(max=self.evidence_cap)
        alpha       = evidence + 1.0
        S           = alpha.sum(dim=1, keepdim=True)
        return {
            "evidence":    evidence,
            "alpha":       alpha,
            "probs":       alpha / S,
            "uncertainty": self.num_classes / S,
        }


# ──────────────────────────────────────────────────────────────────
#  Pure ViT-style backbone (kept for reference / ablation)
# ──────────────────────────────────────────────────────────────────

class ECGTransformerBackbone(nn.Module):
    """Patch embedding + learnable [CLS] token + N pre-norm encoder layers.

    A learnable classification token is prepended to the patch sequence; after
    the encoder stack, its final representation aggregates global context and is
    used as the segment-level feature.

    Input : (B, L)
    Output: (B, d_model)
    """

    def __init__(
        self,
        input_length: int = 500,
        patch_size: int = 10,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 4,
        ff_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        n_patches = input_length // patch_size

        self.patch_embed = PatchEmbedding1D(patch_size, d_model)
        self.cls_token   = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed   = nn.Parameter(torch.zeros(1, n_patches + 1, d_model))
        self.pos_drop    = nn.Dropout(dropout)

        self.encoder = nn.Sequential(*[
            TransformerEncoderLayer1D(d_model, n_heads, ff_dim, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.d_model = d_model

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = x.size(0)
        patches = self.patch_embed(x)                         # (B, N, d_model)
        cls = self.cls_token.expand(b, -1, -1)                # (B, 1, d_model)
        tokens = torch.cat([cls, patches], dim=1)             # (B, N+1, d_model)
        tokens = self.pos_drop(tokens + self.pos_embed)
        tokens = self.encoder(tokens)
        return self.norm(tokens[:, 0])                        # (B, d_model) — CLS


# ──────────────────────────────────────────────────────────────────
#  Model 1 — TransformerStrict  (standard CE / Focal head)
# ──────────────────────────────────────────────────────────────────

class TransformerStrict(nn.Module):
    """Transformer backbone + Dense head -> logits."""

    def __init__(self, input_length: int = 500, num_classes: int = 5,
                 d_model: int = 128, n_heads: int = 4, n_layers: int = 4,
                 ff_dim: int = 256, patch_size: int = 10, dropout: float = 0.1) -> None:
        super().__init__()
        self.backbone = ECGTransformerBackbone(
            input_length, patch_size, d_model, n_heads, n_layers, ff_dim, dropout)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


# ──────────────────────────────────────────────────────────────────
#  Model 2 — TransformerEDL  (Evidential Deep Learning head)
# ──────────────────────────────────────────────────────────────────

class TransformerEDL(nn.Module):
    """Transformer backbone + EDL head -> Dirichlet evidence.

        feature (d_model) -> Linear(d_model, K) -> Softplus -> evidence e_k >= 0
        alpha_k = e_k + 1        (Dirichlet parameters)
        p_k     = alpha_k / S    (mean class probabilities)
        U       = K / S          (total uncertainty, high when evidence is low)

    No Bayesian layers, no MC sampling: uncertainty is available in one pass.
    """

    def __init__(self, input_length: int = 500, num_classes: int = 5,
                 d_model: int = 128, n_heads: int = 4, n_layers: int = 4,
                 ff_dim: int = 256, patch_size: int = 10, dropout: float = 0.1,
                 evidence_cap: float = 20.0) -> None:
        super().__init__()
        self.num_classes  = num_classes
        self.evidence_cap = evidence_cap

        self.backbone = ECGTransformerBackbone(
            input_length, patch_size, d_model, n_heads, n_layers, ff_dim, dropout)
        self.fc       = nn.Linear(d_model, num_classes)
        self.softplus = nn.Softplus()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Returns:
            evidence   : (B, C) — raw evidence e_k >= 0
            alpha      : (B, C) — Dirichlet params alpha_k = e_k + 1
            probs      : (B, C) — mean class probs p_k = alpha_k / S
            uncertainty: (B, 1) — total uncertainty U = K / S
        """
        features = self.backbone(x)
        evidence = self.softplus(self.fc(features))
        if self.evidence_cap > 0:
            evidence = evidence.clamp(max=self.evidence_cap)
        alpha       = evidence + 1.0
        S           = alpha.sum(dim=1, keepdim=True)
        probs       = alpha / S
        uncertainty = self.num_classes / S
        return {
            "evidence":    evidence,
            "alpha":       alpha,
            "probs":       probs,
            "uncertainty": uncertainty,
        }
