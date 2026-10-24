"""Single registry of ECG feature extractors shared by every uncertainty head.

Every backbone obeys the same contract: it maps a batch of z-scored single-lead
segments ``(B, L)`` to a segment-level feature ``(B, hidden_dim)``. Because the
contract is uniform, any backbone can be paired with any uncertainty head, which
is what the unified benchmark (backbone x head x seed) requires.
"""
from __future__ import annotations

from typing import Callable

from torch import nn

from src.models.backbone import ECGBackbone
from src.models.backbone_convnext import ECGConvNeXt1D
from src.models.backbone_inception import ECGInceptionTime
from src.models.backbone_msresnet import ECGMSResNet1D
from src.models.backbone_resnet import ECGResNet1D
from src.models.backbone_simplecnn import SimpleCNN1D
from src.models.backbone_transformer import ECGTransformer
from src.models.backbone_xresnet import ECGXResNet1D

BackboneFactory = Callable[[int, int], nn.Module]

BACKBONES: dict[str, BackboneFactory] = {
    "mlp":         lambda il, hd: ECGBackbone(input_length=il, hidden_dim=hd),
    "simplecnn":   lambda il, hd: SimpleCNN1D(input_length=il, hidden_dim=hd),
    "resnet1d":    lambda il, hd: ECGResNet1D(input_length=il, hidden_dim=hd),
    "xresnet1d":   lambda il, hd: ECGXResNet1D(input_length=il, hidden_dim=hd),
    "msresnet1d":  lambda il, hd: ECGMSResNet1D(input_length=il, hidden_dim=hd),
    "convnext1d":  lambda il, hd: ECGConvNeXt1D(input_length=il, hidden_dim=hd),
    "inception":   lambda il, hd: ECGInceptionTime(input_length=il, hidden_dim=hd),
    "transformer": lambda il, hd: ECGTransformer(input_length=il, hidden_dim=hd),
}

#: Canonical ordering used in tables and figures: increasing local inductive
#: bias for the convolutional family, with mlp as the no-inductive-bias floor
#: and transformer as the no-locality ceiling.
BACKBONE_ORDER: list[str] = [
    "mlp",
    "simplecnn",
    "resnet1d",
    "xresnet1d",
    "msresnet1d",
    "convnext1d",
    "inception",
    "transformer",
]

#: Display names for the manuscripts.
BACKBONE_LABELS: dict[str, str] = {
    "mlp":         "MLP",
    "simplecnn":   "SimpleCNN",
    "resnet1d":    "ResNet1D",
    "xresnet1d":   "xResNet1D",
    "msresnet1d":  "MSResNet1D",
    "convnext1d":  "ConvNeXt1D",
    "inception":   "InceptionTime",
    "transformer": "Transformer",
}


def build_backbone(backbone_type: str, input_length: int, hidden_dim: int) -> nn.Module:
    """Instantiate a backbone by name, failing loudly on an unknown name."""
    if backbone_type not in BACKBONES:
        raise ValueError(
            f"Unknown backbone_type '{backbone_type}'. Choose from: {list(BACKBONES)}"
        )
    return BACKBONES[backbone_type](input_length, hidden_dim)
