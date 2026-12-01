"""Deep-learning architectures for Fire & Smoke classification and hybrid fusion."""

from typing import Optional

import torch
import torch.nn as nn
import torchvision.models as tv_models

from src.config import CLASSES
from src.features import FEATURE_DIM


class SEBlock(nn.Module):
    """Squeeze-and-Excitation channel attention block."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        scale = self.pool(x).view(b, c)
        scale = self.fc(scale).view(b, c, 1, 1)
        return x * scale


class ConvBlock(nn.Module):
    """Residual-friendly Conv-BN-ReLU block with optional Squeeze-and-Excitation."""

    def __init__(self, in_ch: int, out_ch: int, use_se: bool = True) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        out = self.se(out) + self.shortcut(x)
        return self.act(out)


class FireSmokeCNN(nn.Module):
    """Custom lightweight attention CNN for Fire, Smoke, and Normal classification."""

    def __init__(self, num_classes: int = len(CLASSES), dropout: float = 0.3) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.stage1 = nn.Sequential(ConvBlock(32, 48), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(ConvBlock(48, 96), nn.MaxPool2d(2))
        self.stage3 = nn.Sequential(ConvBlock(96, 160), nn.MaxPool2d(2))
        self.stage4 = ConvBlock(160, 192)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.embed_dim = 192
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, 96),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(96, num_classes),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        return self.pool(x).flatten(1)

    def forward(self, x: torch.Tensor, features: Optional[torch.Tensor] = None) -> torch.Tensor:
        emb = self.encode(x)
        return self.classifier(emb)


class HybridFusionNet(nn.Module):
    """Dual-branch deep network fusing CNN embeddings with OpenCV handcrafted features."""

    def __init__(
        self,
        num_classes: int = len(CLASSES),
        feature_dim: int = FEATURE_DIM,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.vision_backbone = FireSmokeCNN(num_classes=num_classes, dropout=dropout)
        vision_dim = self.vision_backbone.embed_dim

        self.feature_branch = nn.Sequential(
            nn.Linear(feature_dim, 96),
            nn.LayerNorm(96),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.ReLU(inplace=True),
        )

        fused_dim = vision_dim + 64
        self.gate = nn.Sequential(
            nn.Linear(fused_dim, fused_dim),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(fused_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        vis_emb = self.vision_backbone.encode(x)
        feat_emb = self.feature_branch(features)
        fused = torch.cat([vis_emb, feat_emb], dim=1)
        gated = fused * self.gate(fused)
        return self.head(gated)


class TransferResNet18(nn.Module):
    """ResNet-18 classifier wrapper with optional ImageNet weights."""

    def __init__(
        self,
        num_classes: int = len(CLASSES),
        pretrained: bool = False,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = tv_models.resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes),
        )
        self.net = backbone

    def forward(self, x: torch.Tensor, features: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.net(x)


def build_model(
    model_name: str,
    num_classes: int = len(CLASSES),
    feature_dim: int = FEATURE_DIM,
    dropout: float = 0.3,
    pretrained: bool = False,
) -> nn.Module:
    """Instantiate a classification backbone by name."""
    name = model_name.lower()
    if name == "cnn":
        return FireSmokeCNN(num_classes=num_classes, dropout=dropout)
    if name == "hybrid":
        return HybridFusionNet(
            num_classes=num_classes, feature_dim=feature_dim, dropout=dropout
        )
    if name == "resnet18":
        return TransferResNet18(
            num_classes=num_classes, pretrained=pretrained, dropout=dropout
        )
    raise ValueError(f"Unknown model_name '{model_name}'. Expected 'cnn', 'hybrid', or 'resnet18'.")
