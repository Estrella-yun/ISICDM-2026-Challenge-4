"""Neural networks for paired CTA synthesis and case-level classification."""

import torch
from torch import nn
from torch.nn import functional as F


CONTEXT_SLICES = 5
CLASS_SHAPE = (96, 112, 112)
DETAIL_CLASS_SHAPE = (128, 144, 144)


def slice_context(centers, depth):
    offsets = torch.arange(-2, 3, device=centers.device)
    return (centers[:, None] + offsets).clamp(0, depth - 1)


class ConvBlock(nn.Sequential):
    def __init__(self, inputs, outputs, stride=1):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, outputs),
            nn.SiLU(inplace=True),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs),
            nn.SiLU(inplace=True),
        )


class SliceGenerator(nn.Module):
    """Predict an HU correction for the middle slice of five adjacent slices."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList([
            ConvBlock(CONTEXT_SLICES, 16),
            ConvBlock(16, 32, stride=2),
            ConvBlock(32, 48, stride=2),
            ConvBlock(48, 80, stride=2),
        ])
        self.decoder = nn.ModuleList([
            ConvBlock(80 + 48, 48),
            ConvBlock(48 + 32, 32),
            ConvBlock(32 + 16, 16),
        ])
        self.correction = nn.Conv2d(16, 1, 1)
        nn.init.zeros_(self.correction.weight)
        nn.init.zeros_(self.correction.bias)

    def forward(self, x):
        features = []
        code = x
        for layer in self.encoder:
            code = layer(code)
            features.append(code)
        for layer, skip in zip(self.decoder, reversed(features[:-1])):
            upsampled = F.interpolate(code, size=skip.shape[-2:], mode="nearest")
            code = layer(torch.cat((upsampled, skip), dim=1))
        return x[:, 2:3] + 1.2 * self.correction(code).float().tanh()


class Residual3D(nn.Module):
    def __init__(self, inputs, outputs, stride):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv3d(inputs, outputs, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, outputs),
            nn.SiLU(inplace=True),
            nn.Conv3d(outputs, outputs, 3, padding=1, bias=False),
            nn.GroupNorm(8, outputs),
        )
        self.skip = nn.Sequential(
            nn.Conv3d(inputs, outputs, 1, stride=stride, bias=False),
            nn.GroupNorm(8, outputs),
        ) if inputs != outputs or stride != 1 else nn.Identity()

    def forward(self, x):
        return F.silu(self.convs(x) + self.skip(x))


class CaseClassifier(nn.Module):
    """Use 3D features and learn how to pool information along the scan."""

    def __init__(self, inputs, axial_detail=False):
        super().__init__()
        stem_stride = (1, 2, 2) if axial_detail else 2
        self.encoder = nn.Sequential(
            nn.Conv3d(inputs, 16, (3, 5, 5), stride=stem_stride, padding=(1, 2, 2), bias=False),
            nn.GroupNorm(8, 16),
            nn.SiLU(inplace=True),
            Residual3D(16, 24, 2),
            Residual3D(24, 48, 2),
            Residual3D(48, 80, (1, 2, 2)),
            Residual3D(80, 96, (1, 2, 2)),
        )
        self.attention = nn.Sequential(nn.Linear(192, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = nn.Sequential(nn.LayerNorm(384), nn.Dropout(0.3), nn.Linear(384, 1))

    def forward(self, x):
        features = self.encoder(x).float()
        tokens = torch.cat((features.mean(dim=(-2, -1)), features.amax(dim=(-2, -1))), dim=1).transpose(1, 2)
        weights = self.attention(tokens).float().softmax(dim=1)
        pooled = torch.cat(((tokens * weights).sum(dim=1), tokens.mean(dim=1)), dim=1)
        return self.head(pooled).flatten().float()
