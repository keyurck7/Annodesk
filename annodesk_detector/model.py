"""A small center-point detector initialized from scratch."""

import torch
from torch import nn
from torch.nn import functional as F

STRIDES = (4, 8, 16)


def conv(in_channels, out_channels, stride=1, kernel=3, eps=1e-5, bias=False):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=kernel // 2, bias=bias),
        nn.GroupNorm(8, out_channels, eps=eps),
        nn.SiLU(inplace=True),
    )


class ResidualBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.features = nn.Sequential(
            conv(width, width),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.GroupNorm(8, width),
        )

    def forward(self, features):
        return F.silu(features + self.features(features))


class Detector(nn.Module):
    """Predict a center heatmap, subcell offsets and log box sizes at three scales."""

    def __init__(self, classes, width=24):
        super().__init__()
        if classes < 1 or width < 8 or width % 8:
            raise ValueError("Use at least one class and a width divisible by eight")
        self.stem = conv(3, width, stride=2)
        self.stage4 = nn.Sequential(conv(width, width, stride=2), ResidualBlock(width))
        self.stage8 = nn.Sequential(conv(width, 2 * width, stride=2), ResidualBlock(2 * width))
        self.stage16 = nn.Sequential(conv(2 * width, 3 * width, stride=2), ResidualBlock(3 * width))
        self.lateral4 = conv(width, width, kernel=1)
        self.lateral8 = conv(2 * width, width, kernel=1)
        self.lateral16 = conv(3 * width, width, kernel=1)
        self.refine = nn.ModuleList(conv(width, width) for _ in STRIDES)
        self.class_head = nn.Sequential(conv(width, width), nn.Conv2d(width, classes, 1))
        self.box_head = nn.Sequential(conv(width, width), nn.Conv2d(width, 4, 1))
        nn.init.constant_(self.class_head[-1].bias, -2.19)
        nn.init.zeros_(self.box_head[-1].bias)

    def forward(self, images):
        c4 = self.stage4(self.stem(images))
        c8 = self.stage8(c4)
        c16 = self.stage16(c8)
        p16 = self.lateral16(c16)
        p8 = self.lateral8(c8) + F.interpolate(p16, size=c8.shape[-2:], mode="nearest")
        p4 = self.lateral4(c4) + F.interpolate(p8, size=c4.shape[-2:], mode="nearest")
        outputs = []
        for refine, features in zip(self.refine, (p4, p8, p16), strict=True):
            features = refine(features)
            outputs.append((self.class_head(features), self.box_head(features)))
        return outputs
