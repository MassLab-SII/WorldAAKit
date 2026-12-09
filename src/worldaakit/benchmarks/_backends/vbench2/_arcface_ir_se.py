# SPDX-License-Identifier: Apache-2.0
"""Local IR-SE-ResNet18 backbone for VBench2 Human Identity scoring.

Implements the 18-layer Improved Residual Network with Squeeze-and-Excitation
(Deng et al., "ArcFace: Additive Angular Margin Loss for Deep Face Recognition", CVPR 2019),
referencing the PyTorch architecture from ``ronghuaiyang/arcface-pytorch`` as integrated in
``Vchitect/VBench@fd18b3d0`` for parameter-name compatibility with ``resnet18_110.pth``.
"""
from __future__ import annotations

import torch.nn as nn


def _conv3x3(in_ch: int, out_ch: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = channels // reduction
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.PReLU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        weights = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
        return x * weights


class IRBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
        use_se: bool = True,
    ) -> None:
        super().__init__()
        self.bn0 = nn.BatchNorm2d(in_ch)
        self.conv1 = _conv3x3(in_ch, in_ch)
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.prelu = nn.PReLU()
        self.conv2 = _conv3x3(in_ch, out_ch, stride=stride)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.downsample = downsample
        self.stride = stride
        self.use_se = use_se
        if use_se:
            self.se = SEBlock(out_ch)

    def forward(self, x):
        identity = x if self.downsample is None else self.downsample(x)
        out = self.prelu(self.bn1(self.conv1(self.bn0(x))))
        out = self.bn2(self.conv2(out))
        if self.use_se:
            out = self.se(out)
        return self.prelu(out + identity)


class ResNetFace(nn.Module):
    def __init__(self, block, layer_counts: list[int], use_se: bool = True) -> None:
        super().__init__()
        self.inplanes = 64
        self.use_se = use_se
        self.conv1 = _conv3x3(1, 64)
        self.bn1 = nn.BatchNorm2d(64)
        self.prelu = nn.PReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self._stage(block, 64, layer_counts[0], stride=1)
        self.layer2 = self._stage(block, 128, layer_counts[1], stride=2)
        self.layer3 = self._stage(block, 256, layer_counts[2], stride=2)
        self.layer4 = self._stage(block, 512, layer_counts[3], stride=2)
        self.bn4 = nn.BatchNorm2d(512)
        self.dropout = nn.Dropout()
        self.fc5 = nn.Linear(512 * 8 * 8, 512)
        self.bn5 = nn.BatchNorm1d(512)

    def _stage(self, block, out_ch: int, count: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != out_ch * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, out_ch * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch * block.expansion),
            )
        blocks = [block(self.inplanes, out_ch, stride, downsample, use_se=self.use_se)]
        self.inplanes = out_ch * block.expansion
        for _ in range(1, count):
            blocks.append(block(self.inplanes, out_ch, use_se=self.use_se))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.maxpool(self.prelu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.dropout(self.bn4(x)).view(x.size(0), -1)
        return self.bn5(self.fc5(x))


def resnet_face18(use_se: bool = True, **kwargs) -> ResNetFace:
    return ResNetFace(IRBlock, [2, 2, 2, 2], use_se=use_se, **kwargs)
