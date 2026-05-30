"""ResNet-18 (He et al., 2015) from scratch for CIFAR-10 at 32x32.

Adapted from the course notebook (03-ResNet-SqueezeAndExcitation.ipynb). Uses the
CIFAR-style stem (3x3 stride-1 conv, no initial max-pool) instead of the ImageNet
7x7 stride-2 stem, because CIFAR images are only 32x32 -- the aggressive ImageNet
stem would throw away almost all spatial information.

The key building block is the residual block with a skip connection:

    x -> conv-bn-relu -> conv-bn -> (+ shortcut(x)) -> relu

The shortcut is identity when shape is preserved, else a 1x1 conv that matches the
channel count / spatial stride. This is what lets gradients flow past the convs and
makes very deep networks trainable (Exercise 1.6d).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Two 3x3 convolutions plus an identity (or 1x1-projection) skip connection."""

    EXPANSION = 1

    def __init__(self, in_planes, out_planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_planes)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != out_planes * self.EXPANSION:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, out_planes * self.EXPANSION, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_planes * self.EXPANSION),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)          # the skip connection
        return F.relu(out)


class ResNet(nn.Module):
    """Generic ResNet body parameterised by block type and per-stage block counts."""

    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.in_planes = 64

        # CIFAR stem: 3x3 stride 1 (keeps 32x32), no max-pool.
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)

        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(512 * block.EXPANSION, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.EXPANSION
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        return self.linear(out)


class ResNet18(ResNet):
    """ResNet-18: BasicBlock with [2, 2, 2, 2] blocks per stage."""

    def __init__(self, num_classes: int = 10):
        super().__init__(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
