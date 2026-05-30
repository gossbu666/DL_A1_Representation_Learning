"""GoogLeNet / Inception-v1 (Szegedy et al., 2014) for CIFAR-10 at 224x224.

The course notebook (02-GoogLeNet.ipynb) used kiangliu's CIFAR variant: a single
3x3 conv stem assuming 32x32 input, and *no* auxiliary classifiers. Exercise 1.3
asks us to (1) restore the paper backbone -- the real ImageNet 224x224 stem before
the first Inception module -- and (2) add the two side (auxiliary) classifiers.

Total training loss = L_main + 0.3 * L_aux1 + 0.3 * L_aux2  (paper, eq. in notebook).
At eval time only the main head is used; ``forward`` returns the bare logits.
"""

from typing import Union, Tuple

import torch
import torch.nn as nn


class Inception(nn.Module):
    """One Inception module: four parallel branches concatenated on the channel dim.

    The 5x5 path is approximated by two stacked 3x3 convolutions (as in the course
    notebook), which is cheaper and matches Inception-v2 practice.
    """

    def __init__(self, in_planes, n1x1, n3x3red, n3x3, n5x5red, n5x5, pool_planes):
        super().__init__()
        # 1x1 branch
        self.b1 = nn.Sequential(
            nn.Conv2d(in_planes, n1x1, kernel_size=1),
            nn.BatchNorm2d(n1x1), nn.ReLU(True),
        )
        # 1x1 -> 3x3 branch
        self.b2 = nn.Sequential(
            nn.Conv2d(in_planes, n3x3red, kernel_size=1),
            nn.BatchNorm2d(n3x3red), nn.ReLU(True),
            nn.Conv2d(n3x3red, n3x3, kernel_size=3, padding=1),
            nn.BatchNorm2d(n3x3), nn.ReLU(True),
        )
        # 1x1 -> 3x3 -> 3x3 branch (5x5 approximation)
        self.b3 = nn.Sequential(
            nn.Conv2d(in_planes, n5x5red, kernel_size=1),
            nn.BatchNorm2d(n5x5red), nn.ReLU(True),
            nn.Conv2d(n5x5red, n5x5, kernel_size=3, padding=1),
            nn.BatchNorm2d(n5x5), nn.ReLU(True),
            nn.Conv2d(n5x5, n5x5, kernel_size=3, padding=1),
            nn.BatchNorm2d(n5x5), nn.ReLU(True),
        )
        # 3x3 pool -> 1x1 branch
        self.b4 = nn.Sequential(
            nn.MaxPool2d(3, stride=1, padding=1),
            nn.Conv2d(in_planes, pool_planes, kernel_size=1),
            nn.BatchNorm2d(pool_planes), nn.ReLU(True),
        )

    def forward(self, x):
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], 1)


class InceptionAux(nn.Module):
    """Auxiliary (side) classifier attached to an intermediate Inception output.

    Paper recipe: 5x5 avg-pool (stride 3) -> 1x1 conv (128) -> FC(1024) -> ReLU
    -> Dropout(0.7) -> FC(num_classes).
    """

    def __init__(self, in_planes, num_classes):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((4, 4))          # robust to exact input size
        self.conv = nn.Sequential(
            nn.Conv2d(in_planes, 128, kernel_size=1),
            nn.BatchNorm2d(128), nn.ReLU(True),
        )
        self.fc1 = nn.Linear(128 * 4 * 4, 1024)
        self.relu = nn.ReLU(True)
        self.dropout = nn.Dropout(0.7)
        self.fc2 = nn.Linear(1024, num_classes)

    def forward(self, x):
        x = self.conv(self.pool(x))
        x = torch.flatten(x, 1)
        x = self.dropout(self.relu(self.fc1(x)))
        return self.fc2(x)


class GoogLeNet(nn.Module):
    """GoogLeNet with the paper 224x224 backbone and two auxiliary classifiers."""

    def __init__(self, num_classes: int = 10, aux_logits: bool = True) -> None:
        super().__init__()
        self.aux_logits = aux_logits

        # --- Paper stem (224 -> 28) ---
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),   # 224 -> 112
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(3, stride=2, padding=1),                   # 112 -> 56
            nn.Conv2d(64, 64, kernel_size=1),
            nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),           # 56
            nn.BatchNorm2d(192), nn.ReLU(True),
            nn.MaxPool2d(3, stride=2, padding=1),                   # 56 -> 28
        )

        # --- Inception stack (same channel configs as the paper / notebook) ---
        self.a3 = Inception(192,  64,  96, 128, 16, 32, 32)
        self.b3 = Inception(256, 128, 128, 192, 32, 96, 64)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)         # 28 -> 14

        self.a4 = Inception(480, 192,  96, 208, 16,  48,  64)       # aux1 after this
        self.b4 = Inception(512, 160, 112, 224, 24,  64,  64)
        self.c4 = Inception(512, 128, 128, 256, 24,  64,  64)
        self.d4 = Inception(512, 112, 144, 288, 32,  64,  64)       # aux2 after this
        self.e4 = Inception(528, 256, 160, 320, 32, 128, 128)
                                                                    # 14 -> 7
        self.a5 = Inception(832, 256, 160, 320, 32, 128, 128)
        self.b5 = Inception(832, 384, 192, 384, 48, 128, 128)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.4)
        self.linear = nn.Linear(1024, num_classes)

        if aux_logits:
            self.aux1 = InceptionAux(512, num_classes)   # on a4 output (512 ch)
            self.aux2 = InceptionAux(528, num_classes)   # on d4 output (528 ch)

    def forward(self, x) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        out = self.stem(x)
        out = self.b3(self.a3(out))
        out = self.maxpool(out)

        out = self.a4(out)
        aux1 = self.aux1(out) if (self.aux_logits and self.training) else None
        out = self.b4(out)
        out = self.c4(out)
        out = self.d4(out)
        aux2 = self.aux2(out) if (self.aux_logits and self.training) else None
        out = self.e4(out)
        out = self.maxpool(out)

        out = self.b5(self.a5(out))
        out = self.avgpool(out)
        out = torch.flatten(out, 1)
        out = self.linear(self.dropout(out))

        if self.aux_logits and self.training:
            return out, aux2, aux1     # (main, aux2, aux1) -- order matches torchvision
        return out
