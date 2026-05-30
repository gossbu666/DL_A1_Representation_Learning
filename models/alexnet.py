"""AlexNet (Krizhevsky et al., 2012) for CIFAR-10 at 224x224.

Adapted from the course notebook's ``AlexNetModule`` (01-AlexNet.ipynb), which
omitted the Local Response Normalization (LRN) of the original paper. Exercise 1.2
asks us to add LRN and compare. We expose it behind a ``use_lrn`` flag so the exact
same network can be trained with and without LRN for a clean comparison.

LRN is placed where the paper puts it: after the ReLU of conv1 and conv2, before the
respective max-pooling. Paper hyper-parameters: size=5, alpha=1e-4, beta=0.75, k=2.
See https://pytorch.org/docs/stable/generated/torch.nn.LocalResponseNorm.html
"""

import torch
import torch.nn as nn


class AlexNet(nn.Module):
    """AlexNet with an optional Local Response Normalization toggle.

    Args:
        num_classes: number of output classes (10 for CIFAR-10).
        use_lrn: if True, insert ``nn.LocalResponseNorm`` after conv1 and conv2
            (paper-faithful). If False, the network matches the course notebook.
    """

    def __init__(self, num_classes: int = 10, use_lrn: bool = False) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.use_lrn = use_lrn

        lrn = (lambda: nn.LocalResponseNorm(size=5, alpha=1e-4, beta=0.75, k=2.0)) \
            if use_lrn else (lambda: nn.Identity())

        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            lrn(),                                    # LRN after conv1 (paper)
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            lrn(),                                    # LRN after conv2 (paper)
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(256 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
