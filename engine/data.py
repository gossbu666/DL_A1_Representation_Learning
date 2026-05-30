"""CIFAR-10 data pipeline with resolution-aware transforms.

A single entry point ``get_dataloaders`` builds train/val/test loaders for a given
model config. Transforms depend on the model's native input size and normalization:

  * 32px  (resnet18, vit_small): RandomCrop(32, pad 4) + HFlip, CIFAR normalization.
  * 224px (alexnet, googlenet, *_pretrained): Resize(256) -> RandomCrop(224) + HFlip
    for train, Resize(256) -> CenterCrop(224) for eval. Pretrained models use
    ImageNet normalization; from-scratch 224 models use CIFAR statistics.

Split: the official 50k train set is split into 45k train / 5k val (val is used for
best-checkpoint selection). The official 10k test set is held out and only touched
for the final reported number.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from config import CIFAR_MEAN, CIFAR_STD, IMAGENET_MEAN, IMAGENET_STD


def _norm(norm: str):
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if norm == "imagenet" else (CIFAR_MEAN, CIFAR_STD)
    return transforms.Normalize(mean, std)


def build_transforms(input_size: int, norm: str):
    """Return (train_tf, eval_tf) for the given input size / normalization."""
    normalize = _norm(norm)
    if input_size == 32:
        train_tf = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), normalize,
        ])
        eval_tf = transforms.Compose([transforms.ToTensor(), normalize])
    else:
        train_tf = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomCrop(input_size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), normalize,
        ])
        eval_tf = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(input_size),
            transforms.ToTensor(), normalize,
        ])
    return train_tf, eval_tf


def get_dataloaders(input_size, norm, batch_size, data_root="data",
                    val_size=5000, num_workers=4, seed=42):
    train_tf, eval_tf = build_transforms(input_size, norm)

    # Two views of the 50k train set so train/val subsets get different transforms.
    full_train = datasets.CIFAR10(data_root, train=True, download=True, transform=train_tf)
    full_eval = datasets.CIFAR10(data_root, train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR10(data_root, train=False, download=True, transform=eval_tf)

    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(full_train))
    val_idx, train_idx = perm[:val_size], perm[val_size:]

    train_ds = Subset(full_train, train_idx)
    val_ds = Subset(full_eval, val_idx)

    common = dict(num_workers=num_workers, pin_memory=True,
                  persistent_workers=num_workers > 0)
    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                            drop_last=True, **common),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, **common),
        "test": DataLoader(test_set, batch_size=batch_size, shuffle=False, **common),
    }
    return loaders
