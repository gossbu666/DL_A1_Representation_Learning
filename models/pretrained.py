"""Builders for ImageNet-pretrained torchvision models, re-headed for CIFAR-10.

Each builder swaps the classification head for a fresh ``nn.Linear`` with
``num_classes`` outputs and records the new head module on ``model.head_module`` so
the trainer can implement the two-stage fine-tuning schedule generically
(stage 1: freeze backbone, train only ``head_module``; stage 2: unfreeze everything).

Used by:
  * resnet18_pretrained, vit_b16_pretrained  -- table rows (Ex 1.6c, Ex 2)
  * alexnet_pretrained, googlenet_pretrained  -- the Ex 1.5 experiment
"""

import torch.nn as nn
import torchvision.models as tvm


def _tag_head(model, head):
    """Attach the trainable-head reference used by the two-stage scheduler."""
    model.head_module = head
    return model


def build_resnet18_pretrained(num_classes: int = 10):
    model = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(512, num_classes)
    return _tag_head(model, model.fc)


def build_alexnet_pretrained(num_classes: int = 10):
    model = tvm.alexnet(weights=tvm.AlexNet_Weights.IMAGENET1K_V1)
    model.classifier[6] = nn.Linear(4096, num_classes)
    return _tag_head(model, model.classifier[6])


def build_googlenet_pretrained(num_classes: int = 10):
    # Keep aux heads (the pretrained weights were trained with them); re-head all three.
    model = tvm.googlenet(weights=tvm.GoogLeNet_Weights.IMAGENET1K_V1)
    model.transform_input = False    # we feed ImageNet-normalized input ourselves
    model.fc = nn.Linear(1024, num_classes)
    head = nn.ModuleList([model.fc])
    if getattr(model, "aux1", None) is not None:
        model.aux1.fc2 = nn.Linear(1024, num_classes)
        model.aux2.fc2 = nn.Linear(1024, num_classes)
        head.extend([model.aux1.fc2, model.aux2.fc2])
    return _tag_head(model, head)


def build_vit_b16_pretrained(num_classes: int = 10):
    model = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
    model.heads = nn.Linear(768, num_classes)   # replace the whole heads block
    return _tag_head(model, model.heads)
