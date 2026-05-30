"""Single source of truth for every model's build + training recipe.

``MODEL_CONFIG[name]`` fully describes how to build and train one entry of the
comparison table. ``run.py`` reads it; nothing else needs editing to add a model.

Resolution is native-per-model (grounded in the assignment + teaching guide):
  * AlexNet / GoogLeNet (scratch)        -> 224 (paper backbones)
  * ResNet-18 / ViT-Small (scratch)      -> 32  (CIFAR-native recipe)
  * all *_pretrained                     -> 224 (ImageNet weights expect it)
"""

from models.alexnet import AlexNet
from models.googlenet import GoogLeNet
from models.resnet import ResNet18
from models.vit import ViTSmall
from models import pretrained

# Normalization statistics.
CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


MODEL_CONFIG = {
    # ---------------- From-scratch CNNs ----------------
    "alexnet": dict(
        builder=lambda nc: AlexNet(nc, use_lrn=False),
        pretty="AlexNet (from scratch)", arch="CNN",
        input_size=224, norm="cifar", aux_weight=0.0,
        epochs=10, batch_size=128,
        optimizer="sgd", lr=0.01, momentum=0.9, weight_decay=5e-4, scheduler="cosine",
    ),
    "alexnet_lrn": dict(
        builder=lambda nc: AlexNet(nc, use_lrn=True),
        pretty="AlexNet + LRN (from scratch)", arch="CNN",
        input_size=224, norm="cifar", aux_weight=0.0,
        epochs=10, batch_size=128,
        optimizer="sgd", lr=0.01, momentum=0.9, weight_decay=5e-4, scheduler="cosine",
    ),
    "googlenet": dict(
        builder=lambda nc: GoogLeNet(nc, aux_logits=True),
        pretty="GoogLeNet (from scratch)", arch="CNN + Inception",
        input_size=224, norm="cifar", aux_weight=0.3,
        epochs=25, batch_size=64,
        optimizer="sgd", lr=0.01, momentum=0.9, weight_decay=5e-4, scheduler="cosine",
    ),
    "resnet18": dict(
        builder=lambda nc: ResNet18(nc),
        pretty="ResNet-18 (from scratch)", arch="CNN + Skip connections",
        input_size=32, norm="cifar", aux_weight=0.0,
        epochs=20, batch_size=128,
        optimizer="sgd", lr=0.1, momentum=0.9, weight_decay=5e-4, scheduler="cosine",
    ),
    # ---------------- From-scratch Transformer ----------------
    "vit_small": dict(
        builder=lambda nc: ViTSmall(num_classes=nc),
        pretty="ViT-Small (from scratch)", arch="Transformer",
        input_size=32, norm="cifar", aux_weight=0.0,
        epochs=40, batch_size=128,            # ViT needs more epochs on small data
        optimizer="adamw", lr=5e-4, weight_decay=0.05, scheduler="cosine",
        warmup_epochs=5, label_smoothing=0.1,
    ),
    # ---------------- Pretrained (two-stage fine-tune) ----------------
    "resnet18_pretrained": dict(
        builder=pretrained.build_resnet18_pretrained,
        pretty="ResNet-18 (pretrained)", arch="CNN + Skip connections",
        input_size=224, norm="imagenet", aux_weight=0.0,
        batch_size=64,
        two_stage=dict(s1_epochs=5, s2_epochs=10, s1_lr=1e-3, s2_lr=1e-4,
                       optimizer="adam", weight_decay=0.0),
    ),
    "vit_b16_pretrained": dict(
        builder=pretrained.build_vit_b16_pretrained,
        pretty="ViT-B/16 (pretrained, fine-tuned)", arch="Transformer",
        input_size=224, norm="imagenet", aux_weight=0.0,
        batch_size=32,
        two_stage=dict(s1_epochs=5, s2_epochs=10, s1_lr=1e-3, s2_lr=1e-5,
                       optimizer="adamw", weight_decay=0.05),
    ),
    # ---------------- Pretrained experiment (Ex 1.5) ----------------
    "alexnet_pretrained": dict(
        builder=pretrained.build_alexnet_pretrained,
        pretty="AlexNet (pretrained)", arch="CNN",
        input_size=224, norm="imagenet", aux_weight=0.0,
        batch_size=128,
        two_stage=dict(s1_epochs=5, s2_epochs=10, s1_lr=1e-3, s2_lr=1e-4,
                       optimizer="adam", weight_decay=0.0),
    ),
    "googlenet_pretrained": dict(
        builder=pretrained.build_googlenet_pretrained,
        pretty="GoogLeNet (pretrained)", arch="CNN + Inception",
        input_size=224, norm="imagenet", aux_weight=0.3,
        batch_size=64,
        two_stage=dict(s1_epochs=5, s2_epochs=10, s1_lr=1e-3, s2_lr=1e-4,
                       optimizer="adam", weight_decay=0.0),
    ),
}

# The six rows of the assignment's comparison table, in order.
TABLE_ORDER = [
    "alexnet", "googlenet", "resnet18", "resnet18_pretrained",
    "vit_small", "vit_b16_pretrained",
]


def get_config(name: str) -> dict:
    if name not in MODEL_CONFIG:
        raise KeyError(f"Unknown model '{name}'. Choices: {list(MODEL_CONFIG)}")
    return MODEL_CONFIG[name]
