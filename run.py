"""A1 Representation Learning -- main entry point.

Sets up the model, dataset, runs training or testing, and saves weights/results.
One CLI for every model in the comparison (see ``config.MODEL_CONFIG``).

Examples
--------
    # Train from scratch
    python run.py --model alexnet   --dataset cifar10 --epochs 10 --batch_size 128 --train
    python run.py --model googlenet --dataset cifar10 --epochs 25 --batch_size 64  --train
    python run.py --model resnet18  --dataset cifar10 --epochs 20 --batch_size 128 --train
    python run.py --model vit_small --dataset cifar10 --epochs 40 --batch_size 128 --train

    # Fine-tune pretrained (two-stage freeze -> unfreeze)
    python run.py --model resnet18_pretrained --dataset cifar10 --train
    python run.py --model vit_b16_pretrained  --dataset cifar10 --train

    # Test saved weights
    python run.py --model resnet18 --dataset cifar10 --test --weights results/resnet18_cifar10.pth

    # Train/eval the whole comparison table in one go
    python run.py --all --train
"""

import argparse
import os
import sys

import torch
import torch.nn as nn

from config import MODEL_CONFIG, TABLE_ORDER, get_config
from engine.data import get_dataloaders
from engine.trainer import evaluate, train_model
from engine.utils import count_parameters, get_device, human_params, set_seed


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="A1 Representation Learning on CIFAR-10")
    p.add_argument("--model", choices=list(MODEL_CONFIG), help="model name")
    p.add_argument("--all", action="store_true",
                   help="run every model in the comparison table")
    p.add_argument("--dataset", default="cifar10", choices=["cifar10"])
    p.add_argument("--epochs", type=int, default=None, help="override default epochs")
    p.add_argument("--batch_size", type=int, default=None, help="override default batch size")
    p.add_argument("--lr", type=float, default=None, help="override default learning rate")
    p.add_argument("--train", action="store_true", help="train the model")
    p.add_argument("--test", action="store_true", help="evaluate saved weights on test set")
    p.add_argument("--weights", default=None, help="checkpoint path for --test")
    p.add_argument("--data_root", default="data")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_amp", action="store_true", help="disable mixed precision")
    return p.parse_args(argv)


def run_one(name, args, device):
    cfg = get_config(name)
    batch = args.batch_size or cfg.get("batch_size", 64)
    amp = (not args.no_amp) and device.type == "cuda"
    loaders = get_dataloaders(cfg["input_size"], cfg["norm"], batch,
                              data_root=args.data_root, num_workers=args.num_workers,
                              seed=args.seed)

    if args.test and not args.train:
        weights = args.weights or os.path.join(args.results_dir, f"{name}_cifar10.pth")
        if not os.path.exists(weights):
            sys.exit(f"weights not found: {weights}")
        model = cfg["builder"](10).to(device)
        ckpt = torch.load(weights, map_location=device)
        model.load_state_dict(ckpt["model"] if "model" in ckpt else ckpt)
        _, test_acc = evaluate(model, loaders["test"], nn.CrossEntropyLoss(), device, amp)
        print(f"[{name}] params={human_params(count_parameters(model))} "
              f"test_acc={test_acc:.2f}%")
        return

    return train_model(name, cfg, loaders, device, args.results_dir, amp=amp,
                       override_epochs=args.epochs, override_lr=args.lr)


def main(argv=None):
    args = parse_args(argv)
    if not (args.model or args.all):
        sys.exit("specify --model <name> or --all")
    if not (args.train or args.test):
        sys.exit("specify --train and/or --test")

    set_seed(args.seed)
    device = get_device()
    torch.backends.cudnn.benchmark = True
    print(f"device: {device} "
          f"({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})")

    names = TABLE_ORDER if args.all else [args.model]
    for name in names:
        run_one(name, args, device)


if __name__ == "__main__":
    main()
