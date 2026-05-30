"""Small shared helpers: device, seeding, param counting, CSV logging, plotting."""

import csv
import os
import random

import numpy as np
import torch


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model) -> int:
    """Total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def human_params(n: int) -> str:
    """Format a parameter count as e.g. '11.2M' / '61.1M'."""
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(n)


def append_results_row(csv_path: str, row: dict) -> None:
    """Append one model's summary row to the aggregate results CSV (idempotent header)."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fields = ["model", "pretty", "arch", "input", "params", "params_h",
              "test_acc", "best_val_acc", "time_per_epoch_s", "epochs"]
    # Rewrite without any previous row for the same model, then append the new one.
    existing = []
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            existing = [r for r in csv.DictReader(f) if r.get("model") != row["model"]]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in existing:
            w.writerow(r)
        w.writerow({k: row.get(k, "") for k in fields})


def write_epoch_log(csv_path: str, history: list) -> None:
    """Dump the full per-epoch history (list of dicts) for one model."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    if not history:
        return
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)


def plot_curves(history: list, out_png: str, title: str) -> None:
    """Save loss + accuracy curves (train vs val) for one model."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, [h["train_loss"] for h in history], label="train")
    ax1.plot(epochs, [h["val_loss"] for h in history], label="val")
    ax1.set_title(f"{title} — loss"); ax1.set_xlabel("epoch"); ax1.legend()
    ax2.plot(epochs, [h["train_acc"] for h in history], label="train")
    ax2.plot(epochs, [h["val_acc"] for h in history], label="val")
    ax2.set_title(f"{title} — accuracy"); ax2.set_xlabel("epoch")
    ax2.set_ylabel("accuracy (%)"); ax2.legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)
