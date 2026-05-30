"""Training / evaluation engine.

Handles, generically across all models:
  * auxiliary-classifier losses -- when ``forward`` returns a tuple/namedtuple
    (our GoogLeNet, or torchvision's GoogLeNetOutputs) the extra heads contribute
    ``aux_weight`` * CE each to the training loss; eval uses the main head only;
  * automatic mixed precision (AMP) for the 224px / ViT-B-16 runs;
  * cosine LR schedule with optional warmup;
  * two-stage fine-tuning (freeze backbone -> train head, then unfreeze all);
  * best-checkpoint selection on the val split + per-epoch CSV + curve plots.
"""

import os
import time
from itertools import chain

import torch
import torch.nn as nn

from engine.utils import (append_results_row, count_parameters, human_params,
                          plot_curves, write_epoch_log)


# --------------------------------------------------------------------------- #
# Output / loss helpers
# --------------------------------------------------------------------------- #
def _split_outputs(out):
    """Return (main_logits, [aux_logits, ...]) for tensor or tuple/namedtuple output."""
    if isinstance(out, torch.Tensor):
        return out, []
    parts = [o for o in tuple(out) if o is not None]
    return parts[0], parts[1:]


def _compute_loss(out, targets, criterion, aux_weight):
    main, auxes = _split_outputs(out)
    loss = criterion(main, targets)
    for a in auxes:
        loss = loss + aux_weight * criterion(a, targets)
    return loss, main


# --------------------------------------------------------------------------- #
# Optimizer / scheduler factories
# --------------------------------------------------------------------------- #
def make_optimizer(params, kind, lr, momentum=0.9, weight_decay=0.0):
    params = list(params)
    if kind == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum,
                               weight_decay=weight_decay, nesterov=True)
    if kind == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if kind == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {kind}")


def make_scheduler(optimizer, epochs, warmup_epochs=0):
    from torch.optim.lr_scheduler import (CosineAnnealingLR, LinearLR,
                                          SequentialLR)
    if warmup_epochs and warmup_epochs > 0:
        warm = LinearLR(optimizer, start_factor=0.01, total_iters=warmup_epochs)
        cos = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))
        return SequentialLR(optimizer, [warm, cos], milestones=[warmup_epochs])
    return CosineAnnealingLR(optimizer, T_max=max(1, epochs))


def _head_parameters(head):
    if isinstance(head, nn.ModuleList):
        return chain.from_iterable(m.parameters() for m in head)
    return head.parameters()


def set_requires_grad(model, flag):
    for p in model.parameters():
        p.requires_grad_(flag)


# --------------------------------------------------------------------------- #
# Train / eval loops
# --------------------------------------------------------------------------- #
def train_one_epoch(model, loader, criterion, optimizer, device, scaler, aux_weight, amp):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    t0 = time.time()
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=amp):
            out = model(x)
            loss, main = _compute_loss(out, y, criterion, aux_weight)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item() * x.size(0)
        correct += (main.argmax(1) == y).sum().item()
        total += x.size(0)
    return running_loss / total, 100.0 * correct / total, time.time() - t0


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp=False):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=amp):
            out = model(x)
            main, _ = _split_outputs(out)
            loss = criterion(main, y)
        running_loss += loss.item() * x.size(0)
        correct += (main.argmax(1) == y).sum().item()
        total += x.size(0)
    return running_loss / total, 100.0 * correct / total


def _run_stage(model, loaders, criterion, optimizer, scheduler, device, scaler,
               aux_weight, amp, n_epochs, history, state, ckpt_path, label=""):
    for _ in range(n_epochs):
        ep = len(history) + 1
        tr_loss, tr_acc, dt = train_one_epoch(
            model, loaders["train"], criterion, optimizer, device, scaler, aux_weight, amp)
        val_loss, val_acc = evaluate(model, loaders["val"], criterion, device, amp)
        if scheduler is not None:
            scheduler.step()
        state["epoch_times"].append(dt)
        history.append(dict(epoch=ep, stage=label, train_loss=round(tr_loss, 4),
                            train_acc=round(tr_acc, 3), val_loss=round(val_loss, 4),
                            val_acc=round(val_acc, 3), time_s=round(dt, 1),
                            lr=round(optimizer.param_groups[0]["lr"], 6)))
        flag = " *" if val_acc > state["best_val"] else ""
        if val_acc > state["best_val"]:
            state["best_val"] = val_acc
            torch.save({"model": model.state_dict(), "val_acc": val_acc, "epoch": ep},
                       ckpt_path)
        print(f"[{state['name']}] epoch {ep:3d}{('/'+label) if label else ''} | "
              f"train {tr_acc:5.2f}% loss {tr_loss:.3f} | val {val_acc:5.2f}% | "
              f"{dt:5.1f}s{flag}", flush=True)


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def train_model(name, cfg, loaders, device, results_dir, amp=True,
                override_epochs=None, override_lr=None):
    """Build, train (single- or two-stage), test, log, and plot one model."""
    os.makedirs(results_dir, exist_ok=True)
    ckpt_path = os.path.join(results_dir, f"{name}_cifar10.pth")
    model = cfg["builder"](10).to(device)
    n_params = count_parameters(model)
    aux_weight = cfg.get("aux_weight", 0.0)
    label_smoothing = cfg.get("label_smoothing", 0.0)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    state = {"best_val": -1.0, "epoch_times": [], "name": name}

    print(f"\n=== {name} | {human_params(n_params)} params | input {cfg['input_size']} "
          f"| AMP={amp} ===", flush=True)

    two = cfg.get("two_stage")
    if two:
        # ---- Stage 1: freeze backbone, train only the new head ----
        head = model.head_module
        set_requires_grad(model, False)
        for p in _head_parameters(head):
            p.requires_grad_(True)
        opt1 = make_optimizer(filter(lambda p: p.requires_grad, model.parameters()),
                              two["optimizer"], override_lr or two["s1_lr"],
                              weight_decay=two.get("weight_decay", 0.0))
        _run_stage(model, loaders, criterion, opt1, None, device, scaler, aux_weight,
                   amp, two["s1_epochs"], history, state, ckpt_path, label="frozen")
        # ---- Stage 2: unfreeze everything, fine-tune ----
        set_requires_grad(model, True)
        opt2 = make_optimizer(model.parameters(), two["optimizer"], two["s2_lr"],
                              weight_decay=two.get("weight_decay", 0.0))
        sched2 = make_scheduler(opt2, two["s2_epochs"])
        _run_stage(model, loaders, criterion, opt2, sched2, device, scaler, aux_weight,
                   amp, two["s2_epochs"], history, state, ckpt_path, label="finetune")
        total_epochs = two["s1_epochs"] + two["s2_epochs"]
    else:
        epochs = override_epochs or cfg["epochs"]
        lr = override_lr or cfg["lr"]
        opt = make_optimizer(model.parameters(), cfg["optimizer"], lr,
                             momentum=cfg.get("momentum", 0.9),
                             weight_decay=cfg.get("weight_decay", 0.0))
        sched = make_scheduler(opt, epochs, cfg.get("warmup_epochs", 0))
        _run_stage(model, loaders, criterion, opt, sched, device, scaler, aux_weight,
                   amp, epochs, history, state, ckpt_path, label="")
        total_epochs = epochs

    # ---- Final: load best checkpoint, evaluate on the held-out test set ----
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    _, test_acc = evaluate(model, loaders["test"], criterion, device, amp)
    avg_epoch = sum(state["epoch_times"]) / max(1, len(state["epoch_times"]))

    print(f"=== {name} DONE | best val {state['best_val']:.2f}% | "
          f"test {test_acc:.2f}% | {avg_epoch:.1f}s/epoch ===", flush=True)

    write_epoch_log(os.path.join(results_dir, "logs", f"{name}.csv"), history)
    plot_curves(history, os.path.join(results_dir, "plots", f"{name}.png"), cfg["pretty"])
    append_results_row(os.path.join(results_dir, "results.csv"), dict(
        model=name, pretty=cfg["pretty"], arch=cfg["arch"], input=cfg["input_size"],
        params=n_params, params_h=human_params(n_params),
        test_acc=round(test_acc, 2), best_val_acc=round(state["best_val"], 2),
        time_per_epoch_s=round(avg_epoch, 1), epochs=total_epochs))
    return dict(test_acc=test_acc, best_val=state["best_val"],
                params=n_params, time_per_epoch=avg_epoch)
