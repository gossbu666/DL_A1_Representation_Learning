"""Generate comparison/analysis figures from ``results/results.csv``.

Produces (into results/plots/):
  * analysis_overview.png  -- test-accuracy bar + accuracy-vs-#params scatter
  * analysis_transfer.png  -- scratch-vs-pretrained gain + AlexNet LRN comparison

Run from the repo root:  python analysis.py
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

SCRATCH = "#4C72B0"
PRETRAINED = "#DD8452"


def load(csv="results/results.csv"):
    df = pd.read_csv(csv).set_index("model")
    df["is_pre"] = df.index.str.contains("pretrained")
    return df


def overview(df, out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # (a) test accuracy bar, sorted, colored by scratch/pretrained
    d = df.sort_values("test_acc")
    colors = [PRETRAINED if p else SCRATCH for p in d["is_pre"]]
    ax1.barh(d["pretty"], d["test_acc"], color=colors)
    for y, v in enumerate(d["test_acc"]):
        ax1.text(v + 0.3, y, f"{v:.1f}", va="center", fontsize=9)
    ax1.set_xlim(70, 100)
    ax1.set_xlabel("CIFAR-10 test accuracy (%)")
    ax1.set_title("Test accuracy by model")
    ax1.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=SCRATCH),
                        plt.Rectangle((0, 0), 1, 1, color=PRETRAINED)],
               labels=["from scratch", "pretrained"], loc="lower right")

    # (b) accuracy vs #params (log x)
    for is_pre, sub in df.groupby("is_pre"):
        ax2.scatter(sub["params"] / 1e6, sub["test_acc"], s=90,
                    marker="^" if is_pre else "o",
                    color=PRETRAINED if is_pre else SCRATCH,
                    label="pretrained" if is_pre else "from scratch")
    for m, r in df.iterrows():
        ax2.annotate(r["pretty"].split(" (")[0], (r["params"] / 1e6, r["test_acc"]),
                     fontsize=8, xytext=(4, 4), textcoords="offset points")
    ax2.set_xscale("log")
    ax2.set_xlabel("# parameters (millions, log scale)")
    ax2.set_ylabel("test accuracy (%)")
    ax2.set_title("Accuracy vs model size")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def transfer(df, out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # (a) scratch vs pretrained per architecture family
    fams = [("AlexNet", "alexnet", "alexnet_pretrained"),
            ("GoogLeNet", "googlenet", "googlenet_pretrained"),
            ("ResNet-18", "resnet18", "resnet18_pretrained"),
            ("ViT", "vit_small", "vit_b16_pretrained")]
    import numpy as np
    x = np.arange(len(fams)); w = 0.38
    sc = [df.loc[s, "test_acc"] for _, s, _ in fams]
    pr = [df.loc[p, "test_acc"] for _, _, p in fams]
    ax1.bar(x - w / 2, sc, w, label="from scratch", color=SCRATCH)
    ax1.bar(x + w / 2, pr, w, label="pretrained", color=PRETRAINED)
    for i, (s, p) in enumerate(zip(sc, pr)):
        ax1.text(i - w / 2, s + 0.4, f"{s:.1f}", ha="center", fontsize=8)
        ax1.text(i + w / 2, p + 0.4, f"{p:.1f}", ha="center", fontsize=8)
        ax1.annotate(f"+{p - s:.1f}", (i, max(s, p) + 2), ha="center",
                     fontsize=9, color="green", weight="bold")
    ax1.set_xticks(x); ax1.set_xticklabels([f[0] for f in fams])
    ax1.set_ylim(70, 104); ax1.set_ylabel("test accuracy (%)")
    ax1.set_title("From scratch vs pretrained (transfer-learning gain)")
    ax1.legend(loc="lower right")
    ax1.text(0.5, 71.5, "ViT: scratch=ViT-Small, pretrained=ViT-B/16",
             fontsize=7, style="italic", color="gray")

    # (b) AlexNet LRN comparison (Ex 1.2)
    lrn = [df.loc["alexnet", "test_acc"], df.loc["alexnet_lrn", "test_acc"]]
    bars = ax2.bar(["AlexNet\n(no LRN)", "AlexNet\n+ LRN"], lrn,
                   color=[SCRATCH, "#C44E52"])
    for b, v in zip(bars, lrn):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.1f}",
                 ha="center", fontsize=10)
    ax2.set_ylim(70, 90); ax2.set_ylabel("test accuracy (%)")
    ax2.set_title(f"Exercise 1.2 — LRN lowers accuracy ({lrn[0] - lrn[1]:+.1f} pts)")

    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def main():
    os.makedirs("results/plots", exist_ok=True)
    df = load()
    overview(df, "results/plots/analysis_overview.png")
    transfer(df, "results/plots/analysis_transfer.png")
    print("wrote results/plots/analysis_overview.png, results/plots/analysis_transfer.png")


if __name__ == "__main__":
    main()
