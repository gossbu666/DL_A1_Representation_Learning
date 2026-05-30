"""Render the comparison table (markdown) from ``results/results.csv``.

    python report.py                 # print markdown table to stdout
    python report.py --extras        # also include the pretrained AlexNet/GoogLeNet rows
"""

import argparse
import csv
import os

from config import TABLE_ORDER

EXTRAS = ["alexnet_pretrained", "googlenet_pretrained"]


def load_rows(csv_path="results/results.csv"):
    if not os.path.exists(csv_path):
        return {}
    with open(csv_path, newline="") as f:
        return {r["model"]: r for r in csv.DictReader(f)}


def fmt_time(s):
    try:
        s = float(s)
    except (TypeError, ValueError):
        return "?"
    return f"{s:.1f}s" if s < 90 else f"{s / 60:.1f}min"


def markdown_table(order, rows):
    head = ("| Model | # Params | Test Accuracy | Time/epoch | Input | Architecture Type |\n"
            "|---|---|---|---|---|---|")
    lines = [head]
    for name in order:
        r = rows.get(name)
        if r:
            lines.append(f"| {r['pretty']} | {r['params_h']} | {float(r['test_acc']):.2f}% "
                         f"| {fmt_time(r['time_per_epoch_s'])} | {r['input']}px | {r['arch']} |")
        else:
            lines.append(f"| {name} | ? | ? | ? | ? | ? |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extras", action="store_true")
    ap.add_argument("--csv", default="results/results.csv")
    args = ap.parse_args()
    rows = load_rows(args.csv)
    order = TABLE_ORDER + (EXTRAS if args.extras else [])
    print(markdown_table(order, rows))


if __name__ == "__main__":
    main()
