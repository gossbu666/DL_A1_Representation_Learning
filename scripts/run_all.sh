#!/usr/bin/env bash
# Train every model in the comparison, plus the LRN variant (Ex 1.2) and the
# pretrained AlexNet/GoogLeNet experiment (Ex 1.5). Each model uses its default
# recipe from config.py. Ordered fast-first so the table fills in early.
# A failure in one model does not abort the rest.
#
#   bash scripts/run_all.sh
set -u
cd "$(dirname "$0")/.."
PY=./.venv/bin/python

MODELS=(
  resnet18
  vit_small
  alexnet
  alexnet_lrn
  resnet18_pretrained
  alexnet_pretrained
  googlenet
  googlenet_pretrained
  vit_b16_pretrained
)

for m in "${MODELS[@]}"; do
  echo "############################################################"
  echo "### TRAIN $m  ($(date '+%H:%M:%S'))"
  echo "############################################################"
  $PY run.py --model "$m" --dataset cifar10 --train || echo "### $m FAILED (continuing)"
done

echo "############################################################"
echo "### ALL RUNS COMPLETE ($(date '+%H:%M:%S'))"
echo "############################################################"
$PY report.py --extras
