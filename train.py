"""Alias for ``run.py`` -- the assignment's Submission section calls the entry point
``train.py``; the example commands call it ``run.py``. Both work and share one CLI.

    python train.py --model alexnet --dataset cifar10 --epochs 10 --batch_size 128 --train
"""

from run import main

if __name__ == "__main__":
    main()
