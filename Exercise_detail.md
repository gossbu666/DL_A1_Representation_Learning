Exercise 1
1. Create these three networks. Be sure to properly define your Python classes, with one class per file and a main module that sets up your
objects, runs the training process, and saves the necessary data.
2. Note that the AlexNet implementation here does not have the local response normalization feature described in the paper. Take a look at the
[PyTorch implementation of LRN](https://pytorch.org/docs/stable/generated/torch.nn.LocalResponseNorm.html) and incorporate it into your AlexNet implementation as
it is described in the paper. Compare your test set results with and without LRN.
3. Note that the backbone of the GoogLeNet implemented thus far does not correspond exactly to the description. Modify the architecture to
1. Use the same backbone (input image size, convolutions, etc.) before the first Inception module
2. Add the two side classifiers
4. Compare your GoogLeNet and AlexNet implementations on CIFAR-10. Comment on the number of parameters, speed of training, and accuracy of the two models on this dataset when
trained from scratch.
5. Experiment with the pretrained GoogLeNet and AlexNet from the torchvision repository. Does it give better results on CIFAR-10 similar to what we found with AlexNet? Comment
on what we can glean from the results about the capacity and generalization ability of these two models.
6. Implement **ResNet-18** from scratch using residual blocks and train on CIFAR-10.

The key building block is the **residual block** with a skip connection:
```
Input x
├── Conv → BN → ReLU → Conv → BN
└── shortcut (identity or 1×1 Conv if channels change)
↓
Add → ReLU → Output
```

> **Why skip connections?**
> In a deep network without skip connections, gradients must pass through every layer during backpropagation.
> Each layer multiplies the gradient by its local derivative — if these are consistently < 1, the gradient
> shrinks exponentially as it travels to earlier layers (**vanishing gradient**), making those layers barely learn.
>
> A skip connection creates a **shortcut path** for the gradient: it flows directly from output back to earlier
> layers without passing through the convolutions. This guarantees the gradient is at least as large as the identity,
> allowing very deep networks (50, 100, 150+ layers) to train successfully.

a) Implement `ResidualBlock` and `ResNet18` classes in PyTorch.

b) Train ResNet-18 on CIFAR-10 for the same number of epochs as AlexNet and GoogLeNet.

c) For the pretrained ResNet-18, load it from torchvision and fine-tune on CIFAR-10:
```python
resnet_pretrained = torchvision.models.resnet18(weights='IMAGENET1K_V1')
resnet_pretrained.fc = nn.Linear(512, 10) # replace head for CIFAR-10

# Step 1: Freeze all layers, train only the FC head for 5 epochs
for param in resnet_pretrained.parameters():
param.requires_grad = False
resnet_pretrained.fc.requires_grad_(True)

# Step 2: Unfreeze all layers and train for 10 more epochs
for param in resnet_pretrained.parameters():
param.requires_grad = True
```

> **Why two stages?**
> The pretrained backbone already contains rich ImageNet features. But the new FC layer starts with **random weights** —
> if we unfreeze everything immediately, large random gradients from FC will flow back and corrupt the pretrained features
> (**catastrophic forgetting**).
>
> **Stage 1 (freeze backbone):** Only the FC head trains. Its weights converge from random → reasonable in ~5 epochs
> without disturbing the backbone.
>
> **Stage 2 (unfreeze all):** Now that FC is stable, the whole network fine-tunes together. Gradients are small and
> meaningful — they gently adapt pretrained features to CIFAR-10 rather than destroying them.

d) **Why does ResNet train deeper networks successfully?** Explain the vanishing gradient problem and how skip connections solve it.

---

Exercise 2
Fine-tune a pretrained **ViT-B/16** from torchvision on CIFAR-10 and add it to the comparison table.

```python
from torchvision.models import vit_b_16, ViT_B_16_Weights

vit_pretrained = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
vit_pretrained.heads = nn.Linear(768, 10) # replace head for CIFAR-10

# Step 1: Freeze all layers, train only the head for 5 epochs
for param in vit_pretrained.parameters():
param.requires_grad = False
vit_pretrained.heads.requires_grad_(True)

# Step 2: Unfreeze all and fine-tune for 10 more epochs
for param in vit_pretrained.parameters():
param.requires_grad = True
```

Note: ViT-B/16 expects input size **224×224** — you will need to resize CIFAR-10 images before feeding them in.

Fill in the full comparison table:

| Model | # Params | Test Accuracy | Time/epoch | Architecture Type |
|---|---|---|---|---|
| AlexNet (from scratch) | ? | ? | ? | CNN |
| GoogLeNet (from scratch) | ? | ? | ? | CNN + Inception |
| ResNet-18 (from scratch) | ? | ? | ? | CNN + Skip connections |
| ResNet-18 (pretrained) | ? | ? | ? | CNN + Skip connections |
| ViT-Small (from scratch) | ? | ? | ? | Transformer |
| ViT-B/16 (pretrained, fine-tuned) | ? | ? | ? | Transformer |

Comment on:
- Which model achieves the best accuracy? Why?
- How does a pretrained Transformer compare to a pretrained CNN on a small dataset like CIFAR-10?
- What are the trade-offs between CNN-based and Transformer-based architectures?

---

## Submission

Submit your work to GitHub. Your repository should contain:

### 1. Training Script (`train.py`)

Your `train.py` must support a `--model` argument to select the model and `--train` / `--test` flags. Example usage:

```bash
# Train from scratch
python3 run.py --model alexnet --dataset cifar10 --epochs 10 --batch_size 64 --train
python3 run.py --model googlenet --dataset cifar10 --epochs 25 --batch_size 64 --train
python3 run.py --model resnet18 --dataset cifar10 --epochs 20 --batch_size 64 --train
python3 run.py --model vit_small --dataset cifar10 --epochs 20 --batch_size 64 --train

# Fine-tune pretrained models
python3 run.py --model resnet18_pretrained --dataset cifar10 --epochs 15 --batch_size 64 --train
python3 run.py --model vit_b16_pretrained --dataset cifar10 --epochs 15 --batch_size 64 --train

# Test saved weights
python3 run.py --model resnet18 --dataset cifar10 --teset --weights resnet18_cifar10.pth
```

### 2. `README.md`

Your `README.md` must include:

**Commands used to train each model** (copy the exact commands you ran)

**Results table:**

| Model | # Params | Test Accuracy | Time/epoch | Architecture Type |
|---|---|---|---|---|
| AlexNet (from scratch) | ? | ? | ? | CNN |
| GoogLeNet (from scratch) | ? | ? | ? | CNN + Inception |
| ResNet-18 (from scratch) | ? | ? | ? | CNN + Skip connections |
| ResNet-18 (pretrained) | ? | ? | ? | CNN + Skip connections |
| ViT-Small (from scratch) | ? | ? | ? | Transformer |
| ViT-B/16 (pretrained, fine-tuned) | ? | ? | ? | Transformer |

**Discussion** (3–5 sentences): Which model performed best and why? What did you observe about CNN vs Transformer architectures?


Navigate to the given link for your assignment: Link
Please submit your code in as your Github link, .ipynb