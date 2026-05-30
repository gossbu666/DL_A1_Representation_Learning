"""Vision Transformer -- small variant, from scratch for CIFAR-10 at 32x32.

Follows the 2026 course notebook (Part 4): 32x32 image -> 4x4 patches -> 64 tokens,
embedding dim 128, depth 6, 4 heads. Uses ``nn.MultiheadAttention`` for the attention
sub-layer (as the notebook does), a learnable [CLS] token and learnable positional
embeddings.

Patch embedding is done with a single conv whose kernel == stride == patch_size,
which tiles the image into non-overlapping patches and projects each to embed_dim
(the one-liner highlighted in the prof's teaching guide).
"""

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Split an image into non-overlapping patches and linearly project each."""

    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=128):
        super().__init__()
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim,
                              kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)                 # (B, embed_dim, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)  # (B, n_patches, embed_dim)
        return x


class TransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block: LN -> MSA -> add, LN -> MLP -> add."""

    def __init__(self, embed_dim=128, n_heads=4, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, n_heads,
                                          dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(embed_dim)
        hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.mlp(self.ln2(x))
        return x


class ViTSmall(nn.Module):
    """A small Vision Transformer sized for CIFAR-10 (trained from scratch)."""

    def __init__(self, img_size=32, patch_size=4, in_channels=3, embed_dim=128,
                 depth=6, n_heads=4, num_classes=10, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        n_patches = self.patch_embed.n_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, n_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.zeros_(m.bias)
            nn.init.ones_(m.weight)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)                              # (B, N, D)
        cls = self.cls_token.expand(B, -1, -1)               # (B, 1, D)
        x = torch.cat([cls, x], dim=1) + self.pos_embed      # (B, N+1, D)
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return self.head(x[:, 0])                            # use the [CLS] token
