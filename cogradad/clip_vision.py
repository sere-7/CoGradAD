from collections import OrderedDict
from math import isqrt

import torch
import torch.nn.functional as F
from torch import nn


class LayerNorm(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(
            x.float(), self.normalized_shape, self.weight.float(), self.bias.float(), self.eps
        ).to(x.dtype)


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads)
        self.ln_1 = LayerNorm(width)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(width, width * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(width * 4, width)),
        ]))
        self.ln_2 = LayerNorm(width)

    def forward(self, x):
        normalized = self.ln_1(x)
        x = x + self.attn(normalized, normalized, normalized, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class Transformer(nn.Module):
    def __init__(self, width, layers, heads):
        super().__init__()
        self.resblocks = nn.ModuleList(ResidualAttentionBlock(width, heads) for _ in range(layers))


class VisionTransformer(nn.Module):
    def __init__(self, input_resolution, patch_size, width, layers, heads, output_dim):
        super().__init__()
        self.patch_size = patch_size
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(
            scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width)
        )
        self.ln_pre = LayerNorm(width)
        self.transformer = Transformer(width, layers, heads)
        self.ln_post = LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, output_dim))

    def _positions(self, height, width, dtype):
        positions = self.positional_embedding
        side = isqrt(positions.shape[0] - 1)
        if (height, width) != (side, side):
            grid = positions[1:].T.reshape(1, -1, side, side).float()
            grid = F.interpolate(grid, size=(height, width), mode="bilinear", align_corners=False)
            positions = torch.cat((positions[:1].float(), grid[0].flatten(1).T), dim=0)
        return positions.to(dtype)

    def forward(self, images, layers):
        features = self.conv1(images)
        height, width = features.shape[-2:]
        tokens = features.flatten(2).transpose(1, 2)
        cls = self.class_embedding.expand(images.shape[0], 1, -1)
        tokens = torch.cat((cls, tokens), dim=1)
        tokens = self.ln_pre(tokens + self._positions(height, width, tokens.dtype)).transpose(0, 1)
        selected = set(layers)
        output = []
        for layer, block in enumerate(self.transformer.resblocks, start=1):
            tokens = block(tokens)
            if layer in selected:
                output.append(self.ln_post(tokens[1:].transpose(0, 1)) @ self.proj)
            if layer == layers[-1]:
                break
        return output
