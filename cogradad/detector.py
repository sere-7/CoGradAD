from math import isqrt

import torch
from torch import nn
from torch.nn import functional as F


PATCH_SCALES = (1, 3, 5)


def validate_patch_scales(scales):
    if not scales or len(set(scales)) != len(scales) or any(s < 1 or s % 2 == 0 for s in scales):
        raise ValueError("PATCH_SCALES must contain distinct positive odd integers, e.g. 1 3 5")


def _gaussian_kernel_1d(scale, device, dtype):
    pad = scale // 2
    sigma = (scale - 1) / 4.0  # 2-sigma truncation at the window radius (r=3 -> 0.5, r=5 -> 1.0)
    coords = torch.arange(-pad, pad + 1, device=device, dtype=dtype)
    kernel = torch.exp(-0.5 * (coords / sigma).square())
    return kernel / kernel.sum()


def multi_scale_gaussian_aggregation(patches, patch_scales=PATCH_SCALES):
    """Aggregate patch features at each Gaussian window size before LayerNorm (Eq. 1)."""
    patches_f = patches.float()
    batch_size, num_patches, dim = patches_f.shape
    side = isqrt(num_patches)
    if side * side != num_patches:
        raise ValueError("Patch tokens must form a square grid for multi-scale pooling")
    grid = patches_f.transpose(1, 2).reshape(batch_size, dim, side, side)
    outputs = []
    for scale in patch_scales:
        if scale == 1:
            outputs.append(patches_f)
        else:
            pad = scale // 2
            kernel_1d = _gaussian_kernel_1d(scale, grid.device, grid.dtype)
            weight_x = kernel_1d.view(1, 1, 1, scale).expand(dim, 1, 1, scale)
            weight_y = kernel_1d.view(1, 1, scale, 1).expand(dim, 1, scale, 1)
            horiz = F.conv2d(F.pad(grid, (pad, pad, 0, 0), mode="replicate"), weight_x, groups=dim)
            pooled = F.conv2d(F.pad(horiz, (0, 0, pad, pad), mode="replicate"), weight_y, groups=dim)
            outputs.append(pooled.flatten(2).transpose(1, 2))
    return outputs


class AsymmetricPatchDetector(nn.Module):
    """Per-layer linear scorer with one-sided asymmetric GELU score calibration.

    For each layer l, scale r in patch_scales, and LayerNorm patch feature z_{l,r} in R^D:
        t_{l,r} = <w_l, z_{l,r}>
        s_{l,r} = t_{l,r} + alpha_l * GELU(t_{l,r} + c_l) + b_l
    All parameters are zero-initialized and exact O(D)-equivariance is preserved.
    """

    def __init__(self, feature_dim, layers, patch_scales=PATCH_SCALES):
        super().__init__()
        if feature_dim <= 0 or not layers:
            raise ValueError("Feature dimension and layer count must be positive")
        validate_patch_scales(patch_scales)
        self.patch_scales = tuple(patch_scales)
        self.weights = nn.Parameter(torch.zeros(len(layers), feature_dim))
        self.asym_scale = nn.Parameter(torch.zeros(len(layers)))
        self.asym_shift = nn.Parameter(torch.zeros(len(layers)))
        self.bias = nn.Parameter(torch.zeros(len(layers)))
        self.image_bias = nn.Parameter(torch.zeros(()))

    def asymmetric_scoring_head(self, linear_scores, layer):
        """Apply the asymmetric GELU correction to each linear score (Eq. 2)."""
        return (
            linear_scores
            + self.asym_scale[layer] * F.gelu(linear_scores + self.asym_shift[layer])
            + self.bias[layer]
        )

    def forward(self, features):
        if len(features) != len(self.weights):
            raise ValueError("Expected patch features for all scorer layers")
        layer_logits = []
        for layer, patches in enumerate(features):
            scale_logits = []
            for scaled in multi_scale_gaussian_aggregation(patches, self.patch_scales):
                z = F.layer_norm(scaled, (scaled.shape[-1],))
                t = z @ self.weights[layer]
                scale_logits.append(self.asymmetric_scoring_head(t, layer))
            layer_logits.append(torch.stack(scale_logits).mean(dim=0))
        return torch.stack(layer_logits).mean(dim=0)
