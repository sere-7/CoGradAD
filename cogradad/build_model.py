from math import isqrt

import torch
from torch import nn

from .clip_vision import VisionTransformer


class VisualOnlyModel(nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    @property
    def feature_dim(self):
        return self.visual.proj.shape[1]

    @property
    def dtype(self):
        return self.visual.conv1.weight.dtype

    def validate_input(self, image_size, layers):
        if image_size <= 0 or image_size % self.visual.patch_size:
            raise ValueError("Image size must be a positive multiple of CLIP's patch size")
        if not layers or list(layers) != sorted(set(layers)):
            raise ValueError("Feature layers must be strictly increasing")
        if layers[0] <= 0 or layers[-1] > len(self.visual.transformer.resblocks):
            raise ValueError("Feature layers are outside the CLIP visual tower")

    @torch.no_grad()
    def encode_image(self, images, layers):
        return self.visual(images.to(dtype=self.dtype), layers)


def build_visual_model(state_dict):
    """Build CLIP's vision branch from OpenAI-format visual weights."""
    visual_state = {
        name.removeprefix("visual."): value
        for name, value in state_dict.items()
        if name.startswith("visual.")
    }
    if "proj" not in visual_state:
        raise ValueError("A ViT-based CLIP checkpoint with visual projection is required")
    width, _, patch_size, _ = visual_state["conv1.weight"].shape
    layers = sum(name.endswith(".attn.in_proj_weight") for name in visual_state)
    grid_size = isqrt(visual_state["positional_embedding"].shape[0] - 1)
    visual = VisionTransformer(
        input_resolution=patch_size * grid_size,
        patch_size=patch_size,
        width=width,
        layers=layers,
        heads=width // 64,
        output_dim=visual_state["proj"].shape[1],
    )
    visual.load_state_dict(visual_state, strict=True)
    return VisualOnlyModel(visual).eval().requires_grad_(False)
