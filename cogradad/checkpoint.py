from pathlib import Path

import torch

from .detector import AsymmetricPatchDetector


def save_checkpoint(path, config, detector):
    """Save the final CoGradAD detector and the settings needed to evaluate it."""
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    if path.exists():
        raise FileExistsError(path)
    with temporary.open("xb") as file:
        torch.save(
            {
                "method": "CoGradAD",
                "config": config,
                "detector": {key: value.detach().cpu() for key, value in detector.state_dict().items()},
            },
            file,
        )
    temporary.rename(path)


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if (
        not isinstance(checkpoint, dict)
        or checkpoint.get("method") != "CoGradAD"
        or not isinstance(checkpoint.get("config"), dict)
        or not isinstance(checkpoint.get("detector"), dict)
    ):
        raise ValueError(f"Expected a CoGradAD final.pth file at {path}")
    return checkpoint


def make_detector(backbone, config, device, checkpoint=None):
    layers = config["extract_layers"]
    backbone.validate_input(config["image_size"], layers)
    if backbone.pretrained_digest != config["backbone_state_digest"]:
        raise ValueError("Backbone weights differ from the ones used for training")
    detector = AsymmetricPatchDetector(backbone.feature_dim, layers, config["patch_scales"]).to(device)
    if checkpoint is not None:
        detector.load_state_dict(checkpoint["detector"], strict=True)
    return detector
