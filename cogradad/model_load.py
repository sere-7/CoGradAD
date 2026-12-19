"""Load frozen CLIP and DINOv2 backbones from local files only."""

from pathlib import Path

import torch
import torch.nn as nn

from utils.runtime import state_dict_digest
from .build_model import build_visual_model

BACKBONE_TYPES = ("clip", "dinov2", "dinov2_registers")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATHS = {
    "clip": "weights/ViT-L-14-336px.pt",
    "dinov2": "weights/dinov2-large",
    "dinov2_registers": "weights/dinov2-with-registers-large",
}
CLIP_URL = (
    "https://openaipublic.azureedge.net/clip/models/"
    "3035c92b350959924f9f00213499208652fc7ea050643e8b385c2dac08641f02/ViT-L-14-336px.pt"
)
SAFETENSORS_FILES = ("model.safetensors", "model.safetensors.index.json")
PYTORCH_FILES = ("pytorch_model.bin", "pytorch_model.bin.index.json")


class MissingWeightsError(FileNotFoundError):
    """The selected backbone has not been installed locally."""


def default_model_path(backbone_type="clip"):
    backbone_type = str(backbone_type).lower()
    if backbone_type not in DEFAULT_MODEL_PATHS:
        raise ValueError(
            f"Unknown backbone_type '{backbone_type}'; choose from {BACKBONE_TYPES}"
        )
    return DEFAULT_MODEL_PATHS[backbone_type]


def require_local_weights(path, backbone_type):
    """Check local files before reading datasets or importing Transformers."""
    default = Path(default_model_path(backbone_type))
    path = Path(path).expanduser()
    if path == default:
        path = PROJECT_ROOT / default
    path = path.resolve()
    if backbone_type == "clip":
        if not path.is_file():
            raise MissingWeightsError(
                f"Missing CLIP weights. Download ViT-L-14-336px.pt and save it as\n{path}\n{CLIP_URL}"
            )
        return path

    missing = []
    if not (path / "config.json").is_file():
        missing.append("config.json")
    if not any((path / name).is_file() for name in SAFETENSORS_FILES + PYTORCH_FILES):
        missing.append("model.safetensors")
    if missing:
        raise MissingWeightsError(
            f"Missing {default.name} files: {', '.join(missing)}.\n"
            f"Download the missing files manually and place them directly in\n{path}\n"
            f"https://huggingface.co/facebook/{default.name}/tree/main"
        )
    return path


def _visual_dtype(device):
    if device.type == "cuda":
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported(including_emulation=False):
                return torch.bfloat16
    return torch.float32


class HuggingFaceVisionBackbone(nn.Module):
    """Expose Hugging Face DINOv2 hidden states through CoGradAD's patch-only visual API."""

    def __init__(self, model, backbone_type, model_name_or_path):
        super().__init__()
        self.model = model
        self.backbone_type = str(backbone_type)
        self.model_name_or_path = str(model_name_or_path)
        self.num_layers = int(model.config.num_hidden_layers)
        self.embed_dim = int(model.config.hidden_size)
        self.patch_size = int(model.config.patch_size)
        self.num_register_tokens = int(getattr(model.config, "num_register_tokens", 0))
        if self.backbone_type == "dinov2_registers" and self.num_register_tokens <= 0:
            raise ValueError(
                "DINOv2-registers backbone must declare a positive num_register_tokens"
            )

    @property
    def feature_dim(self):
        return self.embed_dim

    @property
    def dtype(self):
        return next(self.model.parameters()).dtype

    def validate_input(self, image_size, layers):
        if image_size <= 0 or image_size % self.patch_size:
            raise ValueError(
                f"Image size {image_size} must be a positive multiple of patch size {self.patch_size}"
            )
        if not layers or list(layers) != sorted(set(layers)):
            raise ValueError("Feature layers must be strictly increasing")
        if layers[0] <= 0 or layers[-1] > self.num_layers:
            raise ValueError(
                f"Feature layers {layers} are outside 1..{self.num_layers}"
            )

    def _normalized_tokens(self, hidden_state):
        layernorm = getattr(self.model, "layernorm", None)
        return layernorm(hidden_state) if layernorm is not None else hidden_state

    def _patch_tokens(self, hidden_state):
        """Drop CLS and any register tokens, returning (B, N_patches, D)."""
        patch_start = 1 + self.num_register_tokens
        return hidden_state[:, patch_start:]

    @torch.no_grad()
    def encode_image(self, images, layers):
        height, width = images.shape[-2:]
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"Input size {height}x{width} must be divisible by patch size {self.patch_size}"
            )
        output = self.model(
            pixel_values=images.to(dtype=self.dtype),
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = output.hidden_states
        expected = self.num_layers + 1
        if hidden_states is None or len(hidden_states) != expected:
            count = 0 if hidden_states is None else len(hidden_states)
            raise RuntimeError(f"Expected {expected} hidden states, received {count}")
        return [
            self._patch_tokens(self._normalized_tokens(hidden_states[int(layer)]))
            for layer in layers
        ]


def _load_huggingface_backbone(backbone_type, directory, device):
    try:
        from transformers import AutoConfig, AutoModel
    except ImportError as error:
        raise RuntimeError(
            "DINOv2 backbones require transformers (e.g. transformers>=4.48,<5)"
        ) from error

    config = AutoConfig.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
    )
    if backbone_type == "dinov2_registers":
        if config.model_type != "dinov2_with_registers":
            detail = (
                " The supplied checkpoint is register-free; use backbone_type='dinov2' "
                "or install the register variant in weights/dinov2-with-registers-large."
                if config.model_type == "dinov2"
                else ""
            )
            raise ValueError(
                f"Backbone type 'dinov2_registers' requires model_type 'dinov2_with_registers', "
                f"got '{config.model_type}' from {directory}.{detail}"
            )
        if int(getattr(config, "num_register_tokens", 0)) <= 0:
            raise ValueError("The supplied DINOv2 config has no register tokens")
    elif config.model_type not in ("dinov2", "dinov2_with_registers"):
        raise ValueError(
            f"Backbone type 'dinov2' requires model_type 'dinov2' or 'dinov2_with_registers', "
            f"got '{config.model_type}' from {directory}"
        )

    use_safetensors = any((directory / name).is_file() for name in SAFETENSORS_FILES)
    if not use_safetensors:
        from packaging.version import Version

        if Version(torch.__version__.split("+", 1)[0]) < Version("2.6"):
            raise RuntimeError(
                f"{directory} only contains PyTorch .bin weights. "
                "Download model.safetensors or upgrade to torch>=2.6."
            )

    hf_model = AutoModel.from_pretrained(
        directory,
        config=config,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=use_safetensors,
    )
    hf_model.eval().requires_grad_(False)
    wrapper = HuggingFaceVisionBackbone(hf_model, backbone_type, directory)
    # Hash canonical CPU weights before changing precision or moving to GPU.
    wrapper.pretrained_digest = state_dict_digest(wrapper)
    device = torch.device(device)
    return wrapper.to(device=device, dtype=_visual_dtype(device)).eval().requires_grad_(False)


def load_visual(path, device, backbone_type="clip"):
    """Load a frozen CLIP or DINOv2 visual backbone exposing patch-only encode_image."""
    backbone_type = str(backbone_type).lower()
    path = require_local_weights(path, backbone_type)
    if backbone_type != "clip":
        return _load_huggingface_backbone(backbone_type, path, device)

    with path.open("rb") as file:
        try:
            state = torch.jit.load(file, map_location="cpu").state_dict()
        except RuntimeError:
            file.seek(0)
            state = torch.load(file, map_location="cpu", weights_only=True)

    model = build_visual_model(state)
    model.backbone_type = "clip"
    # Hash the canonical CPU state before changing precision or interpolating positions.
    model.pretrained_digest = state_dict_digest(model)
    device = torch.device(device)
    return model.to(device=device, dtype=_visual_dtype(device))


def load_backbone(backbone_type, model_name_or_path, device):
    """Load a visual backbone by family and weight location."""
    return load_visual(model_name_or_path, device, backbone_type=backbone_type)
