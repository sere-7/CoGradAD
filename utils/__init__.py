import torchvision.transforms as transforms

from cogradad.constants import (
    IMAGENET_DATASET_MEAN,
    IMAGENET_DATASET_STD,
    OPENAI_DATASET_MEAN,
    OPENAI_DATASET_STD,
)


def _convert_to_rgb(image):
    return image.convert("RGB")


def get_transform(args):
    image_size = (args.image_size, args.image_size)
    backbone_type = str(getattr(args, "backbone_type", "clip")).lower()
    if backbone_type == "clip":
        image_mean, image_std = OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
    elif backbone_type in ("dinov2", "dinov2_registers"):
        image_mean, image_std = IMAGENET_DATASET_MEAN, IMAGENET_DATASET_STD
    else:
        raise ValueError(f"Unknown backbone_type: {backbone_type}")
    preprocess = transforms.Compose(
        [
            transforms.Resize(
                image_size,
                interpolation=transforms.InterpolationMode.BICUBIC,
                max_size=None,
                antialias=None,
            ),
            transforms.CenterCrop(image_size),
            _convert_to_rgb,
            transforms.ToTensor(),
            transforms.Normalize(image_mean, image_std),
        ]
    )
    target_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
    ])
    return preprocess, target_transform
