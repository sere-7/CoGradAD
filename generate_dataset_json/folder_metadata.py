"""Generate metadata for datasets organized by class, split and defect type."""

import json


IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def _images(directory):
    return sorted(
        path for path in directory.iterdir()
        if path.is_file() and not path.name.startswith(".") and path.suffix.lower() in IMAGE_SUFFIXES
    )


def _mask_index(directory):
    masks = {}
    for path in _images(directory):
        key = path.stem.casefold()
        if key in masks:
            raise ValueError(f"Duplicate masks for {path.stem} in {directory}")
        masks[key] = path
    return masks


def _match_mask(image, masks):
    stem = image.stem.casefold()
    matches = [
        masks[key] for key in (stem, stem + "_mask", stem + "_label", stem + "_gt")
        if key in masks
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected one matching mask for {image}, found {len(matches)}")
    return matches[0]


def generate_folder_metadata(root, classes, normal="good"):
    info = {"train": {}, "test": {}}
    counts = [0, 0]
    for folder, name in classes.items():
        for phase in info:
            split = root / folder / phase
            records = []
            for group in sorted(split.iterdir()):
                if not group.is_dir() or group.name.startswith("."):
                    continue
                anomaly = int(group.name != normal)
                images = _images(group)
                if not images:
                    continue
                masks = _mask_index(root / folder / "ground_truth" / group.name) if anomaly else {}
                for image in images:
                    mask = _match_mask(image, masks) if anomaly else None
                    records.append({
                        "img_path": image.relative_to(root).as_posix(),
                        "mask_path": mask.relative_to(root).as_posix() if mask else "",
                        "cls_name": name,
                        "specie_name": group.name,
                        "anomaly": anomaly,
                    })
                    if phase == "test":
                        counts[anomaly] += 1
            info[phase][name] = records

    with (root / "meta.json").open("w", encoding="utf-8") as file:
        json.dump(info, file, indent=4)
        file.write("\n")
    print("normal_samples", counts[0], "anomaly_samples", counts[1])
