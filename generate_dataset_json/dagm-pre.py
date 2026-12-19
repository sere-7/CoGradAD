import argparse
import shutil
from pathlib import Path

if __package__:
    from .dataset_paths import data_root, dataset_path
else:
    from dataset_paths import data_root, dataset_path


def prepare(dataset_root, target_root):
    for category in sorted(dataset_root.iterdir()):
        if not category.is_dir() or not category.name.startswith("Class"):
            continue
        output = target_root / category.name
        for subdir in ("train/good", "test/good", "test/defect", "ground_truth/defect"):
            (output / subdir).mkdir(parents=True, exist_ok=True)

        for split in sorted(category.iterdir()):
            if not split.is_dir() or split.name.lower() not in ("train", "test"):
                continue
            images = sorted(p for p in split.iterdir() if p.is_file() and p.suffix.lower() == ".png")
            labels = {}
            for mask in (split / "Label").glob("*"):
                if mask.is_file() and mask.suffix.lower() == ".png":
                    key = mask.stem.lower().removesuffix("_label")
                    if key in labels:
                        raise ValueError(f"Duplicate labels for {key} in {split}")
                    labels[key] = mask

            missing = set(labels) - {image.stem.lower() for image in images}
            if missing:
                raise ValueError(f"Missing images for labels in {split}: {sorted(missing)}")
            # Keep one normal test sample for each labeled defect in this split.
            remaining = len(labels)
            for image in images:
                mask = labels.get(image.stem.lower())
                if mask is not None:
                    subdir = "test/defect"
                    shutil.copyfile(mask, output / "ground_truth/defect" / mask.name)
                elif remaining:
                    subdir = "test/good"
                    remaining -= 1
                else:
                    subdir = "train/good"
                shutil.copyfile(image, output / subdir / image.name)
    print("Done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare DAGM images before generating meta.json.")
    parser.add_argument("--raw_root", type=Path, default=data_root() / "DAGM_KaggleUpload")
    parser.add_argument("--root", help="Output directory for the processed DAGM dataset")
    args = parser.parse_args()
    prepare(args.raw_root.expanduser(), dataset_path("DAGM", args.root))
