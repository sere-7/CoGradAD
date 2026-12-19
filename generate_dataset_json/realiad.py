import json
import re
from pathlib import Path

if __package__:
    from .dataset_paths import dataset_path, metadata_parser
else:
    from dataset_paths import dataset_path, metadata_parser


class RealIADSolver:
    CLSNAMES = [
        "audiojack",
        "bottle_cap",
        "button_battery",
        "end_cap",
        "eraser",
        "fire_hood",
        "mint",
        "mounts",
        "pcb",
        "phone_battery",
        "plastic_nut",
        "plastic_plug",
        "porcelain_doll",
        "regulator",
        "rolled_strip_base",
        "sim_card_set",
        "switch",
        "tape",
        "terminalblock",
        "toothbrush",
        "toy",
        "toy_brick",
        "transistor1",
        "u_block",
        "usb",
        "usb_adaptor",
        "vcpill",
        "wooden_beads",
        "woodstick",
        "zipper",
    ]

    def __init__(self, root=None, json_root=None):
        self.root = dataset_path("realiad", root)
        self.json_root = self._resolve_json_root(json_root)
        self.meta_path = self.root / "meta.json"

    def _resolve_json_root(self, json_root):
        if json_root is None:
            json_container = self.root / "realiad_jsons"
            candidates = (
                json_container / "realiad_jsons_sv",
                self.root / "realiad_jsons_sv",
            )
        else:
            base = Path(json_root)
            candidates = (base, base / "realiad_jsons_sv")
        for candidate in candidates:
            if all((candidate / f"{cls_name}.json").is_file() for cls_name in self.CLSNAMES):
                return candidate
        raise FileNotFoundError(
            "Could not find the 30 official Real-IAD single-view split "
            f"JSONs in: {', '.join(str(path) for path in candidates)}"
        )

    def _category_prefix(self, cls_name):
        category_dir = self.root / cls_name
        repeated_category_dir = category_dir / cls_name
        if repeated_category_dir.is_dir():
            return Path(cls_name) / cls_name
        if category_dir.is_dir():
            return Path(cls_name)
        raise FileNotFoundError(f"Missing Real-IAD category directory: {category_dir}")

    @staticmethod
    def _sample_id(cls_name, image_path):
        return f"{cls_name}/{image_path.parent.as_posix()}"

    @staticmethod
    def _view_id(image_path):
        match = re.search(r"_C(\d+)_", image_path.name)
        return f"C{match.group(1)}" if match else ""

    def run(self):
        info = {
            "_meta": {
                "dataset": "realiad",
                "split_protocol": "single_view",
            },
            "train": {},
            "test": {},
        }
        split_counts = {
            "train": {"normal": 0, "anomaly": 0},
            "test": {"normal": 0, "anomaly": 0},
        }

        for cls_name in self.CLSNAMES:
            json_path = self.json_root / f"{cls_name}.json"
            with json_path.open(encoding="utf-8") as file:
                official_info = json.load(file)

            normal_class = official_info.get("meta", {}).get("normal_class", "OK")
            category_prefix = self._category_prefix(cls_name)

            for split in ("train", "test"):
                cls_info = []
                for record in official_info.get(split, []):
                    record_category = record.get("category", cls_name)
                    if record_category != cls_name:
                        raise ValueError(
                            f"Category mismatch in {json_path}: "
                            f"expected {cls_name}, found {record_category}"
                        )

                    relative_image_path = Path(record["image_path"])
                    image_path = category_prefix / relative_image_path
                    relative_mask_path = record.get("mask_path")
                    mask_path = (
                        (category_prefix / Path(relative_mask_path)).as_posix()
                        if relative_mask_path
                        else ""
                    )
                    anomaly_class = record.get("anomaly_class", normal_class)
                    is_anomaly = anomaly_class != normal_class

                    absolute_image_path = self.root / image_path
                    if not absolute_image_path.is_file():
                        raise FileNotFoundError(f"Missing Real-IAD image: {absolute_image_path}")
                    if mask_path and not (self.root / mask_path).is_file():
                        raise FileNotFoundError(
                            f"Missing Real-IAD mask for {absolute_image_path}: "
                            f"{self.root / mask_path}"
                        )

                    cls_info.append(
                        {
                            "img_path": image_path.as_posix(),
                            "mask_path": mask_path,
                            "cls_name": cls_name,
                            "specie_name": anomaly_class,
                            "anomaly": int(is_anomaly),
                            "sample_id": self._sample_id(cls_name, relative_image_path),
                            "view_id": self._view_id(relative_image_path),
                        }
                    )
                    count_name = "anomaly" if is_anomaly else "normal"
                    split_counts[split][count_name] += 1

                info[split][cls_name] = cls_info

        with self.meta_path.open("w", encoding="utf-8") as file:
            json.dump(info, file, indent=4)
            file.write("\n")

        for split, counts in split_counts.items():
            print(
                split,
                "normal_samples",
                counts["normal"],
                "anomaly_samples",
                counts["anomaly"],
            )


def parse_args():
    parser = metadata_parser("realiad")
    parser.add_argument(
        "--json_root",
        default=None,
        help=(
            "Directory containing the official single-view per-category JSONs, "
            "or their parent directory"
        ),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    RealIADSolver(root=args.root, json_root=args.json_root).run()
