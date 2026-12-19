import csv
import json

if __package__:
    from .dataset_paths import dataset_path, metadata_parser
else:
    from dataset_paths import dataset_path, metadata_parser


class VisASolver(object):
    CLSNAMES = [
        'candle', 'capsules', 'cashew', 'chewinggum', 'fryum',
        'macaroni1', 'macaroni2', 'pcb1', 'pcb2', 'pcb3',
        'pcb4', 'pipe_fryum',
    ]

    def __init__(self, root=None):
        self.root = dataset_path("visa", root)
        self.meta_path = self.root / "meta.json"
        self.csv_path = self.root / "split_csv" / "1cls.csv"

    def run(self):
        info = {split: {name: [] for name in self.CLSNAMES} for split in ("train", "test")}
        counts = [0, 0]
        with self.csv_path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            required = {"object", "split", "label", "image", "mask"}
            if not required.issubset(reader.fieldnames or ()):
                raise ValueError(f"Expected columns {sorted(required)} in {self.csv_path}")
            for row in reader:
                name, split, label = (row[key].strip() for key in ("object", "split", "label"))
                if split not in info or name not in info[split] or label not in ("normal", "anomaly"):
                    raise ValueError(f"Invalid object, split or label at {self.csv_path}, line {reader.line_num}")
                anomaly = int(label == "anomaly")
                image = row["image"].strip()
                mask = (row["mask"] or "").strip() if anomaly else ""
                if not image or (anomaly and not mask):
                    raise ValueError(f"Missing path at {self.csv_path}, line {reader.line_num}")
                info[split][name].append({
                    "img_path": image,
                    "mask_path": mask,
                    "cls_name": name,
                    "specie_name": "",
                    "anomaly": anomaly,
                })
                if split == "test":
                    counts[anomaly] += 1

        with self.meta_path.open("w", encoding="utf-8") as file:
            json.dump(info, file, indent=4)
            file.write("\n")
        print("normal_samples", counts[0], "anomaly_samples", counts[1])


if __name__ == "__main__":
    args = metadata_parser("visa").parse_args()
    VisASolver(root=args.root).run()
