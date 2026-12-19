import json

if __package__:
    from .dataset_paths import dataset_path, metadata_parser
else:
    from dataset_paths import dataset_path, metadata_parser


class MVTec2Solver:
    CLSNAMES = [
        "can",
        "fabric",
        "fruit_jelly",
        "rice",
        "sheet_metal",
        "vial",
        "wallplugs",
        "walnuts",
    ]
    IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff"}

    def __init__(self, root=None):
        self.root = dataset_path("mvtec2", root)
        self.meta_path = self.root / "meta.json"

    @classmethod
    def _image_paths(cls, directory):
        return sorted(
            path
            for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in cls.IMAGE_SUFFIXES
        )

    @staticmethod
    def _relative(path, root):
        return path.relative_to(root).as_posix()

    def _ground_truth_dir(self, cls_dir):
        for directory_name in ("ground_truth", "gt"):
            candidate = cls_dir / "test_public" / directory_name / "bad"
            if candidate.is_dir():
                return candidate
        raise FileNotFoundError(
            f"Missing ground-truth directory under {cls_dir / 'test_public'}; "
            "expected ground_truth/bad or gt/bad"
        )

    def _mask_for(self, image_path, ground_truth_dir):
        expected_stem = f"{image_path.stem}_mask"
        matches = [
            path
            for path in self._image_paths(ground_truth_dir)
            if path.stem == expected_stem
        ]
        if len(matches) != 1:
            raise FileNotFoundError(
                f"Expected exactly one mask named {expected_stem}.* for {image_path}, "
                f"found {len(matches)}"
            )
        return matches[0]

    def run(self):
        info = {"test": {}}
        anomaly_samples = 0
        normal_samples = 0

        for cls_name in self.CLSNAMES:
            cls_dir = self.root / cls_name
            test_dir = cls_dir / "test_public"
            good_dir = test_dir / "good"
            bad_dir = test_dir / "bad"
            if not good_dir.is_dir() or not bad_dir.is_dir():
                raise FileNotFoundError(
                    f"{test_dir} must contain both good and bad directories"
                )

            ground_truth_dir = self._ground_truth_dir(cls_dir)
            cls_info = []

            for image_path in self._image_paths(good_dir):
                cls_info.append(
                    {
                        "img_path": self._relative(image_path, self.root),
                        "mask_path": "",
                        "cls_name": cls_name,
                        "specie_name": "good",
                        "anomaly": 0,
                    }
                )
                normal_samples += 1

            for image_path in self._image_paths(bad_dir):
                mask_path = self._mask_for(image_path, ground_truth_dir)
                cls_info.append(
                    {
                        "img_path": self._relative(image_path, self.root),
                        "mask_path": self._relative(mask_path, self.root),
                        "cls_name": cls_name,
                        "specie_name": "bad",
                        "anomaly": 1,
                    }
                )
                anomaly_samples += 1

            info["test"][cls_name] = cls_info

        with self.meta_path.open("w", encoding="utf-8") as file:
            json.dump(info, file, indent=4)
            file.write("\n")

        print("normal_samples", normal_samples, "anomaly_samples", anomaly_samples)


def parse_args():
    parser = metadata_parser("mvtec2")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    MVTec2Solver(root=args.root).run()
