if __package__:
    from .dataset_paths import dataset_path, metadata_parser
    from .folder_metadata import generate_folder_metadata
else:
    from dataset_paths import dataset_path, metadata_parser
    from folder_metadata import generate_folder_metadata


class MVTecSolver:
    CLSNAMES = [
        'bottle', 'cable', 'capsule', 'carpet', 'grid',
        'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
        'tile', 'toothbrush', 'transistor', 'wood', 'zipper',
    ]

    def __init__(self, root=None):
        self.root = dataset_path("mvtec", root)

    def run(self):
        classes = {name: name for name in self.CLSNAMES}
        generate_folder_metadata(self.root, classes)


if __name__ == "__main__":
    args = metadata_parser("mvtec").parse_args()
    MVTecSolver(root=args.root).run()
