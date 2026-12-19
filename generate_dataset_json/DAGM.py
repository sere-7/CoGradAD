if __package__:
    from .dataset_paths import dataset_path, metadata_parser
    from .folder_metadata import generate_folder_metadata
else:
    from dataset_paths import dataset_path, metadata_parser
    from folder_metadata import generate_folder_metadata


class DAGMSolver:
    DIR_TO_CLS = {f"Class{i}": f"textured surface{i}" for i in range(1, 11)}

    def __init__(self, root=None):
        self.root = dataset_path("DAGM", root)

    def run(self):
        generate_folder_metadata(self.root, self.DIR_TO_CLS)


if __name__ == "__main__":
    args = metadata_parser("DAGM").parse_args()
    DAGMSolver(root=args.root).run()
