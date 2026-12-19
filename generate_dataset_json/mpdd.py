if __package__:
    from .dataset_paths import dataset_path, metadata_parser
    from .folder_metadata import generate_folder_metadata
else:
    from dataset_paths import dataset_path, metadata_parser
    from folder_metadata import generate_folder_metadata


class MpddSolver:
    CLSNAMES = ['bracket_black', 'bracket_brown', 'bracket_white', 'connector', 'metal_plate', 'tubes']

    def __init__(self, root=None):
        self.root = dataset_path("mpdd", root)

    def run(self):
        classes = {name: name for name in self.CLSNAMES}
        generate_folder_metadata(self.root, classes)


if __name__ == "__main__":
    args = metadata_parser("mpdd").parse_args()
    MpddSolver(root=args.root).run()
