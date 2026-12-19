if __package__:
    from .dataset_paths import dataset_path, metadata_parser
    from .folder_metadata import generate_folder_metadata
else:
    from dataset_paths import dataset_path, metadata_parser
    from folder_metadata import generate_folder_metadata


class BtadSolver:
    CLSNAMES = ['01', '02', '03']

    def __init__(self, root=None):
        self.root = dataset_path("btad", root)

    def run(self):
        classes = {name: name for name in self.CLSNAMES}
        generate_folder_metadata(self.root, classes, normal="ok")


if __name__ == "__main__":
    args = metadata_parser("btad").parse_args()
    BtadSolver(root=args.root).run()
