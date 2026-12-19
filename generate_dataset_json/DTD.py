if __package__:
    from .dataset_paths import dataset_path, metadata_parser
    from .folder_metadata import generate_folder_metadata
else:
    from dataset_paths import dataset_path, metadata_parser
    from folder_metadata import generate_folder_metadata


class DTDSolver:
    CLSNAMES = ['Woven_001', 'Woven_127', 'Woven_104', 'Stratified_154', 'Blotchy_099', 'Woven_068', 'Woven_125', 'Marbled_078', 'Perforated_037', 'Mesh_114', 'Fibrous_183', 'Matted_069']

    def __init__(self, root=None):
        self.root = dataset_path("DTD", root)

    def run(self):
        classes = {name: name for name in self.CLSNAMES}
        generate_folder_metadata(self.root, classes)


if __name__ == "__main__":
    args = metadata_parser("DTD").parse_args()
    DTDSolver(root=args.root).run()
