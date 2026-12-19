"""Dataset locations shared by metadata generation, training and evaluation."""

import argparse
import os
from configparser import ConfigParser
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_FILE = PROJECT_ROOT / "config.ini"
DATASET_DIRS = {
    "mvtec": "Mvtec",
    "mvtec2": "Mvtec2",
    "visa": "VisA",
    "mpdd": "MPDD",
    "btad": "BTech_Dataset_transformed",
    "DAGM": "DAGM",
    "DTD": "DTD-Synthetic",
    "realiad": "Real-IAD",
}


def data_root():
    """Resolve relative roots against the project, independent of the current directory."""
    value = os.environ.get("DATA_ROOT")
    if not value:
        config = ConfigParser(interpolation=None)
        with CONFIG_FILE.open(encoding="utf-8-sig") as file:
            config.read_file(file)
        value = config.get("paths", "data_root", fallback="")
        if not value:
            raise ValueError(f"Set data_root in the [paths] section of {CONFIG_FILE}")
    root = Path(value).expanduser()
    return root if root.is_absolute() else (PROJECT_ROOT / root).resolve()


def dataset_path(name, root=None):
    """An explicit path points directly to the individual dataset."""
    if root is not None:
        return Path(root).expanduser()
    return data_root() / DATASET_DIRS[name]


def metadata_parser(name):
    parser = argparse.ArgumentParser(description=f"Generate meta.json for {name}.")
    parser.add_argument("--root", help=f"Override the {DATASET_DIRS[name]} directory under DATA_ROOT or config.ini")
    return parser
