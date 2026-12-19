import json
import os

import numpy as np
import torch.utils.data as data
from PIL import Image
import tifffile


# Order within each dataset determines the class IDs.
DATASET_CLASSES = {
    "mvtec": (
        "carpet", "bottle", "hazelnut", "leather", "cable", "capsule", "grid", "pill",
        "transistor", "metal_nut", "screw", "toothbrush", "zipper", "tile", "wood",
    ),
    "mvtec2": (
        "can", "fabric", "fruit_jelly", "rice", "sheet_metal", "vial", "wallplugs", "walnuts",
    ),
    "visa": (
        "candle", "capsules", "cashew", "chewinggum", "fryum", "macaroni1", "macaroni2", "pcb1",
        "pcb2", "pcb3", "pcb4", "pipe_fryum",
    ),
    "mpdd": (
        "bracket_black", "bracket_brown", "bracket_white", "connector", "metal_plate", "tubes",
    ),
    "btad": (
        "01", "02", "03",
    ),
    "DAGM": (
        "textured surface1", "textured surface2", "textured surface3", "textured surface4",
        "textured surface5", "textured surface6", "textured surface7", "textured surface8",
        "textured surface9", "textured surface10",
    ),
    "DTD": (
        "Woven_001", "Woven_127", "Woven_104", "Stratified_154", "Blotchy_099", "Woven_068",
        "Woven_125", "Marbled_078", "Perforated_037", "Mesh_114", "Fibrous_183", "Matted_069",
    ),
    "realiad": (
        "audiojack", "bottle_cap", "button_battery", "end_cap", "eraser", "fire_hood", "mint",
        "mounts", "pcb", "phone_battery", "plastic_nut", "plastic_plug", "porcelain_doll",
        "regulator", "rolled_strip_base", "sim_card_set", "switch", "tape", "terminalblock",
        "toothbrush", "toy", "toy_brick", "transistor1", "u_block", "usb", "usb_adaptor", "vcpill",
        "wooden_beads", "woodstick", "zipper",
    ),
}
SUPPORTED_DATASETS = tuple(DATASET_CLASSES)


def generate_class_info(dataset_name):
    if dataset_name not in DATASET_CLASSES:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    obj_list = list(DATASET_CLASSES[dataset_name])
    return obj_list, {name: index for index, name in enumerate(obj_list)}


class Dataset(data.Dataset):
    def __init__(
        self,
        root,
        transform,
        target_transform,
        dataset_name,
        mode="test",
        is_train=False,
    ):
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        self.mode = mode
        self.is_train = is_train
        self.obj_list, self.class_name_map_class_id = generate_class_info(dataset_name)
        self.data_all = []
        metadata = os.path.join(self.root, "meta.json")
        if not os.path.isfile(metadata):
            raise FileNotFoundError(f"Missing {metadata}. Run python generate_dataset_json/{dataset_name}.py first.")
        with open(metadata, encoding="utf-8") as file:
            self.meta_info = json.load(file)
        if mode not in self.meta_info:
            raise ValueError(f"Dataset metadata has no '{mode}' split")
        self.mode_info = self.meta_info[mode]

        self.cls_names = list(self.mode_info.keys())
        for cls_name in self.cls_names:
            self.data_all.extend(self.mode_info[cls_name])
        self.length = len(self.data_all)

        unknown_classes = set(self.cls_names) - set(self.class_name_map_class_id)
        if unknown_classes:
            raise ValueError(
                f"Metadata contains unsupported classes for {dataset_name}: "
                f"{sorted(unknown_classes)}"
            )

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        data = self.data_all[index]
        img_path, cls_name, anomaly = data['img_path'], data['cls_name'], data['anomaly']
        mask_path = data.get('mask_path') or ''
        with Image.open(os.path.join(self.root, img_path)) as source:
            img = source.copy()
        has_pixel_target = True
        if anomaly == 0:
            img_mask = Image.fromarray(np.zeros((img.height, img.width), dtype=np.uint8))
        else:
            absolute_mask_path = os.path.join(self.root, mask_path)
            if not self.is_train and (not mask_path or os.path.isdir(absolute_mask_path)):
                has_pixel_target = False
                img_mask = Image.fromarray(np.zeros((img.height, img.width), dtype=np.uint8))
            else:
                if os.path.splitext(absolute_mask_path)[1].lower() in (".tif", ".tiff"):
                    with tifffile.TiffFile(absolute_mask_path) as tif:
                        series = tif.series[0]
                        axes = series.axes
                        try:
                            values = series.asarray()
                        except (ValueError, NotImplementedError) as error:
                            if "imagecodecs" not in str(error):
                                raise
                            with Image.open(absolute_mask_path) as source:
                                values = np.asarray(source.convert("L"))
                            axes = "YX"
                    if self.is_train and not np.isfinite(values).all():
                        raise ValueError(f"Source mask has non-finite values: {mask_path}")
                    if "S" in axes and values.shape[axes.index("S")] == 4:
                        values = np.take(values, [0, 1, 2], axis=axes.index("S"))
                    channels = tuple(i for i, name in enumerate(axes) if name not in "YX")
                    img_mask_array = np.any(values > 0, axis=channels)
                else:
                    with Image.open(absolute_mask_path) as source:
                        img_mask_array = np.array(source.convert("L")) > 0
                if self.is_train and not img_mask_array.any():
                    raise ValueError(f"Source anomaly has an empty mask: {mask_path}")
                img_mask = Image.fromarray(img_mask_array.astype(np.uint8) * 255)

        img = self.transform(img) if self.transform is not None else img
        if self.target_transform is not None:
            img_mask = self.target_transform(img_mask)
        img_mask = [] if img_mask is None else img_mask
        sample = {
            "img": img,
            "img_mask": img_mask,
            "has_pixel_target": has_pixel_target,
            "cls_name": cls_name,
            "anomaly": anomaly,
            "img_path": os.path.join(self.root, img_path),
            "cls_id": self.class_name_map_class_id[cls_name],
        }
        if "sample_id" in data:
            sample["sample_id"] = data["sample_id"]
        if "view_id" in data:
            sample["view_id"] = data["view_id"]
        return sample
