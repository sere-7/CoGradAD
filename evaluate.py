"""Evaluate CoGradAD with Self-Affinity Logit Propagation (SALP)."""

import argparse
import math
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from tabulate import tabulate
from torchvision.transforms import GaussianBlur
from tqdm import tqdm

from cogradad.salp import SALP_KAPPA, apply_salp
from cogradad.checkpoint import load_checkpoint, make_detector
from cogradad.model_load import load_visual, require_local_weights
from dataset import SUPPORTED_DATASETS, Dataset
from generate_dataset_json.dataset_paths import dataset_path
from utils import get_transform
from utils.logger import get_logger
from utils.loss import lse_image_score_pool, upsample_patch_logits
from utils.metrics import image_level_metrics, pixel_level_metric_bundle, pixel_level_metrics
from utils.runtime import select_device, set_random_seed

METRIC_HEADERS = (
    "object", "img_auroc", "img_ap", "img_f1max",
    "pix_auroc", "pix_ap", "pix_f1max", "pix_pro",
)


def _metric_row(category, record, compute_pro):
    results = {category: record}
    image_metrics = tuple(
        image_level_metrics(results, category, metric)
        for metric in ("image-auroc", "image-ap", "image-f1max")
    )
    pixel_metrics = (None, None, None)
    pro = None
    if record["imgs_masks"]:
        for key in ("imgs_masks", "anomaly_maps"):
            record[key] = torch.cat(record[key]).numpy()
        pixel_metrics = pixel_level_metric_bundle(results, category)
        if compute_pro and np.isfinite(pixel_metrics[0]):
            pro = pixel_level_metrics(results, category, "pixel-pro", compute_pro=True)
    values = (*image_metrics, *pixel_metrics, pro)
    return [category, *(float(v) if v is not None and np.isfinite(v) else None for v in values)]


def _log_results(logger, dataset, rows, salp_kappa):
    display = [
        [row[0], *("-" if value is None else f"{100 * value:.1f}" for value in row[1:])]
        for row in rows
    ]
    table = tabulate(
        display, headers=METRIC_HEADERS, tablefmt="pipe", disable_numparse=True,
        colalign=("left",) + ("right",) * (len(METRIC_HEADERS) - 1),
    )
    logger.info("\nTest %s (%%)  SALP_KAPPA=%s\n%s", dataset, salp_kappa, table)


def evaluate(args):
    checkpoint = load_checkpoint(args.checkpoint_path)
    config = checkpoint["config"]
    lse_tau = config["lse_tau"]
    backbone_type = str(config.get("backbone_type", "clip")).lower()
    model_path = require_local_weights(args.model_path or config["model_path"], backbone_type)
    metadata = Path(args.data_path) / "meta.json"
    if not metadata.is_file():
        raise FileNotFoundError(f"Missing {metadata}. Run generate_dataset_json/{args.dataset}.py first.")
    device = select_device(args.gpu)
    set_random_seed(config["seed"])
    output = Path(args.save_path)
    backbone = load_visual(model_path, device, backbone_type=backbone_type)
    backbone_dtype = str(backbone.dtype).removeprefix("torch.")
    detector = make_detector(backbone, config, device, checkpoint).eval().requires_grad_(False)
    image_size, layers = config["image_size"], config["extract_layers"]
    args.image_size = image_size
    args.backbone_type = backbone_type
    preprocess, mask_transform = get_transform(args)
    dataset = Dataset(args.data_path, preprocess, mask_transform, args.dataset, mode="test")
    categories = list(args.categories or dataset.obj_list)
    if len(categories) != len(set(categories)):
        raise ValueError("Evaluation categories must be unique")
    missing = set(categories).difference(dataset.obj_list)
    if missing:
        raise ValueError(f"Unknown evaluation categories: {sorted(missing)}")
    indices_by_category = {category: [] for category in categories}
    pixel_categories = set()
    for index, item in enumerate(dataset.data_all):
        category = item["cls_name"]
        if category in indices_by_category:
            indices_by_category[category].append(index)
            if item["anomaly"] == 1 and item.get("mask_path"):
                pixel_categories.add(category)
    indices = [index for group in indices_by_category.values() for index in group]
    dataset = torch.utils.data.Subset(dataset, indices)
    if not len(dataset):
        raise ValueError("No samples found for the requested evaluation dataset/categories")

    logger = get_logger(output, config, checkpoint_path=args.checkpoint_path)
    same_dataset = args.dataset == config["source_dataset"]
    if same_dataset:
        logger.warning(
            "[WARNING] Training and evaluation both use '%s'. "
            "Exclude this result from cross-dataset comparisons.",
            args.dataset,
        )
    empty = [name for name, group in indices_by_category.items() if not group]
    if empty:
        logger.warning("Excluded %s categories with no samples: %s", args.dataset, ", ".join(empty))
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    rows = []
    num_pixel_samples = 0
    blur = GaussianBlur(kernel_size=9, sigma=4.0)
    with torch.inference_mode():
        progress = tqdm(loader, desc=f"Test {args.dataset}", dynamic_ncols=True, leave=False)
        for category, batches in groupby(progress, key=lambda items: items["cls_name"][0]):
            record = {"gt_sp": [], "pr_sp": [], "imgs_masks": [], "anomaly_maps": []}
            for items in batches:
                images = items["img"].to(device, non_blocking=True)
                features = backbone.encode_image(images, layers)
                logits = apply_salp(detector(features), features, kappa=args.salp_kappa)
                if not torch.isfinite(logits).all():
                    raise ValueError("Detector produced non-finite logits")
                image_scores = lse_image_score_pool(logits, tau=lse_tau) + detector.image_bias
                record["gt_sp"].extend(items["anomaly"].tolist())
                record["pr_sp"].extend(image_scores.cpu().tolist())
                if category in pixel_categories and items["has_pixel_target"][0]:
                    maps = upsample_patch_logits(logits, (image_size, image_size))
                    maps = blur(maps)
                    record["imgs_masks"].append(items["img_mask"] > 0.5)
                    record["anomaly_maps"].append(maps.cpu())
            num_pixel_samples += len(record["imgs_masks"])
            rows.append(_metric_row(category, record, args.compute_pro))

    means = []
    for column in range(1, len(METRIC_HEADERS)):
        values = [row[column] for row in rows if row[column] is not None]
        means.append(float(np.mean(values)) if values else None)
    rows.append(["mean", *means])
    _log_results(logger, args.dataset, rows, args.salp_kappa)
    report = {
        "checkpoint_path": str(Path(args.checkpoint_path).resolve()),
        "source_dataset": config["source_dataset"],
        "target_dataset": args.dataset,
        "target_domain_fit_or_selection": same_dataset,
        "metric_scale": "fraction_0_1",
        "mean_aggregation": "category_macro_mean_excluding_unavailable_metrics",
        "f1_reporting": "maximum F1 over evaluation thresholds; not a deployment threshold",
        "config": config,
        "evaluation": {
            "data_path": str(Path(args.data_path).resolve()),
            "model_path": str(model_path),
            "backbone_dtype": backbone_dtype,
            "categories": categories,
            "salp_kappa": args.salp_kappa,
            "compute_pro": args.compute_pro,
            "num_samples": len(dataset),
            "num_pixel_samples": num_pixel_samples,
        },
        "results": [dict(zip(METRIC_HEADERS, row)) for row in rows],
    }
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--data_path", help="Override the dataset directory from DATA_ROOT or config.ini")
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--save_path", help="Log directory (default: checkpoint directory)")
    parser.add_argument("--model_path", help="New local file or directory for the same pretrained backbone")
    parser.add_argument("--salp_kappa", type=float, default=SALP_KAPPA, help="SALP affinity scale")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--compute_pro", action="store_true")
    parser.add_argument("--categories", nargs="+")
    args = parser.parse_args(argv)
    if not math.isfinite(args.salp_kappa) or args.salp_kappa <= 0:
        parser.error("SALP_KAPPA must be finite and positive")
    args.save_path = args.save_path or str(Path(args.checkpoint_path).parent)
    args.data_path = str(dataset_path(args.dataset, args.data_path))
    if min(args.gpu, args.num_workers) < 0:
        parser.error("GPU index and worker count must be nonnegative")
    return args


if __name__ == "__main__":
    try:
        evaluate(parse_args())
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from None
