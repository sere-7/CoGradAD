"""Train CoGradAD with Decoupled Gradient Consensus Optimization (DGCO)."""

import argparse
import math

from cogradad.detector import PATCH_SCALES, validate_patch_scales
from cogradad.dgco import DGCO_EMA_BETA, DGCO_RHO
from cogradad.model_load import BACKBONE_TYPES, default_model_path
from cogradad.training import RANK_WEIGHT, WEIGHT_DECAY, train_source as train
from dataset import SUPPORTED_DATASETS
from generate_dataset_json.dataset_paths import dataset_path
from utils.loss import DEFAULT_LSE_TAU


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_path", help="Override the dataset directory from DATA_ROOT or config.ini")
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS)
    parser.add_argument("--source_split", default="test")
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--save_path", required=True)

    parser.add_argument("--max_steps", type=int, default=200, help="Fixed number of optimizer updates")
    parser.add_argument("--batch_size", type=int, default=1, help="Maximum images per frozen-backbone forward")
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=WEIGHT_DECAY, help="Base AdamW weight decay")
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--seed", type=int, default=227)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--num_workers", type=int, default=4)

    parser.add_argument(
        "--backbone_type", choices=BACKBONE_TYPES, default="clip",
        help="Frozen visual backbone family: clip, dinov2, or dinov2_registers",
    )
    parser.add_argument(
        "--model_path", default=None,
        help="Local CLIP weights file or DINOv2 directory (defaults to the selected model under weights/)",
    )
    parser.add_argument("--extract_layers", nargs="+", type=int, default=[6, 12, 18, 24])

    parser.add_argument(
        "--patch_scales", nargs="+", type=int, default=list(PATCH_SCALES),
        help="Gaussian window widths in patches (distinct positive odd integers)",
    )
    parser.add_argument(
        "--lse_tau", type=float,
        help="LogSumExp temperature for image scores (default: 1 for VisA, 2 otherwise)",
    )
    parser.add_argument("--rank_weight", type=float, default=RANK_WEIGHT, help="Hard patch ranking loss weight")
    parser.add_argument("--dgco_rho", type=float, default=DGCO_RHO, help="DGCO consensus exponent")
    parser.add_argument("--dgco_ema_beta", type=float, default=DGCO_EMA_BETA, help="Gradient EMA decay in [0, 1)")

    args = parser.parse_args(argv)
    if args.lse_tau is None:
        args.lse_tau = 1.0 if args.dataset == "visa" else DEFAULT_LSE_TAU
    try:
        validate_patch_scales(args.patch_scales)
    except ValueError as error:
        parser.error(str(error))
    for name in ("learning_rate", "lse_tau", "dgco_rho"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"{name.upper()} must be finite and positive")
    for name in ("weight_decay", "rank_weight"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"{name.upper()} must be finite and nonnegative")
    if not 0 <= args.dgco_ema_beta < 1:
        parser.error("DGCO_EMA_BETA must be in [0, 1)")
    args.data_path = str(dataset_path(args.dataset, args.data_path))
    if not args.model_path:
        args.model_path = default_model_path(args.backbone_type)
    if min(args.image_size, args.max_steps, args.batch_size) <= 0:
        parser.error("Image size, max_steps and batch size must be positive")
    if min(args.gpu, args.num_workers, args.seed) < 0 or args.seed >= 2**32:
        parser.error("Invalid GPU, worker count or seed")
    return args


if __name__ == "__main__":
    try:
        train(parse_args())
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from None
