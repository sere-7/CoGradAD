#!/usr/bin/env bash
set -euo pipefail

# Training on MVTec AD
MAX_STEPS=200
BATCH_SIZE=1
LEARNING_RATE=0.001
WEIGHT_DECAY=5.0
IMAGE_SIZE=518
SEED=227

# Run settings
GPU=0
NUM_WORKERS=4
RUN_TRAIN=1
RUN_TEST=1
TEST_DATASETS="visa btad mpdd DAGM DTD"  # Evaluation only: mvtec, visa, btad, mpdd, DAGM, DTD, mvtec2, realiad.
RUN_TIMESTAMP=""  # Set the timestamp of an existing run when RUN_TRAIN=0.
COMPUTE_PRO=0

# Backbone
BACKBONE_TYPE="clip"  # clip, dinov2, or dinov2_registers
MODEL_PATH=""  # Leave empty to use the selected model under weights/.
EXTRACT_LAYERS="6 12 18 24"  # Space-separated layer numbers in increasing order.

# CoGradAD
PATCH_SCALES="1 3 5"  # Gaussian window widths in patches. Use distinct positive odd integers.
LSE_TAU=2.0  # LogSumExp temperature for image scores.
RANK_WEIGHT=0.1
DGCO_RHO=0.3
DGCO_EMA_BETA=0.5
SALP_KAPPA=15.0  # Evaluation only. Can be changed without retraining.

SCRIPT_DIR="$(cd -- "$(dirname -- "$BASH_SOURCE")" && pwd)"
source "$SCRIPT_DIR/scripts/run_pipeline.sh" mvtec
