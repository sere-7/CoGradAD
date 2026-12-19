#!/usr/bin/env bash
set -euo pipefail

DATASET="realiad"
CHECKPOINT_PATH=""  # Path to the source-trained final.pth.
DATA_PATH=""  # Leave empty to use config.ini.
RESULT_ROOT=""  # Leave empty to append to log.txt beside final.pth.
CATEGORIES=""  # Leave empty for all categories, or use space-separated IDs.

GPU=0
NUM_WORKERS=4
COMPUTE_PRO=0

MODEL_PATH=""  # Leave empty to use the backbone saved in the checkpoint.
SALP_KAPPA=15.0  # SALP affinity scale for this evaluation.

SCRIPT_DIR="$(cd -- "$(dirname -- "$BASH_SOURCE")" && pwd)"
source "$SCRIPT_DIR/scripts/run_evaluation.sh"
