#!/usr/bin/env bash
# Run the standalone evaluation configured in test_realiad.sh.
cd "$SCRIPT_DIR"

if [[ ! -f "$CHECKPOINT_PATH" ]]; then
    echo "Set CHECKPOINT_PATH at the top of $0 to an existing final.pth." >&2
    exit 1
fi

set -- --dataset "$DATASET" --checkpoint_path "$CHECKPOINT_PATH" \
    --salp_kappa "$SALP_KAPPA" --gpu "$GPU" --num_workers "$NUM_WORKERS"
if [[ -n "$MODEL_PATH" ]]; then
    set -- "$@" --model_path "$MODEL_PATH"
fi
if [[ -n "$DATA_PATH" ]]; then
    set -- "$@" --data_path "$DATA_PATH"
fi
if [[ -n "$RESULT_ROOT" ]]; then
    set -- "$@" --save_path "$RESULT_ROOT"
fi
case "$COMPUTE_PRO" in
    0) ;;
    1) set -- "$@" --compute_pro ;;
    *) echo "COMPUTE_PRO must be 0 or 1." >&2; exit 1 ;;
esac
if [[ -n "$CATEGORIES" ]]; then
    # Split only the space-separated category IDs, without expanding wildcards.
    set -f
    set -- "$@" --categories $CATEGORIES
fi
exec python evaluate.py "$@"
