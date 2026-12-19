#!/usr/bin/env bash
# Edit the settings at the top of run_mvtec.sh or run_visa.sh.
cd "$SCRIPT_DIR"
# Split layer numbers, window sizes and dataset IDs without expanding wildcards.
set -f
for flag in "$RUN_TRAIN" "$RUN_TEST" "$COMPUTE_PRO"; do
    if [[ "$flag" != 0 && "$flag" != 1 ]]; then
        echo "Pipeline switches must be 0 or 1." >&2
        exit 1
    fi
done
case "${1:-}" in
    mvtec|visa) readonly source_dataset="$1" ;;
    *) echo "Use run_mvtec.sh or run_visa.sh." >&2; exit 1 ;;
esac
if [[ "$RUN_TRAIN" == 1 ]]; then
    previous=0
    for layer in $EXTRACT_LAYERS; do
        if [[ ! "$layer" =~ ^[1-9][0-9]*$ ]] || (( layer <= previous )); then
            echo "EXTRACT_LAYERS must contain increasing positive integers, e.g. 6 12 18 24." >&2
            exit 1
        fi
        previous="$layer"
    done
    if [[ "$previous" == 0 ]]; then
        echo "Set EXTRACT_LAYERS to at least one feature layer." >&2
        exit 1
    fi
fi
if [[ "$RUN_TEST" == 1 ]]; then
    seen=" "
    for target in $TEST_DATASETS; do
        case "$target" in
            mvtec|visa|btad|mpdd|DAGM|DTD|mvtec2|realiad) ;;
            *) echo "Unknown dataset in TEST_DATASETS: $target" >&2; exit 1 ;;
        esac
        if [[ "$seen" == *" $target "* ]]; then
            echo "Duplicate dataset in TEST_DATASETS: $target" >&2
            exit 1
        fi
        seen+="$target "
    done
    if [[ "$seen" == " " ]]; then
        echo "Set TEST_DATASETS to at least one dataset or set RUN_TEST=0." >&2
        exit 1
    fi
fi
if [[ -z "$RUN_TIMESTAMP" ]]; then
    if [[ "$RUN_TRAIN" == 1 ]]; then
        RUN_TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
    else
        echo "Set RUN_TIMESTAMP to evaluate an existing run." >&2
        exit 1
    fi
fi
if [[ ! "$RUN_TIMESTAMP" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]]; then
    echo "Invalid RUN_TIMESTAMP." >&2
    exit 1
fi
printf -v RUN_DIR './runs/%s_%s' "$source_dataset" "$RUN_TIMESTAMP"
FINAL_CHECKPOINT="$RUN_DIR/final.pth"

set --
if [[ -n "$MODEL_PATH" ]]; then
    set -- --model_path "$MODEL_PATH"
fi

if [[ "$RUN_TRAIN" == 1 ]]; then
    python train.py \
        --dataset "$source_dataset" --save_path "$RUN_DIR" \
        --max_steps "$MAX_STEPS" --batch_size "$BATCH_SIZE" --learning_rate "$LEARNING_RATE" \
        --weight_decay "$WEIGHT_DECAY" --image_size "$IMAGE_SIZE" --seed "$SEED" \
        --gpu "$GPU" --num_workers "$NUM_WORKERS" \
        --backbone_type "$BACKBONE_TYPE" --extract_layers $EXTRACT_LAYERS \
        --patch_scales $PATCH_SCALES --lse_tau "$LSE_TAU" --rank_weight "$RANK_WEIGHT" \
        --dgco_rho "$DGCO_RHO" --dgco_ema_beta "$DGCO_EMA_BETA" "$@"
fi

if [[ "$RUN_TEST" == 1 ]]; then
    if [[ ! -f "$FINAL_CHECKPOINT" ]]; then
        echo "Missing completed detector: $FINAL_CHECKPOINT" >&2
        exit 1
    fi
    if [[ "$COMPUTE_PRO" == 1 ]]; then
        set -- "$@" --compute_pro
    fi
    for target in $TEST_DATASETS; do
        python evaluate.py \
            --checkpoint_path "$FINAL_CHECKPOINT" --dataset "$target" --salp_kappa "$SALP_KAPPA" \
            --gpu "$GPU" --num_workers "$NUM_WORKERS" "$@"
    done
fi
