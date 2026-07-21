#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY=${PY:-python}
EPOCHS=${EPOCHS:-150}
SEEDS=${SEEDS:-"42 1 2 3 4"}
WORKERS=${WORKERS:-0}
OUT=${OUT:-paper_results}
COMMON=(--model_type ShuttleNet --encode_length 4 --max_ball_round 35
  --shot_dim 32 --area_dim 32 --player_dim 32 --encode_dim 32
  --epochs "$EPOCHS" --num_workers "$WORKERS")
mkdir -p "$OUT/models" "$OUT/eval" "$OUT/grad" "$OUT/logs"

train_eval () {
  local label=$1 seed=$2
  shift 2
  local model="$OUT/models/${label}_s${seed}/"
  local eval_json="$OUT/eval/${label}_s${seed}.json"
  if [[ ! -f "${model}1/config" ]]; then
    "$PY" train.py --output_folder_name "$model" --experiment_label "$label" \
      --seed_value "$seed" "${COMMON[@]}" "$@" 2>&1 | tee "$OUT/logs/${label}_s${seed}.train.log"
  fi
  "$PY" eval_teacher_forced.py "$model" --grid-x 8 --grid-y 6 --decode expected \
    --num-workers "$WORKERS" --output-json "$eval_json" \
    2>&1 | tee "$OUT/logs/${label}_s${seed}.eval.log"
  if [[ "$seed" == "42" ]]; then
    # Non-fatal: a diagnostics failure for one label must not abort the whole sweep.
    "$PY" gradient_diagnostics.py "$model" --batches 5 --num-workers "$WORKERS" \
      --output-json "$OUT/grad/${label}_s${seed}.json" \
      2>&1 | tee "$OUT/logs/${label}_s${seed}.grad.log" \
      || echo "WARN: gradient_diagnostics failed for ${label}_s${seed}; continuing" >&2
  fi
}

stage=${1:-main}
case "$stage" in
  main)
    for seed in $SEEDS; do
      train_eval gaussian "$seed" --area_head gaussian --area_loss_weight 1
      train_eval mdn3 "$seed" --area_head mdn --mdn_k 3 --area_loss_weight 1
      train_eval grid "$seed" --area_head gridoff --grid_x 8 --grid_y 6 --area_loss_weight 1
      train_eval full "$seed" --area_head gridoff --grid_x 8 --grid_y 6 \
        --area_loss_weight 1 --couple_shot 1 --use_pos 1
    done
    ;;
  causal)
    seed=${CAUSAL_SEED:-42}
    for weight in 0.25 0.5 2; do
      tag=${weight/./p}
      train_eval "gaussian_w${tag}" "$seed" --area_head gaussian --area_loss_weight "$weight"
      train_eval "grid_w${tag}" "$seed" --area_head gridoff --grid_x 8 --grid_y 6 \
        --area_loss_weight "$weight"
    done
    train_eval gaussian_detach "$seed" --area_head gaussian --detach_area_trunk 1
    train_eval grid_detach "$seed" --area_head gridoff --grid_x 8 --grid_y 6 --detach_area_trunk 1
    ;;
  full_clean)
    for seed in $SEEDS; do
      train_eval full_clean "$seed" --area_head gridoff --grid_x 8 --grid_y 6 \
        --area_loss_weight 1 --couple_shot 1 --use_pos 1
    done
    ;;
  architecture)
    for seed in $SEEDS; do
      train_eval interaction_gaussian "$seed" --model_type InteractionShuttleNet \
        --area_head gaussian --use_pos 1 --area_loss_weight 0.5
      train_eval interaction_mdn3 "$seed" --model_type InteractionShuttleNet \
        --area_head mdn --mdn_k 3 --use_pos 1 --area_loss_weight 0.5
      train_eval interaction_grid "$seed" --model_type InteractionShuttleNet \
        --area_head gridoff --grid_x 8 --grid_y 6 --use_pos 1 --area_loss_weight 1
    done
    ;;
  generic)
    for seed in $SEEDS; do
      # Experiment B: same-scale generic-module control. Identical wiring, inputs,
      # heads and loss weights as the InteractionShuttleNet (architecture) stage, but
      # the alternating role-interaction unit is swapped for a plain causal GRU.
      train_eval generic_gaussian "$seed" --model_type GenericShuttleNet \
        --area_head gaussian --use_pos 1 --area_loss_weight 0.5
      train_eval generic_mdn3 "$seed" --model_type GenericShuttleNet \
        --area_head mdn --mdn_k 3 --use_pos 1 --area_loss_weight 0.5
      train_eval generic_grid "$seed" --model_type GenericShuttleNet \
        --area_head gridoff --grid_x 8 --grid_y 6 --use_pos 1 --area_loss_weight 1
    done
    ;;
  architecture_controls)
    for seed in $SEEDS; do
      # Same inputs, heads, and loss weights as InteractionShuttleNet, but with
      # the unmodified ShuttleNet backbone. These controls isolate architecture.
      train_eval shuttle_pos_gaussian "$seed" --model_type ShuttleNet \
        --area_head gaussian --use_pos 1 --area_loss_weight 0.5
      train_eval shuttle_pos_mdn3 "$seed" --model_type ShuttleNet \
        --area_head mdn --mdn_k 3 --use_pos 1 --area_loss_weight 0.5
      train_eval shuttle_pos_grid "$seed" --model_type ShuttleNet \
        --area_head gridoff --grid_x 8 --grid_y 6 --use_pos 1 --area_loss_weight 1
      # Role-memory ablation: alternating interaction is retained, while court
      # positions and geometry are removed.
      train_eval interaction_role_grid "$seed" --model_type InteractionShuttleNet \
        --area_head gridoff --grid_x 8 --grid_y 6 --use_pos 0 --area_loss_weight 1
    done
    ;;
  sensitivity)
    seed=${SENSITIVITY_SEED:-42}
    train_eval mdn5 "$seed" --area_head mdn --mdn_k 5 --area_loss_weight 1
    train_eval mdn10 "$seed" --area_head mdn --mdn_k 10 --area_loss_weight 1
    train_eval grid12x8 "$seed" --area_head gridoff --grid_x 12 --grid_y 8 --area_loss_weight 1
    train_eval grid16x10 "$seed" --area_head gridoff --grid_x 16 --grid_y 10 --area_loss_weight 1
    train_eval grid24x16 "$seed" --area_head gridoff --grid_x 24 --grid_y 16 --area_loss_weight 1
    ;;
  causal_multiseed)
    for seed in $SEEDS; do
      train_eval gaussian_w0p5 "$seed" --area_head gaussian --area_loss_weight 0.5
      train_eval grid_w2 "$seed" --area_head gridoff --grid_x 8 --grid_y 6 --area_loss_weight 2
      train_eval gaussian_detach "$seed" --area_head gaussian --detach_area_trunk 1
      train_eval grid_detach "$seed" --area_head gridoff --grid_x 8 --grid_y 6 --detach_area_trunk 1
    done
    ;;
  collect)
    "$PY" collect_paper_results.py "$OUT"/eval/*.json \
      --pairs gaussian:mdn3 gaussian:grid grid:full gaussian:full \
        shuttle_pos_gaussian:interaction_gaussian \
        shuttle_pos_mdn3:interaction_mdn3 \
        shuttle_pos_grid:interaction_grid \
        grid:interaction_role_grid \
      --output-json "$OUT/summary.json" \
      > "$OUT/summary.txt"
    ;;
  *)
    echo "usage: $0 main|causal|causal_multiseed|full_clean|sensitivity|architecture|generic|architecture_controls|collect" >&2
    exit 2
    ;;
esac
