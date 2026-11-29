#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL_PATH="${1:-models/Qwen2.5-7B-hh-rlhf-sft}"
DATASET_PATH="${DATASET_PATH:-data/hh-rlhf}"
SEED="${SEED:-42}"
OUTPUT_DIR="${2:-outputs/ultra-dpo-hh-rlhf/seed-${SEED}}"

accelerate launch \
  --config_file configs/deepspeed_zero2.yaml \
  --num_processes "${NUM_PROCESSES:-2}" \
  ultra_dpo.py \
  --model_path "$MODEL_PATH" \
  --dataset_path "$DATASET_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --lr 5e-8 \
  --beta1 0.05 \
  --beta2 0.005 \
  --lambda 0.03 \
  --k_shot 2 \
  --per_device_train_batch_size "${PER_DEVICE_BATCH_SIZE:-32}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS:-2}" \
  --num_train_epochs 1 \
  --max_length 512 \
  --seed "$SEED"
