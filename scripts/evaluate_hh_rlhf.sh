#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

: "${OPENAI_API_KEY:?Set OPENAI_API_KEY before submitting GPT-5.2 evaluation.}"
MODEL_PATH="${1:-outputs/ultra-dpo-hh-rlhf/seed-42}"
REFERENCE_PATH="${2:-models/Qwen2.5-7B-hh-rlhf-sft}"
OUTPUT_DIR="${3:-outputs/hh_rlhf_eval}"
DATASET_PATH="${DATASET_PATH:-data/hh-rlhf}"

python generate.py \
  --model_path "$MODEL_PATH" \
  --reference_path "$REFERENCE_PATH" \
  --dataset_path "$DATASET_PATH" \
  --output_dir "$OUTPUT_DIR" \
  --eval_size 1000 \
  --seed 42
python evaluate.py prepare \
  --completions "$OUTPUT_DIR/completions.jsonl" \
  --output_dir "$OUTPUT_DIR/gpt52" \
  --seed 42
python evaluate.py submit --output_dir "$OUTPUT_DIR/gpt52"
printf 'Batch submitted. Retrieve later with:\npython evaluate.py retrieve --output_dir %q\n' "$OUTPUT_DIR/gpt52"
