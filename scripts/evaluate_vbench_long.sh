#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
MODEL="${MODEL:-vbench-long-model-30s}"
ARGS=(--samples "${SAMPLES:?Set SAMPLES to the generation root or its videos directory}"
      --output_path "${OUTPUT_DIR:-$ROOT/evaluation_results/vbench-long/$MODEL}"
      --model_name "$MODEL" --vbench_dir "${VBENCH_DIR:-$ROOT/../VBench}"
      --num_gpus "${NPROC_PER_NODE:-4}" --max_seconds "${MAX_SECONDS:-30}"
      --prepare_workers "${PREPARE_WORKERS:-4}" --input_encoding "${INPUT_ENCODING:-rgb_lossless}"
      --split_workers "${SPLIT_WORKERS:-4}" --split_backend "${SPLIT_BACKEND:-auto}")
if [[ -n "${EXPECT_PROMPT_MODE:-}" ]]; then ARGS+=(--expect_prompt_mode "$EXPECT_PROMPT_MODE"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then ARGS+=(--dry_run); fi
exec "${PYTHON:-python}" -u scripts/evaluate_vbench_long.py "${ARGS[@]}" "$@"
