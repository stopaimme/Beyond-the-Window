#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
MODEL="${MODEL:-vbench-ttt-step200}"
SAMPLES="${SAMPLES:-$ROOT/videos/$MODEL}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/evaluation_results/$MODEL}"
ARGS=(--samples "$SAMPLES" --output_path "$OUTPUT_DIR" --model_name "$MODEL"
      --vbench_dir "${VBENCH_DIR:-$ROOT/../VBench}" --num_gpus "${NPROC_PER_NODE:-4}"
      --filter_gpus "${FILTER_GPUS:-1}" --flickering_selection "${FLICKERING_SELECTION:-first_five}")
if [[ -n "${EXPECT_PROMPT_MODE:-}" ]]; then
    ARGS+=(--expect_prompt_mode "$EXPECT_PROMPT_MODE")
fi
if [[ -n "${RAFT_MODEL:-}" ]]; then
    ARGS+=(--raft_model "$RAFT_MODEL")
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    ARGS+=(--dry_run)
fi
exec "${PYTHON:-python}" -u scripts/evaluate_vbench.py "${ARGS[@]}" "$@"
