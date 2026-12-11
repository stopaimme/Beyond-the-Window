#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
: "${CONFIG:?Set CONFIG to the matching inference YAML}"
: "${CHECKPOINT:?Set CHECKPOINT to the trained model.pt}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a separate benchmark output directory}"
ARGS=(--config_path "$CONFIG" --checkpoint_path "$CHECKPOINT" --output_folder "$OUTPUT_DIR"
      --prompts_dir "${PROMPTS_DIR:-$ROOT/../VBench/prompts}" --num_gpus "${NPROC_PER_NODE:-4}"
      --num_output_frames "${NUM_OUTPUT_FRAMES:-21}" --fps "${FPS:-16}" --seed "${SEED:-42}"
      --prompt_mode "${PROMPT_MODE:-raw}" --flickering_samples "${FLICKERING_SAMPLES:-25}")
if [[ -n "${EXTENDED_PROMPTS:-}" ]]; then
    ARGS+=(--extended_prompt_path "$EXTENDED_PROMPTS")
fi
if [[ -n "${ORIGINAL_PROMPTS:-}" ]]; then
    ARGS+=(--original_prompt_path "$ORIGINAL_PROMPTS")
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    ARGS+=(--dry_run)
fi
exec "${PYTHON:-python}" -u inference/stream_long/inference_vbench.py "${ARGS[@]}" "$@"
