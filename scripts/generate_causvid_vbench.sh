#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
ARGS=(--causvid_dir "${CAUSVID_DIR:-$ROOT/../CausVid}"
      --assets_root "${ASSETS_ROOT:-$ROOT}"
      --prompts_dir "${PROMPTS_DIR:-$ROOT/../VBench/prompts}"
      --output_folder "${OUTPUT_DIR:-$ROOT/videos/vbench-causvid-ar-extended}"
      --prompt_mode "${PROMPT_MODE:-extended}" --num_gpus "${NPROC_PER_NODE:-8}"
      --num_output_frames "${NUM_OUTPUT_FRAMES:-21}" --fps "${FPS:-16}"
      --seed "${SEED:-42}" --flickering_samples "${FLICKERING_SAMPLES:-25}")
if [[ -n "${CONFIG:-}" ]]; then ARGS+=(--config_path "$CONFIG"); fi
if [[ -n "${CHECKPOINT:-}" ]]; then ARGS+=(--checkpoint_path "$CHECKPOINT"); fi
if [[ -n "${LORA_CKPT:-}" ]]; then
    echo 'CausVid AR requires a full generator checkpoint, not LORA_CKPT.' >&2
    exit 1
fi
if [[ -n "${EXTENDED_PROMPTS:-}" ]]; then ARGS+=(--extended_prompt_path "$EXTENDED_PROMPTS"); fi
if [[ -n "${ORIGINAL_PROMPTS:-}" ]]; then ARGS+=(--original_prompt_path "$ORIGINAL_PROMPTS"); fi
if [[ -n "${REFERENCE_MANIFEST:-}" ]]; then ARGS+=(--reference_manifest "$REFERENCE_MANIFEST"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then ARGS+=(--dry_run); fi
exec "${PYTHON:-python}" -u scripts/generate_causvid_vbench.py "${ARGS[@]}" "$@"
