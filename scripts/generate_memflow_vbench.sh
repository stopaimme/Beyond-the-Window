#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a separate MemFlow benchmark output directory}"
ARGS=(--method memflow --repo_dir "${MEMFLOW_DIR:-$ROOT/../MemFlow}"
      --assets_root "${ASSETS_ROOT:-$ROOT}"
      --prompts_dir "${PROMPTS_DIR:-$ROOT/../VBench/prompts}" --output_folder "$OUTPUT_DIR"
      --prompt_mode "${PROMPT_MODE:-extended}" --num_gpus "${NPROC_PER_NODE:-8}"
      --num_output_frames "${NUM_OUTPUT_FRAMES:-120}" --fps "${FPS:-16}" --seed "${SEED:-42}"
      --flickering_samples "${FLICKERING_SAMPLES:-5}")
if [[ -n "${CONFIG:-}" ]]; then ARGS+=(--config_path "$CONFIG"); fi
if [[ -n "${CHECKPOINT:-}" ]]; then ARGS+=(--checkpoint_path "$CHECKPOINT"); fi
if [[ -n "${LORA_CKPT:-}" ]]; then ARGS+=(--lora_ckpt "$LORA_CKPT"); fi
if [[ -n "${EXTENDED_PROMPTS:-}" ]]; then ARGS+=(--extended_prompt_path "$EXTENDED_PROMPTS"); fi
if [[ -n "${ORIGINAL_PROMPTS:-}" ]]; then ARGS+=(--original_prompt_path "$ORIGINAL_PROMPTS"); fi
if [[ -n "${REFERENCE_MANIFEST:-}" ]]; then ARGS+=(--reference_manifest "$REFERENCE_MANIFEST"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then ARGS+=(--dry_run); fi
exec "${PYTHON:-python}" -u scripts/generate_longlive_vbench.py "${ARGS[@]}" "$@"
