#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a separate LTX VBench output directory}"
LTX_DIR="${LTX_DIR:-$ROOT/../LTX-Video}"
ARGS=(--ltx_dir "$LTX_DIR"
      --checkpoint_path "${CHECKPOINT:-$LTX_DIR/checkpoints/ltxv-2b-0.9.6-dev-04-25.safetensors}"
      --text_encoder_dir "${TEXT_ENCODER_DIR:-$LTX_DIR/checkpoints/PixArt-XL-2-1024-MS}"
      --reference_manifest "${REFERENCE_MANIFEST:-$ROOT/videos/vbench-a2-low-lr-dmd-step400-extended-ema/_metadata/manifest.json}"
      --output_folder "$OUTPUT_DIR" --prompts_dir "${PROMPTS_DIR:-$ROOT/../VBench/prompts}"
      --prompt_mode "${PROMPT_MODE:-extended}" --num_gpus "${NPROC_PER_NODE:-8}"
      --num_frames "${NUM_FRAMES:-81}" --width "${WIDTH:-768}" --height "${HEIGHT:-512}"
      --fps "${FPS:-16}" --seed "${SEED:-42}" --flickering_samples "${FLICKERING_SAMPLES:-5}")
if [[ -n "${CONFIG:-}" ]]; then ARGS+=(--config_path "$CONFIG"); fi
if [[ -n "${EXTENDED_PROMPTS:-}" ]]; then ARGS+=(--extended_prompt_path "$EXTENDED_PROMPTS"); fi
if [[ -n "${ORIGINAL_PROMPTS:-}" ]]; then ARGS+=(--original_prompt_path "$ORIGINAL_PROMPTS"); fi
if [[ "${OFFLOAD_TO_CPU:-0}" == 1 ]]; then ARGS+=(--offload_to_cpu); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then ARGS+=(--dry_run); fi
exec "${PYTHON:-python}" -u scripts/generate_ltx_vbench.py "${ARGS[@]}" "$@"
