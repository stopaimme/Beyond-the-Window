#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
ARGS=(--method causal-forcing-rolling
      --repo_dir "${CAUSAL_FORCING_LONG_DIR:-${CAUSAL_FORCING_DIR:-$ROOT/../Causal-Forcing}/long_video}"
      --assets_root "${ASSETS_ROOT:-$ROOT}"
      --checkpoint_path "${CHECKPOINT:-$ROOT/checkpoints/causal-forcing/chunkwise/longvideo.pt}"
      --prompts_dir "${PROMPTS_DIR:-$ROOT/../VBench/prompts}"
      --output_folder "${OUTPUT_DIR:-$ROOT/videos/vbench-long-causal-forcing-rolling-60s-extended-5samples}"
      --prompt_mode "${PROMPT_MODE:-extended}" --num_gpus "${NPROC_PER_NODE:-8}"
      --num_output_frames "${NUM_OUTPUT_FRAMES:-240}" --fps "${FPS:-16}" --seed "${SEED:-42}"
      --local_attn_size "${LOCAL_ATTN_SIZE:-21}" --flickering_samples "${FLICKERING_SAMPLES:-5}"
      --low_memory "${LOW_MEMORY:-off}")
if [[ -n "${CONFIG:-}" ]]; then ARGS+=(--config_path "$CONFIG"); fi
if [[ -n "${EXTENDED_PROMPTS:-}" ]]; then ARGS+=(--extended_prompt_path "$EXTENDED_PROMPTS"); fi
if [[ -n "${ORIGINAL_PROMPTS:-}" ]]; then ARGS+=(--original_prompt_path "$ORIGINAL_PROMPTS"); fi
if [[ -n "${REFERENCE_MANIFEST:-}" ]]; then ARGS+=(--reference_manifest "$REFERENCE_MANIFEST"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then ARGS+=(--dry_run); fi
exec "${PYTHON:-python}" -u scripts/generate_forcing_vbench_long.py "${ARGS[@]}" "$@"
