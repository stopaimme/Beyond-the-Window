#!/usr/bin/env bash
# Official Rolling Forcing (5-step, 15-latent rolling window, 3-frame anchor) on VBench.
# Reuses the shared VBench task plan: 5 samples/prompt, per-video seeds, validated resume.
# NUM_OUTPUT_FRAMES is in latents: 21 -> 81 frames (~5 s), 120 -> 477 frames (~30 s), 240 -> 957 frames (~60 s).
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
ARGS=(--method rolling-forcing
      --repo_dir "${ROLLING_FORCING_DIR:-$ROOT/../RollingForcing}"
      --assets_root "${ASSETS_ROOT:-$ROOT}"
      --checkpoint_path "${CHECKPOINT:-$ROOT/../RollingForcing/checkpoints/rolling_forcing_dmd.pt}"
      --prompts_dir "${PROMPTS_DIR:-$ROOT/../VBench/prompts}"
      --output_folder "${OUTPUT_DIR:?Set OUTPUT_DIR to a dedicated output directory}"
      --prompt_mode "${PROMPT_MODE:-extended}" --num_gpus "${NPROC_PER_NODE:-8}"
      --num_output_frames "${NUM_OUTPUT_FRAMES:?Set NUM_OUTPUT_FRAMES (latents): 21 for 5s, 120 for 30s}"
      --fps "${FPS:-16}" --seed "${SEED:-42}"
      --local_attn_size "${LOCAL_ATTN_SIZE:-21}" --flickering_samples "${FLICKERING_SAMPLES:-5}"
      --low_memory "${LOW_MEMORY:-off}")
if [[ -n "${CONFIG:-}" ]]; then ARGS+=(--config_path "$CONFIG"); fi
if [[ -n "${EXTENDED_PROMPTS:-}" ]]; then ARGS+=(--extended_prompt_path "$EXTENDED_PROMPTS"); fi
if [[ -n "${ORIGINAL_PROMPTS:-}" ]]; then ARGS+=(--original_prompt_path "$ORIGINAL_PROMPTS"); fi
if [[ -n "${REFERENCE_MANIFEST:-}" ]]; then ARGS+=(--reference_manifest "$REFERENCE_MANIFEST"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then ARGS+=(--dry_run); fi
exec "${PYTHON:-python}" -u scripts/generate_forcing_vbench_long.py "${ARGS[@]}" "$@"
