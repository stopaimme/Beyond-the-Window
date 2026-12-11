#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a separate original-Wan benchmark directory}"
ARGS=(--wan_dir "${WAN_DIR:-$ROOT/../Wan2.1}"
      --ckpt_dir "${CKPT_DIR:-$ROOT/wan_models/Wan2.1-T2V-1.3B}"
      --reference_manifest "${REFERENCE_MANIFEST:-$ROOT/videos/vbench-a2-low-lr-dmd-step400-extended-ema/_metadata/manifest.json}"
      --prompts_dir "${PROMPTS_DIR:-$ROOT/../VBench/prompts}" --output_folder "$OUTPUT_DIR"
      --prompt_mode "${PROMPT_MODE:-extended}" --num_gpus "${NPROC_PER_NODE:-8}"
      --num_output_frames "${NUM_OUTPUT_FRAMES:-21}" --fps "${FPS:-16}" --seed "${SEED:-42}"
      --flickering_samples "${FLICKERING_SAMPLES:-5}"
      --sample_solver "${SAMPLE_SOLVER:-unipc}" --sample_steps "${SAMPLE_STEPS:-50}"
      --sample_shift "${SAMPLE_SHIFT:-8}" --sample_guide_scale "${SAMPLE_GUIDE_SCALE:-6}"
      --offload_model "${OFFLOAD_MODEL:-on}")
if [[ "${T5_CPU:-0}" == 1 ]]; then ARGS+=(--t5_cpu); fi
if [[ -n "${EXTENDED_PROMPTS:-}" ]]; then ARGS+=(--extended_prompt_path "$EXTENDED_PROMPTS"); fi
if [[ -n "${ORIGINAL_PROMPTS:-}" ]]; then ARGS+=(--original_prompt_path "$ORIGINAL_PROMPTS"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then ARGS+=(--dry_run); fi
exec "${PYTHON:-python}" -u scripts/generate_wan21_vbench.py "${ARGS[@]}" "$@"
