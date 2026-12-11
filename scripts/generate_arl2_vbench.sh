#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
: "${OUTPUT_DIR:?Set OUTPUT_DIR to a separate ARL2 VBench output directory}"
ARL2_ROOT="${ARL2_DIR:-$ROOT/../ARL2}"
ARGS=(--repo_dir "$ARL2_ROOT" --assets_root "${ASSETS_ROOT:-$ROOT}"
      --variant "${ARL2_VARIANT:-50pct}" --config_path "${CONFIG:-$ARL2_ROOT/configs/causal_forcing_dmd_chunkwise.yaml}"
      --checkpoint_path "${CHECKPOINT:-$ARL2_ROOT/checkpoints/arl2_${ARL2_VARIANT:-50pct}.pt}"
      --prompts_dir "${PROMPTS_DIR:-$ROOT/../VBench/prompts}" --output_folder "$OUTPUT_DIR"
      --prompt_mode "${PROMPT_MODE:-extended}" --num_gpus "${NPROC_PER_NODE:-8}"
      --num_output_frames "${NUM_OUTPUT_FRAMES:-120}" --fps "${FPS:-16}" --seed "${SEED:-42}"
      --flickering_samples "${FLICKERING_SAMPLES:-5}" --decode_chunk_size "${DECODE_CHUNK_SIZE:-21}"
      --local_attn_size "${LOCAL_ATTN_SIZE:--1}" --sink_size "${SINK_SIZE:-0}"
      --low_memory "${LOW_MEMORY:-auto}")
if [[ -n "${REFERENCE_MANIFEST:-}" ]]; then ARGS+=(--reference_manifest "$REFERENCE_MANIFEST"); fi
if [[ -n "${EXTENDED_PROMPTS:-}" ]]; then ARGS+=(--extended_prompt_path "$EXTENDED_PROMPTS"); fi
if [[ -n "${ORIGINAL_PROMPTS:-}" ]]; then ARGS+=(--original_prompt_path "$ORIGINAL_PROMPTS"); fi
if [[ -n "${HYBRID_LAYERS:-}" ]]; then read -r -a layers <<< "$HYBRID_LAYERS"; ARGS+=(--hybrid_layers "${layers[@]}"); fi
if [[ "${FFN_LORA_ALL_LAYERS:-0}" == 1 ]]; then ARGS+=(--ffn_lora_all_layers); fi
if [[ "${USE_EMA:-0}" == 1 ]]; then ARGS+=(--use_ema); fi
if [[ "${NO_MMAP:-0}" == 1 ]]; then ARGS+=(--no_mmap_checkpoint); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then ARGS+=(--dry_run); fi
exec "${PYTHON:-python}" -u scripts/generate_arl2_vbench.py "${ARGS[@]}" "$@"
