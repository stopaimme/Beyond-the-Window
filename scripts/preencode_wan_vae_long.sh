#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
ARGS=(--input-dir "${INPUT_DIR:-$ROOT/../datasets/mira}"
      --output-dir "${OUTPUT_DIR:-$ROOT/../datasets/mira_wan21_45s_latents}"
      --vae-checkpoint "${VAE_CHECKPOINT:-$ROOT/wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth}"
      --num-gpus "${NPROC_PER_NODE:-8}" --max-seconds "${MAX_SECONDS:-45}" --max-frames "${MAX_FRAMES:-0}"
      --fps "${FPS:-16}" --height "${HEIGHT:-480}" --width "${WIDTH:-832}"
      --dtype "${VAE_DTYPE:-float32}" --save-dtype "${SAVE_DTYPE:-float32}")
if [[ "${DRY_RUN:-0}" == 1 ]]; then ARGS+=(--dry-run); fi
exec "${PYTHON:-python}" -u scripts/preencode_wan_vae_long.py "${ARGS[@]}" "$@"
