#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PROMPT_MODE="${PROMPT_MODE:-extended}"
ARGS=(--self_forcing_dir "${SELF_FORCING_DIR:-$ROOT/../Self-Forcing}"
      --assets_root "${ASSETS_ROOT:-$ROOT}"
      --checkpoint_path "${CHECKPOINT:-$ROOT/checkpoints/self_forcing_dmd.pt}"
      --prompts_dir "${PROMPTS_DIR:-$ROOT/../VBench/prompts}"
      --output_folder "${OUTPUT_DIR:-$ROOT/videos/vbench-self-forcing-dmd-$PROMPT_MODE}"
      --prompt_mode "$PROMPT_MODE" --num_gpus "${NPROC_PER_NODE:-4}" --seed "${SEED:-42}")
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    ARGS+=(--dry_run)
fi
exec "${PYTHON:-python}" -u scripts/generate_self_forcing_vbench.py "${ARGS[@]}" "$@"
