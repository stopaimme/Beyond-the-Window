#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export CONFIG="${CONFIG:-$ROOT/configs/on_commit_no_sink_mixed_dmd.yaml}"
export LOGDIR="${LOGDIR:-$ROOT/logs/memory_adaptation/on_commit_no_sink/dmd_mixed_mira}"
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    "${PYTHON:-python}" scripts/check_mixed_dmd.py --config "$CONFIG"
fi
exec bash scripts/train_direct_init.sh --no-one-logger "$@"
