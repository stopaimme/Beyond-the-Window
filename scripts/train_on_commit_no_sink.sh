#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
STAGE="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
case "$STAGE" in
  a1|a2)
    SUFFIX="$STAGE"
    if [[ "$STAGE" == a2 ]]; then SUFFIX=a2_low_lr; fi
    export CONFIG="$ROOT/configs/on_commit_no_sink_${SUFFIX}.yaml"
    export RDZV_ID="${RDZV_ID:-on-commit-no-sink-$STAGE}"
    ARGS=(--wandb-project Beyond-the-Window-on-commit-no-sink --wandb-name "on-commit-no-sink-$STAGE")
    if [[ "${USE_WANDB:-0}" == 1 ]]; then ARGS+=(--wandb); fi
    exec bash "$ROOT/scripts/train_memory_adaptation.sh" "$STAGE" "${ARGS[@]}" "$@"
    ;;
  short)
    SUFFIX="${STAGE//-/_}"
    export CONFIG="$ROOT/configs/on_commit_no_sink_dmd_${SUFFIX}.yaml"
    export LOGDIR="$ROOT/logs/memory_adaptation/on_commit_no_sink/dmd_${SUFFIX}"
    exec bash "$ROOT/scripts/train_direct_init.sh" "$@"
    ;;
  *)
    echo 'Usage: bash scripts/train_on_commit_no_sink.sh a1|a2|short [stage arguments]; mixed DMD: scripts/train_mixed_dmd.sh' >&2
    exit 1
    ;;
esac
