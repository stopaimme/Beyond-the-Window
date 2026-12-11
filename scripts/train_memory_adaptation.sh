#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
STAGE="${1:-a1}"
if [[ "$STAGE" != a1 && "$STAGE" != a2 ]]; then
    echo 'Usage: bash scripts/train_memory_adaptation.sh a1|a2 [Python arguments]' >&2
    exit 1
fi
if [[ $# -gt 0 ]]; then shift; fi
PYTHON="${PYTHON:-python}"
SUFFIX="$STAGE"
if [[ "$STAGE" == a2 ]]; then SUFFIX=a2_low_lr; fi
CONFIG="${CONFIG:-configs/on_commit_no_sink_${SUFFIX}.yaml}"
export PYTHONUNBUFFERED=1
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exec "$PYTHON" scripts/train_memory_adaptation.py --config "$CONFIG" --dry-run "$@"
fi
NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
if [[ ! "$NNODES" =~ ^[1-9][0-9]*$ || ! "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo 'NNODES/NPROC_PER_NODE must be positive integers' >&2
    exit 1
fi
ARGS=(--nnodes="$NNODES" --nproc_per_node="$NPROC_PER_NODE" --max-restarts=0)
if [[ "$NNODES" == 1 ]]; then
    ARGS+=(--standalone)
else
    : "${RDZV_ENDPOINT:?Set RDZV_ENDPOINT=host:port for multi-node training}"
    ARGS+=(--rdzv_backend=c10d --rdzv_endpoint="$RDZV_ENDPOINT" --rdzv_id="${RDZV_ID:-memory-adaptation-$STAGE}")
fi
exec "$PYTHON" -m torch.distributed.run "${ARGS[@]}" scripts/train_memory_adaptation.py --config "$CONFIG" "$@"
