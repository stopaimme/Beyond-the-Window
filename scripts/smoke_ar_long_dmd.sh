#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
PYTHON="${PYTHON:-python}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
SMOKE_LOG_ROOT="${SMOKE_LOG_ROOT:-logs/wan_score/smoke}"

if [[ "${NNODES:-1}" != 1 ]]; then
    echo 'ERROR: this smoke launcher supports one node only' >&2
    exit 1
fi
if [[ ! "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo 'ERROR: NPROC_PER_NODE must be a positive integer' >&2
    exit 1
fi
for arg in "$@"; do
    if [[ "$arg" == --logdir || "$arg" == --logdir=* ]]; then
        echo 'ERROR: set SMOKE_LOG_ROOT instead; each run creates a new directory' >&2
        exit 1
    fi
    if [[ "$arg" == --help || "$arg" == -h ]]; then
        exec "$PYTHON" scripts/smoke_ar_long_dmd.py --help
    fi
done

export PYTHONUNBUFFERED=1
export WANDB_MODE=disabled
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exec "$PYTHON" scripts/smoke_ar_long_dmd.py --logdir "$SMOKE_LOG_ROOT/dry_run" --dry-run "$@"
fi

"$PYTHON" -c 'import sys, torch; n=int(sys.argv[1]); visible=torch.cuda.device_count(); print(f"CUDA GPUs={visible}; requested={n}", flush=True); sys.exit(0 if torch.cuda.is_available() and visible >= n else "ERROR: insufficient visible CUDA GPUs")' "$NPROC_PER_NODE"
mkdir -p "$SMOKE_LOG_ROOT"
RUN_DIR=$(mktemp -d "$SMOKE_LOG_ROOT/run_$(date +%Y%m%d_%H%M%S)_XXXXXX")
echo "SMOKE_LOGDIR=$RUN_DIR"
echo "SMOKE_LOGFILE=$RUN_DIR/train.log"
"$PYTHON" -m torch.distributed.run \
    --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" --max-restarts=0 \
    --log-dir "$RUN_DIR/torchrun" --tee 3 \
    scripts/smoke_ar_long_dmd.py "$@" --logdir "$RUN_DIR" \
    2>&1 | tee "$RUN_DIR/train.log"
