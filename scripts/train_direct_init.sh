#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"

NNODES="${NNODES:-1}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
CONFIG="${CONFIG:-configs/on_commit_no_sink_dmd_short.yaml}"
CONFIG_NAME=$(basename "$CONFIG" .yaml)
LOGDIR="${LOGDIR:-logs/${CONFIG_NAME}}"
WANDB_SAVE_DIR="${WANDB_SAVE_DIR:-wandb}"
PYTHON="${PYTHON:-python}"

if [[ ! "$NNODES" =~ ^[1-9][0-9]*$ || ! "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: NNODES and NPROC_PER_NODE must be positive integers" >&2
    exit 1
fi
if [[ ! -f "$CONFIG" ]]; then
    echo "ERROR: config not found: $CONFIG (repository: $ROOT)" >&2
    exit 1
fi

LAUNCH_ARGS=(--nnodes="$NNODES" --nproc_per_node="$NPROC_PER_NODE")
if [[ "$NNODES" == 1 ]]; then
    LAUNCH_ARGS+=(--standalone)
else
    ENDPOINT="${RDZV_ENDPOINT:-${MASTER_ADDR:-}}"
    if [[ -z "$ENDPOINT" ]]; then
        echo "ERROR: multi-node training requires RDZV_ENDPOINT=host:port on every node" >&2
        exit 1
    fi
    if [[ "$ENDPOINT" != *:* ]]; then
        ENDPOINT="${ENDPOINT}:${MASTER_PORT:-29560}"
    fi
    LAUNCH_ARGS+=(--rdzv_backend=c10d --rdzv_endpoint="$ENDPOINT" --rdzv_id="${RDZV_ID:-$CONFIG_NAME}")
fi

if [[ "${DEBUG_DISTRIBUTED:-0}" == 1 ]]; then
    export TRAIN_TRACE=1
    export PYTHONUNBUFFERED=1
    export TORCH_NCCL_TRACE_BUFFER_SIZE="${TORCH_NCCL_TRACE_BUFFER_SIZE:-20000}"
    export TORCH_NCCL_DUMP_ON_TIMEOUT="${TORCH_NCCL_DUMP_ON_TIMEOUT:-1}"
    LAUNCH_ARGS+=(--log-dir "$LOGDIR/torchrun" --tee 3)
fi

TRAIN_ARGS=(train.py --config_path "$CONFIG" --logdir "$LOGDIR" --wandb-save-dir "$WANDB_SAVE_DIR")
if [[ "${USE_WANDB:-0}" == 0 ]]; then
    TRAIN_ARGS+=(--disable-wandb)
fi
COMMAND=("$PYTHON" -m torch.distributed.run "${LAUNCH_ARGS[@]}" "${TRAIN_ARGS[@]}" "$@")

printf 'ROOT=%s\nCONFIG=%s\nLOGDIR=%s\n' "$ROOT" "$CONFIG" "$LOGDIR"
printf 'Command: '
printf '%q ' "${COMMAND[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == 1 ]]; then
    exit 0
fi

"$PYTHON" - "$NPROC_PER_NODE" <<'PY'
import os
import sys

import torch

requested = int(sys.argv[1])
visible = torch.cuda.device_count()
print(f"Python={sys.executable}; CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}; visible GPUs={visible}; requested processes={requested}", flush=True)
if not torch.cuda.is_available() or visible == 0:
    sys.exit("ERROR: No usable CUDA GPU is visible. Check the training environment and GPU allocation.")
if requested > visible:
    sys.exit(f"ERROR: NPROC_PER_NODE={requested} exceeds visible GPUs={visible}. Check CUDA_VISIBLE_DEVICES/container allocation, or explicitly lower NPROC_PER_NODE and review the effective batch size.")
PY

mkdir -p "$LOGDIR"
LOGFILE="${LOGDIR}/train_$(date +%Y%m%d_%H%M%S).log"
echo "LOGFILE=$LOGFILE"
"${COMMAND[@]}" 2>&1 | tee "$LOGFILE"
