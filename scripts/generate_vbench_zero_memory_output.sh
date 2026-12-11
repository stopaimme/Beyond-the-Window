#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
export CONFIG="${CONFIG:-configs/short_inference.yaml}"
: "${CHECKPOINT:?Set CHECKPOINT to the same trained model.pt as the baseline run}"
export OUTPUT_DIR="${OUTPUT_DIR:-outputs/vbench_memory_output_zero/run_$(date +%Y%m%d_%H%M%S)_$$}"
echo "ABLATION: zero post-projection memory addition only; local/SWA gates and memory reads/writes remain enabled"
echo "OUTPUT_DIR=$OUTPUT_DIR"
exec bash "$ROOT/scripts/generate_vbench.sh" --zero_memory_output "$@"
