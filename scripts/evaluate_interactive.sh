#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
SAMPLES="${SAMPLES:?Set SAMPLES to the interactive generation root or videos directory}"
MODEL="${MODEL:-$(basename "${SAMPLES%/}")}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/evaluation_results/interactive/$MODEL}"
BENCHMARK="${BENCHMARK_PATH:-$ROOT/../MemFlow/prompts/interactive_benchmark.jsonl}"
PYTHON="${PYTHON:-python}"
STAGE="${STAGE:-all}"
case "$STAGE" in all|quality|clip|prepare) ;; *) echo 'STAGE must be all, quality, clip or prepare' >&2; exit 2;; esac
if [[ "$STAGE" == all ]]; then
  for arg in "$@"; do
    if [[ "$arg" != --dry_run ]]; then
      echo 'For STAGE=all, configure both stages through environment variables; only --dry_run is accepted as an extra argument.' >&2
      exit 2
    fi
  done
fi
COMMON=(--samples "$SAMPLES" --benchmark_path "$BENCHMARK"
        --num_gpus "${NPROC_PER_NODE:-4}" --samples_per_prompt "${SAMPLES_PER_PROMPT:-5}")
if [[ -n "${GENERATION_MANIFEST:-}" ]]; then COMMON+=(--generation_manifest "$GENERATION_MANIFEST"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then COMMON+=(--dry_run); fi
if [[ "$STAGE" == all || "$STAGE" == quality || "$STAGE" == prepare ]]; then
  QUALITY=(--output_path "$OUTPUT_DIR/quality" --vbench_dir "${VBENCH_DIR:-$ROOT/../VBench}"
           --prepare_workers "${PREPARE_WORKERS:-4}" --split_workers "${SPLIT_WORKERS:-8}"
           --split_backend "${SPLIT_BACKEND:-ffmpeg}")
  if [[ "${LOCAL_WEIGHTS:-0}" == 1 ]]; then QUALITY+=(--local_weights); fi
  if [[ "$STAGE" == prepare ]]; then QUALITY+=(--prepare_only); fi
  "$PYTHON" -u scripts/evaluate_interactive_quality.py "${COMMON[@]}" "${QUALITY[@]}" "$@"
fi
if [[ "$STAGE" == all || "$STAGE" == clip ]]; then
  CLIP=(--output_path "$OUTPUT_DIR/clip" --clip_model "${CLIP_MODEL:-ViT-B/32}"
        --frames_per_segment "${CLIP_FRAMES:-16}" --image_batch_size "${CLIP_BATCH_SIZE:-32}"
        --text_policy "${CLIP_TEXT_POLICY:-truncate}" --boundary_mode "${CLIP_BOUNDARY_MODE:-effective}"
        --decode_threads "${CLIP_DECODE_THREADS:-1}")
  if [[ -n "${CLIP_CHECKPOINT:-}" ]]; then CLIP+=(--clip_checkpoint "$CLIP_CHECKPOINT"); fi
  if [[ -n "${CLIP_CACHE_DIR:-}" ]]; then CLIP+=(--download_root "$CLIP_CACHE_DIR"); fi
  "$PYTHON" -u scripts/evaluate_interactive_clip.py "${COMMON[@]}" "${CLIP[@]}" "$@"
fi
