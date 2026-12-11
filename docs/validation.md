# Validation and benchmark generation

[Back to README](../README.md) · [Inference](inference.md) · [Training](training.md)

Run commands from the repository root. Select the matching checkpoint pair before generating benchmark videos:

```bash
export BASE_CKPT="$PWD/checkpoints/beyond_window/short_dmd.pt"
export MIXED_CKPT="$PWD/checkpoints/beyond_window/mixed_dmd.pt"
```

## Benchmark Generation

These commands **generate videos only**. VBench and interactive scoring require their own evaluation dependencies. Keep the same prompts, seeds, checkpoint pair, and evaluation encoding when comparing methods.

### VBench-Long: 30 seconds, five samples per prompt

Prepare the VBench prompt suite and the paired original/extended prompts used in your comparison. Replace the following external paths:

```bash
export VBENCH_PROMPTS=/path/to/VBench/prompts
export ORIGINAL_PROMPTS=/path/to/paired_prompts/all_dimension.txt
export EXTENDED_PROMPTS=/path/to/paired_prompts/all_dimension_extended.txt

CUDA_VISIBLE_DEVICES=0,1,2,3 \
PYTHON="$(which python)" \
CONFIG=configs/mixed_inference.yaml \
CHECKPOINT="$BASE_CKPT" \
OUTPUT_DIR=videos/vbench-long-best-30s-extended-5samples \
PROMPTS_DIR="$VBENCH_PROMPTS" \
PROMPT_MODE=extended \
NPROC_PER_NODE=4 NUM_OUTPUT_FRAMES=120 FPS=16 SEED=42 FLICKERING_SAMPLES=5 \
bash scripts/generate_vbench.sh \
  --lora_ckpt "$MIXED_CKPT" \
  --use_ema
```

For the 944-prompt suite, this produces 4,720 videos with canonical per-video seeds, including five samples for temporal flickering. Extended text is used for generation while the original benchmark prompt identifies the video. Do not change to raw prompts when comparing against extended-prompt results.

### MemFlow multi-prompt benchmark: 60 seconds, five samples per script

Prepare MemFlow's `prompts/interactive_benchmark.jsonl`, then run:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
python scripts/generate_interactive_benchmark.py \
  --method ours-on-commit \
  --config_path configs/mixed_interactive.yaml \
  --checkpoint_path "$BASE_CKPT" \
  --lora_ckpt "$MIXED_CKPT" \
  --benchmark_path /path/to/MemFlow/prompts/interactive_benchmark.jsonl \
  --output_folder videos/interactive-bench-best-60s-5samples \
  --num_gpus 4 \
  --samples_per_prompt 5 \
  --seed 42 \
  --recache_mode full \
  --use_ema
```

The 100-script suite produces 500 videos of 957 frames. The controller uses MemFlow's nominal switch indices `[40, 80, 120, 160, 200]`, applied at the next three-frame chunk boundary: `[42, 81, 120, 162, 201]`. `ours-on-commit` is the implementation identifier for BeST.

Both benchmark controllers start independent GPU workers: **run them with `python`/`bash`, not an outer `torchrun`**. Add `--dry_run` for a plan check. For a GPU smoke test, use a separate output directory and append `--max_videos 1`; do not reuse the smoke-test directory for the full run. Successful runs write videos to `videos/` and metadata/logs to `_metadata/` inside the selected output directory. Repeating the same command resumes a compatible interrupted run.

## Source checks

These checks do not require model weights or CUDA. Real memory-bank compatibility
tests run on CPU when PyTorch is installed; otherwise those tests are skipped:

```bash
python -m pip install pytest omegaconf pyyaml tqdm
python -m pytest tests
python scripts/audit_release.py --git
```

For an organization-specific audit, add `--policy /path/to/private-policy.json`.
The JSON object must contain a `forbidden_literals` list. Keep that policy outside
the public repository. The scanner reports locations and rule names without
printing matched secrets, and checks all local Git objects, including unreachable
ones. This scanner checks repository hygiene.
