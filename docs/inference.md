# Inference guide

[Back to README](../README.md) · [Model downloads](installation.md#checkpoints) · [Validation](validation.md)

## Inference

Activate the working model environment and run commands from the repository root. The examples use one visible GPU. Prompt files are TXT files with one prompt per line, or JSONL files for interactive generation.

### Select matching checkpoints

For matching weights downloaded in [Assets and Data](installation.md#assets-and-data):

```bash
export BASE_CKPT="$PWD/checkpoints/beyond_window/short_dmd.pt"
export MIXED_CKPT="$PWD/checkpoints/beyond_window/mixed_dmd.pt"
```

For a locally trained model, replace these paths with the matching short full checkpoint and mixed-stage LoRA/memory checkpoint.

For long and interactive inference:

1. `--checkpoint_path` supplies the matching **short full checkpoint**.
2. `--use_ema` selects its EMA backbone; short memory parameters are restored from the live generator branch.
3. `--lora_ckpt` supplies the **mixed-stage LoRA and memory**. These are the trained live parameters; there is no additional mixed-stage EMA selection.

Do not pass the mixed LoRA file as `--checkpoint_path`, omit its memory weights, or pair it with an unrelated short-stage base. The `mixed_inference.yaml` and `mixed_interactive.yaml` templates below use the matching short and mixed checkpoints.

### Checkpoint naming compatibility

The supplied training and inference entry points read both legacy and current
memory checkpoints. New saves use `state_memory` and the `bounded_relative`
attention-layout tag. The loader translates the older names without changing
weights, optimizer values, steps, EMA selection or recache settings. Conflicting
old/new keys and architecture/layout mismatches are rejected.

For custom loading code, call `utils.checkpoint_compat.normalize_memory_checkpoint`
on the loaded checkpoint before selecting generator, EMA or LoRA branches.
Older checkouts may not read newly saved checkpoints; keep the original files
when comparing versions. This compatibility does not enable removed query-token
or learned-sink memory architectures.

### Short generation: approximately 5 seconds

Uses the short-stage checkpoint without a long-stage adapter:

```bash
CUDA_VISIBLE_DEVICES=0 python inference/inference.py \
  --config_path configs/short_inference.yaml \
  --checkpoint_path "$BASE_CKPT" \
  --use_ema \
  --data_path inference/prompts/demo_5s.txt \
  --num_output_frames 21 \
  --num_samples 1 \
  --output_folder outputs/best_short_5s \
  --seed 42
```

### Single-prompt long generation: approximately 30 seconds

```bash
CUDA_VISIBLE_DEVICES=0 python inference/inference.py \
  --config_path configs/mixed_inference.yaml \
  --checkpoint_path "$BASE_CKPT" \
  --lora_ckpt "$MIXED_CKPT" \
  --use_ema \
  --data_path example/long_example.txt \
  --num_output_frames 120 \
  --num_samples 1 \
  --output_folder outputs/best_long_30s \
  --seed 42
```

Replace `example/long_example.txt` with your own TXT file. It contains multiple prompts; use a one-line TXT file to generate just one video. For a 60-second single-prompt rollout, set `--num_output_frames 240`.

`num_output_frames` counts **latent frames**, not decoded video frames. With the three-latent-frame chunk configuration, use a multiple of three:

| Nominal duration | Latent frames | Decoded frames at 16 FPS |
|---|---:|---:|
| 5 s | 21 | 81 |
| 30 s | 120 | 477 |
| 60 s | 240 | 957 |

The decoded frame count is `4 * latent_frames - 3`; the duration labels are approximate.

### Interactive generation: six prompts over approximately 60 seconds

```bash
CUDA_VISIBLE_DEVICES=0 python inference/interactive_inference.py \
  --config_path configs/mixed_interactive.yaml \
  --checkpoint_path "$BASE_CKPT" \
  --lora_ckpt "$MIXED_CKPT" \
  --use_ema \
  --data_path example/interactive_example.jsonl \
  --output_folder outputs/best_interactive_60s \
  --seed 42
```

Each JSONL line represents one video and contains a `prompts` list. The supplied configuration expects six prompts, generates 240 latent frames, and switches at latent frames `42, 81, 120, 162, 201`. Example format:

```json
{"prompts":["A watchmaker examines a pocket watch.","A customer brings a music box.","The watchmaker examines the music box.","He opens its back while the customer watches.","He repairs the mechanism with small tools.","The customer smiles as the repaired music box plays."]}
```

To change duration, sample count, or switching times for this entry point, edit `num_output_frames`, `num_samples`, and `switch_frame_indices` in the interactive YAML; they are not CLI arguments here. Preserve the comma-separated format of `switch_frame_indices`.

The main configuration rebuilds recent KV and memory under the new prompt while preserving the sink. Do not disable memory recaching when reproducing the full method. The optional `--random_seed_per_video` flag records independently sampled seeds for exploration; use the benchmark controllers in the [validation guide](validation.md) for reproducible cross-method comparisons.

Only load checkpoints from trusted sources. Some training checkpoints contain optimizer/RNG metadata in addition to tensors; with newer PyTorch versions, a weights-only deserialization error is a checkpoint-loading compatibility issue, not a missing model parameter.
