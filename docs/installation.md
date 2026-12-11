# Environment and data

[Back to README](../README.md) · [Training](training.md) · [Inference](inference.md)

## Environment

Use Linux, NVIDIA GPUs, Python 3.10, and a CUDA-enabled PyTorch/torchvision pair compatible with the driver. Run commands from the repository root.

```bash
cd /path/to/Beyond-the-Window

conda create -n beyond_window python=3.10 pip setuptools wheel -y
conda activate beyond_window

# Install the matching PyTorch/torchvision CUDA build first, following:
# https://pytorch.org/get-started/previous-versions/
python -m pip install -r requirements.txt --no-build-isolation
python -m pip install -e . --no-deps
```

`requirements.txt` includes FlashAttention and OpenAI CLIP. A source build of FlashAttention additionally requires a compatible CUDA toolkit and `nvcc`. System `ffmpeg`/`ffprobe` are required for video preprocessing. Keep a fixed, verified environment for training and inference.

## Assets and Data

The checkpoint and dataset repositories below are publicly reachable. Anonymous
repository API access was verified on 2026-12-11. Authentication is optional for
public downloads; use `hf auth login` if your environment requires an account.
Model and dataset licenses remain separate from the source-code license.

### Checkpoints

[BackRabb1t/Beyond-the-Window](https://huggingface.co/BackRabb1t/Beyond-the-Window/tree/main) hosts the project checkpoints. Download with:

```bash
hf download BackRabb1t/Beyond-the-Window \
  --local-dir checkpoints/beyond_window
```

The main training stages are `adaptation_stage1.pt`, `adaptation_stage2.pt`, `short_dmd.pt`, and `mixed_dmd.pt`. For inference, the short-stage full checkpoint is `short_dmd.pt`, and the matching mixed-stage LoRA/memory checkpoint is `mixed_dmd.pt`. Expected ablation weights, if provided, must use the matching model configuration.

Inference additionally requires the Wan2.1 1.3B assets:

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B \
  --local-dir wan_models/Wan2.1-T2V-1.3B
```

Training from scratch additionally requires Wan2.1-T2V-14B and the Causal Forcing initialization:

```bash
hf download Wan-AI/Wan2.1-T2V-14B \
  --local-dir wan_models/Wan2.1-T2V-14B

hf download zhuhz22/Causal-Forcing chunkwise/causal_forcing.pt \
  --local-dir checkpoints/causal-forcing
```

Keep all shards, tokenizer files, and safetensors index files from the original model repositories.

### Training Data

The training pipeline expects the following datasets. Refer to each dataset publisher for its terms:

- [MIRA 45s Wan latents](https://huggingface.co/datasets/BackRabb1t/mira_wan21_45s_latents)
- [Wan2.1-14B adaptation data](https://huggingface.co/datasets/worstcoder/Wan_datasets/tree/main/Wan2.1_14B_480p_16%3A9_Euler-step100_shift-3.0_cfg-5.0_seed-0_250K)

```bash
hf download BackRabb1t/mira_wan21_45s_latents \
  --type dataset \
  --local-dir data/mira_wan21_45s_latents

hf download worstcoder/Wan_datasets \
  --type dataset \
  --include "Wan2.1_14B_480p_16:9_Euler-step100_shift-3.0_cfg-5.0_seed-0_250K/*.tar" \
  --local-dir data/wan21_adaptation
```

The adaptation dataset contains tar shards. Extract each shard into its own directory so that A1/A2 can read `<root>/shard-*/*/*.latent.pt` and matching `.embed.pt` files:

```bash
DATASET_DIR="Wan2.1_14B_480p_16:9_Euler-step100_shift-3.0_cfg-5.0_seed-0_250K"
mkdir -p "$PWD/data/wan21_adaptation/extracted"
for archive in "$PWD/data/wan21_adaptation/$DATASET_DIR"/*.tar; do
    shard="$(basename "$archive" .tar)"
    mkdir -p "$PWD/data/wan21_adaptation/extracted/$shard"
    tar -xf "$archive" -C "$PWD/data/wan21_adaptation/extracted/$shard"
done

export ADAPT_DATA_ROOT="$PWD/data/wan21_adaptation/extracted"
```

The mixed-DMD configuration already uses the relative paths above. Update its `mixed_dmd.latent_root`, `mixed_dmd.caption_csv`, and `vis_interactive.prompt_path` only when using a different layout.

### DMD training prompts

Download the [paired prompts](https://huggingface.co/datasets/BackRabb1t/Beyond-the-Window-Prompts) into the paths used by the training configs.

```bash
hf download BackRabb1t/Beyond-the-Window-Prompts --repo-type dataset \
  vidprom_filtered_extended.txt vidprom_filtered_extended_switch.txt \
  --local-dir prompts
wc -l prompts/vidprom_filtered_extended{,_switch}.txt
```

Both files contain **248,221 lines**. Short DMD reads the initial prompts. Mixed DMD pairs each initial prompt with the same line in the switch file. Keep the 46 blank switch lines in place so the pairs remain aligned.

If re-encoding raw MIRA videos instead of using preprocessed latents, see `scripts/preencode_wan_vae_long.sh`.
