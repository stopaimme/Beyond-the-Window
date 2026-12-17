# Beyond-the-Window: Learning State Memory for Long-Horizon Streaming and Interactive Video Generation

Hongze Chen<sup>1,&#42;</sup>, Lunjie Zhu<sup>1,&#42;</sup>, Xingtong Ge<sup>1</sup>, Runze Zhang<sup>2,†</sup>, Weikai Chen<sup>2</sup>,<br>Keyang Luo<sup>2</sup>, Yingda Yin<sup>2</sup>, Xin Wang<sup>2</sup>, Jun Zhang<sup>1,†</sup>

<sup>1</sup> The Hong Kong University of Science and Technology · <sup>2</sup> LIGHTSPEED<br><sup>&#42;</sup> Equal contribution. &nbsp; <sup>†</sup> Corresponding authors.

[![Paper](assets/paper.svg)](https://arxiv.org/pdf/2612.25314) &nbsp; [![Project Page](assets/project-page.svg)](https://stopaimme.github.io/Beyond-the-Window/) &nbsp; [![Hugging Face Models](assets/hf-models.svg)](https://huggingface.co/BackRabb1t/Beyond-the-Window)

BeST complements a bounded local KV cache with recurrent state memory for long-horizon streaming and interactive video generation.

![BeST teaser: long-video consistency and interactive generation compared with LongLive and MemFlow.](assets/teaser.png)

## Abstract

Long-horizon video generation requires remembering more than the recent past. Autoregressive (AR) generators typically rely on bounded KV caches that discard older information, limiting visual consistency as generation continues. We present BeST (Beyond-the-Window State Memory), which complements local attention with a compact recurrent memory that preserves historical context beyond the attention window. BeST continuously updates this memory through joint associative learning with learnable proximity regularization, balancing new evidence against stored information without explicit decay. To effectively exploit the memory over extended generation, we first adapt it to a pretrained generator, then jointly optimize the generator and memory using distribution matching distillation (DMD). Our proposed mixed long-horizon training combines real-video-prefix continuations with self-generated streaming rollouts to mitigate distribution drift. Experiments on short-video, long-video, and interactive generation demonstrate improved visual quality and consistency while maintaining bounded memory cost.

## Table of Contents

- [Qualitative Comparisons](#qualitative-comparisons)
- [Installation](#installation)
- [Inference](#inference)
- [Training](#training)
- [Validation](#validation)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Qualitative Comparisons

**Single prompt · 30 seconds.** Follow the rover’s white chassis, solar panels and wheels as the camera moves across the Martian landscape. Each column shows a frame from a five-second interval.

![A Mars rover over 30 seconds, comparing LongLive, MemFlow, Rolling Forcing, Echo-Infinity and BeST (Ours).](assets/long-comparison.png)

**Interactive generation · 60 seconds.** A visitor brings a broken music box to a watchmaker. Across six prompts, look for the same two people and workshop as the watchmaker opens, repairs and winds the box. Red text highlights new instructions.

![Six stages of the watchmaker scene, comparing LongLive, MemFlow, Echo-Infinity and BeST (Ours).](assets/interactive-comparison.png)

## Installation

Use **Linux, an NVIDIA GPU, and Python 3.10**. Install a CUDA-compatible [PyTorch and torchvision build](https://pytorch.org/get-started/previous-versions/) before installing the project dependencies. Run commands from the repository root.

```bash
conda create -n beyond_window python=3.10 pip setuptools wheel -y
conda activate beyond_window
# Install the matching PyTorch/torchvision build in this environment first.
python -m pip install -r requirements.txt --no-build-isolation
python -m pip install -e . --no-deps
```

FlashAttention needs a compatible CUDA toolkit; video tools need `ffmpeg`. See [environment and data setup](docs/installation.md) for details.

### Model Weights

Download the backbone assets and BeST checkpoints:

| Model | Usage | Local path |
| --- | --- | --- |
| [Wan2.1-T2V-1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) | Backbone, text encoder and VAE assets | `wan_models/Wan2.1-T2V-1.3B` |
| [BeST short DMD](https://huggingface.co/BackRabb1t/Beyond-the-Window) | Full short-stage checkpoint | `checkpoints/beyond_window/short_dmd.pt` |
| [BeST mixed DMD](https://huggingface.co/BackRabb1t/Beyond-the-Window) | Long-stage LoRA and state memory | `checkpoints/beyond_window/mixed_dmd.pt` |

```bash
hf download Wan-AI/Wan2.1-T2V-1.3B --local-dir wan_models/Wan2.1-T2V-1.3B
hf download BackRabb1t/Beyond-the-Window --local-dir checkpoints/beyond_window
```

The configs select the matching `short_dmd.pt` and `mixed_dmd.pt` automatically.

## Inference

### 1. Short video (~5 s, 10 prompts)

```bash
CUDA_VISIBLE_DEVICES=0 python inference/inference.py \
  --config_path configs/short_inference.yaml \
  --data_path inference/prompts/demo_5s.txt --num_output_frames 21 \
  --output_folder outputs/short
```

### 2. Long video (~30 s, 8 prompts)

```bash
CUDA_VISIBLE_DEVICES=0 python inference/inference.py \
  --config_path configs/mixed_inference.yaml \
  --data_path example/long_example.txt --num_output_frames 120 \
  --output_folder outputs/long
```

### 3. Interactive video (~60 s, 12 scripts)

Each JSONL row contains six successive prompts for one video.

```bash
CUDA_VISIBLE_DEVICES=0 python inference/interactive_inference.py \
  --config_path configs/mixed_interactive.yaml \
  --data_path example/interactive_example.jsonl \
  --output_folder outputs/interactive
```

`num_output_frames` counts latent frames. For a 60-second single-prompt video, use 240 in the long-video command. See the [inference guide](docs/inference.md) for prompt formats, switch times and custom checkpoints.

## Training

Prepare the [training weights and datasets](docs/installation.md#assets-and-data). Download the [DMD prompts](https://huggingface.co/datasets/BackRabb1t/Beyond-the-Window-Prompts) from the repository root. Short DMD uses the first file. Mixed DMD uses both files, paired by line number.

```bash
hf download BackRabb1t/Beyond-the-Window-Prompts --repo-type dataset \
  vidprom_filtered_extended.txt vidprom_filtered_extended_switch.txt \
  --local-dir prompts
```

Run the four stages in order on **one node with eight GPUs**.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NNODES=1 NPROC_PER_NODE=8

bash scripts/train_on_commit_no_sink.sh a1
bash scripts/train_on_commit_no_sink.sh a2
bash scripts/train_on_commit_no_sink.sh short --no-one-logger
bash scripts/train_mixed_dmd.sh
```

**A1 attention-output adaptation → A2 velocity adaptation → short DMD → mixed DMD.** The configs link each stage to its predecessor; mixed DMD uses the short-stage step-400 checkpoint. W&B logging is disabled by default.

See the [training guide](docs/training.md) for data paths, checkpoints and resumption, and the [configuration index](configs/README.md) for paper ablations, including **w/o adaptation**.

## Validation

Check the mixed-training data after preparation, and run CPU source/compatibility tests:

```bash
python scripts/check_mixed_dmd.py --config configs/on_commit_no_sink_mixed_dmd.yaml
python -m pip install pytest
python -m pytest -q tests
```

The [validation guide](docs/validation.md) provides **VBench-Long** and **multi-prompt** generation commands, seeds and smoke-test options. These scripts generate evaluation videos; scoring uses the respective benchmark evaluators. Full CUDA/FSDP validation with production checkpoints remains pending.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{beyondthewindow,
  title  = {Beyond-the-Window: Learning State Memory for Long-Horizon Streaming and Interactive Video Generation},
  author = {Hongze Chen and Lunjie Zhu and Xingtong Ge and Runze Zhang and Weikai Chen and Keyang Luo and Yingda Yin and Xin Wang and Jun Zhang},
  year   = {2026},
  eprint = {2612.25314},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/pdf/2612.25314}
}
```

## Acknowledgements

We thank [Wan2.1](https://github.com/Wan-Video/Wan2.1), [Self Forcing](https://github.com/guandeh17/Self-Forcing), [Causal Forcing](https://github.com/thu-ml/Causal-Forcing), and [LongLive](https://github.com/NVlabs/LongLive) for their open-source contributions.

## License

Our original code is licensed under [Apache-2.0](LICENSE). Third-party components retain their own licenses. In particular, the LongLive backbones [causal_model.py](wan/modules/causal_model.py) and [causal_model_infinity.py](wan/modules/causal_model_infinity.py) carry [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) notices. Please observe the noncommercial and share-alike terms when using or adapting these components. Model weights and datasets have separate terms.
