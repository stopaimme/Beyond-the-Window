# Training guide

[Back to README](../README.md) · [Data preparation](installation.md#training-data) · [Configurations](../configs/README.md)

Prepare the training assets and data first, then run commands from the repository root.

## Training

The [configuration index](../configs/README.md) lists the four main training stages,
matching inference settings, and retained ablation recipes. Only these final
recipes are bundled; exploratory variants are excluded.

Run the stages in order. The following commands use **one node with eight GPUs** and disable Weights & Biases logging by default.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export NNODES=1
export NPROC_PER_NODE=8
export PYTHON="$(which python)"
export USE_WANDB=0
```

Some filenames retain the research name `on_commit_no_sink`. Here, **no sink means no sink-memory writes**; the local attention sink is still enabled.

### 1. A1: attention-output adaptation

Train the new state memory to match the frozen teacher's attention outputs:

```bash
bash scripts/train_on_commit_no_sink.sh a1 \
  --data-root "$ADAPT_DATA_ROOT"
```

Configuration: `configs/on_commit_no_sink_a1.yaml`.

Output at step 200:

```text
logs/memory_adaptation/on_commit_no_sink/a1/checkpoint_model_000200/
├── state.pt
└── model.pt
```

### 2. A2: velocity adaptation

Initialize from A1 and align the memory-augmented generator's velocity predictions:

```bash
bash scripts/train_on_commit_no_sink.sh a2 \
  --data-root "$ADAPT_DATA_ROOT" \
  --init-memory logs/memory_adaptation/on_commit_no_sink/a1/checkpoint_model_000200/state.pt
```

Configuration: `configs/on_commit_no_sink_a2_low_lr.yaml`.

Output at step 500: `logs/memory_adaptation/on_commit_no_sink/a2_low_lr/checkpoint_model_000500/model.pt`. This full export initializes short DMD. `state.pt` is used for adaptation initialization/resumption, not as the full generator checkpoint for inference.

### 3. Short-sequence DMD

Jointly train the generator and state memory on short self-generated sequences:

```bash
bash scripts/train_on_commit_no_sink.sh short --no-one-logger
```

Configuration: `configs/on_commit_no_sink_dmd_short.yaml`.

The configuration initializes from the A2 full export and runs for up to 500 iterations. The mixed stage uses the **step-400 short checkpoint**:

```text
logs/memory_adaptation/on_commit_no_sink/dmd_short/checkpoint_model_000400/model.pt
```

### 4. Mixed long-horizon DMD

After preparing the MIRA data and visualization prompts, run the CPU data/configuration preflight, then launch training:

```bash
python scripts/check_mixed_dmd.py \
  --config configs/on_commit_no_sink_mixed_dmd.yaml

bash scripts/train_mixed_dmd.sh
```

Configuration: `configs/on_commit_no_sink_mixed_dmd.yaml`.

This stage initializes from the short step-400 EMA backbone, trains rank-256 LoRA adapters and the state memory, and mixes:

- Real-video-prefix continuations, selected with probability approximately `6/7` at episode boundaries.
- Complete self-generated streaming episodes with a prompt switch, selected otherwise.

This is an **episode-selection probability**, not an optimizer-update or compute ratio. Use the numeric `mixed_dmd.a_probability` field as the source of truth.

Outputs are saved under `logs/memory_adaptation/on_commit_no_sink/dmd_mixed_mira/checkpoint_model_XXXXXX/model.pt`. Mixed checkpoints contain `generator_lora` and `state_memory`, rather than a standalone full generator. The configuration permits up to 5,000 iterations, but checkpoints are saved at complete episode boundaries, so their step numbers need not be exact multiples of the logging interval.

### Logging, resumption, and custom runs

- DMD launchers save console output as `train_<timestamp>.log` inside the run directory. A1/A2 record scalar metrics in `metrics.jsonl`.
- Set `USE_WANDB=1` to enable W&B and configure your credentials/project settings.
- A1/A2 use `--resume /path/to/state.pt` for same-stage recovery. `--init-memory` starts a new adaptation stage without restoring the old optimizer or step.
- DMD automatically resumes from an existing run directory. Use a new log directory for a new experiment; `--checkpoint_path` alone does not override automatic resumption.
- `DRY_RUN=1` prints/checks the training setup without starting GPU training. Adaptation and mixed preflight can still read CPU data samples.
- For multi-node runs, set `NNODES`, `NPROC_PER_NODE`, a shared `RDZV_ENDPOINT=host:port`, and `RDZV_ID`, then launch on every node. Review batch-size and accumulation settings when changing the GPU count.

For a custom short-DMD configuration, use the lower-level launcher because the stage wrapper sets its own `CONFIG` and `LOGDIR`:

```bash
CONFIG=configs/my_short.yaml LOGDIR=logs/my_short \
bash scripts/train_direct_init.sh --no-one-logger
```

The mixed wrapper accepts these overrides directly:

```bash
CONFIG=configs/my_mixed.yaml LOGDIR=logs/my_mixed \
bash scripts/train_mixed_dmd.sh
```

## Experiment logging

The documented shell launchers disable W&B by default. To enable it, run
`wandb login` locally or supply `WANDB_API_KEY` through your environment, then set
`USE_WANDB=1`. Never put a key in YAML, source files, command-line arguments or
version control. Legacy nonempty `wandb_key` configuration values are rejected;
empty placeholders are removed before experiment configuration is logged.
`WANDB_MODE=offline` is respected. `wandb_entity: null` uses your account default.

The optional One Logger integration is disabled by default. Explicitly pass
`--use-one-logger` only if you have independently installed and configured it.
`--no-one-logger` remains accepted for compatibility.
