"""Run Long-DMD with original bidirectional Wan scores for bounded GPU steps."""

import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/ablation_no_mixed_dmd.yaml')
    parser.add_argument('--steps', type=int, default=6, help='Additional optimizer iterations, not an absolute checkpoint step')
    parser.add_argument('--logdir', required=True)
    parser.add_argument('--checkpoint-path', help='Override the Stage-1 student checkpoint')
    parser.add_argument('--dry-run', action='store_true', help='Validate configuration and file existence without importing the trainer or reading weights')
    args = parser.parse_args()
    if args.steps < 1:
        parser.error('--steps must be positive')
    return args


def prepare_config(args):
    from omegaconf import OmegaConf

    config = OmegaConf.merge(OmegaConf.load(ROOT / 'configs/default_config.yaml'), OmegaConf.load(args.config))
    if config.trainer != 'score_distillation' or not config.get('streaming_training', False):
        raise ValueError('This smoke test requires score_distillation with streaming_training')
    config.ar_score = {'enabled': False}
    config.real_name = 'Wan2.1-T2V-14B'
    config.fake_name = 'Wan2.1-T2V-1.3B'
    config.load_base_critic = False
    for name in (config.real_name, config.fake_name):
        model_config = ROOT / 'wan_models' / name / 'config.json'
        if not model_config.is_file():
            raise FileNotFoundError(model_config)
    value = args.checkpoint_path or config.get('generator_ckpt')
    if not value or not Path(value).expanduser().is_file():
        raise FileNotFoundError(f'generator_ckpt: {value}')
    config.generator_ckpt = str(Path(value).expanduser().resolve())
    if int(config.get('gradient_accumulation_steps', 1)) < 2:
        raise ValueError('Use gradient_accumulation_steps >= 2 to exercise log merging')
    config.config_name = 'smoke_wan_long_dmd'
    config.logdir = str(Path(args.logdir).resolve())
    config.wandb_save_dir = config.logdir
    config.disable_wandb = True
    config.use_one_logger = False
    config.auto_resume = False
    config.lora_ckpt = None
    config.no_save = True
    config.no_visualize = True
    config.vis_interval = -1
    config.memory_profile = True
    return config


def main():
    args = parse_args()
    os.chdir(ROOT)
    config = prepare_config(args)
    rank = int(os.environ.get('RANK', '0'))
    if rank == 0:
        print(f'[SMOKE] config={args.config}; original bidirectional Wan scores; TF/AR disabled', flush=True)
        for field, value in (('student', config.generator_ckpt),
                             ('real-score', ROOT / 'wan_models' / config.real_name),
                             ('fake-score', ROOT / 'wan_models' / config.fake_name)):
            print(f'[SMOKE] {field}={value}', flush=True)
        print(f'[SMOKE] steps={args.steps}; accumulation={config.gradient_accumulation_steps}; '
              f'load_base_critic=False; logdir={config.logdir}', flush=True)
        print('[SMOKE] checkpoint saving, visualization, W&B and auto-resume disabled', flush=True)
    if args.dry_run:
        print('[SMOKE] DRY RUN OK: no weights read, no GPU work performed', flush=True)
        return

    import torch
    import torch.distributed as dist
    from torch.distributed.elastic.multiprocessing.errors import record

    if 'LOCAL_RANK' not in os.environ:
        raise RuntimeError('Launch with scripts/smoke_ar_long_dmd.sh or torchrun')
    if not torch.cuda.is_available():
        raise RuntimeError('No CUDA GPU is visible; run this script inside the GPU training container')
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)

    @record
    def run():
        from trainer import ScoreDistillationTrainer

        class SmokeTrainer(ScoreDistillationTrainer):
            def fwdbwd_one_step_streaming(self, train_generator):
                logs = super().fwdbwd_one_step_streaming(train_generator)
                role = 'generator' if train_generator else 'critic'
                for key, value in logs.items():
                    if isinstance(value, torch.Tensor) and not torch.isfinite(value).all().item():
                        raise FloatingPointError(f'{role} returned non-finite {key} at step {self.step}')
                self.smoke_calls[role] += 1
                if self.is_main_process:
                    shapes = {key: tuple(value.shape) for key, value in logs.items()
                              if isinstance(value, torch.Tensor) and 'timestep' in key}
                    print(f'[SMOKE] step={self.step} role={role} backward=OK log_shapes={shapes}', flush=True)
                return logs

        started = time.perf_counter()
        print(f'[SMOKE] rank={rank} device={torch.cuda.get_device_name(local_rank)} loading trainer/weights', flush=True)
        trainer = SmokeTrainer(config)
        trainer.smoke_calls = {'generator': 0, 'critic': 0}
        if trainer.model.ar_score_enabled:
            raise RuntimeError('Expected original Wan scores, but TF AR scores were enabled')
        start_step = int(trainer.step)
        # Trainer stops after incrementing step when step > max_iters.
        config.max_iters = start_step + args.steps - 1
        if rank == 0:
            print(f'[SMOKE] initialization_seconds={time.perf_counter() - started:.1f}; '
                  f'start_step={start_step}; expected_end_step={start_step + args.steps}', flush=True)
        trainer.train()
        if trainer.step != start_step + args.steps:
            raise RuntimeError(f'Unexpected final step: {trainer.step}')
        if not all(trainer.smoke_calls.values()):
            raise RuntimeError('Both generator and critic must run; increase --steps to cover their update schedule')
        dist.barrier()
        if rank == 0:
            print(f'[SMOKE PASS] completed={args.steps}; end_step={trainer.step}; '
                  f'backward_calls_per_rank={trainer.smoke_calls}; '
                  f'total_seconds={time.perf_counter() - started:.1f}; no checkpoints written', flush=True)

    try:
        run()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
