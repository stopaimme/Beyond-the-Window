"""Measure direct-memory output projections during real training, without saving checkpoints.

Run with torchrun in the training environment. --updates counts encoder optimizer
steps, not critic-only iterations. --self-test runs tiny CPU tensors only.
"""

import argparse
import io
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def cpu_copy(tensor):
    import torch
    return tensor.detach().to(device='cpu', dtype=torch.float32, copy=True)


def stats(tensor):
    import torch
    x = tensor.detach().float()
    finite = torch.isfinite(x)
    result = {'numel': x.numel(), 'finite_fraction': finite.float().mean().item(),
              'zero_fraction': (x == 0).float().mean().item()}
    if not bool(finite.all()):
        result.update(norm=None, rms=None, abs_max=None)
    else:
        norm = torch.linalg.vector_norm(x, dtype=torch.float64).item()
        result.update(norm=norm, rms=norm / math.sqrt(x.numel()), abs_max=x.abs().max().item())
    return result


def ratio(numerator, denominator):
    if numerator is None or denominator is None or denominator == 0:
        return None
    return numerator / denominator


def cosine(a, b):
    sa, sb = stats(a), stats(b)
    if sa['norm'] is None or sb['norm'] is None or sa['norm'] == 0 or sb['norm'] == 0:
        return None
    return (a.double().flatten().dot(b.double().flatten()).item() / sa['norm'] / sb['norm'])


def scalar(value):
    return value.item() if hasattr(value, 'item') else value


def clean_json(value):
    if isinstance(value, dict):
        return {k: clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


class OutputProjectionProbe:
    """Observe full, externally replicated memory parameters, never FSDP shards."""

    def __init__(self, trainer, layers, sink=None):
        self.trainer = trainer
        self.bank = trainer.state_memory
        self.optimizer = trainer.encoder_optimizer
        self.sink = sink
        self.updates = 0
        self.before = {}
        self.initial = {}
        self.history = {}
        self.targets = {}
        if self.optimizer is None or not getattr(self.bank, 'is_direct', False):
            raise ValueError('Expected direct memory with its own encoder_optimizer')
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        if any(isinstance(module, FSDP) for module in self.bank.modules()):
            raise ValueError('This probe expects unsharded external memory, as used by this Trainer')
        for index in layers:
            projection = getattr(self.bank.layers[index], 'output_proj', None)
            if projection is None:
                raise ValueError(f'Layer {index} has no separate output_proj')
            for suffix, parameter in projection.named_parameters():
                name = f'layers.{index}.output_proj.{suffix}'
                groups = [group for group in self.optimizer.param_groups
                          if any(p is parameter for p in group['params'])]
                if len(groups) > 1:
                    raise ValueError(f'{name} occurs in multiple optimizer groups')
                for other in (trainer.generator_optimizer, trainer.critic_optimizer):
                    if other is not None and any(p is parameter for group in other.param_groups for p in group['params']):
                        raise ValueError(f'{name} is also owned by another optimizer')
                self.targets[name] = (parameter, groups[0] if groups else None)
                if sink is not None:
                    weight = cpu_copy(parameter)
                    self.initial[name] = weight
                    self.history[name] = []
                    self.emit({'event': 'initial', 'parameter': name, 'shape': list(parameter.shape),
                               'dtype': str(parameter.dtype), 'requires_grad': parameter.requires_grad,
                               'in_optimizer': bool(groups), 'weight': stats(weight),
                               'optimizer': self.optimizer_info(parameter, groups[0] if groups else None)})
        if not self.targets:
            raise ValueError('No output_proj parameters selected')
        self.handles = [self.optimizer.register_step_pre_hook(self.before_step),
                        self.optimizer.register_step_post_hook(self.after_step)]
        self.old_finish = self.bank.finish_diagnostics
        self.bank.finish_diagnostics = self.finish_diagnostics

    def emit(self, row):
        if self.sink is not None:
            self.sink.write(json.dumps(clean_json(row), allow_nan=False) + '\n')
            self.sink.flush()

    def optimizer_info(self, parameter, group):
        state = self.optimizer.state.get(parameter, {})
        return {'step': scalar(state.get('step', 0)),
                'group': group.get('name') if group else None,
                'lr': scalar(group['lr']) if group else None,
                'weight_decay': scalar(group.get('weight_decay', 0)) if group else None,
                'eps': scalar(group.get('eps')) if group else None,
                'betas': group.get('betas') if group else None,
                'exp_avg_dtype': str(state['exp_avg'].dtype) if 'exp_avg' in state else None,
                'exp_avg_sq_dtype': str(state['exp_avg_sq'].dtype) if 'exp_avg_sq' in state else None}

    def before_step(self, optimizer, args, kwargs):
        if self.sink is None:
            return
        for name, (parameter, group) in self.targets.items():
            weight = cpu_copy(parameter)
            grad = cpu_copy(parameter.grad) if parameter.grad is not None else None
            row = {'event': 'update', 'parameter': name, 'update': self.updates + 1,
                   'train_step_before': int(self.trainer.step), 'dtype': str(parameter.dtype),
                   'grad_dtype': str(parameter.grad.dtype) if parameter.grad is not None else None,
                   'requires_grad': parameter.requires_grad, 'in_optimizer': group is not None,
                   'weight_before': stats(weight), 'grad_is_none': grad is None,
                   'grad': stats(grad) if grad is not None else None,
                   'optimizer_before': self.optimizer_info(parameter, group)}
            self.before[name] = (weight, grad, row)

    def after_step(self, optimizer, args, kwargs):
        self.updates += 1
        if self.sink is None:
            return
        changed_layers = 0
        for name, (parameter, group) in self.targets.items():
            before, grad, row = self.before.pop(name)
            after = cpu_copy(parameter)
            delta = after - before
            weight_stats, delta_stats = stats(after), stats(delta)
            changed_fraction = (after != before).float().mean().item()
            row.update(weight_after=weight_stats, delta=delta_stats,
                       delta_to_weight=ratio(delta_stats['norm'], row['weight_before']['norm']),
                       changed_fraction=changed_fraction,
                       weight_norm_change=(weight_stats['norm'] - row['weight_before']['norm']
                                           if weight_stats['norm'] is not None and row['weight_before']['norm'] is not None else None),
                       cosine_delta_weight=cosine(delta, before),
                       cosine_update_negative_grad=cosine(delta, -grad) if grad is not None else None,
                       grad_nonzero_but_unchanged_fraction=((grad != 0) & (after == before)).float().mean().item() if grad is not None else None,
                       optimizer_after=self.optimizer_info(parameter, group))
            self.emit(row)
            self.history[name].append(row)
            changed_layers += changed_fraction > 0
        print(f'[OUTPUT_PROJ] update={self.updates} train_step={self.trainer.step} '
              f'parameters_changed={changed_layers}/{len(self.targets)}', flush=True)

    def finish_diagnostics(self):
        metrics = self.old_finish()
        if self.sink is not None and metrics:
            reads = {key: value for key, value in metrics.items()
                     if any(token in key for token in ('projected', 'memory_rms', 'swa_rms',
                                                       'memory_to_swa', 'vda_gate', 'swa_gate'))}
            self.emit({'event': 'activations', 'update': self.updates,
                       'train_step_after': int(self.trainer.step),
                       'sampling': 'rank0, first history-bearing read per selected layer, batch0, sampled tokens; before optimizer update; may be a no-grad denoising pass',
                       'metrics': reads})
        return metrics

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.bank.finish_diagnostics = self.old_finish
        if self.sink is None:
            return
        for name, (parameter, _) in self.targets.items():
            current = cpu_copy(parameter)
            rows = self.history[name]
            summary = {'event': 'summary', 'parameter': name, 'updates': len(rows),
                       'final_weight': stats(current),
                       'net_change_from_probe_start': stats(current - self.initial[name]),
                       'missing_grad_updates': sum(row['grad_is_none'] for row in rows),
                       'zero_grad_updates': sum(row['grad'] is not None and row['grad']['zero_fraction'] == 1 for row in rows),
                       'zero_change_updates': sum(row['changed_fraction'] == 0 for row in rows),
                       'nonfinite_updates': sum(row['delta']['finite_fraction'] < 1 or
                                                (row['grad'] is not None and row['grad']['finite_fraction'] < 1) for row in rows)}
            self.emit(summary)
        self.before.clear()
        self.initial.clear()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/on_commit_no_sink_dmd_short.yaml')
    parser.add_argument('--checkpoint-path', help='Full checkpoint to inspect; use the exact matching training config')
    parser.add_argument('--lora-ckpt', help='Optional Stage-2 LoRA checkpoint, used with its Stage-1 full checkpoint')
    parser.add_argument('--logdir', help='Separate diagnostic directory; existing output_proj.jsonl will not be overwritten')
    parser.add_argument('--updates', type=int, default=6, help='Number of encoder optimizer steps, including normal intervening critic iterations')
    parser.add_argument('--layers', default='0,15,29', help='Comma-separated layer indices, or all')
    parser.add_argument('--dry-run', action='store_true', help='Read configuration and check paths only; no trainer or weights')
    parser.add_argument('--self-test', action='store_true', help='Validate metrics and hooks with tiny CPU tensors only')
    args = parser.parse_args()
    if not args.self_test and (not args.checkpoint_path or not args.logdir):
        parser.error('--checkpoint-path and --logdir are required')
    if args.updates <= 0:
        parser.error('--updates must be positive')
    return args


def prepare_config(args):
    from omegaconf import OmegaConf
    config = OmegaConf.merge(OmegaConf.load(ROOT / 'configs/default_config.yaml'), OmegaConf.load(args.config))
    if config.trainer != 'score_distillation' or not config.model_kwargs.get('direct_memory', False):
        raise ValueError('Expected the direct-memory score-distillation config')
    if not config.memory_kwargs.get('enabled', False):
        raise ValueError('Memory must be enabled')
    if OmegaConf.select(config, 'ar_score.enabled', default=False):
        raise ValueError('Use your original Wan score config; this probe does not enable TF/AR scores')
    count = int(config.memory_kwargs.num_layers)
    layers = list(range(count)) if args.layers == 'all' else sorted({int(s) for s in args.layers.split(',')})
    if not layers or any(i < 0 or i >= count for i in layers):
        raise ValueError(f'--layers must be within [0, {count - 1}]')
    for field, value in (('generator_ckpt', args.checkpoint_path), ('lora_ckpt', args.lora_ckpt)):
        if value:
            path = Path(value).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            config[field] = str(path)
        elif field == 'lora_ckpt':
            config[field] = None
    if args.lora_ckpt and not config.get('adapter'):
        raise ValueError('--lora-ckpt requires the matching Stage-2 LoRA config')
    if int(config.dfake_gen_update_ratio) <= 0:
        raise ValueError('dfake_gen_update_ratio must be positive')
    config.config_name = 'check_output_proj'
    config.logdir = str(Path(args.logdir).expanduser().resolve())
    config.wandb_save_dir = config.logdir
    config.disable_wandb = True
    config.wandb_key = ''
    config.use_one_logger = False
    config.auto_resume = False
    config.no_save = True
    config.no_visualize = True
    config.vis_interval = -1
    config.memory_kwargs.diagnostics_interval = 1
    config.memory_kwargs.diagnostics_layers = layers
    return config, layers


def self_test():
    import torch
    from torch import nn

    class Bank(nn.Module):
        is_direct = True

        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module()])
            self.layers[0].output_proj = nn.Linear(2, 2, bias=False)

        def finish_diagnostics(self):
            return {'memory_rank0/layer_0/memory_to_swa_projected': 0.01}

    bank = Bank()
    p = bank.layers[0].output_proj.weight
    nn.init.zeros_(p)
    optimizer = torch.optim.AdamW(bank.parameters(), lr=0.01, weight_decay=0.1)
    other = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1)
    trainer = SimpleNamespace(state_memory=bank, encoder_optimizer=optimizer,
                              generator_optimizer=other, critic_optimizer=other, step=0)
    sink = io.StringIO()
    probe = OutputProjectionProbe(trainer, [0], sink)
    p.grad = torch.ones_like(p)
    optimizer.step()
    expected = cpu_copy(p)
    p.grad = None
    trainer.step += 1
    optimizer.step()
    assert torch.equal(expected, cpu_copy(p))
    assert bank.finish_diagnostics()['memory_rank0/layer_0/memory_to_swa_projected'] == 0.01
    probe.close()
    rows = [json.loads(line) for line in sink.getvalue().splitlines()]
    updates = [row for row in rows if row['event'] == 'update']
    assert updates[0]['changed_fraction'] == 1 and updates[0]['delta_to_weight'] is None
    assert math.isclose(updates[0]['delta']['norm'], stats(expected)['norm'])
    assert updates[1]['grad_is_none'] and updates[1]['changed_fraction'] == 0
    assert updates[1]['optimizer_before']['step'] == updates[1]['optimizer_after']['step']
    assert rows[-1]['missing_grad_updates'] == 1 and rows[-1]['zero_change_updates'] == 1
    assert ratio(1, 0) is None and stats(torch.tensor([float('nan')]))['norm'] is None
    assert len(optimizer._optimizer_step_pre_hooks) == 0
    bank = Bank().to(dtype=torch.bfloat16)
    p = bank.layers[0].output_proj.weight
    nn.init.ones_(p)
    trainer.state_memory = bank
    trainer.encoder_optimizer = torch.optim.AdamW(bank.parameters(), lr=1e-8, weight_decay=0)
    sink = io.StringIO()
    probe = OutputProjectionProbe(trainer, [0], sink)
    p.grad = torch.ones_like(p)
    trainer.encoder_optimizer.step()
    probe.close()
    update = next(json.loads(line) for line in sink.getvalue().splitlines() if json.loads(line)['event'] == 'update')
    assert update['grad']['norm'] > 0 and update['changed_fraction'] == 0
    print('[SELF TEST PASS] FP32 update, missing gradient, BF16 rounding, zero norm, JSON and hook cleanup')


def main():
    args = parse_args()
    if args.self_test:
        self_test()
        return
    os.chdir(ROOT)
    config, layers = prepare_config(args)
    rank = int(os.environ.get('RANK', '0'))
    output = Path(config.logdir) / 'output_proj.jsonl'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}; choose a new --logdir')
    if rank == 0:
        print(f'[PROBE] checkpoint={config.generator_ckpt}; lora={config.lora_ckpt}; layers={layers}')
        print(f'[PROBE] write_policy={config.memory_kwargs.get("write_policy", "on_commit")}; '
              f'write_kappa={config.memory_kwargs.get("write_kappa")}; output_gate={config.memory_kwargs.get("output_gate")}')
        print('[PROBE] Preserving training LR, dtype, critic initialization and optimizer restoration. No checkpoints saved.')
    if args.dry_run:
        print('[DRY RUN PASS] No weights read; checkpoint compatibility is validated only by the real trainer.')
        return
    import torch
    import torch.distributed as dist
    from torch.distributed.elastic.multiprocessing.errors import record
    if 'LOCAL_RANK' not in os.environ or not torch.cuda.is_available():
        raise RuntimeError('Run with torchrun in the GPU training container')
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    os.environ['WANDB_MODE'] = 'disabled'

    @record
    def run():
        from trainer import ScoreDistillationTrainer
        trainer = ScoreDistillationTrainer(config)
        start = int(trainer.step)
        stride = int(config.dfake_gen_update_ratio)
        first_update_step = start + (-start) % stride
        end = first_update_step + (args.updates - 1) * stride + 1
        config.max_iters = end - 1
        sink = None
        probe = None
        try:
            if rank == 0:
                output.parent.mkdir(parents=True, exist_ok=True)
                sink = output.open('x', encoding='utf-8')
            probe = OutputProjectionProbe(trainer, layers, sink)
            probe.emit({'event': 'run', 'config': str(Path(args.config).resolve()),
                        'checkpoint': config.generator_ckpt, 'lora_checkpoint': config.lora_ckpt,
                        'start_step': start, 'end_step': end, 'updates_requested': args.updates,
                        'world_size': dist.get_world_size(), 'layers': layers,
                        'write_policy': config.memory_kwargs.get('write_policy', 'on_commit'),
                        'write_kappa': config.memory_kwargs.get('write_kappa'),
                        'output_gate': config.memory_kwargs.get('output_gate'),
                        'gradient_accumulation_steps': trainer.gradient_accumulation_steps,
                        'encoder_optimizer_state_parameters': len(trainer.encoder_optimizer.state),
                        'gradient_sampling': 'after accumulation and distributed averaging, before encoder optimizer; external memory is not clipped by generator FSDP',
                        'delta_sampling': 'actual stored parameter difference; includes optimizer momentum, weight decay and dtype rounding'})
            if rank == 0:
                print(f'[PROBE] {args.updates} encoder updates require {end - start} training iterations; output={output}', flush=True)
                if any(stats(weight)['zero_fraction'] == 1 for weight in probe.initial.values()):
                    print('[PROBE] Some projections start at zero: this probes learning onset, not evidence of converged small corrections.', flush=True)
            trainer.train()
            if probe.updates != args.updates or int(trainer.step) != end:
                raise RuntimeError(f'Unexpected run length: updates={probe.updates}, step={trainer.step}')
            dist.barrier()
            if rank == 0:
                print(f'[PROBE PASS] Observations recorded in {output}; no checkpoint saved.', flush=True)
        finally:
            try:
                if probe is not None:
                    probe.close()
            finally:
                if sink is not None:
                    sink.close()

    try:
        run()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == '__main__':
    main()
