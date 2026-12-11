"""Train A1/A2 memory adaptation on cached Wan latents, without critic/T5/VAE.

Each GPU holds frozen teacher/student replicas; only FP32 memory gradients are
synchronized. Model checkpointing reduces A2 activation memory. Run via torchrun.
"""

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from utils.checkpoint_compat import normalize_memory_checkpoint

def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--logdir', type=Path)
    parser.add_argument('--data-root', type=Path)
    parser.add_argument('--teacher-checkpoint', type=Path)
    parser.add_argument('--init-memory', type=Path, help='A1 state.pt used to initialize A2; optimizer/step are NOT inherited')
    parser.add_argument('--resume', type=Path, help='Same-stage state.pt; restore memory, optimizer and next step')
    parser.add_argument('--steps', type=int, help='Absolute adaptation optimizer-step limit')
    parser.add_argument('--max-samples', type=int, default=0, help='Optional dataset cap for a smoke experiment')
    parser.add_argument('--dry-run', action='store_true', help='Check config, paths and ONE small data sample; no model weights/GPU')
    parser.add_argument('--wandb', action='store_true', help='Rank 0 logs reduced scalar metrics to Weights & Biases')
    parser.add_argument('--wandb-project', default='Beyond-the-Window-memory-adaptation')
    parser.add_argument('--wandb-entity', help='Optional W&B team or username; otherwise use your default entity')
    parser.add_argument('--wandb-name', help='Optional display name; defaults to the stage and logdir name')
    return parser.parse_args()


def prepare_config(args):
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    for field, value in (('logdir', args.logdir), ('data_root', args.data_root),
                         ('teacher_checkpoint', args.teacher_checkpoint), ('init_memory', args.init_memory),
                         ('max_steps', args.steps)):
        if value is not None:
            cfg[field] = str(value) if isinstance(value, Path) else value
    if cfg.stage not in ('a1', 'a2'):
        raise ValueError('stage must be a1 or a2')
    for name in ('max_steps', 'frames', 'num_frame_per_block', 'gradient_accumulation_steps', 'save_every',
                 'log_every', 'val_every', 'val_samples', 'text_length'):
        if int(cfg[name]) <= 0:
            raise ValueError(f'{name} must be positive')
    if (args.max_samples < 0 or not 0 <= int(cfg.seed) < 2**32 or int(cfg.warmup_steps) < 0
            or not 0 < float(cfg.min_lr) <= float(cfg.lr) or float(cfg.grad_clip) <= 0):
        raise ValueError('Invalid seed, sample limit or optimizer settings')
    mem, model = cfg.memory_kwargs, cfg.model_kwargs
    if (mem.get('type') != 'direct' or mem.get('state_type') != 'vda'
            or mem.get('write_policy') not in ('on_eviction', 'on_commit') or mem.get('output_gate') != 'vdn'
            or mem.get('param_dtype') != 'float32' or not model.get('direct_memory', False)):
        raise ValueError('Adaptation requires gated FP32 direct VDA with on_eviction or on_commit writes')
    if (not isinstance(mem.get('write_sink', True), bool) or mem.get('memory_recache', False)
            or (not mem.get('write_sink', True) and mem.write_policy != 'on_commit')):
        raise ValueError('Adaptation requires memory_recache=false; write_sink=false is only for on_commit')
    if cfg.frames % cfg.num_frame_per_block or cfg.frames <= model.local_attn_size + model.sink_size:
        raise ValueError('Need block-aligned video length beyond sink+recent for memory supervision')
    if cfg.stage == 'a2' and not args.resume and not cfg.get('init_memory'):
        raise ValueError('A2 requires --init-memory pointing to an A1 state.pt')
    for field in ('teacher_checkpoint', 'data_root'):
        path = Path(cfg[field]).expanduser().resolve(strict=True)
        cfg[field] = str(path)
    if not Path(cfg.teacher_checkpoint).is_file() or not Path(cfg.data_root).is_dir():
        raise ValueError('Invalid teacher checkpoint or dataset directory')
    initial = args.resume or (cfg.get('init_memory') if cfg.stage == 'a2' else None)
    if initial and not Path(initial).is_file():
        raise FileNotFoundError(initial)
    cfg.logdir = str(Path(cfg.logdir).resolve())
    cfg.max_samples = args.max_samples
    return cfg


def learning_rate(step, cfg):
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / max(1, cfg.warmup_steps)
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
    return cfg.min_lr + (cfg.lr - cfg.min_lr) * (1 + math.cos(math.pi * progress)) / 2


def adaptation_contract(cfg, teacher_key, dataset_digest, world_size):
    from omegaconf import OmegaConf
    from utils.vbench_generation import artifact_identity
    return dict(version=1, teacher=artifact_identity(cfg.teacher_checkpoint), teacher_key=teacher_key,
                model_name=cfg.model_name, model_kwargs=OmegaConf.to_container(cfg.model_kwargs, resolve=True),
                memory_kwargs=OmegaConf.to_container(cfg.memory_kwargs, resolve=True),
                denoising_step_list=list(cfg.denoising_step_list), frames=cfg.frames,
                block=cfg.num_frame_per_block, latent_shape=list(cfg.latent_shape), text_length=cfg.text_length,
                context='dataset_clean_t0_no_add_noise', teacher_attention='full_past_absolute_rope',
                targets='one_uniformly_sampled_history_block_per_sample',
                data_root=cfg.data_root, dataset_digest=dataset_digest, world_size=world_size,
                seed=cfg.seed, accumulation=cfg.gradient_accumulation_steps)


def normalized_adaptation_contract(contract):
    if not isinstance(contract, dict):
        return contract
    result = copy.deepcopy(contract)
    memory = result.get('memory_kwargs')
    if isinstance(memory, dict):
        memory.setdefault('write_sink', True)
        memory.setdefault('memory_recache', False)
    return result


def restore_adaptation(state, bank, optimizer, cfg, contract, resume=False):
    if not isinstance(state, dict) or state.get('format') != 'causal_memory_adaptation_v1':
        raise ValueError('Expected adaptation state.pt, not a DMD/full checkpoint')
    source = normalized_adaptation_contract(state.get('contract', {}))
    contract = normalized_adaptation_contract(contract)
    if resume:
        if state.get('stage') != cfg.stage or source != contract:
            raise ValueError('Same-stage resume contract mismatch (model, data, seed, world size or protocol)')
        expected = {key: cfg[key] for key in ('lr', 'min_lr', 'warmup_steps', 'max_steps', 'grad_clip', 'beta1', 'beta2', 'weight_decay')}
        if state.get('optimizer_config') != expected:
            raise ValueError('Resume optimizer/schedule mismatch; start a new experiment instead')
    else:
        if cfg.stage != 'a2' or state.get('stage') != 'a1':
            raise ValueError('A2 initialization must come from A1')
        for key in ('teacher', 'teacher_key', 'model_name', 'model_kwargs', 'memory_kwargs', 'denoising_step_list',
                    'block', 'latent_shape', 'text_length', 'context', 'teacher_attention'):
            if source.get(key) != contract.get(key):
                raise ValueError(f'A1 to A2 protocol mismatch: {key}')
    bank.load_state_dict(state['memory'], strict=True)
    if resume:
        optimizer.load_state_dict(state['optimizer'])
        return int(state['adaptation_step'])
    return 0


def load_causal_base(checkpoint, teacher, student, key='auto'):
    if not isinstance(checkpoint, dict):
        raise ValueError('Expected a Causal Forcing checkpoint dictionary')
    if key == 'auto':
        key = next((name for name in ('generator', 'model', 'generator_ema') if name in checkpoint), None)
    if key is None or key not in checkpoint or not isinstance(checkpoint[key], dict):
        raise ValueError('No selected teacher state dict in Causal Forcing checkpoint')
    base = {name.replace('_fsdp_wrapped_module.', ''): value for name, value in checkpoint[key].items()}
    if any('state_memory' in name for name in base):
        raise ValueError('Use the original Causal Forcing checkpoint, not an learned memory checkpoint')
    teacher.load_state_dict(base, strict=True)
    student.load_state_dict(base, strict=True)
    return key


def training_seed(seed, step, world, accumulation, rank, micro):
    return (seed + step * world * accumulation + rank * accumulation + micro) % 2**32


def choose_sample(length, starts, times, seed):
    import torch
    rng = torch.Generator().manual_seed(seed)
    return (int(torch.randint(length, (), generator=rng)), starts[int(torch.randint(len(starts), (), generator=rng))],
            times[int(torch.randint(len(times), (), generator=rng))])


def checkpoint_payload(bank, optimizer, cfg, contract, step):
    import torch
    memory = {key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
              for key, value in bank.state_dict().items()}
    return dict(format='causal_memory_adaptation_v1', stage=cfg.stage, adaptation_step=step,
                memory=memory, optimizer=optimizer.state_dict(), contract=contract,
                optimizer_config={key: cfg[key] for key in ('lr', 'min_lr', 'warmup_steps', 'max_steps', 'grad_clip',
                                                          'beta1', 'beta2', 'weight_decay')})


def export_generator(teacher, memory, cfg, step):
    import torch
    generator = {key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
                 for key, value in teacher.state_dict().items()}
    generator.update({'model.state_memory.' + key: value for key, value in memory.items()})
    return dict(generator=generator, step=0, adaptation_stage=cfg.stage, adaptation_step=step,
                adaptation_teacher=cfg.teacher_checkpoint)


def start_wandb(args, cfg, rank, world, start_step):
    if rank != 0 or not args.wandb:
        return None
    try:
        import wandb
        # Explicitly select scalar experiment metadata; never upload credentials or sample contents.
        metadata = {key: cfg[key] for key in ('stage', 'frames', 'seed', 'gradient_accumulation_steps',
                                             'max_steps', 'lr', 'min_lr', 'warmup_steps', 'grad_clip')}
        metadata.update(world_size=world, start_step=start_step,
                        loss_definition='mean_layer_relative_squared_error' if cfg.stage == 'a1' else 'velocity_mse')
        run = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                         name=args.wandb_name or f'{cfg.stage}-{Path(cfg.logdir).name}',
                         dir=cfg.logdir, config=metadata, settings=wandb.Settings(init_timeout=30))
        run.define_metric('adaptation_step')
        for pattern in ('train/*', 'val/*', 'optimizer/*'):
            run.define_metric(pattern, step_metric='adaptation_step')
        print(f'[W&B] {run.url or "Offline run; sync the local wandb directory later"}', flush=True)
        return run
    except Exception as exc:
        print(f'[W&B] Initialization failed ({type(exc).__name__}); continuing with metrics.jsonl. '
              'Check wandb installation/login or use WANDB_MODE=offline.', flush=True)
        return None


def wandb_metrics(row):
    metrics = {'adaptation_step': row['step'], 'train/loss': row['loss'],
               'train/grad_norm': row['grad_norm'], 'optimizer/lr': row['lr']}
    if 'val_loss' in row:
        metrics['val/loss'] = row['val_loss']
    return metrics


def main():
    args = parse_args()
    os.chdir(ROOT)
    cfg = prepare_config(args)
    print(f'[Adaptation] stage={cfg.stage}; teacher={cfg.teacher_checkpoint}; frames={cfg.frames}; steps={cfg.max_steps}', flush=True)
    if args.dry_run:
        from utils.adaptation_dataset import discover_samples, WanAdaptationDataset
        sample_paths = discover_samples(cfg.data_root, 1)
        sample = WanAdaptationDataset(cfg.data_root, sample_paths, cfg.frames, cfg.latent_shape, cfg.text_length)[0]
        print(f'[DRY RUN] sample={sample["sample_id"]}; latent={tuple(sample["latents"].shape)}; text={tuple(sample["prompt_embeds"].shape)}')
        print('[DRY RUN PASS] No model weights loaded. No GPU work or output files.')
        return
    import torch
    import torch.distributed as dist
    from utils.distributed import launch_distributed_job, sync_module_gradients
    from utils.adaptation_dataset import discover_samples, validation_sample, WanAdaptationDataset
    from utils.memory_adaptation import CausalMemoryAdaptation, target_starts, adaptation_times, noisy_block
    from utils.vbench_generation import run_lock
    if not torch.cuda.is_available() or 'LOCAL_RANK' not in os.environ:
        raise RuntimeError('Run with torchrun in a CUDA training container')
    launch_distributed_job()
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    dtype = torch.bfloat16
    lock = None
    engine = None
    wandb_run = None
    wandb_logging = False
    try:
        error = [None]
        if rank == 0:
            try:
                candidate_lock = run_lock(cfg.logdir)
                candidate_lock.__enter__()
                lock = candidate_lock
                if not args.resume and any(p.name != '.generation.lock' for p in Path(cfg.logdir).iterdir()):
                    raise FileExistsError('Output directory is not empty; choose a new logdir or explicitly --resume state.pt')
            except Exception as exc:
                error[0] = str(exc)
        dist.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(error[0])
        paths, error = [None], [None]
        if rank == 0:
            try:
                paths[0] = discover_samples(cfg.data_root, cfg.max_samples)
            except Exception as exc:
                error[0] = str(exc)
        dist.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(error[0])
        dist.broadcast_object_list(paths, src=0)
        samples = paths[0]
        digest = hashlib.sha256('\n'.join(samples).encode()).hexdigest()
        train = WanAdaptationDataset(cfg.data_root, [p for p in samples if not validation_sample(p)],
                                     cfg.frames, cfg.latent_shape, cfg.text_length)
        val = WanAdaptationDataset(cfg.data_root, [p for p in samples if validation_sample(p)],
                                   cfg.frames, cfg.latent_shape, cfg.text_length)
        if rank == 0:
            print(f'[Data] train={len(train)} validation={len(val)}; replicas={world}; batch=1/rank; accumulation={cfg.gradient_accumulation_steps}', flush=True)
        from utils.wan_wrapper import WanDiffusionWrapper
        from model.direct_memory import DirectMemory
        torch.manual_seed(cfg.seed)
        teacher = WanDiffusionWrapper(model_name=cfg.model_name, timestep_shift=cfg.model_kwargs.timestep_shift,
                                      is_causal=True, local_attn_size=-1, sink_size=0)
        student = WanDiffusionWrapper(model_name=cfg.model_name, is_causal=True, **dict(cfg.model_kwargs))
        checkpoint = normalize_memory_checkpoint(torch.load(cfg.teacher_checkpoint, map_location='cpu', weights_only=True, mmap=True))
        teacher_key = load_causal_base(checkpoint, teacher, student, cfg.get('teacher_weight_key', 'auto'))
        del checkpoint
        teacher.requires_grad_(False).eval().to(device=device, dtype=dtype)
        student.requires_grad_(False).eval().to(device=device, dtype=dtype)
        bank = DirectMemory(cfg.memory_kwargs).to(device=device)
        bank.configure_attention(cfg.model_kwargs.local_attn_size, cfg.model_kwargs.sink_size, cfg.model_kwargs.relative_rope_pmax)
        object.__setattr__(student.model, 'state_memory', bank)
        if cfg.stage == 'a2' and cfg.gradient_checkpointing:
            student.enable_gradient_checkpointing()
        engine = CausalMemoryAdaptation(teacher, student, bank, cfg.stage, cfg.num_frame_per_block,
                                        cfg.model_kwargs.local_attn_size, cfg.model_kwargs.sink_size)
        if any(p.dtype != torch.float32 for p in bank.parameters()):
            raise RuntimeError('Memory parameters must stay FP32')
        optimizer = torch.optim.AdamW(bank.optimizer_param_groups(cfg.lr), betas=(float(cfg.beta1), float(cfg.beta2)),
                                      weight_decay=cfg.weight_decay, foreach=False)
        contract = adaptation_contract(cfg, teacher_key, digest, world)
        step = 0
        initial = args.resume or (cfg.get('init_memory') if cfg.stage == 'a2' else None)
        if initial:
            state = normalize_memory_checkpoint(torch.load(initial, map_location='cpu', weights_only=True))
            step = restore_adaptation(state, bank, optimizer, cfg, contract, resume=bool(args.resume))
            del state
        if step >= cfg.max_steps:
            raise ValueError(f'Checkpoint already reached {step} updates; max_steps={cfg.max_steps}')
        for p in bank.parameters():
            dist.broadcast(p.data, src=0)
        times = adaptation_times(teacher.scheduler, cfg.denoising_step_list)
        starts = target_starts(cfg.frames, cfg.num_frame_per_block, cfg.model_kwargs.local_attn_size, cfg.model_kwargs.sink_size)
        if rank == 0:
            print(f'[Train] teacher_key={teacher_key}; times={times.tolist()}; target_starts={starts}; memory only, SWA gates frozen', flush=True)
            print('[Train] Frozen backbone replicas, not FSDP; no critic, VAE or text encoder loaded.', flush=True)

        def sample_step(dataset, seed, backward):
            index, target_start, time = choose_sample(len(dataset), starts, times, seed)
            item = dataset[index]
            torch.manual_seed(seed)
            clean = item['latents'].unsqueeze(0).to(device=device, dtype=dtype)
            text = item['prompt_embeds'].unsqueeze(0).to(device=device, dtype=dtype)
            noisy, timestep = noisy_block(clean[:, target_start:target_start + cfg.num_frame_per_block], time, teacher.scheduler)
            return engine.sample(clean, text, target_start, noisy, timestep, backward=backward,
                                 loss_scale=1 / cfg.gradient_accumulation_steps if backward else 1)['loss']

        def collective_save(completed):
            error = [None]
            if rank == 0:
                try:
                    directory = Path(cfg.logdir) / f'checkpoint_model_{completed:06d}'
                    directory.mkdir(exist_ok=True)
                    state = checkpoint_payload(bank, optimizer, cfg, contract, completed)
                    for filename, value in (('model.pt', export_generator(teacher, state['memory'], cfg, completed)),
                                            ('state.pt', state)):
                        target = directory / filename
                        temporary = directory / (filename + '.tmp')
                        if target.exists():
                            raise FileExistsError(target)
                        try:
                            torch.save(value, temporary)
                            os.replace(temporary, target)
                        finally:
                            temporary.unlink(missing_ok=True)
                    print(f'[Saved] {directory}; model.pt for DMD/inference (step=0), state.pt for adaptation', flush=True)
                except Exception as exc:
                    error[0] = f'{type(exc).__name__}: {exc}'
            dist.broadcast_object_list(error, src=0)
            if error[0]:
                raise RuntimeError(error[0])

        wandb_run = start_wandb(args, cfg, rank, world, step)
        wandb_logging = wandb_run is not None
        dist.barrier()
        for current in range(step, cfg.max_steps):
            optimizer.zero_grad(set_to_none=True)
            train_loss = 0.0
            for micro in range(cfg.gradient_accumulation_steps):
                seed = training_seed(cfg.seed, current, world, cfg.gradient_accumulation_steps, rank, micro)
                train_loss += sample_step(train, seed, True) / cfg.gradient_accumulation_steps
            valid = torch.tensor(int(all(p.grad is None or torch.isfinite(p.grad).all() for p in bank.parameters())), device=device)
            dist.all_reduce(valid, op=dist.ReduceOp.MIN)
            if not valid.item():
                raise FloatingPointError('Non-finite memory gradients; no optimizer update performed')
            sync_module_gradients(bank)
            if not any(p.grad is not None for p in bank.parameters() if p.requires_grad):
                raise RuntimeError('No memory gradients')
            rate = learning_rate(current, cfg)
            bank.configure_optimizer_lrs(optimizer, rate)
            if cfg.stage == 'a1':
                norms = [torch.nn.utils.clip_grad_norm_([p for p in layer.parameters() if p.requires_grad], cfg.grad_clip,
                                                       error_if_nonfinite=True) for layer in bank.layers]
                grad_norm = float(torch.stack(norms).max())
            else:
                grad_norm = float(torch.nn.utils.clip_grad_norm_([p for p in bank.parameters() if p.requires_grad],
                                                                cfg.grad_clip, error_if_nonfinite=True))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            completed = current + 1
            metrics = torch.tensor([train_loss, grad_norm], device=device, dtype=torch.float64)
            dist.all_reduce(metrics)
            metrics /= world
            row = dict(step=completed, loss=float(metrics[0]), grad_norm=float(metrics[1]), lr=rate)
            if completed % cfg.val_every == 0 or completed == cfg.max_steps:
                value = sum(sample_step(val, (cfg.seed + 100000000 + rank * cfg.val_samples + index) % 2**32, False)
                            for index in range(cfg.val_samples)) / cfg.val_samples
                value = torch.tensor(value, device=device, dtype=torch.float64)
                dist.all_reduce(value)
                row['val_loss'] = float(value / world)
            if rank == 0 and (completed % cfg.log_every == 0 or 'val_loss' in row or completed == 1):
                line = json.dumps(row, allow_nan=False)
                print(f'[{cfg.stage.upper()}] {line}', flush=True)
                with (Path(cfg.logdir) / 'metrics.jsonl').open('a') as stream:
                    stream.write(line + '\n')
                if wandb_logging:
                    try:
                        wandb_run.log(wandb_metrics(row))
                    except Exception as exc:
                        print(f'[W&B] Logging failed ({type(exc).__name__}); disabling remote logging, metrics.jsonl remains active.', flush=True)
                        wandb_logging = False
            if completed % cfg.save_every == 0 or completed == cfg.max_steps:
                collective_save(completed)
    finally:
        if engine is not None:
            engine.close()
        if lock is not None:
            lock.__exit__(None, None, None)
        if dist.is_initialized():
            dist.destroy_process_group()
        if wandb_run is not None:
            try:
                wandb_run.finish(exit_code=1 if sys.exc_info()[0] is not None else 0)
            except Exception as exc:
                print(f'[W&B] Finish failed ({type(exc).__name__}); local metrics remain available.', flush=True)


if __name__ == '__main__':
    main()
