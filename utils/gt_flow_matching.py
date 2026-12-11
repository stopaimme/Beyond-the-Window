"""Optional A-only GT velocity supervision on an isolated mixed-history cache branch."""

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from utils.stream_cache import StreamCache, direct_memory_bank


DEFAULTS = dict(enabled=False, weight_k0=0.1, weight_kmax=0.01,
                weight_schedule='linear_global_kmax_v1',
                protocol='same_mixed_history_gt_teacher_forced_v1',
                timestep_sampling='uniform_scheduler_index', insufficient_gt='resample')


def validate_gt_fm(options):
    if not isinstance(options, dict) or set(options) - set(DEFAULTS):
        raise ValueError('Unknown gt_fm configuration fields')
    opts = dict(DEFAULTS, **options)
    if not isinstance(opts['enabled'], bool):
        raise ValueError('gt_fm.enabled must be boolean')
    for name in ('weight_k0', 'weight_kmax'):
        value = opts[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError(f'gt_fm.{name} must be finite and nonnegative')
    if opts['weight_kmax'] > opts['weight_k0']:
        raise ValueError('GT FM weight at K_max must not exceed the K=0 weight')
    for name in ('weight_schedule', 'protocol', 'timestep_sampling', 'insufficient_gt'):
        if opts[name] != DEFAULTS[name]:
            raise ValueError(f'Unsupported gt_fm.{name}: {opts[name]}')
    return opts


def fm_weight(options, k, k_max=None):
    """Interpolate by numeric K, using max(config.k_choices), not per-video limits."""
    opts = validate_gt_fm(options)
    if not opts['enabled']:
        return 0.0
    if (not isinstance(k, int) or isinstance(k, bool) or not isinstance(k_max, int)
            or isinstance(k_max, bool) or not 0 <= k <= k_max):
        raise ValueError('FM interpolation requires integer 0 <= K <= global K_max')
    if k == 0:
        return float(opts['weight_k0'])
    if k == k_max:
        return float(opts['weight_kmax'])
    ratio = k / k_max
    return (1 - ratio) * opts['weight_k0'] + ratio * opts['weight_kmax']


def load_gt_target(dataset, record, start, frames, device, dtype):
    """All ranks must have a complete target after length-constrained N/K sampling.

    Do not silently drop FM if data changed or became invalid after sampling.
    Error status is synchronized before any additional FSDP model calls.
    """
    target, status = None, 0
    try:
        target = dataset.target(record, start, frames)
        if target is None:
            status = 1
        else:
            target = target.to(device=device, dtype=dtype)
            if not torch.isfinite(target).all():
                raise ValueError('Non-finite GT after dtype conversion')
    except Exception as exc:
        status = 2
        print(f'[GT FM] invalid target for {record["latent"]}: {exc}', flush=True)
    collective = torch.tensor(status, dtype=torch.long, device=device)
    if dist.is_initialized():
        dist.all_reduce(collective, op=dist.ReduceOp.MAX)
    status = collective.item()
    if status:
        reason = 'insufficient GT despite constrained sampling' if status == 1 else 'invalid GT data'
        raise ValueError(f'GT FM requires a complete valid target on every rank: {reason}')
    return target, status


def _clone_value(value):
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_clone_value(v) for v in value)
    if isinstance(value, dict):
        return {k: _clone_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_value(v) for v in value]
    return value


def snapshot_target_history(pipeline):
    """Independent mutable entries; tensor clones retain the bounded writer graph."""
    bank = direct_memory_bank(pipeline.generator)
    if bank is None or not isinstance(pipeline.kv_cache1, StreamCache) or pipeline.crossattn_cache is None:
        raise ValueError('GT FM requires initialized direct-memory StreamCache')
    with torch.enable_grad():
        return dict(kv=StreamCache([_clone_value(e) for e in pipeline.kv_cache1]),
                    cross=StreamCache([_clone_value(e) for e in pipeline.crossattn_cache]))


def gt_flow_matching_loss(pipeline, history, target, start_frame, conditional):
    """Predict raw GT velocity, then commit only preceding GT blocks on this branch.

    The starting history includes the actual detached K>0 rollout, NOT its GT
    replacement. This is a weak paired auxiliary loss for K>0, not an unbiased
    supervision claim for diverged trajectories. History graphs are shared with
    DMD: sum both G losses and backward once, before critic backward.
    """
    block = pipeline.num_frame_per_block
    if (target.ndim != 5 or target.shape[1] != 18 or block != 3
            or start_frame < block or start_frame % block):
        raise ValueError('GT FM requires 18 raw target latent frames at a positive 3-frame boundary')
    bank = direct_memory_bank(pipeline.generator)
    if bank is None or bank.write_policy != 'on_commit' or bank.write_sink:
        raise ValueError('GT FM requires on_commit/no-sink memory')
    expected_end = start_frame * pipeline.frame_seq_length
    if len(history['kv']) != bank.num_layers or any(e['direct_end'] != expected_end for e in history['kv']):
        raise ValueError('Snapshot is not at the GT target start; do not snapshot after DMD generation')
    scheduler = pipeline.scheduler
    if not hasattr(scheduler, 'training_target') or not hasattr(scheduler, 'timesteps'):
        raise ValueError('GT FM requires a flow-matching scheduler with training_target and timesteps')
    original_kv, original_cross = pipeline.kv_cache1, pipeline.crossattn_cache
    losses = []
    device = target.device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        pipeline.kv_cache1, pipeline.crossattn_cache = history['kv'], history['cross']
        bank.bind(pipeline.kv_cache1)
        # Auxiliary randomness does not perturb future DMD/C or branch sampling.
        with torch.random.fork_rng(devices=devices):
            times = scheduler.timesteps.to(device)
            for offset in range(0, target.shape[1], block):
                clean = target[:, offset:offset + block].detach()
                index = torch.randint(len(times), (target.shape[0],), device=device)
                timestep = times[index, None].expand(-1, block).contiguous()
                noise = torch.randn_like(clean)
                noisy = scheduler.add_noise(clean.flatten(0, 1), noise.flatten(0, 1), timestep.flatten()).unflatten(0, clean.shape[:2])
                velocity_target = scheduler.training_target(clean, noise, timestep).detach()
                absolute = (start_frame + offset) * pipeline.frame_seq_length
                flow, _ = pipeline.generator(noisy_image_or_video=noisy, conditional_dict=conditional, timestep=timestep,
                    kv_cache=pipeline.kv_cache1, crossattn_cache=pipeline.crossattn_cache,
                    current_start=absolute, memory_grad=True)
                losses.append(F.mse_loss(flow.float(), velocity_target.float()))
                if offset + block < target.shape[1]:
                    with torch.no_grad():
                        pipeline.generator(noisy_image_or_video=clean, conditional_dict=conditional,
                            timestep=torch.zeros_like(timestep), kv_cache=pipeline.kv_cache1,
                            crossattn_cache=pipeline.crossattn_cache, current_start=absolute,
                            memory_commit=True, memory_grad=True)
        return torch.stack(losses).mean()
    finally:
        pipeline.kv_cache1, pipeline.crossattn_cache = original_kv, original_cross
        bank.bind(original_kv)
