"""Mixed-DMD protocol and GT-prefix rollout. No optimizer updates inside branch A."""

from contextlib import contextmanager
import math

import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from utils.stream_cache import direct_memory_bank, release_direct_pipeline_cache


def validate_config(cfg):
    mode = cfg.get('train_recache_mode', 'full')
    if mode not in ('full', 'none'):
        raise ValueError('train_recache_mode must be full or none')
    local_only = bool(cfg.model_kwargs.get('local_kv_only', False))
    if mode == 'none' and ((not local_only and cfg.memory_kwargs.get('write_policy') != 'on_commit')
                           or cfg.get('apr_enabled', False)):
        raise ValueError('Mixed-DMD none mode requires on_commit memory and APR disabled')
    cfg.train_recache_mode = mode
    opts = OmegaConf.to_container(cfg.mixed_dmd, resolve=True)
    probability = opts['a_probability']
    if not isinstance(probability, (int, float)) or not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError('a_probability must be in [0,1]')
    for key in ('n_choices', 'k_choices'):
        values = opts[key]
        if not values or any(not isinstance(v, int) or isinstance(v, bool) for v in values) or len(set(values)) != len(values):
            raise ValueError(f'{key} must be a nonempty unique integer list')
    if any(n < 3 or n % 3 for n in opts['n_choices']) or any(k < 0 for k in opts['k_choices']):
        raise ValueError('N must be positive block-aligned latent frames; K must be nonnegative')
    if opts['history_grad_frames'] < 0 or opts['history_grad_frames'] % 3:
        raise ValueError('history_grad_frames must be a nonnegative multiple of 3')
    if opts['max_episode_frames'] % 3 or opts['max_episode_frames'] > 999:
        raise ValueError('A max_episode_frames must be block aligned and within RoPE limits')
    if not all(any(n + 18 * (k + 1) <= opts['max_episode_frames'] for k in opts['k_choices']) for n in opts['n_choices']):
        raise ValueError('Every N must admit at least one K and a target window')
    if (cfg.batch_size != 1 or cfg.gradient_accumulation_steps < 1
            or list(cfg.image_or_video_shape[:1]) != [1] or list(cfg.image_or_video_shape[2:]) != [16, 60, 104]):
        raise ValueError('Mixed v1 requires batch_size=1 and image_or_video_shape=[1,T,16,60,104]')
    if not isinstance(cfg.seed, int) or cfg.seed <= 0:
        raise ValueError('Use an explicit positive seed for reproducible mixed resume')
    if not math.isfinite(opts.get('memory_grad_clip', 1.0)) or opts.get('memory_grad_clip', 1.0) <= 0:
        raise ValueError('memory_grad_clip must be finite and positive')
    if (not cfg.streaming_training or cfg.distribution_loss != 'dmd_switch'
            or cfg.get('ar_score', {}).get('enabled', False) or cfg.get('i2v', False)):
        raise ValueError('Mixed v1 requires streaming dmd_switch, bidirectional scores, T2V')
    if (cfg.streaming_chunk_size != 21 or cfg.streaming_min_new_frame != 18 or cfg.num_frame_per_block != 3
            or not cfg.train_first_chunk or cfg.context_noise != 0 or cfg.streaming_max_length < 39
            or cfg.get('streaming_possible_max_length') is not None):
        raise ValueError('Mixed v1 requires clean 3-frame blocks, first21/next18 streaming windows and fixed B length >=39')
    mem = cfg.memory_kwargs
    policy = mem.get('write_policy')
    valid_write = ((policy == 'on_commit' and mem.get('write_sink', True) is False)
                   or (policy == 'on_eviction' and mem.get('write_sink', True) is True))
    if local_only:
        if (mem.get('enabled', False) or not cfg.model_kwargs.get('direct_memory', False)
                or cfg.get('allow_memory_recache_init', False) or cfg.get('apr_enabled', False)):
            raise ValueError('local_kv_only requires disabled memory and no memory migration or APR')
    elif (not cfg.model_kwargs.get('direct_memory', False) or not valid_write
            or not mem.get('enabled', False) or mem.get('type') != 'direct'
            or mem.get('state_type') != 'vda' or mem.get('vda_profile', 'adapter') != 'adapter'
            or not mem.memory_recache or mem.bptt_clips != 1):
        raise ValueError('Mixed v1 requires adapter VDA recache with on_commit/write_sink=false or on_eviction (omit write_sink), and bptt_clips=1')
    if (not cfg.get('adapter') or not cfg.adapter.get('apply_to_critic', False)
            or cfg.get('freeze_generator_backbone', False)):
        raise ValueError('Mixed v1 trains generator/critic LoRA + memory on both branches')
    if not cfg.init_from_ema or (not local_only and not cfg.allow_memory_recache_init):
        raise ValueError('Mixed v1 uses an EMA full base and explicit recache migration')
    if cfg.get('use_one_logger', False):
        raise ValueError('Mixed trainer uses metrics.jsonl/W&B; pass --no-one-logger')
    if cfg.dfake_gen_update_ratio < 1 or cfg.log_iters < 1:
        raise ValueError('Invalid update/save intervals')
    if opts.get('max_data_retries', 32) < 1:
        raise ValueError('max_data_retries must be positive')
    if 'gt_fm' in opts:
        from utils.gt_flow_matching import validate_gt_fm
        fm = validate_gt_fm(opts['gt_fm'])
        if fm['enabled'] and policy != 'on_commit':
            raise ValueError('GT FM is only supported with on_commit/no-sink; eviction mixed DMD requires GT FM disabled')
    return opts


def synchronized_choice(values, rng, device):
    index = rng.randrange(len(values))
    if dist.is_initialized():
        payload = torch.tensor(index, device=device, dtype=torch.long)
        dist.broadcast(payload, src=0)
        index = payload.item()
    return values[index]


def feasible_nk(length, opts):
    """Keep complete GT targets whenever FM is enabled, including critic-only A."""
    limit = opts['max_episode_frames']
    if opts.get('gt_fm', {}).get('enabled', False):
        limit = min(limit, length)
    pairs = {}
    for n in opts['n_choices']:
        if n <= length:
            choices = [k for k in opts['k_choices'] if n + 18 * (k + 1) <= limit]
            if choices:
                pairs[n] = choices
    return pairs


def choose_nk(length, opts, rng, device):
    if dist.is_initialized():
        tensor = torch.tensor(length, dtype=torch.long, device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.MIN)
        length = tensor.item()
    available = feasible_nk(length, opts)
    if not available:
        raise ValueError('No common feasible N/K with a complete target across ranks')
    n = synchronized_choice(list(available), rng, device)
    k = synchronized_choice(available[n], rng, device)
    return n, k


@contextmanager
def full_denoising(pipeline):
    previous = pipeline.last_step_only
    pipeline.last_step_only = True
    try:
        yield
    finally:
        pipeline.last_step_only = previous


def release_episode(runner):
    runner._clear_cache_gradients()
    bank = direct_memory_bank(runner.generator)
    if bank is not None:
        bank.reset()
    release_direct_pipeline_cache(runner.inference_pipeline)
    runner.reset_state()


def gt_prefix_rollout(runner, prefix, k, conditional, unconditional, prompt, history_grad_frames=21, requires_grad=True,
                      capture_target_history=False):
    """Prefill blocks causally; intermediate samples are detached full-step rollouts.

    Keep writer BPTT over updates triggered in the last W history frames, without
    differentiating through generated pixels or GT hidden extraction. For eviction,
    these updates archive older clean KV leaving the recent window, not current KV.
    Score window is the original first-frame-reencoded 21-frame window, with only
    18 new frames supervised. Caller computes one G or C loss then releases the episode.
    """
    pipe = runner.inference_pipeline
    bank = direct_memory_bank(pipe.generator)
    n = prefix.shape[1]
    block = runner.num_frame_per_block
    local_only = getattr(pipe.generator, 'local_kv_only', False)
    valid_write = (bank is None and local_only) or (bank is not None and not local_only and
                  ((bank.write_policy == 'on_commit' and not bank.write_sink) or bank.write_policy == 'on_eviction'))
    if bank is None:
        history_grad_frames = 0
    if n < block or n % block or k < 0 or not valid_write or runner.ar_score_enabled:
        raise ValueError('A requires block-aligned GT prefix, nonnegative K and on_commit/no-sink or on_eviction memory')
    if capture_target_history and (bank is None or bank.write_policy != 'on_commit'):
        raise ValueError('GT FM target-history capture currently requires on_commit/no-sink memory')
    end_history = n + k * 18
    grad_start = max(0, end_history - history_grad_frames)
    release_episode(runner)
    runner.setup_sequence(conditional, unconditional, temp_max_length=end_history + 18, text_prompts=prompt)
    pipe._set_all_modules_max_attention_size(pipe.local_attn_size)
    pipe.generator.model.local_attn_size = int(pipe.local_attn_size)
    suffix = prefix[:, :0].detach()
    for start in range(0, n, block):
        clean = prefix[:, start:start + block].detach()
        with torch.no_grad():
            pipe.generator(noisy_image_or_video=clean, conditional_dict=conditional,
                timestep=torch.zeros((prefix.shape[0], block), device=prefix.device, dtype=torch.long),
                kv_cache=pipe.kv_cache1, crossattn_cache=pipe.crossattn_cache,
                current_start=start * pipe.frame_seq_length, memory_commit=True,
                memory_grad=requires_grad and start >= grad_start and history_grad_frames > 0)
        suffix = torch.cat((suffix, clean), dim=1)[:, -21:].detach().clone()
    with full_denoising(pipe), torch.no_grad():
        for start in range(n, end_history, block):
            noise = torch.randn((prefix.shape[0], block, *prefix.shape[2:]), device=prefix.device, dtype=prefix.dtype)
            generated, _, _ = pipe.generate_chunk_with_cache(noise, conditional, current_start_frame=start,
                requires_grad=False, memory_grad_start_frame=grad_start if requires_grad and history_grad_frames > 0 else None)
            suffix = torch.cat((suffix, generated.detach()), dim=1)[:, -21:].detach().clone()
    runner.state['current_length'] = end_history
    runner.state['previous_frames'] = suffix
    if 'recache_frames' in runner.state:
        horizon = bank.memory_recache_frames if bank is not None else 21
        runner.state['recache_frames'] = suffix[:, -horizon:].detach().clone()
    history = None
    if capture_target_history:
        from utils.gt_flow_matching import snapshot_target_history
        history = snapshot_target_history(pipe)
    chunk, info = runner.generate_next_chunk(requires_grad=requires_grad)
    if history is not None:
        info['target_history'] = history
    info.update(n=n, k=k, history_grad_frames=min(end_history, history_grad_frames) if requires_grad else 0)
    if info['new_frames_generated'] != 18 or chunk.shape[1] != 21:
        raise RuntimeError('A score window must contain 3 historical + 18 new latent frames')
    return chunk, info
