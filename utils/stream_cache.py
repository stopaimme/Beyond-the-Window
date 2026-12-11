"""Stream-owned caches that retain identity across FSDP forward boundaries."""


class StreamCache:
    """An opaque, indexable owner of per-layer cache dictionaries.

    FSDP's input device/dtype traversal reconstructs lists, dicts, tuples and
    dataclasses. Updates to those copies (including new FP32 recurrent states
    with autograd history) do not reach the caller. This plain object passes
    through unchanged; it must be created BEFORE calling the outer FSDP module.

    Entries must be allocated on the owning rank's device by the pipeline.
    FSDP intentionally does not migrate/cast these tensors. Mutable caches must
    not be used directly in checkpoint replay: blocks receive tensor snapshots.
    This is runtime state, not a module or a persistent checkpoint buffer.
    """

    __slots__ = ('_entries',)

    def __init__(self, entries):
        self._entries = list(entries)

    def __len__(self):
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    def __getitem__(self, index):
        return self._entries[index]


def validate_local_kv_checkpoint(config, checkpoint, resume=False):
    from utils.checkpoint_compat import normalize_memory_checkpoint
    checkpoint = normalize_memory_checkpoint(checkpoint)
    local_only = bool(config.model_kwargs.get('local_kv_only', False))
    saved = bool(checkpoint.get('local_kv_only', False))
    if saved and not local_only:
        raise ValueError('A local_kv_only checkpoint cannot resume the memory-enabled method')
    if not local_only:
        return
    has_memory = any(key in checkpoint for key in ('state_memory', 'encoder_optimizer'))
    has_memory = has_memory or any('state_memory' in key
        for branch in ('generator', 'generator_ema', 'model')
        for key in checkpoint.get(branch, {}))
    if has_memory:
        raise ValueError('local_kv_only refuses pretrained memory weights/optimizer; initialize from the original ODE base')
    if resume and not saved:
        raise ValueError('Cannot auto-resume local_kv_only from an untagged checkpoint; use a new logdir')


def release_direct_pipeline_cache(pipeline):
    """Release a finished independent rollout without touching saved tensors.

    Never call at a streaming subclip boundary: that stream still needs its
    history. Removing references is safe even before backward because direct
    blocks/checkpoints own immutable inputs, not this live cache container.
    """
    if pipeline is None or not getattr(pipeline.generator, 'direct_memory', False):
        return
    cache = getattr(pipeline, 'kv_cache1', None)
    bank = getattr(pipeline.generator.model, 'state_memory', None)
    if bank is not None and getattr(bank, '_active_cache', None) is cache:
        bank.reset()
    pipeline.kv_cache1 = None
    pipeline.kv_cache2 = None
    pipeline.crossattn_cache = None


def direct_memory_bank(generator):
    """Resolve the external bank through wrapper, nested FSDP and PEFT forwarding."""
    model = getattr(generator, 'model', generator)
    seen = set()
    while model is not None and id(model) not in seen:
        seen.add(id(model))
        bank = getattr(model, 'state_memory', None)
        if getattr(bank, 'is_direct', False):
            return bank
        if hasattr(model, '_fsdp_wrapped_module'):
            model = model._fsdp_wrapped_module
        elif hasattr(model, 'base_model'):
            model = model.base_model
        else:
            model = getattr(model, 'model', None)
    return None


def prepare_direct_recache_base(generator, state, config):
    """Explicit full base initialization only; Stage-2 memory still loads strictly."""
    from utils.checkpoint_compat import normalize_memory_checkpoint
    state = normalize_memory_checkpoint(state)
    if not getattr(config, 'allow_memory_recache_init', False):
        return state
    if not getattr(config, 'adapter', None):
        raise ValueError('allow_memory_recache_init is only for a full base used with Stage-2 LoRA')
    bank = direct_memory_bank(generator)
    if bank is None:
        raise ValueError('No direct memory bank for recache base initialization')
    return bank.prepare_recache_base_state(state, prefix='model.state_memory.')


def direct_sink_frames(generator):
    if not getattr(generator, 'direct_memory', False):
        return 0
    model = getattr(generator, 'model', None)
    return int(getattr(model, 'direct_sink_size', 0))


def attention_cache_frames(generator, local_frames):
    """Direct local_frames means recent INCLUDING current, sink is additional."""
    return int(local_frames) + direct_sink_frames(generator)


def rebuild_direct_recent_memory(pipeline, bank, frames, current_end_frame, conditional_dict, memory_grad=False,
                                 *, rebuild_memory=True):
    """Rebuild from a bounded clean suffix, keeping the original sink byte-for-byte.

    By default, commits rebuild memory and forget outside-suffix history.
    Inference-only rebuild_memory=False refreshes the same suffix's local KV
    through memory_replay: no memory readout, reset, write or committed-cursor change.
    Raw latent t=0 replay draws no noise in either mode.
    """
    import torch
    if bank is None:
        if not getattr(pipeline.generator, 'local_kv_only', False):
            raise ValueError('Missing memory bank outside local_kv_only ablation')
        rebuild_memory, memory_grad = False, False
    if not rebuild_memory and memory_grad:
        raise ValueError('Local-only suffix replay is an inference-only ablation')
    block = int(pipeline.num_frame_per_block)
    sink = direct_sink_frames(pipeline.generator)
    recent = int(pipeline.local_attn_size)
    horizon = bank.memory_recache_frames if bank is not None else 21
    layers = bank.num_layers if bank is not None else len(pipeline.kv_cache1)
    tpf = int(pipeline.frame_seq_length)
    if (block <= 0 or tpf <= 0 or current_end_frame < 0 or recent < block
            or sink % block or recent % block or horizon % block or current_end_frame % block
            or horizon <= recent):
        raise ValueError('Recent rebuild needs block-aligned sink/window/end and horizon > recent')
    if getattr(pipeline, 'apr_enabled', False):
        raise ValueError('Recent memory rebuild cannot mix old-prompt KV via APR')
    if not getattr(pipeline, 'global_sink', True):
        raise ValueError('Recent memory rebuild requires global_sink=true')
    if getattr(pipeline, 'context_noise', 0) != 0:
        raise ValueError('Recent memory rebuild requires clean context_noise=0')
    length = min(horizon, max(0, current_end_frame - sink))
    if frames.ndim != 5 or frames.shape[1] < length:
        raise ValueError(f'Recent rebuild needs {length} suffix frames, received {frames.shape[1]}')
    cache = pipeline.kv_cache1
    if (not isinstance(cache, StreamCache) or len(cache) != layers or layers == 0
            or pipeline.crossattn_cache is None or len(pipeline.crossattn_cache) != layers):
        raise ValueError('Recent rebuild requires complete per-layer self/cross-attention caches')
    start = current_end_frame - length
    sink_tokens = min(sink, current_end_frame) * tpf
    for entry in cache:
        if (entry.get('direct_end') != current_end_frame * tpf
                or int(entry['global_end_index'].item()) != current_end_frame * tpf
                or int(entry['local_end_index'].item()) < sink_tokens
                or entry['k'].shape != entry['v'].shape or entry['k'].shape[1] < (sink + recent) * tpf
                or entry['k'].shape[0] != frames.shape[0]):
            raise ValueError('Recache must follow clean commits with complete sink and matching cache geometry')
    # Validate first: malformed suffix/cursor must not destroy the existing history.
    for entry in cache:
        if rebuild_memory:
            entry['direct_state'] = None
            entry['direct_end'] = start * tpf
            if bank.write_policy == 'on_eviction':
                entry['direct_evicted_end'] = max(sink, start) * tpf
                entry['direct_history_start'] = max(sink, start) * tpf
            else:
                entry.pop('direct_evicted_end', None)
                entry.pop('direct_history_start', None)
        entry['k'][:, sink_tokens:].zero_()
        entry['v'][:, sink_tokens:].zero_()
        entry['local_end_index'].fill_(sink_tokens)
        entry['global_end_index'].fill_(start * tpf)
    if bank is not None:
        bank.bind(cache)
    for entry in pipeline.crossattn_cache:
        entry['k'].zero_()
        entry['v'].zero_()
        entry['is_init'] = False
    if length:
        suffix = frames[:, -length:].detach().to(device=cache[0]['k'].device, dtype=cache[0]['k'].dtype)
        write_args = dict(memory_commit=True, memory_grad=memory_grad) if rebuild_memory else dict(memory_replay=True)
        with torch.no_grad():
            for offset in range(0, length, block):
                chunk = suffix[:, offset:offset + block]
                pipeline.generator(noisy_image_or_video=chunk, conditional_dict=conditional_dict,
                    timestep=torch.zeros(chunk.shape[:2], dtype=torch.long, device=chunk.device),
                    kv_cache=cache, crossattn_cache=pipeline.crossattn_cache,
                    current_start=(start + offset) * tpf, **write_args)
    for entry in pipeline.crossattn_cache:
        entry['k'].zero_()
        entry['v'].zero_()
        entry['is_init'] = False
    if any(entry['direct_end'] != current_end_frame * tpf
           or int(entry['global_end_index'].item()) != current_end_frame * tpf for entry in cache):
        raise RuntimeError('Recent context rebuild did not restore the complete suffix')


def replay_direct_context(pipeline, frames, current_end_frame, conditional_dict, memory_grad=False):
    """Refresh recent context with a new prompt, preserving fixed sink and memory.

    frames contains the available suffix ending at current_end_frame. The fixed
    sink remains intact throughout replay.
    """
    import torch

    if getattr(pipeline, 'apr_enabled', False):
        raise ValueError('APR is not supported by direct prompt replay')
    if current_end_frame == 0:
        return
    bank = direct_memory_bank(pipeline.generator)
    if getattr(pipeline.generator, 'local_kv_only', False):
        return rebuild_direct_recent_memory(pipeline, None, frames, current_end_frame, conditional_dict,
                                            rebuild_memory=False)
    if bank is not None and bank.memory_recache and not getattr(pipeline, 'disable_memory_recache', False):
        return rebuild_direct_recent_memory(pipeline, bank, frames, current_end_frame, conditional_dict, memory_grad)
    sink_frames = direct_sink_frames(pipeline.generator)
    available_recent = max(0, current_end_frame - sink_frames)
    length = min(int(pipeline.local_attn_size), frames.shape[1], available_recent)
    if available_recent and not length:
        raise ValueError('Direct prompt replay requires the recent latent suffix')
    start = current_end_frame - length
    tpf = pipeline.frame_seq_length
    for entry in pipeline.kv_cache1:
        count = int(entry['local_end_index'].item())
        sink_count = min(sink_frames * tpf, count)
        entry['k'][:, sink_count:].zero_()
        entry['v'][:, sink_count:].zero_()
        entry['local_end_index'].fill_(sink_count)
        entry['global_end_index'].fill_(start * tpf)
    for entry in pipeline.crossattn_cache:
        entry['k'].zero_()
        entry['v'].zero_()
        entry['is_init'] = False
    if length:
        device = pipeline.kv_cache1[0]['k'].device
        frames = frames[:, -length:].to(device)
        with torch.no_grad():
            pipeline.generator(noisy_image_or_video=frames, conditional_dict=conditional_dict,
                               timestep=torch.zeros(frames.shape[:2], dtype=torch.long, device=device),
                               kv_cache=pipeline.kv_cache1, crossattn_cache=pipeline.crossattn_cache,
                               current_start=start * tpf, memory_replay=True)
    for entry in pipeline.crossattn_cache:
        entry['k'].zero_()
        entry['v'].zero_()
        entry['is_init'] = False
