"""Causal teacher-hidden A1 and independent-student A2 adaptation protocols."""

import inspect
import math
from functools import partial

import torch
from torch.nn import functional as F

from utils.stream_cache import StreamCache


def allocate_cache(model, batch, capacity, device, dtype, text_length=512):
    entries, cross = [], []
    for block in model.blocks:
        attention = block.self_attn
        heads, dim = attention.num_heads, attention.head_dim
        shape = (batch, capacity, heads, dim)
        entries.append(dict(k=torch.zeros(shape, device=device, dtype=dtype),
                            v=torch.zeros(shape, device=device, dtype=dtype),
                            global_end_index=torch.zeros(1, device=device, dtype=torch.long),
                            local_end_index=torch.zeros(1, device=device, dtype=torch.long)))
        cross.append(dict(k=torch.zeros(batch, text_length, heads, dim, device=device, dtype=dtype),
                          v=torch.zeros(batch, text_length, heads, dim, device=device, dtype=dtype), is_init=False))
    return StreamCache(entries), StreamCache(cross)


def target_starts(frames, block, recent, sink):
    return [start for start in range(0, frames - block + 1, block) if start + block - recent > sink]


def adaptation_times(scheduler, steps):
    raw = torch.tensor(steps, dtype=torch.long)
    if torch.any(raw <= 0) or torch.any(raw > 1000):
        raise ValueError('Raw denoising steps must be in (0,1000]')
    return torch.cat((scheduler.timesteps.cpu(), torch.zeros(1)))[1000 - raw]


def noisy_block(clean, timestep, scheduler, generator=None):
    noise = torch.randn(clean.shape, dtype=clean.dtype, device=clean.device, generator=generator)
    times = torch.full(clean.shape[:2], float(timestep), dtype=torch.float32, device=clean.device)
    return scheduler.add_noise(clean.flatten(0, 1), noise.flatten(0, 1), times.flatten()).unflatten(0, clean.shape[:2]), times


class CausalMemoryAdaptation:
    """One random target block per sample; previous dataset blocks form clean history.

    Backbone modules are replicated/frozen, not FSDP-wrapped. Only the external
    memory gradients are averaged across data-parallel ranks by the runner.
    State-update graphs span the clean prefix, but past backbone KV is detached,
    exactly as in the existing direct-memory writer. No future blocks are read.
    """

    def __init__(self, teacher, student, bank, stage, block=3, recent=9, sink=3):
        if stage not in ('a1', 'a2') or bank.write_policy not in ('on_eviction', 'on_commit'):
            raise ValueError('Expected a1/a2 with on_eviction or on_commit memory')
        if bank.memory_recache:
            raise ValueError('Adaptation uses one prompt per sample and requires memory_recache=false')
        self.teacher, self.student, self.bank = teacher, student, bank
        self.stage, self.block, self.recent, self.sink = stage, block, recent, sink
        self.handles = []
        self.phase = None
        self.teacher_cache = self.student_cache = None
        self.teacher_cross = self.student_cross = None
        teacher.requires_grad_(False).eval()
        student.requires_grad_(False).eval()
        bank.requires_grad_(True)
        for layer in bank.layers:
            layer.swa_gate.requires_grad_(False)
        if any(p.requires_grad for p in teacher.parameters()):
            raise ValueError('Teacher must be fully frozen and cannot own student memory')
        self.teacher.model.num_frame_per_block = block
        self.student.model.num_frame_per_block = block
        if len(teacher.model.blocks) != bank.num_layers or len(student.model.blocks) != bank.num_layers:
            raise ValueError('Teacher/student/memory layer count mismatch')
        for module in teacher.model.blocks:
            sa = module.self_attn
            if (sa.sink_size != 0 or sa.local_attn_size != -1
                    or any(getattr(sa, key, False) for key in ('relative_rope', 'tri_rope_cont', 'dr_rope'))):
                raise ValueError('Teacher must use full-past causal attention with original absolute RoPE')
        if getattr(teacher.model, 'state_memory', None) is not None:
            raise ValueError('Teacher must not use compressed memory')
        if stage == 'a1':
            for index, module in enumerate(teacher.model.blocks):
                self.handles.append(module.self_attn.register_forward_hook(partial(self._align, index), with_kwargs=True))

    def _align(self, index, module, args, kwargs, output):
        if self.phase is None:
            return
        values = inspect.signature(module.forward).bind(*args, **kwargs).arguments
        x = values['x'].detach()
        grid = values['grid_sizes']
        if not isinstance(output, tuple):
            raise ValueError('Teacher cached attention must return output and cache metadata')
        layer = self.bank.layers[index]
        entry = self.student_cache[index]
        sa = self.student.model.blocks[index].self_attn
        if self.phase == 'clean':
            # Only pre-RoPE clean KV is needed; do not run student block/FFN or read memory.
            from model.direct_memory import local_cache_view
            with torch.no_grad():
                shape = (*x.shape[:2], sa.num_heads, sa.head_dim)
                k, v = sa.norm_k(sa.k(x)).view(shape), sa.v(x).view(shape)
                local_k, local_v = local_cache_view(entry, k, v, self.start,
                    self.recent * self.tpf, sink_tokens=self.sink * self.tpf)
                count = local_k.shape[1]
                entry['k'][:, :count].copy_(local_k)
                entry['v'][:, :count].copy_(local_v)
                entry['local_end_index'].fill_(count)
                entry['global_end_index'].fill_(self.start + x.shape[1])
                if self.bank.write_policy == 'on_commit':
                    device = 'cpu' if self.bank.offload_checkpoint_cpu and self.backward else k.device
                    payload = (k, v, x) if getattr(layer, 'needs_write_hidden', False) else (k, v)
                    self.clean_writes[index] = tuple(u.detach().to(device, copy=True) for u in payload)
            return
        target = output[0].detach()
        with torch.set_grad_enabled(self.backward):
            prediction, _ = sa(x, grid, self.student.model.freqs.to(x.device), entry, self.start,
                                layer, entry['direct_state'])
            loss = (prediction.float() - target.float()).square().sum() / target.float().square().sum().clamp_min(1e-8)
            if not torch.isfinite(loss):
                raise FloatingPointError(f'A1 non-finite layer loss: {index}')
            self.layer_losses[index] = float(loss.detach())
            if self.backward:
                if not loss.requires_grad:
                    raise RuntimeError(f'A1 layer {index} lost its memory gradient graph')
                (loss * self.loss_scale).backward()
        # The teacher output continues downstream, never the student prediction.

    def _call(self, wrapper, video, timestep, cache, cross, start, commit=False, memory_grad=False):
        return wrapper(noisy_image_or_video=video, timestep=timestep,
                       conditional_dict={'prompt_embeds': self.text}, kv_cache=cache,
                       crossattn_cache=cross, current_start=start, memory_commit=commit, memory_grad=memory_grad)[0]

    def sample(self, clean, text, target_start, noisy, timestep, backward=True, loss_scale=1.0):
        """clean [B,F,C,H,W], text [B,L,D]; noisy contains only the selected target block."""
        if target_start not in target_starts(clean.shape[1], self.block, self.recent, self.sink):
            raise ValueError('Target must be block-aligned and have evicted history')
        if (noisy.shape != clean[:, target_start:target_start + self.block].shape
                or timestep.shape != noisy.shape[:2] or text.shape[0] != clean.shape[0]):
            raise ValueError('Mismatched adaptation inputs')
        self.backward, self.loss_scale, self.text = backward, loss_scale, text
        self.layer_losses = [None] * self.bank.num_layers
        patch = self.student.model.patch_size
        self.tpf = (clean.shape[-2] // patch[1]) * (clean.shape[-1] // patch[2])
        teacher_capacity = (target_start + self.block) * self.tpf
        for module in self.teacher.model.blocks:
            module.self_attn.max_attention_size = teacher_capacity
        self.bank.reset()
        self.teacher_cache, self.teacher_cross = allocate_cache(self.teacher.model, clean.shape[0], teacher_capacity,
                                                               clean.device, clean.dtype, text.shape[1])
        self.student_cache, self.student_cross = allocate_cache(self.student.model, clean.shape[0],
            (self.recent + self.sink) * self.tpf, clean.device, clean.dtype, text.shape[1])
        self.bank.bind(self.student_cache)
        try:
            for frame in range(0, target_start, self.block):
                self.start, self.phase = frame * self.tpf, 'clean'
                current = clean[:, frame:frame + self.block]
                zeros = torch.zeros(current.shape[:2], device=clean.device, dtype=torch.float32)
                if self.stage == 'a1':
                    self.clean_writes = [None] * self.bank.num_layers if self.bank.write_policy == 'on_commit' else []
                    self.bank.evict(self.student_cache, self.start, self.start + self.block * self.tpf,
                                    self.recent * self.tpf, self.sink * self.tpf, self.tpf, with_grad=backward)
                with torch.no_grad():
                    self._call(self.teacher, current, zeros, self.teacher_cache, self.teacher_cross, self.start, commit=True)
                    if self.stage == 'a2':
                        self._call(self.student, current, zeros, self.student_cache, self.student_cross,
                                   self.start, commit=True, memory_grad=backward)
                if self.stage == 'a1':
                    if any(payload is None for payload in self.clean_writes):
                        raise RuntimeError('A1 did not collect every clean attention layer')
                    self.bank.commit(self.student_cache, self.clean_writes, self.start, self.start + self.block * self.tpf,
                                     with_grad=backward, tokens_per_frame=self.tpf)
                    self.clean_writes = None
            self.start, self.phase = target_start * self.tpf, 'target'
            if self.stage == 'a1':
                self.bank.evict(self.student_cache, self.start, self.start + self.block * self.tpf,
                                self.recent * self.tpf, self.sink * self.tpf, self.tpf, with_grad=backward)
            with torch.no_grad():
                target = self._call(self.teacher, noisy, timestep, self.teacher_cache, self.teacher_cross, self.start)
            if self.stage == 'a1':
                if any(value is None for value in self.layer_losses):
                    raise RuntimeError('A1 did not visit every attention layer')
                return {'loss': sum(self.layer_losses) / len(self.layer_losses), 'layer_loss': list(self.layer_losses)}
            with torch.set_grad_enabled(backward):
                prediction = self._call(self.student, noisy, timestep, self.student_cache, self.student_cross,
                                        self.start, memory_grad=backward)
                loss = F.mse_loss(prediction.float(), target.float())
                relative = loss.detach() / target.float().square().mean().clamp_min(1e-8)
                if not torch.isfinite(loss):
                    raise FloatingPointError('A2 non-finite velocity loss')
                if backward:
                    if not loss.requires_grad:
                        raise RuntimeError('A2 lost the memory gradient graph')
                    (loss * loss_scale).backward()
            return {'loss': float(loss.detach()), 'relative_loss': float(relative)}
        finally:
            self.phase = None
            self.clean_writes = None
            self.bank.reset()
            self.teacher_cache = self.teacher_cross = self.student_cache = self.student_cross = None
            self.text = None

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.bank.reset()
