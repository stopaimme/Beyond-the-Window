# Extends the inherited causal-model implementation.

"""Causal Wan with per-layer SWA + direct recurrent-memory readout."""

import math
import types

import torch
from torch.utils.checkpoint import checkpoint

from model.direct_memory import DirectMemory, local_cache_view
from utils.training_memory import checkpoint_on_cpu
from utils.checkpoint_compat import normalize_memory_checkpoint
from wan.modules.attention import attention
from wan.modules.causal_model import causal_rope_apply
from wan.modules.local_position import local_window_positions
from wan.modules.causal_model_infinity import CausalWanModel as BaseCausalWanModel
from wan.modules.model import sinusoidal_embedding_1d


def _direct_self_attention(self, x, grid_sizes, freqs, kv_cache, current_start,
                           memory_layer, memory_state, replay=False, diagnostics=False,
                           read_observer=None, read_info=None):
    b, tokens, _ = x.shape
    shape = (b, tokens, self.num_heads, self.head_dim)
    zero_memory_output = getattr(memory_layer, 'zero_additive_output', False)
    if zero_memory_output and (torch.is_grad_enabled() or memory_layer.output_projection not in ('separate_zero', 'separate_random')):
        raise ValueError('Memory output ablation requires inference-only separate projection')
    raw_q, raw_k = self.q(x), self.k(x)
    q = self.norm_q(raw_q).view(shape)
    k = self.norm_k(raw_k).view(shape)
    v = self.v(x).view(shape)
    official = getattr(memory_layer, 'requires_hidden', False)
    tpf = math.prod(grid_sizes[0, 1:].tolist())
    window = int(self.local_attn_size) * tpf
    local_k, local_v = local_cache_view(kv_cache, k, v, current_start, window,
                                       sink_tokens=self.sink_size * tpf, replay=replay)
    num_frames = tokens // tpf
    sink_frames = min(self.sink_size, local_k.shape[1] // tpf)
    recent_frames = local_k.shape[1] // tpf - sink_frames
    positions = local_window_positions(
        current_start_frame=current_start // tpf, query_frames=num_frames,
        recent_frames=recent_frames, pmax=self.relative_rope_pmax)
    if positions['q_start'] < 0 or (recent_frames and positions['local_start'] < sink_frames):
        raise ValueError('Relative RoPE window exceeds the available temporal positions')
    query_readout = getattr(memory_layer, 'query_readout', 'none') != 'none'
    memory_out = None
    swa_q = q
    if query_readout and not replay:
        memory_out = memory_layer.read(q, memory_state)
        query_delta = memory_layer.project_query(memory_out).to(raw_q.dtype)
        swa_q = self.norm_q(raw_q + query_delta).view(shape)
    rq = causal_rope_apply(swa_q, grid_sizes, freqs, start_frame=positions['q_start']).type_as(v)
    roped_keys = []
    if sink_frames:
        sink_grid = grid_sizes.clone()
        sink_grid[:, 0] = sink_frames
        roped_keys.append(causal_rope_apply(local_k[:, :sink_frames * tpf], sink_grid, freqs,
                                           start_frame=positions['sink_start']).type_as(v))
    if recent_frames:
        local_grid = grid_sizes.clone()
        local_grid[:, 0] = recent_frames
        roped_keys.append(causal_rope_apply(local_k[:, sink_frames * tpf:], local_grid, freqs,
                                           start_frame=positions['local_start']).type_as(v))
    rk = torch.cat(roped_keys, dim=1)
    local_out = attention(rq, rk, local_v)
    if memory_layer is None:
        if diagnostics or read_observer is not None:
            raise ValueError('Memory diagnostics are unavailable in local-KV-only mode')
        return self.o(local_out.flatten(2)), (local_k, local_v)
    gated = getattr(memory_layer, 'output_gate', 'scale') == 'vdn'
    if official:
        memory_out = torch.zeros_like(local_out) if replay else memory_layer.read(raw_q.view(shape), memory_state, hidden=x)
        local_out = memory_layer.gate_local(local_out, x)
    elif gated:
        memory_out = torch.zeros_like(local_out) if replay else memory_layer.read(q, memory_state, hidden=x)
        local_out = memory_layer.gate_local(local_out, x)
    elif memory_out is None:
        memory_out = torch.zeros_like(local_out) if replay else memory_layer.read(q, memory_state)
    separate = memory_layer.output_projection in ('separate_zero', 'separate_random')
    if separate:
        local_projected = self.o(local_out.flatten(2))
        memory_projected = torch.zeros_like(local_projected) if replay else memory_layer.project_output(memory_out)
        if getattr(memory_layer, 'fp32_readout', False):
            memory_projected = memory_projected.to(local_projected.dtype)
        if zero_memory_output:
            memory_projected = torch.zeros_like(memory_projected)
        out = local_projected + memory_projected
    else:
        out = self.o((local_out + memory_out).flatten(2))
    if read_observer is not None:
        if torch.is_grad_enabled() or replay or not separate:
            raise ValueError('Read statistics require inference-only independent branches, outside replay')
        read_observer.record_read(read_info, memory_out.detach(), local_out.detach(),
                                  memory_projected.detach(), local_projected.detach(),
                                  has_history=memory_state is not None)
    update = (local_k, local_v, raw_k.view(shape), v, x) if official else (local_k, local_v, k, v)
    if not official and getattr(memory_layer, 'needs_write_hidden', False):
        update += (x,)
    if diagnostics:
        with torch.no_grad():
            stride = max(1, math.ceil(tokens / 64))
            mem_rms = memory_out.detach()[0, ::stride, 0].float().square().mean().sqrt()
            local_rms = local_out.detach()[0, ::stride, 0].float().square().mean().sqrt()
            metrics = (mem_rms, local_rms, mem_rms / local_rms.clamp_min(1e-8))
            if separate:
                mem_post = memory_projected.detach()[0, ::stride].float().square().mean().sqrt()
                local_post = local_projected.detach()[0, ::stride].float().square().mean().sqrt()
                metrics += (mem_post, local_post, mem_post / local_post.clamp_min(1e-8))
            if query_readout and not replay:
                delta_rms = query_delta.detach()[0, ::stride].float().square().mean().sqrt()
                query_rms = raw_q.detach()[0, ::stride].float().square().mean().sqrt()
                metrics += (delta_rms, query_rms, delta_rms / query_rms.clamp_min(1e-8))
            if gated:
                gate_hidden = x.detach()[:1, ::stride]
                for gate in (memory_layer.swa_gate(gate_hidden), memory_layer.linear_gate(gate_hidden)):
                    metrics += (gate.mean(), gate.amin(), gate.amax())
            update += (torch.stack(metrics),)
    return out, update


def _direct_block(self, x, e, grid_sizes, freqs, context, context_lens,
                  kv_cache, current_start, memory_layer, memory_state,
                  crossattn_cache=None, replay=False, diagnostics=False,
                  read_observer=None, read_info=None):
    frames, tpf = e.shape[1], x.shape[1] // e.shape[1]
    mod = (self.modulation.unsqueeze(1) + e).chunk(6, dim=2)
    h = (self.norm1(x).unflatten(1, (frames, tpf)) * (1 + mod[1]) + mod[0]).flatten(1, 2)
    y, update = self.self_attn(h, grid_sizes, freqs, kv_cache, current_start,
                               memory_layer, memory_state, replay=replay, diagnostics=diagnostics,
                               read_observer=read_observer, read_info=read_info)
    x = x + (y.unflatten(1, (frames, tpf)) * mod[2]).flatten(1, 2)
    x = x + self.cross_attn(self.norm3(x), context, context_lens, crossattn_cache=crossattn_cache)
    y = self.ffn((self.norm2(x).unflatten(1, (frames, tpf)) * (1 + mod[4]) + mod[3]).flatten(1, 2))
    x = x + (y.unflatten(1, (frames, tpf)) * mod[5]).flatten(1, 2)
    return x, update


class CausalWanModelDirectMemory(BaseCausalWanModel):
    """local_attn_size is recent frames INCLUDING current; sink_size is extra.

    The local cache stores nine recent frames and three fixed sink frames.
    Only SWA Q/K get relative RoPE. Recurrent read/write features remain pre-RoPE.
    """

    def enable_direct_memory(self, relative_rope_pmax=21):
        if self.model_type != 't2v':
            raise ValueError('Direct memory currently supports the T2V backbone only')
        if not isinstance(self.local_attn_size, int) or not 0 < self.local_attn_size <= relative_rope_pmax:
            raise ValueError('Direct memory needs a fixed positive SWA window <= relative_rope_pmax')
        self.relative_rope_pmax = relative_rope_pmax
        self.relative_rope = True
        self.direct_sink_size = self.blocks[0].self_attn.sink_size
        if (not isinstance(self.direct_sink_size, int) or self.direct_sink_size < 0
                or self.direct_sink_size + self.local_attn_size > relative_rope_pmax):
            raise ValueError('Direct sink + recent window must fit relative_rope_pmax')
        for block in self.blocks:
            if block.self_attn.sink_size != self.direct_sink_size:
                raise ValueError('Direct memory requires a uniform sink size across layers')
            block.self_attn.relative_rope = True
            block.self_attn.max_attention_size = (self.local_attn_size + self.direct_sink_size) * 1560
            block.self_attn.relative_rope_pmax = relative_rope_pmax
            block.self_attn.forward = types.MethodType(_direct_self_attention, block.self_attn)
            block.forward = types.MethodType(_direct_block, block)
        object.__setattr__(self, 'state_memory', None)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        migrated = normalize_memory_checkpoint(state_dict)
        state_dict.clear()
        state_dict.update(migrated)
        if getattr(self, 'local_kv_only', False) and any(k.startswith(prefix + 'state_memory.') for k in state_dict):
            error_msgs.append('local_kv_only cannot load a checkpoint containing learned memory')
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)

    def setup_memory_encoder(self, memory_kwargs):
        if getattr(self, 'local_kv_only', False):
            raise ValueError('local_kv_only must not construct a memory encoder')
        from model.memory_factory import build_memory_encoder
        bank = build_memory_encoder(memory_kwargs)
        if not isinstance(bank, DirectMemory) or bank.num_layers != len(self.blocks):
            raise ValueError('The direct backend requires memory_kwargs.type=direct and matching num_layers')
        bank.configure_attention(self.local_attn_size, self.direct_sink_size, self.relative_rope_pmax)
        self.state_memory = bank

    def _forward_inference(self, x, t, context, seq_len, clip_fea=None, y=None,
                           kv_cache=None, crossattn_cache=None, current_start=0,
                           cache_start=0, sink_recache_after_switch=False,
                           memory_commit=False, memory_grad=False, memory_replay=False):
        if kv_cache is None:
            raise ValueError('Direct memory uses self-forcing KV-cache training/inference')
        bank = self.state_memory
        local_only = getattr(self, 'local_kv_only', False)
        if local_only and bank is not None:
            raise ValueError('local_kv_only must have no memory module')
        if not local_only and not isinstance(bank, DirectMemory):
            raise ValueError('Initialize memory_kwargs.type=direct before running the direct backend')
        if memory_commit and memory_replay:
            raise ValueError('Prompt recache is replay-only, not a new memory commit')
        if memory_commit and torch.any(t != 0):
            raise ValueError('Direct memory writes require clean context (context_noise=0)')
        if y is not None or clip_fea is not None:
            raise ValueError('Direct memory currently supports T2V without image conditioning')
        frames = x.shape[2]
        if frames > self.num_frame_per_block:
            if not (memory_commit or memory_replay):
                raise ValueError('Denoise one generation chunk at a time')
            outputs = []
            tpf = (x.shape[-2] // self.patch_size[1]) * (x.shape[-1] // self.patch_size[2])
            for start in range(0, frames, self.num_frame_per_block):
                stop = min(start + self.num_frame_per_block, frames)
                outputs.append(self._forward_inference(
                    x[:, :, start:stop], t[:, start:stop], context, seq_len,
                    kv_cache=kv_cache, crossattn_cache=crossattn_cache,
                    current_start=current_start + start * tpf,
                    memory_commit=memory_commit, memory_grad=memory_grad,
                    memory_replay=memory_replay))
            return torch.cat(outputs, dim=2)
        if current_start == 0 and int(kv_cache[0]['global_end_index'].item()) == 0 and not memory_replay:
            for entry in kv_cache:
                entry.pop('direct_state', None)
                entry.pop('direct_end', None)
                entry.pop('direct_evicted_end', None)
                entry.pop('direct_history_start', None)
        if bank is not None:
            bank.bind(kv_cache)
        else:
            for entry in kv_cache:
                entry.setdefault('direct_end', 0)
        chunk_tokens = frames * (x.shape[-2] // self.patch_size[1]) * (x.shape[-1] // self.patch_size[2])
        if not memory_replay:
            for layer_index, entry in enumerate(kv_cache):
                committed = entry['direct_end']
                if committed != current_start and not (memory_commit and committed == current_start + chunk_tokens):
                    raise ValueError(
                        'A clean memory commit is required between generated chunks: '
                        f'layer={layer_index}, committed_end={committed}, '
                        f'current_start={current_start}, chunk_tokens={chunk_tokens}, '
                        f'memory_commit={memory_commit}, cache_type={type(kv_cache).__name__}. '
                        'Direct-memory pipelines must allocate StreamCache before calling FSDP.')
        device = self.patch_embedding.weight.device
        self.freqs = self.freqs.to(device)
        patches = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        grid_sizes = torch.tensor([u.shape[2:] for u in patches], dtype=torch.long)
        x = torch.cat([u.flatten(2).transpose(1, 2) for u in patches])
        if x.shape[1] > seq_len:
            raise ValueError('Token count exceeds seq_len')
        end = current_start + x.shape[1]
        if bank is not None and not memory_replay:
            tokens_per_frame = math.prod(grid_sizes[0, 1:].tolist())
            bank.evict(kv_cache, current_start, end, self.local_attn_size * tokens_per_frame,
                       self.direct_sink_size * tokens_per_frame, tokens_per_frame, with_grad=memory_grad)
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, t.flatten()).type_as(x))
        e0 = self.time_projection(e).unflatten(1, (6, self.dim)).unflatten(0, t.shape)
        context = self.text_embedding(torch.stack([
            torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context]))
        writes = []
        checkpointing = torch.is_grad_enabled() and self.gradient_checkpointing
        offload = bank.offload_checkpoint_cpu if bank is not None else False
        for i, block in enumerate(self.blocks):
            layer = bank.layers[i] if bank is not None else None
            if layer is not None and (layer.heads, layer.dim) != (block.self_attn.num_heads, block.self_attn.head_dim):
                raise ValueError('Direct memory head geometry must match Wan attention')
            # Offloaded checkpoints copy inputs directly to CPU; no GPU clone first.
            # Eager calls finish before this layer's cache changes.
            count = int(kv_cache[i]['local_end_index'].item())
            snapshot = {}
            for key in ('k', 'v', 'global_end_index', 'local_end_index'):
                value = kv_cache[i][key][:, :count] if key in ('k', 'v') else kv_cache[i][key]
                snapshot[key] = value.detach().clone() if checkpointing and not offload else value.detach()
            snapshot['cache_capacity'] = kv_cache[i]['k'].shape[1]
            snapshot['direct_end'] = kv_cache[i]['direct_end']
            kwargs = dict(e=e0, grid_sizes=grid_sizes, freqs=self.freqs,
                          context=context, context_lens=None, kv_cache=snapshot,
                          current_start=current_start, memory_layer=layer,
                          memory_state=kv_cache[i].get('direct_state'), replay=memory_replay,
                          diagnostics=(bank is not None and not memory_commit and not memory_replay
                                       and kv_cache[i]['direct_state'] is not None
                                       and bank.wants_read_diagnostics(i)))
            observer = getattr(bank, 'read_observer', None)
            if observer is not None and not memory_commit and not memory_replay:
                if torch.is_grad_enabled():
                    raise ValueError('Read statistics are inference-only')
                kwargs.update(read_observer=observer,
                              read_info=dict(layer=i, start_token=current_start,
                                             tokens_per_frame=math.prod(grid_sizes[0, 1:].tolist()),
                                             timestep=t.detach()))
            if checkpointing:
                if offload:
                    x, update = checkpoint_on_cpu(block, x, **kwargs)
                else:
                    x, update = checkpoint(block, x, use_reentrant=False, **kwargs)
            else:
                kwargs['crossattn_cache'] = crossattn_cache[i] if crossattn_cache is not None else None
                x, update = block(x, **kwargs)
            write_end = 5 if (getattr(layer, 'requires_hidden', False) or getattr(layer, 'needs_write_hidden', False)) else 4
            if len(update) > write_end:
                bank.record_read_diagnostics(i, update[write_end])
            if memory_commit and bank is not None and bank.write_policy == 'on_commit':
                write_device = 'cpu' if offload and memory_grad else update[2].device
                writes.append(tuple(u.detach().to(write_device) for u in update[2:write_end]))
            # Only this layer needs the temporary attention KV; do not retain all
            # 30 layers' concatenations alongside a second full set of buffers.
            with torch.no_grad():
                entry = kv_cache[i]
                count = update[0].shape[1]
                entry['k'].zero_()
                entry['v'].zero_()
                entry['k'][:, :count] = update[0].detach()
                entry['v'][:, :count] = update[1].detach()
                entry['global_end_index'].fill_(end)
                entry['local_end_index'].fill_(count)
            del update, snapshot, kwargs
        if memory_commit:
            if bank is not None:
                tokens_per_frame = math.prod(grid_sizes[0, 1:].tolist())
                bank.commit(kv_cache, writes, current_start, end,
                            with_grad=memory_grad, tokens_per_frame=tokens_per_frame)
            else:
                for entry in kv_cache:
                    entry['direct_end'] = end
        x = self.head(x, e.unflatten(0, t.shape).unsqueeze(2))
        return torch.stack(self.unpatchify(x, grid_sizes))
