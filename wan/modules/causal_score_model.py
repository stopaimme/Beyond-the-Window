# Extends the inherited causal-model implementation.

"""Stateless teacher-forcing score path, separate from student memory/cache logic."""

import torch
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask
from torch.utils.checkpoint import checkpoint

from utils.ar_score import teacher_forcing_mask
from wan.modules.causal_model import CausalWanModel, CausalWanSelfAttention, causal_rope_apply, flex_attention
from wan.modules.model import sinusoidal_embedding_1d


class CausalTFScoreSelfAttention(CausalWanSelfAttention):
    def forward(self, x, seq_lens, grid_sizes, freqs, block_mask, kv_cache=None,
                current_start=0, cache_start=None, sink_recache_after_switch=False):
        if kv_cache is not None:
            raise ValueError('TF scores do not consume student KV or state memory')
        batch, tokens = x.shape[:2]
        shape = (batch, tokens, self.num_heads, self.head_dim)
        q, k = self.norm_q(self.q(x)).view(shape), self.norm_k(self.k(x)).view(shape)
        v = self.v(x).view(shape)
        clean_grid, noisy_grid = grid_sizes
        clean_tokens = int(clean_grid[0].prod().item())
        history_frames = int(clean_grid[0, 0] - noisy_grid[0, 0])

        def apply_rope(value):
            return torch.cat([
                causal_rope_apply(value[:, :clean_tokens], clean_grid, freqs),
                causal_rope_apply(value[:, clean_tokens:], noisy_grid, freqs, start_frame=history_frames),
            ], dim=1).to(v.dtype)

        q, k = apply_rope(q), apply_rope(k)
        q, k, v = (value.transpose(1, 2) for value in (q, k, v))
        if x.device.type == 'cpu':
            result = F.scaled_dot_product_attention(q, k, v, attn_mask=block_mask)
        else:
            pad = (-tokens) % 128
            q, k, v = (F.pad(value, (0, 0, 0, pad)) for value in (q, k, v))
            result = flex_attention(q, k, v, block_mask=block_mask)[:, :, :tokens]
        return self.o(result.transpose(1, 2).flatten(2))


class CausalWanTFScoreModel(CausalWanModel):
    def enable_tf_score(self, num_frame_per_block, history_frames):
        self.num_frame_per_block = int(num_frame_per_block)
        self.score_history_frames = int(history_frames)
        if self.model_type != 't2v' or self.patch_size[0] != 1:
            raise ValueError('TF score path requires T2V with temporal patch size 1')
        for block in self.blocks:
            block.self_attn = CausalTFScoreSelfAttention(
                self.dim, self.num_heads, qk_norm=self.qk_norm, eps=self.eps)
        self._score_mask_key = None
        self._score_mask = None

    def forward(self, x, t, context, *, clean_target, history_latents=None):
        if x.ndim != 5 or clean_target.shape != x.shape or t.shape != (x.shape[0], x.shape[2]):
            raise ValueError('TF scores expect matching noisy/clean [B,C,T,H,W] and timestep [B,T]')
        block_size = self.num_frame_per_block
        if x.shape[2] == 0 or x.shape[2] % block_size:
            raise ValueError('TF score targets must contain whole AR blocks')
        if any(size % patch for size, patch in zip(x.shape[2:], self.patch_size)):
            raise ValueError('TF score spatial dimensions must be divisible by patch size')
        if history_latents is None:
            history_latents = x[:, :, :0]
        if (history_latents.ndim != 5 or history_latents.shape[:2] != x.shape[:2]
                or history_latents.shape[3:] != x.shape[3:] or history_latents.shape[2] % block_size):
            raise ValueError('TF score history must be matching block-aligned latent frames')
        if self.score_history_frames != -1:
            history_latents = history_latents[:, :, -self.score_history_frames:]
        history_frames, target_frames = history_latents.shape[2], x.shape[2]
        if history_frames + target_frames > self.freqs.shape[0]:
            raise ValueError('TF score history exceeds the rotary position table')
        clean = torch.cat([history_latents.detach(), clean_target.detach()], dim=2)
        clean_emb = self.patch_embedding(clean)
        noisy_emb = self.patch_embedding(x)
        clean_grid = torch.tensor([clean_emb.shape[2:]] * x.shape[0], dtype=torch.long)
        noisy_grid = torch.tensor([noisy_emb.shape[2:]] * x.shape[0], dtype=torch.long)
        frame_seqlen = noisy_emb.shape[3] * noisy_emb.shape[4]
        clean_tokens = clean_emb.shape[2] * frame_seqlen
        hidden = torch.cat([clean_emb.flatten(2).transpose(1, 2), noisy_emb.flatten(2).transpose(1, 2)], dim=1)
        times = torch.cat([t.new_zeros((t.shape[0], clean.shape[2])), t], dim=1)
        e = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, times.flatten()).type_as(hidden))
        e0 = self.time_projection(e).unflatten(1, (6, self.dim)).unflatten(0, times.shape)
        text = self.text_embedding(torch.stack([
            torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))]) for u in context]))
        if self.freqs.device != x.device:
            self.freqs = self.freqs.to(x.device)
        key = (history_frames, target_frames, frame_seqlen, block_size, self.score_history_frames, x.device)
        if key != self._score_mask_key:
            mask_fn = teacher_forcing_mask(history_frames, target_frames, frame_seqlen,
                                           block_size, self.score_history_frames)
            tokens = hidden.shape[1]
            if x.device.type == 'cpu':
                indices = torch.arange(tokens, device=x.device)
                mask = mask_fn(None, None, indices[:, None], indices[None, :])
            else:
                padded_tokens = tokens + (-tokens) % 128
                mask = create_block_mask(mask_fn, B=None, H=None, Q_LEN=padded_tokens,
                                         KV_LEN=padded_tokens, device=x.device, _compile=True)
            self._score_mask_key, self._score_mask = key, mask
        kwargs = dict(e=e0, seq_lens=None, grid_sizes=(clean_grid, noisy_grid),
                      freqs=self.freqs, context=text, context_lens=None, block_mask=self._score_mask)
        for block in self.blocks:
            if torch.is_grad_enabled() and self.gradient_checkpointing:
                hidden = checkpoint(block, hidden, **kwargs, use_reentrant=False)
            else:
                hidden = block(hidden, **kwargs)
        noisy_e = e.unflatten(0, times.shape)[:, -target_frames:].unsqueeze(2)
        output = self.head(hidden[:, clean_tokens:], noisy_e)
        return torch.stack(self.unpatchify(output, noisy_grid))
