# Copyright 2026 the VDN authors. (Adapted upstream portions.)
# Sources: OpenVDN (linear_attention update-rule adaptations), SANA-WM (paper equations).
# Modified/integrated for Beyond-the-Window.

"""Per-layer fast weights read by current queries, parallel to sliding attention.

Update-rule adaptations, not full reproductions of the source architectures:
- ttt: SwiGLU/dot fast weights; delta: our trace-clipped batched MSE baseline.
- sana_wm: SANA-WM Sec. 3.2, Eqs. (3)-(5), arxiv.org/html/2605.15178v1.
  Default features are non-affine RMSNorm -> ReLU; only K is additionally
  divided by sqrt(head_dim * tokens_per_update).
- vda: openvdn.github.io, and OpenVDN/vdn-minimax-h3 (main, read 2026-09-15),
  src/models/linear_attention/{delta_rule,scan,features}.py. VdnDelta solves
  the unscaled joint normal equation; default Q/K features are SiLU -> L2,
  V uses SiLU. We solve for the state using Cholesky rather than explicitly
  constructing the inverse used by the upstream parallel frame scan.
- vda_write_mode=scaled_exp: VDA-v0 uses gamma=(write_kappa*d_k/U)*exp(z)
  with zero-initialized logits. exp_logit_clip is an explicit numerical guard;
  base_lr/beta_max are unused in this mode. decay_mode=none gives alpha=1
  without creating decay parameters. The reference sigmoid defaults are unchanged.
- vda_write_mode=learned_layer_exp: gamma=kappa_layer*d_k*exp(clipped z),
  with one positive scalar per layer shared across heads. write_kappa is its
  initial value (e.g. 0.02/4680), not a runtime /U factor. A zero-centered
  relative-softplus parameter starts exactly at that value, also under BF16.
- vda_write_mode=softmax_budget: gamma=kappa_h*d_k*softmax_tokens(z),
  with learned positive per-head kappa initialized from write_kappa. The softmax
  spans one update unit (chunk by default), independently per batch and head.
- vda_prior=learned_diag: P=diag(softplus(prior_logit)+epsilon), initialized
  to identity per layer/head; solves (P+G)S_new=P*S_bar+C. P is a static learned
  metric, not an online confidence estimate. Both options are independent.

vda_profile=openvdn_causal selects the separate OpenVDACausalLayer: upstream
hidden-input sigmoid beta, FrameKDAAlpha, raw-QKV SiLU/L2 features, per-branch
output gates and shared-head RMSNorm. The memory adapter defaults to one joint
update/decay per AR chunk and an independent zero-initialized output projection.
Explicit frame updates/random projection remain available for earlier checkpoints.
There is no learned initial state or token-count scaling.

The default on_commit policy writes every clean block. Adapter VDA can opt into
on_eviction: archive only clean non-sink K/V leaving the recent window, before
reading memory for the next block. Prompt replay preserves the recurrent state.
No bidirectional scan, short conv or text initialization is imported.
output_gate=vdn replaces the adapter's static readout scale with two independent
sigmoid gates on attention-input hidden: headwise SWA (init 0.99) and low-rank
channelwise memory (random init). Both precede their own output projection.
It retains adapter per-head RMSNorm gains and the existing joint training schedule,
not VDN's staged softmax-gate freezing curriculum. separate_random opts into
PyTorch's default Linear initialization; separate_zero remains the default
independent projection. param_dtype=float32 locks adapter VDA parameters and
readout computation to FP32, casting only at the backbone fusion boundary.
The default adapter profile keeps K/V gate prediction, optional zero output
projection, and existing VDA-v0 behavior. Adapter VDA, TTT and delta default to
chunk-wise updates; SANA-WM defaults to frame-wise updates.
Explicit frame-wise updates remain available for matching earlier checkpoints.
Feature maps, decay mode and update granularity can be matched for ablations.
State and updates use FP32 even under autocast. No memory tokens are created.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from utils.training_memory import checkpoint_on_cpu
from utils.checkpoint_compat import normalize_memory_checkpoint


class DirectMemoryLayer(nn.Module):
    positive_epsilon = 1e-6

    def __init__(self, config):
        super().__init__()
        self.heads = int(getattr(config, 'num_heads', 12))
        self.dim = int(getattr(config, 'head_dim', 128))
        self.state_type = getattr(config, 'state_type', 'ttt')
        if self.state_type not in ('ttt', 'delta', 'sana_wm', 'vda'):
            raise ValueError('state_type must be ttt, delta, sana_wm or vda')
        self.is_linear = self.state_type != 'ttt'
        reference_backend = self.state_type in ('sana_wm', 'vda')
        self.base_lr = float(getattr(config, 'base_lr', 1e-3))
        self.beta_max = float(getattr(config, 'beta_max', 1.0 if reference_backend else 2.0))
        self.decay_init = float(getattr(config, 'decay_init', 0.01))
        self.update_granularity = getattr(config, 'update_granularity', 'frame' if self.state_type == 'sana_wm' else 'chunk')
        self.qk_feature_map = getattr(config, 'qk_feature_map', {'sana_wm': 'rms_relu', 'vda': 'silu_l2'}.get(self.state_type, 'l2'))
        self.value_activation = getattr(config, 'value_activation', 'silu' if self.state_type == 'vda' else 'identity')
        self.decay_mode = getattr(config, 'decay_mode', 'channel' if self.state_type == 'vda' else 'scalar')
        self.inter_multi = float(getattr(config, 'inter_multi', 2.0))
        self.vda_write_mode = getattr(config, 'vda_write_mode', 'sigmoid')
        self.write_kappa = float(getattr(config, 'write_kappa', 0.02))
        self.exp_logit_clip = float(getattr(config, 'exp_logit_clip', 10.0))
        self.vda_prior = getattr(config, 'vda_prior', 'identity')
        if self.vda_prior not in ('identity', 'learned_diag'):
            raise ValueError('vda_prior must be identity or learned_diag')
        if self.vda_prior != 'identity' and self.state_type != 'vda':
            raise ValueError('learned_diag prior is only supported by vda')
        if self.vda_write_mode not in ('sigmoid', 'scaled_exp', 'softmax_budget', 'learned_layer_exp'):
            raise ValueError('vda_write_mode must be sigmoid, scaled_exp, softmax_budget or learned_layer_exp')
        if self.vda_write_mode in ('scaled_exp', 'softmax_budget', 'learned_layer_exp'):
            if self.state_type != 'vda':
                raise ValueError(f'{self.vda_write_mode} is only supported by vda')
            if not math.isfinite(self.write_kappa) or self.write_kappa <= 0:
                raise ValueError('write_kappa must be finite and positive')
            if self.vda_write_mode in ('scaled_exp', 'learned_layer_exp') and (not math.isfinite(self.exp_logit_clip) or not 0 < self.exp_logit_clip <= 20):
                raise ValueError('exp_logit_clip must be in (0, 20]')
            if self.qk_feature_map not in ('l2', 'silu_l2'):
                raise ValueError(f'{self.vda_write_mode} requires L2-normalized keys for the write budget')
        elif not 0 < self.base_lr < self.beta_max <= 2:
            raise ValueError('Require 0 < base_lr < beta_max <= 2')
        if min(self.heads, self.dim) <= 0:
            raise ValueError('Require positive head geometry')
        if reference_backend and self.vda_write_mode == 'sigmoid' and self.beta_max > 1:
            raise ValueError('sana_wm and sigmoid vda use beta_max <= 1')
        if self.decay_mode != 'none' and (not math.isfinite(self.decay_init) or self.decay_init <= 0):
            raise ValueError('decay_init must be finite and positive')
        if self.update_granularity not in ('frame', 'chunk'):
            raise ValueError('update_granularity must be frame or chunk')
        if self.qk_feature_map not in ('l2', 'rms_relu', 'silu_l2'):
            raise ValueError('qk_feature_map must be l2, rms_relu or silu_l2')
        if self.value_activation not in ('identity', 'silu'):
            raise ValueError('value_activation must be identity or silu')
        if self.decay_mode not in ('scalar', 'channel', 'none', 'vdn_hidden') or (not self.is_linear and self.decay_mode != 'scalar'):
            raise ValueError('decay_mode must be scalar, channel, none or vdn_hidden')
        if self.decay_mode == 'vdn_hidden' and self.state_type != 'vda':
            raise ValueError('vdn_hidden decay requires adapter VDA')
        self.needs_write_hidden = self.decay_mode == 'vdn_hidden'
        if self.decay_mode == 'none' and self.state_type != 'vda':
            raise ValueError('Explicit no-decay mode is only supported by vda')
        h, d = self.heads, self.dim
        eye = torch.eye(d).expand(h, d, d).clone()
        self.q_map = nn.Parameter(eye.clone())
        self.k_map = nn.Parameter(eye.clone())
        self.v_map = nn.Parameter(eye.clone())
        rates = 3 if self.state_type == 'ttt' else 1
        self.lr_weight = nn.Parameter(torch.zeros(h, 2 * d, rates))
        if self.vda_write_mode in ('scaled_exp', 'softmax_budget', 'learned_layer_exp'):
            bias = 0.0
        else:
            bias = math.log(math.expm1(self.base_lr)) if rates == 3 else math.log(self.base_lr / (self.beta_max - self.base_lr))
        self.lr_bias = nn.Parameter(torch.full((h, rates), bias))
        if self.vda_write_mode == 'learned_layer_exp':
            self.layer_kappa_logit = nn.Parameter(torch.zeros(()))
        if self.vda_write_mode == 'softmax_budget':
            if self.write_kappa <= self.positive_epsilon:
                raise ValueError('softmax_budget requires write_kappa > positive_epsilon')
            initial = self.write_kappa - self.positive_epsilon
            self.kappa_logit = nn.Parameter(torch.full((h,), initial + math.log(-math.expm1(-initial))))
        if self.vda_prior == 'learned_diag':
            initial = 1.0 - self.positive_epsilon
            self.prior_logit = nn.Parameter(torch.full((h, d), initial + math.log(-math.expm1(-initial))))
        self.output_norm = nn.Parameter(torch.ones(h, d))
        self.output_gate = getattr(config, 'output_gate', 'scale')
        self.output_projection = getattr(config, 'output_projection', 'shared')
        if self.output_gate not in ('scale', 'vdn'):
            raise ValueError('output_gate must be scale or vdn')
        if self.output_projection not in ('shared', 'separate_zero', 'separate_random'):
            raise ValueError('output_projection must be shared, separate_zero or separate_random')
        self.fp32_readout = getattr(config, 'param_dtype', 'follow_model') == 'float32'
        if self.output_gate == 'vdn':
            if self.state_type != 'vda' or self.output_projection not in ('separate_zero', 'separate_random'):
                raise ValueError('vdn output gates require adapter VDA with independent output projection')
            if hasattr(config, 'output_scale_init'):
                raise ValueError('Remove output_scale_init when output_gate=vdn; gates replace the static scale')
            self.hidden_dim = h * d
            self.swa_gate = VDNOutputGate(self.hidden_dim, h)
            self.linear_gate = VDNOutputGate(self.hidden_dim, h, d)
        else:
            self.output_scale = nn.Parameter(torch.full((h, 1), float(getattr(config, 'output_scale_init', 0.01))))
        if self.output_projection in ('separate_zero', 'separate_random'):
            if self.state_type != 'vda':
                raise ValueError('Separate output projection is only supported by vda')
            if self.output_gate == 'scale' and (not torch.isfinite(self.output_scale).all() or not torch.all(self.output_scale != 0)):
                raise ValueError('Separate projection requires finite nonzero output_scale_init to start learning')
            self.output_proj = nn.Linear(h * d, h * d, bias=False)
            if self.output_projection == 'separate_zero':
                nn.init.zeros_(self.output_proj.weight)
        self.query_readout = getattr(config, 'query_readout', 'none')
        if self.query_readout not in ('none', 'separate_zero'):
            raise ValueError('query_readout must be none or separate_zero')
        if self.output_gate == 'vdn' and self.query_readout != 'none':
            raise ValueError('vdn output gates currently require query_readout=none')
        if self.query_readout != 'none':
            if self.state_type != 'vda' or self.output_projection not in ('separate_zero', 'separate_random'):
                raise ValueError('query_readout requires adapter VDA with separate output projection')
            self.query_proj = nn.Linear(h * d, h * d, bias=False)
            nn.init.zeros_(self.query_proj.weight)
        if self.is_linear:
            self.initial_matrix = nn.Parameter(torch.zeros(h, d, d))
            if self.decay_mode == 'vdn_hidden':
                self.hidden_dim = h * d
                self.alpha = VDNFrameAlpha(self.hidden_dim, h, d)
            elif self.decay_mode != 'none':
                decay_channels = d if self.decay_mode == 'channel' else 1
                self.decay_weight = nn.Parameter(torch.zeros(h, 2 * d, decay_channels))
                self.decay_bias = nn.Parameter(torch.full((h, decay_channels), math.log(math.expm1(self.decay_init))))
        else:
            hidden = int(d * self.inter_multi)
            if hidden <= 0:
                raise ValueError('inter_multi must produce a positive hidden dimension')
            self.w0 = nn.Parameter(torch.randn(h, hidden, d) / math.sqrt(d))
            self.w1 = nn.Parameter(torch.randn(h, d, hidden) / math.sqrt(hidden))
            self.w2 = nn.Parameter(torch.randn(h, hidden, d) / math.sqrt(d))

    def initial_state(self, batch_size):
        params = (self.initial_matrix,) if self.is_linear else (self.w0, self.w1, self.w2)
        return tuple(p.float().unsqueeze(0).expand(batch_size, *p.shape).clone() for p in params)

    @staticmethod
    def _project(x, weight):
        return torch.einsum('bthd,hde->bhte', x.float(), weight.float())

    def _qk_features(self, x):
        if self.qk_feature_map == 'rms_relu':
            # Non-affine RMSNorm preserves the key energy bound ||phi(k)||^2 <= d.
            return F.relu(x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6))
        if self.qk_feature_map == 'silu_l2':
            x = F.silu(x)
        return F.normalize(x, dim=-1, eps=1e-6)

    def read(self, q, state=None, hidden=None):
        if self.output_gate == 'vdn' and (hidden is None or hidden.shape != (*q.shape[:2], self.hidden_dim)):
            raise ValueError('vdn output gates require the current attention-input hidden features')
        with torch.autocast(device_type=q.device.type, enabled=False):
            if state is None:
                state = self.initial_state(q.shape[0])
            state = tuple(s.to(q.device) for s in state)
            query = self._qk_features(self._project(q, self.q_map))
            if self.is_linear:
                out = query @ state[0]
            else:
                w0, w1, w2 = state
                features = F.silu(query @ w0.transpose(-1, -2)) * (query @ w2.transpose(-1, -2))
                out = features @ w1.transpose(-1, -2)
            out = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + 1e-6)
            out = out * self.output_norm.float()[None, :, None]
            if self.output_gate == 'vdn':
                out = out * self.linear_gate(hidden).transpose(1, 2)
            else:
                out = out * self.output_scale.float()[None, :, None]
            return out.transpose(1, 2).to(torch.float32 if self.fp32_readout else q.dtype)

    def gate_local(self, local, hidden):
        if self.output_gate != 'vdn':
            return local
        if hidden.shape != (*local.shape[:2], self.hidden_dim):
            raise ValueError('SWA output gate requires matching attention-input hidden features')
        return (local.float() * self.swa_gate(hidden)).to(local.dtype)

    def project_output(self, memory_out):
        """Keep the explicit FP32 branch in FP32 until the backbone fusion boundary."""
        if self.fp32_readout:
            with torch.autocast(device_type=memory_out.device.type, enabled=False):
                return F.linear(memory_out.float().flatten(2), self.output_proj.weight.float())
        return F.linear(memory_out.flatten(2), self.output_proj.weight.to(memory_out.dtype))

    def project_query(self, memory_out):
        """Delta-mem Eq. (7)-(9) inspired: same readout, independent query correction.

        This implementation retains its VDA read normalization/scale, not the paper's alpha/r.
        The correction is added to backbone W_Q(x) before QK norm and RoPE.
        """
        if self.fp32_readout:
            with torch.autocast(device_type=memory_out.device.type, enabled=False):
                return F.linear(memory_out.float().flatten(2), self.query_proj.weight.float())
        return F.linear(memory_out.flatten(2), self.query_proj.weight.to(memory_out.dtype))

    @staticmethod
    def delta_step(state, k, v, beta, alpha):
        """Gated batched delta: decay first, then a single MSE gradient step.

        The weighted key-energy bound caps lambda_max(K^T D K) below two,
        including correlated or non-unit keys. This bounds the homogeneous
        transition; it does not guarantee bounded forced state for arbitrary V.
        """
        mass = (beta * k.square().sum(-1, keepdim=True)).sum(-2, keepdim=True)
        beta = beta * ((2.0 - 1e-4) / mass.clamp_min(1e-12)).clamp(max=1.0)
        decayed = alpha * state
        return decayed + k.transpose(-1, -2) @ (beta * (v - k @ decayed))

    @staticmethod
    def sana_step(state, k, v, beta, alpha):
        """SANA-WM Eq. (3); k is already scaled per Eq. (5).

        No trace clip, value scaling or row-norm restoration is applied.
        State is [B,H,d_k,d_v], the transpose of the paper's state.
        """
        decayed = alpha * state
        return decayed + k.transpose(-1, -2) @ (beta * (v - k @ decayed))

    @staticmethod
    def vda_step(state, k, v, beta, alpha, prior_diag=None):
        """Solve (P + K^T D K) S_new = P*(alpha*S) + K^T D V.

        P defaults to identity (OpenVDN). Optional prior_diag is positive with
        shape [H,d_k] or [B,H,d_k]. Its transition is non-expansive in the
        P metric with alpha=1, not necessarily in the Euclidean metric.
        """
        weighted_k = k * beta
        gram = k.transpose(-1, -2) @ weighted_k
        gram = 0.5 * (gram + gram.transpose(-1, -2))
        if prior_diag is None:
            system = gram + torch.eye(k.shape[-1], dtype=k.dtype, device=k.device)
            prior_state = alpha * state
        else:
            system = gram + torch.diag_embed(prior_diag)
            prior_state = prior_diag.unsqueeze(-1) * (alpha * state)
        rhs = prior_state + weighted_k.transpose(-1, -2) @ v
        chol = torch.linalg.cholesky(system)
        return torch.cholesky_solve(rhs, chol)

    @staticmethod
    def ttt_step(state, k, v, rates, restore_norm=True):
        """Analytic SGD on -sum <f_W(k), v>; differentiable outer update."""
        w0, w1, w2 = state
        a = k @ w0.transpose(-1, -2)
        b = k @ w2.transpose(-1, -2)
        silu = F.silu(a)
        features = silu * b
        dh = v @ w1
        sig = a.sigmoid()
        da = dh * b * sig * (1 + a * (1 - sig))
        db = dh * silu
        updates = (
            da.transpose(-1, -2) @ (k * rates[..., 0:1]),
            v.transpose(-1, -2) @ (features * rates[..., 1:2]),
            db.transpose(-1, -2) @ (k * rates[..., 2:3]),
        )
        result = tuple(w + dw for w, dw in zip(state, updates))
        if restore_norm:
            result = tuple(new * (old.norm(dim=-1, keepdim=True) / new.norm(dim=-1, keepdim=True).clamp_min(1e-8)) for old, new in zip(state, result))
        return result

    def update(self, state, k, v, tokens_per_frame=None, gate_observer=None, *, hidden=None):
        device = self.k_map.device
        k, v = k.to(device), v.to(device)
        if self.needs_write_hidden:
            if hidden is None or hidden.shape != (*k.shape[:2], self.hidden_dim):
                raise ValueError('vdn_hidden decay requires matching attention-input hidden features')
            hidden = hidden.to(device)
        state = tuple(s.to(device) for s in state) if state is not None else None
        if k.shape[1] == 0:
            raise ValueError('Memory update needs at least one token')
        unit = k.shape[1]
        if self.update_granularity == 'frame':
            if not isinstance(tokens_per_frame, int) or tokens_per_frame <= 0 or k.shape[1] % tokens_per_frame:
                raise ValueError('Frame-wise updates require the actual positive tokens_per_frame and complete frames')
            unit = tokens_per_frame
        with torch.autocast(device_type=k.device.type, enabled=False):
            if state is None:
                state = self.initial_state(k.shape[0])
            for start in range(0, k.shape[1], unit):
                state = self._update_unit(state, k[:, start:start + unit], v[:, start:start + unit],
                                          gate_observer=gate_observer, token_offset=start,
                                          hidden=hidden[:, start:start + unit] if self.needs_write_hidden else None)
            return state

    def write_scale(self):
        """Learned positive per-head budget scale; static across tokens and streams."""
        return F.softplus(self.kappa_logit.float()) + self.positive_epsilon

    def layer_write_scale(self):
        """Positive layer scalar, shared across heads; zero logit gives write_kappa.

        The zero-centered parameter preserves initialization and small initial
        optimizer steps under BF16. write_kappa is a fixed reference initial
        value, not a runtime token-count normalization.
        """
        ratio = (F.softplus(self.layer_kappa_logit.float()) + self.positive_epsilon) / (math.log(2.0) + self.positive_epsilon)
        return self.write_kappa * ratio

    def prior_diagonal(self):
        """Static per-head/key-channel metric; no additional recurrent state."""
        if self.vda_prior == 'identity':
            return None
        return F.softplus(self.prior_logit.float()) + self.positive_epsilon

    def _write_weights(self, raw, tokens):
        if not self.is_linear:
            return F.softplus(raw).clamp(max=self.beta_max)
        if self.vda_write_mode == 'scaled_exp':
            # Explicit numerical guard, not trace clipping or a gamma <= 1 cap.
            return (self.write_kappa * self.dim / tokens) * raw.clamp(
                -self.exp_logit_clip, self.exp_logit_clip).exp()
        if self.vda_write_mode == 'softmax_budget':
            return self.dim * self.write_scale()[None, :, None, None] * raw.float().softmax(dim=-2)
        if self.vda_write_mode == 'learned_layer_exp':
            return (self.layer_write_scale() * self.dim) * raw.float().clamp(
                -self.exp_logit_clip, self.exp_logit_clip).exp()
        return self.beta_max * raw.sigmoid()

    def _update_unit(self, state, k, v, gate_observer=None, token_offset=0, hidden=None):
        keys = self._qk_features(self._project(k, self.k_map))
        values = self._project(v, self.v_map)
        if self.value_activation == 'silu':
            values = F.silu(values)
        features = torch.cat((k.float(), v.float()), dim=-1)
        raw = torch.einsum('bthd,hdr->bhtr', features, self.lr_weight.float()) + self.lr_bias.float()[None, :, None]
        beta = self._write_weights(raw, k.shape[1])
        if gate_observer is not None:
            gate_observer(self, raw, beta, token_offset)
        if not self.is_linear:
            return self.ttt_step(state, keys, values, beta)
        alpha = 1.0
        if self.decay_mode == 'vdn_hidden':
            alpha = self.alpha(hidden.mean(dim=1, dtype=torch.float32)).unsqueeze(-1)
        elif self.decay_mode != 'none':
            decay = torch.einsum('bthd,hdr->bhtr', features, self.decay_weight.float()) + self.decay_bias.float()[None, :, None]
            alpha = torch.exp(-F.softplus(decay).mean(-2, keepdim=True))
            if self.decay_mode == 'channel':
                alpha = alpha.transpose(-1, -2)
        if self.state_type == 'sana_wm':
            # Paper features have energy <= d; unit-L2 control features have energy <= 1.
            energy_bound = self.dim if self.qk_feature_map == 'rms_relu' else 1
            keys = keys / math.sqrt(energy_bound * k.shape[1])
            result = self.sana_step(state[0], keys, values, beta, alpha)
        elif self.state_type == 'vda':
            result = self.vda_step(state[0], keys, values, beta, alpha, self.prior_diagonal())
        else:
            result = self.delta_step(state[0], keys, values, beta, alpha)
        return (result,)


class VDNOutputGate(nn.Module):
    """OpenVDN attention_gates.OutputGate, adapted to batched video tokens."""

    def __init__(self, hidden, heads, dim=None):
        super().__init__()
        self.heads, self.dim = heads, dim or 1
        self.down = nn.Linear(hidden, dim, bias=False) if dim is not None else None
        self.up = nn.Linear(dim or hidden, heads * self.dim, bias=True)
        if dim is None:
            nn.init.zeros_(self.up.weight)
            nn.init.constant_(self.up.bias, math.log(0.99 / 0.01))

    def forward(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            features = x.float()
            if self.down is not None:
                features = F.linear(features, self.down.weight.float())
            logits = F.linear(features, self.up.weight.float(), self.up.bias.float())
            return logits.sigmoid().unflatten(-1, (self.heads, self.dim))


class VDNFrameAlpha(nn.Module):
    """OpenVDN FrameKDAAlpha; mean hidden input, learned KDA channel decay."""

    def __init__(self, hidden, heads, dim):
        super().__init__()
        self.heads, self.dim = heads, dim
        self.down = nn.Linear(hidden, dim, bias=False)
        self.up = nn.Linear(dim, heads * dim, bias=False)
        self.A_log = nn.Parameter(torch.empty(heads).uniform_(1, 16).log())
        dt = torch.exp(torch.rand(heads * dim) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp(min=1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

    def forward(self, frame_mean):
        with torch.autocast(device_type=frame_mean.device.type, enabled=False):
            delta = F.linear(frame_mean.float(), self.down.weight.float())
            delta = F.linear(delta, self.up.weight.float()) + self.dt_bias.float()
            delta = delta.unflatten(-1, (self.heads, self.dim))
            return torch.exp(-self.A_log.float().exp()[:, None] * F.softplus(delta))


class OpenVDACausalLayer(nn.Module):
    """Official VDN local branch rules with the existing past-clean-state read timing.

    Sources: OpenVDN/vdn-minimax-h3 main, checked 2026-09-26:
    linear_attention/{branch,layers,features,delta_rule}.py, attention_gates.py,
    hybrid_attention.py. Uses the supported short_conv=() and zero-state path.
    No backward scan, text initial state or far-only window exclusion is claimed.
    FP32 state/solve uses the existing existing Cholesky implementation; not upstream
    low-precision transition storage or its optimized bidirectional scan kernels.
    """

    requires_hidden = True
    state_type = 'vda'
    is_linear = True
    update_granularity = 'chunk'
    qk_feature_map = 'silu_l2'
    value_activation = 'silu'
    decay_mode = 'channel'
    vda_write_mode = 'sigmoid'
    vda_prior = 'identity'
    output_projection = 'separate_zero'
    beta_max = 1.0

    def __init__(self, config):
        super().__init__()
        self.heads = int(getattr(config, 'num_heads', 12))
        self.dim = int(getattr(config, 'head_dim', 128))
        self.hidden_dim = self.heads * self.dim
        if min(self.heads, self.dim) <= 0:
            raise ValueError('Require positive head geometry')
        self.update_granularity = getattr(config, 'update_granularity', 'chunk')
        self.output_projection = getattr(config, 'output_projection', 'separate_zero')
        if self.update_granularity not in ('chunk', 'frame'):
            raise ValueError('update_granularity must be chunk or frame')
        if self.output_projection not in ('separate_zero', 'separate_random'):
            raise ValueError('openvdn_causal requires an independent output projection')
        for field in ('state_type', 'qk_feature_map', 'value_activation',
                      'decay_mode', 'vda_write_mode', 'vda_prior', 'beta_max'):
            if getattr(config, field, getattr(self, field)) != getattr(self, field):
                raise ValueError(f'openvdn_causal requires {field}={getattr(self, field)}')
        for field in ('base_lr', 'write_kappa', 'exp_logit_clip', 'output_scale_init', 'decay_init'):
            if hasattr(config, field):
                raise ValueError(f'{field} is not an openvdn_causal parameter')
        if getattr(config, 'query_readout', 'none') != 'none':
            raise ValueError('query_readout is only supported by the adapter VDA profile')
        if tuple(getattr(config, 'short_conv', ())):
            raise ValueError('openvdn_causal supports short_conv=[] only; no temporal convolution approximation')
        self.alpha = VDNFrameAlpha(self.hidden_dim, self.heads, self.dim)
        self.beta_proj = nn.Linear(self.hidden_dim, self.heads, bias=False)
        self.linear_gate = VDNOutputGate(self.hidden_dim, self.heads, self.dim)
        self.output_norm = nn.Parameter(torch.ones(self.dim))
        self.swa_gate = VDNOutputGate(self.hidden_dim, self.heads)
        self.output_proj = nn.Linear(self.hidden_dim, self.hidden_dim, bias=False)
        if self.output_projection == 'separate_zero':
            nn.init.zeros_(self.output_proj.weight)

    def initial_state(self, batch_size):
        return (self.beta_proj.weight.new_zeros(batch_size, self.heads, self.dim, self.dim, dtype=torch.float32),)

    def write_weights(self, hidden, gate_observer=None, token_offset=0):
        with torch.autocast(device_type=hidden.device.type, enabled=False):
            raw = F.linear(hidden.float(), self.beta_proj.weight.float())
            weights = raw.sigmoid().transpose(1, 2).unsqueeze(-1)
            if gate_observer is not None:
                gate_observer(self, raw.transpose(1, 2).unsqueeze(-1), weights, token_offset)
            return weights

    def key_features(self, k):
        return F.normalize(F.silu(k.float()), dim=-1, eps=1e-6).transpose(1, 2)

    def prior_diagonal(self):
        return None

    def update(self, state, k, v, tokens_per_frame=None, hidden=None, gate_observer=None):
        if (k.ndim != 4 or k.shape != v.shape or k.shape[2:] != (self.heads, self.dim)
                or hidden is None or hidden.shape != (*k.shape[:2], self.hidden_dim)):
            raise ValueError('openvdn_causal needs raw K/V and matching attention-input hidden features')
        if not isinstance(tokens_per_frame, int) or tokens_per_frame <= 0 or not k.shape[1] or k.shape[1] % tokens_per_frame:
            raise ValueError('Memory updates require complete frames and positive tokens_per_frame')
        unit = k.shape[1] if self.update_granularity == 'chunk' else tokens_per_frame
        device = self.beta_proj.weight.device
        with torch.autocast(device_type=device.type, enabled=False):
            k, v, hidden = k.to(device), v.to(device), hidden.to(device)
            matrix = self.initial_state(k.shape[0])[0] if state is None else state[0].to(device).float()
            for start in range(0, k.shape[1], unit):
                stop = start + unit
                x = hidden[:, start:stop]
                keys = self.key_features(k[:, start:stop])
                values = F.silu(v[:, start:stop].float()).transpose(1, 2)
                beta = self.write_weights(x, gate_observer=gate_observer, token_offset=start)
                alpha = self.alpha(x.mean(dim=1, dtype=torch.float32)).unsqueeze(-1)
                matrix = DirectMemoryLayer.vda_step(matrix, keys, values, beta, alpha)
            return (matrix,)

    def read(self, q, state=None, hidden=None):
        if hidden is None or hidden.shape != (*q.shape[:2], self.hidden_dim):
            raise ValueError('openvdn_causal read needs matching attention-input hidden features')
        with torch.autocast(device_type=q.device.type, enabled=False):
            matrix = self.initial_state(q.shape[0])[0] if state is None else state[0].to(q.device).float()
            out = (self.key_features(q) @ matrix).transpose(1, 2)
            out = out * torch.rsqrt(out.square().mean(-1, keepdim=True) + 1e-6)
            out = out * self.output_norm.float() * self.linear_gate(hidden)
            return out.to(q.dtype)

    def gate_local(self, local, hidden):
        return (local.float() * self.swa_gate(hidden)).to(local.dtype)

    def project_output(self, memory_out):
        return F.linear(memory_out.flatten(2), self.output_proj.weight.to(memory_out.dtype))


class DirectMemory(nn.Module):
    """Layer bank; recurrent state belongs to each stream's KV-cache object.

    The state_memory attribute connects the bank to optimizer/checkpoint plumbing;
    recurrent state is never exposed as synthetic memory KV tokens.
    """
    is_direct = True
    memory_recache = False

    def __init__(self, config):
        super().__init__()
        self.num_layers = int(getattr(config, 'num_layers', 30))
        self.bptt_clips = int(getattr(config, 'bptt_clips', 1))
        if self.num_layers <= 0 or self.bptt_clips != 1:
            raise ValueError('Require positive num_layers and bptt_clips=1 (the trainer backpropagates each subclip separately)')
        self.encoder_lr_multiplier = float(getattr(config, 'encoder_lr_multiplier', 5.0))
        self.projection_lr_multiplier = float(getattr(config, 'projection_lr_multiplier', 1.0))
        if any(not math.isfinite(value) or value <= 0 for value in (self.encoder_lr_multiplier, self.projection_lr_multiplier)):
            raise ValueError('Memory LR multipliers must be finite and positive')
        self.optimizer_lr_policy = getattr(config, 'optimizer_lr_policy', 'legacy')
        if self.optimizer_lr_policy not in ('legacy', 'config'):
            raise ValueError('optimizer_lr_policy must be legacy or config')
        self.param_dtype = getattr(config, 'param_dtype', 'follow_model')
        if self.param_dtype not in ('follow_model', 'float32'):
            raise ValueError('param_dtype must be follow_model or float32')
        self.vda_profile = getattr(config, 'vda_profile', 'adapter')
        if self.vda_profile not in ('adapter', 'openvdn_causal'):
            raise ValueError('vda_profile must be adapter or openvdn_causal')
        if self.param_dtype == 'float32' and (self.vda_profile != 'adapter'
                or getattr(config, 'state_type', 'ttt') != 'vda'
                or getattr(config, 'output_projection', 'shared') not in ('separate_zero', 'separate_random')):
            raise ValueError('Explicit FP32 memory requires adapter VDA with separate output projection')
        layer_class = OpenVDACausalLayer if self.vda_profile == 'openvdn_causal' else DirectMemoryLayer
        self.layers = nn.ModuleList([layer_class(config) for _ in range(self.num_layers)])
        if self.param_dtype == 'float32':
            self.float()
        self.write_policy = getattr(config, 'write_policy', 'on_commit')
        if self.write_policy not in ('on_commit', 'on_eviction'):
            raise ValueError('write_policy must be on_commit or on_eviction')
        if self.write_policy == 'on_eviction' and getattr(self.layers[0], 'needs_write_hidden', False):
            raise ValueError('Hidden-based alpha requires on_commit; eviction caches do not store matching hidden')
        if self.write_policy == 'on_eviction' and (self.vda_profile != 'adapter' or self.layers[0].state_type != 'vda'):
            raise ValueError('on_eviction currently requires adapter VDA with cached pre-RoPE K/V')
        self.write_sink = getattr(config, 'write_sink', True)
        if not isinstance(self.write_sink, bool):
            raise ValueError('write_sink must be a boolean')
        if not self.write_sink and (self.write_policy != 'on_commit' or self.vda_profile != 'adapter'
                                    or self.layers[0].state_type != 'vda'):
            raise ValueError('write_sink=false requires on_commit adapter VDA; on_eviction already excludes sink')
        self.memory_recache = bool(getattr(config, 'memory_recache', False))
        self.memory_recache_frames = int(getattr(config, 'memory_recache_frames', 21))
        if self.memory_recache and (self.memory_recache_frames <= 0
                or (self.write_policy == 'on_commit' and self.write_sink)):
            raise ValueError('Recent memory recache requires on_eviction or on_commit/write_sink=false, and positive memory_recache_frames')
        self._active_cache = None
        self._attention_layout = None
        self.offload_checkpoint_cpu = bool(getattr(config, 'offload_checkpoint_cpu', False))
        self.diagnostics_interval = int(getattr(config, 'diagnostics_interval', 0))
        self.diagnostics_layers = tuple(getattr(config, 'diagnostics_layers', (0, self.num_layers - 1)))
        if self.diagnostics_interval < 0 or any(not isinstance(i, int) or not 0 <= i < self.num_layers for i in self.diagnostics_layers):
            raise ValueError('Invalid diagnostics interval or layer index')
        self.begin_diagnostics(False)

    def _apply(self, fn, recurse=True):
        """Protect FP32 weights before parent .to/.half/.bfloat16 can round them."""
        if self.param_dtype != 'float32':
            return super()._apply(fn, recurse=recurse)

        def preserve_fp32(tensor):
            if not tensor.is_floating_point():
                return fn(tensor)
            probe = fn(torch.empty(0, device=tensor.device, dtype=tensor.dtype))
            if probe.dtype != torch.float32:
                return tensor.to(device=probe.device, dtype=torch.float32)
            return fn(tensor)

        return super()._apply(preserve_fp32, recurse=recurse)

    def optimizer_param_groups(self, base_lr):
        projections = [p for layer in self.layers if hasattr(layer, 'output_proj')
                       for p in layer.output_proj.parameters() if p.requires_grad]
        query_projections = [p for layer in self.layers if hasattr(layer, 'query_proj')
                             for p in layer.query_proj.parameters() if p.requires_grad]
        projection_ids = {id(p) for p in projections + query_projections}
        memory = [p for p in self.parameters() if p.requires_grad and id(p) not in projection_ids]
        groups = [dict(params=memory, lr=base_lr * self.encoder_lr_multiplier)]
        if self.optimizer_lr_policy == 'config':
            groups[0]['name'] = 'memory_internal'
        if projections:
            groups.append(dict(params=projections, lr=base_lr * self.projection_lr_multiplier, name='memory_output_projection'))
        if query_projections:
            groups.append(dict(params=query_projections, lr=base_lr, name='memory_query_projection'))
        return groups

    def configure_optimizer_lrs(self, optimizer, base_lr):
        """Called after optimizer restore; config policy intentionally overrides saved LRs."""
        expected = self.optimizer_param_groups(base_lr)
        if len(expected) != len(optimizer.param_groups):
            raise ValueError('Memory optimizer group count mismatch')
        for actual, target in zip(optimizer.param_groups, expected):
            if [id(p) for p in actual['params']] != [id(p) for p in target['params']]:
                raise ValueError('Memory optimizer parameter order mismatch')
            name = target.get('name')
            if self.optimizer_lr_policy == 'config' or name in ('memory_output_projection', 'memory_query_projection'):
                actual['lr'] = target['lr']
                if name is not None:
                    actual['name'] = name

    def configure_attention(self, recent_frames, sink_frames, rope_pmax):
        """Called before loading weights, by both trainer and inference setup.

        Preserve the old no-sink checkpoint signature. New sink-enabled runs
        record their layout to reject accidental resumes from incompatible runs.
        """
        if recent_frames <= 0 or sink_frames < 0 or recent_frames + sink_frames > rope_pmax:
            raise ValueError('Invalid direct attention geometry')
        if self.memory_recache and self.memory_recache_frames <= recent_frames:
            raise ValueError('memory_recache_frames must exceed recent_frames so history can be archived')
        # Legacy layout tags are normalized only when loading checkpoints.
        self._attention_layout = (dict(recent_frames=recent_frames, sink_frames=sink_frames,
                                       rope_pmax=rope_pmax, rope_mode='bounded_relative')
                                  if sink_frames or self.write_policy == 'on_eviction' or not self.write_sink else None)

    def begin_diagnostics(self, enabled):
        """Explicit trainer-controlled sampling; never infer it from .training.

        At most one new commit and one history-bearing read per selected layer.
        No counters or activations from diagnostics are persisted in checkpoints.
        """
        self.diagnostics_enabled = bool(enabled)
        self._diagnostic_values = {}
        self._diagnostic_reads = set()
        self._diagnostic_writes = set()

    def wants_read_diagnostics(self, layer_index):
        return (self.diagnostics_enabled and layer_index in self.diagnostics_layers
                and layer_index not in self._diagnostic_reads)

    def record_read_diagnostics(self, layer_index, values):
        if self.wants_read_diagnostics(layer_index):
            prefix = f'memory_rank0/layer_{layer_index}/'
            names = ('memory_rms_h0', 'swa_rms_h0', 'memory_to_swa_h0',
                     'memory_projected_rms', 'swa_projected_rms', 'memory_to_swa_projected',
                     'query_delta_rms', 'query_base_rms', 'query_delta_to_base')
            if getattr(self.layers[layer_index], 'output_gate', 'scale') == 'vdn':
                names = names[:6] + ('swa_gate_mean', 'swa_gate_min', 'swa_gate_max',
                                     'vda_gate_mean', 'vda_gate_min', 'vda_gate_max')
            for name, value in zip(names, values):
                self._diagnostic_values[prefix + name] = value.detach()
            self._diagnostic_reads.add(layer_index)

    @torch.no_grad()
    def _record_commit_diagnostics(self, index, layer, k, v, old, new, start, tokens_per_frame, hidden=None):
        # Recompute small summaries outside ALL checkpointed functions; batch 0,
        # final update unit of the first new commit only. Spectra use head 0.
        unit = tokens_per_frame if layer.update_granularity == 'frame' else k.shape[1]
        official = getattr(layer, 'requires_hidden', False)
        device = layer.beta_proj.weight.device if official else layer.k_map.device
        k, v = k[:1, -unit:].detach().to(device).float(), v[:1, -unit:].detach().to(device).float()
        old = tuple(s.detach().to(k.device) for s in old) if old is not None else None
        new = tuple(s.detach().to(k.device) for s in new)
        with torch.autocast(device_type=k.device.type, enabled=False):
            raw = None
            if official:
                if hidden is None:
                    raise ValueError('Official write diagnostics require hidden features')
                hidden = hidden[:1, -unit:].detach().to(device).float()
                weights = layer.write_weights(hidden)
            else:
                features = torch.cat((k, v), dim=-1)
                raw = torch.einsum('bthd,hdr->bhtr', features, layer.lr_weight.float()) + layer.lr_bias.float()[None, :, None]
                weights = layer._write_weights(raw, unit)
            values = dict(write_mean=weights.mean(), write_min=weights.amin(), write_max=weights.amax(),
                          commit_start_token=weights.new_tensor(start),
                          state_rms_h0=torch.stack([s.detach()[0, 0].square().mean() for s in new]).mean().sqrt())
            if getattr(layer, 'needs_write_hidden', False):
                if hidden is None:
                    raise ValueError('Hidden-alpha diagnostics need the committed hidden features')
                pooled = hidden[:1, -unit:].detach().to(device).mean(dim=1, dtype=torch.float32)
                alpha = layer.alpha(pooled)
                values.update(alpha_mean=alpha.mean(), alpha_min=alpha.amin(), alpha_max=alpha.amax(),
                              alpha_log_mean=alpha.clamp_min(1e-30).log().mean())
            if official and hidden is not None:
                alpha = layer.alpha(hidden.mean(dim=1))
                values.update(alpha_mean=alpha.mean(), alpha_min=alpha.amin(), alpha_max=alpha.amax(),
                              swa_gate_mean=layer.swa_gate(hidden).mean(), linear_gate_mean=layer.linear_gate(hidden).mean())
            if old is not None:
                change = sum((n.detach()[0, 0] - o.detach()[0, 0]).square().sum() for n, o in zip(new, old))
                norm = sum(o.detach()[0, 0].square().sum() for o in old)
                values['relative_update_h0'] = change.sqrt() / norm.sqrt().clamp_min(1e-8)
            if layer.vda_write_mode in ('scaled_exp', 'learned_layer_exp') and raw is not None:
                values['exp_clip_fraction'] = (raw.abs() >= layer.exp_logit_clip).float().mean()
            if layer.vda_write_mode == 'learned_layer_exp':
                values['layer_kappa'] = layer.layer_write_scale()
                values['layer_kappa_multiplier'] = values['layer_kappa'] / layer.write_kappa
            if layer.vda_write_mode == 'softmax_budget':
                kappa = layer.write_scale()
                values.update(kappa_mean=kappa.mean(), kappa_min=kappa.amin(), kappa_max=kappa.amax(),
                              write_budget_h0=weights[0, 0].sum())
            if layer.is_linear:
                keys = layer.key_features(k) if official else layer._qk_features(layer._project(k, layer.k_map))
                if layer.state_type == 'sana_wm':
                    keys = keys / math.sqrt(unit * (layer.dim if layer.qk_feature_map == 'rms_relu' else 1))
                if layer.state_type == 'delta':
                    mass = (weights * keys.square().sum(-1, keepdim=True)).sum(-2, keepdim=True)
                    weights = weights * ((2.0 - 1e-4) / mass.clamp_min(1e-12)).clamp(max=1.0)
                values['effective_trace_per_dim'] = (weights * keys.square().sum(-1, keepdim=True)).sum(-2).mean() / layer.dim
                gram = keys[0, 0].T @ (weights[0, 0] * keys[0, 0])
                eig = torch.linalg.eigvalsh((gram + gram.T) * 0.5).clamp_min(0)
                values['gram_lambda_max_h0'] = eig[-1]
                if layer.state_type == 'vda':
                    # These spectra exclude any additional alpha decay.
                    prior = layer.prior_diagonal()
                    if prior is None:
                        values['inverse_retention_mean_h0'] = (1 + eig).reciprocal().mean()
                        values['inverse_retention_min_h0'] = (1 + eig[-1]).reciprocal()
                    else:
                        inv_sqrt = prior[0].rsqrt()
                        whitened = inv_sqrt[:, None] * gram * inv_sqrt[None, :]
                        metric_eig = torch.linalg.eigvalsh((whitened + whitened.T) * 0.5).clamp_min(0)
                        values.update(prior_min=prior.amin(), prior_max=prior.amax(), prior_mean=prior.mean(),
                                      prior_metric_retention_mean_h0=(1 + metric_eig).reciprocal().mean(),
                                      prior_metric_retention_min_h0=(1 + metric_eig[-1]).reciprocal())
            prefix = f'memory_rank0/layer_{index}/'
            self._diagnostic_values.update({prefix + name: value.detach() for name, value in values.items()})
            self._diagnostic_writes.add(index)

    def finish_diagnostics(self):
        values = self._diagnostic_values
        self.begin_diagnostics(False)
        if not values:
            return {}
        scalars = torch.stack(list(values.values())).float().cpu().tolist()
        return dict(zip(values, scalars))

    def bind(self, cache):
        if len(cache) != self.num_layers:
            raise ValueError(f'Memory has {self.num_layers} layers, model has {len(cache)}')
        self._active_cache = cache
        for entry in cache:
            entry.setdefault('direct_state', None)
            entry.setdefault('direct_end', 0)

    def reset(self, batch_size=1, device=None, dtype=None):
        if self._active_cache is not None:
            for entry in self._active_cache:
                entry.pop('direct_state', None)
                entry.pop('direct_end', None)
                entry.pop('direct_evicted_end', None)
                entry.pop('direct_history_start', None)
        self._active_cache = None

    def detach_state(self):
        if self._active_cache is not None:
            for entry in self._active_cache:
                state = entry.get('direct_state')
                if state is not None:
                    entry['direct_state'] = tuple(s.detach() for s in state)

    def evict(self, cache, start, end, window_tokens, sink_tokens, tokens_per_frame, with_grad=False):
        """Archive only the clean prefix leaving the effective window, before any KV overwrite."""
        if self.write_policy != 'on_eviction':
            return
        self.bind(cache)
        if (not isinstance(tokens_per_frame, int) or tokens_per_frame <= 0
                or not 0 <= start < end or sink_tokens < 0 or window_tokens < end - start
                or any(n % tokens_per_frame for n in (start, end, window_tokens, sink_tokens))):
            raise ValueError('Eviction requires whole frames and a window containing the current block')
        floor = cache[0].get('direct_history_start', sink_tokens)
        if (not isinstance(floor, int) or floor < sink_tokens or floor > max(start, sink_tokens)
                or floor % tokens_per_frame
                or any(entry.get('direct_history_start', sink_tokens) != floor for entry in cache)):
            raise ValueError('Invalid recent-memory history boundary')
        stop = max(sink_tokens, floor, end - window_tokens)
        first = cache[0].get('direct_evicted_end', sink_tokens)
        if any(entry.get('direct_evicted_end', sink_tokens) != first for entry in cache):
            raise ValueError('Inconsistent per-layer eviction cursors')
        if stop < first:
            raise ValueError('Eviction cursor cannot move backwards outside prompt replay')
        if stop == first:
            return
        writes = []
        for entry in cache:
            count = int(entry['local_end_index'].item())
            cached_end = int(entry['global_end_index'].item())
            sink_count = min(sink_tokens, count, cached_end)
            recent_start = cached_end - (count - sink_count)
            if not recent_start <= first < stop <= min(start, entry['direct_end'], cached_end):
                raise ValueError('Clean history was dropped before eviction or includes uncommitted tokens')
            offset = sink_count + first - recent_start
            device = 'cpu' if self.offload_checkpoint_cpu and with_grad else entry['k'].device
            writes.append(tuple(entry[key][:, offset:offset + stop - first].detach().to(device, copy=True)
                                for key in ('k', 'v')))
        for entry in cache:
            entry.setdefault('direct_evicted_end', sink_tokens)
        self._write(cache, writes, first, stop, with_grad, tokens_per_frame, 'direct_evicted_end')

    def commit(self, cache, writes, start, end, with_grad=False, tokens_per_frame=None):
        """Record clean KV completion; only the legacy policy writes the current block."""
        self.bind(cache)
        if self.write_policy == 'on_eviction':
            if writes or not 0 <= start < end or any(entry['direct_end'] not in (start, end) for entry in cache):
                raise ValueError('Invalid clean cache commit for on_eviction')
            for entry in cache:
                entry['direct_end'] = end
            return
        self._write(cache, writes, start, end, with_grad, tokens_per_frame, 'direct_end')

    def _write(self, cache, writes, start, end, with_grad, tokens_per_frame, cursor):
        """Update once outside checkpointed blocks, with independent immutable write inputs."""
        if not 0 <= start < end or len(writes) != self.num_layers:
            raise ValueError('Invalid memory commit interval or layer count')
        for layer, entry, payload in zip(self.layers, cache, writes):
            needs_hidden = getattr(layer, 'requires_hidden', False) or getattr(layer, 'needs_write_hidden', False)
            if len(payload) != (3 if needs_hidden else 2):
                raise ValueError('Commit payload must include matching hidden features when the layer requires them')
            k, v = payload[:2]
            if needs_hidden and payload[2].shape != (*k.shape[:2], layer.hidden_dim):
                raise ValueError('Commit hidden geometry must match attention input')
            if entry[cursor] not in (start, end):
                raise ValueError('Non-contiguous memory commit: prefix chunks must be committed in order')
            if k.shape != v.shape or k.ndim != 4 or k.shape[1:] != (end - start, layer.heads, layer.dim):
                raise ValueError('Commit K/V must match [batch, chunk_tokens, heads, head_dim]')
            state = entry['direct_state']
            if state is not None and state[0].shape[0] != k.shape[0]:
                raise ValueError('A stream cannot change batch size without resetting its state')
        observer = getattr(self, 'gate_observer', None)
        if observer is not None and with_grad:
            raise ValueError('Write-gate statistics are inference-only; disable them before training')
        write_start = start
        if self.write_policy == 'on_commit' and not self.write_sink:
            if (self._attention_layout is None or not isinstance(tokens_per_frame, int) or tokens_per_frame <= 0
                    or start % tokens_per_frame or end % tokens_per_frame):
                raise ValueError('Non-sink commits require configured attention and whole latent frames')
            write_start = min(end, max(start, self._attention_layout['sink_frames'] * tokens_per_frame))
            writes = [tuple(u[:, write_start - start:] for u in payload) for payload in writes]
        next_states = []
        with torch.set_grad_enabled(with_grad):
            for index, (layer, entry, payload) in enumerate(zip(self.layers, cache, writes)):
                k, v = payload[:2]
                args = (entry['direct_state'], k.detach(), v.detach(), tokens_per_frame)
                hidden_kwargs = dict(hidden=payload[2].detach()) if len(payload) == 3 else {}
                if entry[cursor] == end or write_start == end:
                    next_states.append(entry['direct_state'])
                elif with_grad:
                    if self.offload_checkpoint_cpu:
                        updated = checkpoint_on_cpu(layer.update, *args, **hidden_kwargs)
                        next_states.append(tuple(s.to('cpu') for s in updated))
                    else:
                        next_states.append(checkpoint(layer.update, *args, use_reentrant=False, **hidden_kwargs))
                else:
                    if observer is None:
                        next_states.append(layer.update(*args, **hidden_kwargs))
                    else:
                        def record_gate(module, raw, gamma, offset, layer_index=index):
                            observer.record(layer_index, module, raw, gamma, write_start + offset)
                        next_states.append(layer.update(*args, gate_observer=record_gate, **hidden_kwargs))
        for index, (entry, state) in enumerate(zip(cache, next_states)):
            if (self.diagnostics_enabled and index in self.diagnostics_layers
                    and index not in self._diagnostic_writes and entry[cursor] != end and write_start < end):
                payload = writes[index]
                k, v = payload[:2]
                hidden = payload[2] if len(payload) == 3 else None
                self._record_commit_diagnostics(index, self.layers[index], k, v,
                                                entry['direct_state'], state, write_start, tokens_per_frame, hidden)
            entry['direct_state'] = state
            entry[cursor] = end

    def get_extra_state(self):
        layer = self.layers[0]
        fields = ('state_type', 'heads', 'dim', 'beta_max', 'update_granularity',
                  'qk_feature_map', 'value_activation', 'decay_mode')
        signature = {name: getattr(layer, name) for name in fields}
        if self._attention_layout is not None:
            signature['attention_layout'] = dict(self._attention_layout)
        if self.vda_profile == 'openvdn_causal':
            return dict(version=5, num_layers=self.num_layers, **signature,
                        vda_profile=self.vda_profile, vda_write_mode='sigmoid', gate_input='hidden',
                        alpha_type=f'{layer.update_granularity}_kda', qkv_source='pre_qknorm', feature_projection='shared_backbone',
                        output_projection=layer.output_projection, output_gates='swa_head_linear_channel',
                        norm_eps=1e-6, norm_affine='shared_heads', short_conv=[],
                        initial_state='zeros', text_state=False, scan='causal_clean', read_scope='all_past_commits')
        if not layer.is_linear:
            signature['inter_multi'] = layer.inter_multi
        version = 1
        if layer.vda_write_mode == 'scaled_exp':
            signature.pop('beta_max')
            signature.update(vda_write_mode=layer.vda_write_mode, write_kappa=layer.write_kappa,
                             exp_logit_clip=layer.exp_logit_clip)
            version = 2
        if layer.output_projection in ('separate_zero', 'separate_random'):
            signature['output_projection'] = layer.output_projection
            version = 3
        if layer.vda_write_mode == 'softmax_budget':
            signature.pop('beta_max')
            signature.update(vda_write_mode=layer.vda_write_mode, write_kappa=layer.write_kappa)
            version = 4
        if layer.vda_prior != 'identity':
            signature['vda_prior'] = layer.vda_prior
            version = 4
        if layer.vda_write_mode == 'learned_layer_exp':
            signature.pop('beta_max')
            signature.update(vda_write_mode=layer.vda_write_mode, write_kappa=layer.write_kappa,
                             exp_logit_clip=layer.exp_logit_clip, kappa_scope='layer',
                             kappa_parameterization='relative_softplus', token_scaling='none')
            version = 6
        if version in (4, 6):
            signature['positive_epsilon'] = layer.positive_epsilon
        if layer.query_readout != 'none':
            version = 7
            signature.update(query_readout=layer.query_readout,
                             query_injection='pre_qknorm_pre_rope', query_read_source='shared_output_readout')
        if self.write_policy == 'on_eviction':
            version = 8
            signature.update(write_policy=self.write_policy, read_scope='evicted_non_sink',
                             write_timing='before_block', prompt_switch='preserve_state')
        if layer.output_gate == 'vdn':
            version = 9
            signature.update(output_gate='vdn', output_gates='swa_head_linear_channel',
                             gate_input='attention_hidden_pre_qkv', gate_activation='sigmoid',
                             swa_gate_init=0.99, linear_gate_init='random',
                             linear_gate_bottleneck=layer.dim, norm_affine='per_head_channel',
                             output_scale=False)
        if self.param_dtype == 'float32':
            version = 10
            signature.update(param_dtype='float32', readout_dtype='float32',
                             output_cast='backbone_fusion_boundary')
        if self.write_policy == 'on_commit' and not self.write_sink:
            version = 12
            signature.update(write_policy='on_commit', write_sink=False, read_scope='committed_non_sink',
                             write_timing='after_clean_block', prompt_switch='preserve_state')
        if self.memory_recache:
            version = 13 if self.write_policy == 'on_commit' else 11
            signature.update(prompt_switch='rebuild_recent', memory_recache_frames=self.memory_recache_frames,
                             recache_protocol='raw_clean_t0_commit_sink_fixed_v1')
        if getattr(layer, 'needs_write_hidden', False):
            signature.update(alpha_input='attention_hidden_pre_qkv_mean_per_update',
                             alpha_parameterization='vdn_kda', alpha_init='A_uniform_1_16_dt_loguniform_0.001_0.1',
                             alpha_axis='key')
        return dict(version=version, num_layers=self.num_layers, **signature)

    def prepare_recache_base_state(self, state_dict, prefix=''):
        """One-way preserve->recent rebuild for an explicitly selected full base.

        No tensor values are changed. Never call this for LoRA/resume state;
        regular load_state_dict keeps strict policy/shape/completeness checks.
        """
        key = prefix + '_extra_state'
        expected = self.get_extra_state()
        saved = normalize_memory_checkpoint(state_dict.get(key))
        if saved == expected:
            self.validate_checkpoint_state(state_dict, prefix)
            return state_dict
        if not self.memory_recache:
            raise RuntimeError('Recache base migration requires memory_recache=true')
        legacy = dict(expected)
        legacy_version = (12 if self.write_policy == 'on_commit' else
                          10 if self.param_dtype == 'float32' else 9 if self.layers[0].output_gate == 'vdn' else 8)
        legacy.update(version=legacy_version, prompt_switch='preserve_state')
        legacy.pop('memory_recache_frames')
        legacy.pop('recache_protocol')
        if saved != legacy:
            raise RuntimeError('Recache base migration permits only matching preserve-state weights; other metadata mismatch')
        converted = dict(state_dict)
        converted[key] = expected
        self.validate_checkpoint_state(converted, prefix)
        print('[Memory] Base initialization: preserve_state -> rebuild_recent; all trained parameters retained.', flush=True)
        return converted

    def set_extra_state(self, state):
        state = normalize_memory_checkpoint(state)
        if state != self.get_extra_state():
            raise RuntimeError(f'Direct memory checkpoint/config mismatch: {state} != {self.get_extra_state()}')

    def validate_checkpoint_state(self, state_dict, prefix=''):
        """Do not silently leave a missing trained projection at its zero init."""
        key = prefix + '_extra_state'
        if key not in state_dict:
            raise RuntimeError('Separate memory projection checkpoint requires complete memory weights and metadata')
        self.set_extra_state(state_dict[key])
        missing = [prefix + name for name, _ in self.named_parameters() if prefix + name not in state_dict]
        if missing:
            raise RuntimeError(f'Incomplete separate memory projection checkpoint: missing {missing}')

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        layer = self.layers[0]
        if (layer.output_projection in ('separate_zero', 'separate_random')
                or layer.vda_write_mode in ('softmax_budget', 'learned_layer_exp') or layer.vda_prior != 'identity'):
            self.validate_checkpoint_state(state_dict, prefix)
        key = prefix + '_extra_state'
        if key not in state_dict and any(k.startswith(prefix) for k in state_dict):
            layer = self.layers[0]
            legacy = (layer.state_type in ('ttt', 'delta') and layer.update_granularity == 'chunk'
                      and layer.qk_feature_map == 'l2' and layer.value_activation == 'identity'
                      and layer.decay_mode == 'scalar' and self._attention_layout is None)
            if not legacy:
                raise RuntimeError('Direct memory checkpoint has no backend metadata; cannot safely load it into this comparison backend')
            state_dict[key] = self.get_extra_state()
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict,
                                     missing_keys, unexpected_keys, error_msgs)

    def extra_repr(self):
        layer = self.layers[0]
        if self.vda_profile == 'openvdn_causal':
            return (f'layers={self.num_layers}, vda_profile=openvdn_causal, update={layer.update_granularity}, '
                    f'write=sigmoid(hidden), token_scaling=none, alpha={layer.update_granularity}_kda, features=silu_l2/silu, '
                    f'qkv=pre_qknorm, gates=swa_head/linear_channel, output_projection={layer.output_projection}, '
                    f'short_conv=none, initial_state=zeros, read=all_past_clean_commits, '
                    f'attention_layout={self._attention_layout}, offload_checkpoint_cpu={self.offload_checkpoint_cpu}')
        return (f'layers={self.num_layers}, state_type={layer.state_type}, '
                f'features={layer.qk_feature_map}/{layer.value_activation}, decay={layer.decay_mode}, '
                f'update={layer.update_granularity}, read=current_query, write_policy={self.write_policy}, write_sink={self.write_sink}, '
                f'vda_write={layer.vda_write_mode}, kappa={layer.write_kappa}, '
                f'exp_logit_clip={layer.exp_logit_clip}, diagnostics_interval={self.diagnostics_interval}, '
                f'attention_layout={self._attention_layout}, offload_checkpoint_cpu={self.offload_checkpoint_cpu}, '
                f'output_projection={layer.output_projection}, output_gate={layer.output_gate}, '
                f'query_readout={layer.query_readout}, vda_prior={layer.vda_prior}, '
                f'learned_kappa={layer.vda_write_mode in ("softmax_budget", "learned_layer_exp")}, '
                f'layer_kappa={layer.vda_write_mode == "learned_layer_exp"}, '
                f'runtime_token_normalization={layer.vda_write_mode == "scaled_exp"}')


def local_cache_view(cache, k, v, current_start, window_tokens, sink_tokens=0, replay=False):
    """Pure pre-RoPE [fixed prefix | recent including current chunk] view.

    window_tokens counts recent tokens ONLY; total capacity includes the sink.
    Prefix tokens are excluded from recent, refreshed until clean-committed,
    then preserved (including on replay). No live cache is mutated here.
    """
    count = int(cache['local_end_index'].item())
    previous_end = int(cache['global_end_index'].item())
    capacity = cache.get('cache_capacity', cache['k'].shape[1])
    if sink_tokens < 0 or window_tokens < k.shape[1] or capacity < window_tokens + sink_tokens:
        raise ValueError('SWA cache must fit the sink plus a window containing a complete chunk')
    sink_count = min(sink_tokens, count, previous_end)
    committed = int(cache.get('direct_end', 0))
    current_end = current_start + k.shape[1]
    sink_k, sink_v = cache['k'][:, :sink_count].detach(), cache['v'][:, :sink_count].detach()
    if not replay and current_start < sink_tokens and committed < min(current_end, sink_tokens):
        if current_start > sink_count:
            raise ValueError('Sink prefix must be filled in order')
        write_end = min(current_end, sink_tokens)
        sink_k = torch.cat((sink_k[:, :current_start], k[:, :write_end - current_start], sink_k[:, write_end:]), 1)
        sink_v = torch.cat((sink_v[:, :current_start], v[:, :write_end - current_start], sink_v[:, write_end:]), 1)
    recent_count = count - sink_count
    recent_start = previous_end - recent_count
    history_count = max(0, min(recent_count, current_start - recent_start))
    offset = min(k.shape[1], max(0, sink_tokens - current_start))
    new_k, new_v = k[:, offset:], v[:, offset:]
    begin = max(0, history_count - (window_tokens - new_k.shape[1]))
    history_k = cache['k'][:, sink_count + begin:sink_count + history_count].detach()
    history_v = cache['v'][:, sink_count + begin:sink_count + history_count].detach()
    return torch.cat((sink_k, history_k, new_k), 1), torch.cat((sink_v, history_v, new_v), 1)
