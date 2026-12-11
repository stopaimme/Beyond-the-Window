"""Teacher-forced AR score configuration, checkpoint conversion and wrapper."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

from utils.scheduler import FlowMatchScheduler


ROOT = Path(__file__).resolve().parents[1]


def ar_score_config(args):
    options = dict(getattr(args, 'ar_score', {}) or {})
    if not options.get('enabled', False):
        return None
    if not getattr(args, 'streaming_training', False):
        raise ValueError('AR scores require streaming_training with raw generated history')
    if getattr(args, 'independent_first_frame', False) or getattr(args, 'i2v', False):
        raise ValueError('AR scores currently support block-aligned T2V training only')
    block_size = int(options.get('num_frame_per_block', 3))
    history_frames = int(options.get('history_frames', 21))
    if block_size < 1 or history_frames == 0 or history_frames < -1:
        raise ValueError('AR score block size must be positive; history_frames must be positive or -1')
    if history_frames != -1 and history_frames % block_size:
        raise ValueError('AR score history_frames must contain whole blocks')
    for key, default in (('streaming_chunk_size', 21), ('streaming_min_new_frame', 18)):
        if int(getattr(args, key, default)) % block_size:
            raise ValueError(f'{key} must be divisible by the AR score block size')
    if int(getattr(args, 'num_frame_per_block', 3)) != block_size:
        raise ValueError('Student and TF score block boundaries must agree')
    result = dict(type='wan_tf_ar_v1', num_frame_per_block=block_size,
                  history_frames=history_frames, context_timestep=0,
                  target='raw_new_frames', patch_embedding_layout='cthw',
                  timestep_shift=float(getattr(args, 'model_kwargs', {}).get('timestep_shift', 8.0)))
    for role in ('real', 'fake'):
        key = f'{role}_checkpoint'
        if not options.get(key):
            raise ValueError(f'ar_score.{key} is required')
        path = Path(options[key]).expanduser()
        path = path if path.is_absolute() else ROOT / path
        if not path.is_file():
            raise FileNotFoundError(path)
        result[key] = str(path.resolve())
        result[f'{role}_name'] = getattr(args, f'{role}_name', 'Wan2.1-T2V-1.3B')
    return result


def convert_tf_state_dict(checkpoint, expected_state):
    """Wan-TF/RCM uses net.* and a linear C,T,H,W patch projection."""
    state = checkpoint
    if not isinstance(state, Mapping):
        raise ValueError('Wan-TF checkpoint must contain a state dict')
    for key in ('state_dict', 'model', 'generator'):
        if key in state and isinstance(state[key], Mapping):
            state = state[key]
            break
    converted = {}
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError('Wan-TF state dict must contain only named tensors')
        name = key
        for prefix in ('module.', 'net.', 'model.'):
            if name.startswith(prefix):
                name = name[len(prefix):]
        if name in converted:
            raise ValueError(f'Duplicate Wan-TF parameter: {name}')
        if name == 'patch_embedding.weight' and value.ndim == 2:
            shape = expected_state[name].shape
            if value.shape != (shape[0], expected_state[name].numel() // shape[0]):
                raise ValueError('Wan-TF patch embedding shape mismatch')
            value = value.reshape(shape)
        converted[name] = value
    missing = sorted(set(expected_state) - set(converted))
    unexpected = sorted(set(converted) - set(expected_state))
    wrong_shapes = [name for name in set(expected_state) & set(converted)
                    if expected_state[name].shape != converted[name].shape]
    if missing or unexpected or wrong_shapes:
        raise ValueError(f'Incompatible Wan-TF checkpoint: missing={missing}, '
                         f'unexpected={unexpected}, shape_mismatch={sorted(wrong_shapes)}')
    return converted


def teacher_forcing_mask(history_frames, target_frames, frame_seqlen, block_size, history_limit=-1):
    """Layout: [clean history, clean target, noisy target]. No target leakage."""
    clean_tokens = (history_frames + target_frames) * frame_seqlen
    total_tokens = clean_tokens + target_frames * frame_seqlen
    block_tokens = block_size * frame_seqlen

    def mask(b, h, q, k):
        q_clean, k_clean = q < clean_tokens, k < clean_tokens
        q_time = torch.where(q_clean, q, q - clean_tokens + history_frames * frame_seqlen)
        k_time = torch.where(k_clean, k, k - clean_tokens + history_frames * frame_seqlen)
        q_block, k_block = q_time // block_tokens, k_time // block_tokens
        clean_visible = k_clean & torch.where(q_clean, k_block <= q_block, k_block < q_block)
        if history_limit != -1:
            clean_visible = clean_visible & (k_time >= q_block * block_tokens - history_limit * frame_seqlen)
        noisy_visible = (~q_clean) & (~k_clean) & (q_block == k_block)
        valid = (q < total_tokens) & (k < total_tokens)
        return (valid & (clean_visible | noisy_visible)) | (q == k)

    return mask


class WanTFScoreWrapper(nn.Module):
    def __init__(self, model_name, checkpoint_path, num_frame_per_block=3,
                 history_frames=21, timestep_shift=8.0):
        super().__init__()
        from wan.modules.causal_score_model import CausalWanTFScoreModel
        from wan.modules.model import rope_params

        config = CausalWanTFScoreModel.load_config(str(ROOT / 'wan_models' / model_name))
        with torch.device('meta'):
            self.model = CausalWanTFScoreModel.from_config(config)
            self.model.enable_tf_score(num_frame_per_block, history_frames)
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True, mmap=True)
        state = convert_tf_state_dict(checkpoint, self.model.state_dict())
        self.model.load_state_dict(state, strict=True, assign=True)
        head_dim = self.model.dim // self.model.num_heads
        self.model.freqs = torch.cat([
            rope_params(1024, head_dim - 4 * (head_dim // 6)),
            rope_params(1024, 2 * (head_dim // 6)),
            rope_params(1024, 2 * (head_dim // 6)),
        ], dim=1)
        self.model.eval()
        self.scheduler = FlowMatchScheduler(shift=timestep_shift, sigma_min=0.0, extra_one_step=True)
        self.scheduler.set_timesteps(1000, training=True)

    def enable_gradient_checkpointing(self):
        self.model.enable_gradient_checkpointing()

    def forward(self, noisy_image_or_video, conditional_dict, timestep, *,
                history_latents=None, clean_target=None):
        if clean_target is None:
            raise ValueError('TF AR scores require clean_target for preceding generated blocks')
        flow = self.model(
            noisy_image_or_video.permute(0, 2, 1, 3, 4), t=timestep,
            context=conditional_dict['prompt_embeds'],
            clean_target=clean_target.detach().permute(0, 2, 1, 3, 4),
            history_latents=None if history_latents is None else history_latents.detach().permute(0, 2, 1, 3, 4),
        ).permute(0, 2, 1, 3, 4)
        times = self.scheduler.timesteps.to(device=flow.device, dtype=torch.float64)
        ids = (times[None] - timestep.flatten().double()[:, None]).abs().argmin(dim=1)
        sigma = self.scheduler.sigmas.to(device=flow.device, dtype=torch.float64)[ids]
        sigma = sigma.reshape(*flow.shape[:2], 1, 1, 1)
        x0 = (noisy_image_or_video.double() - sigma * flow.double()).to(flow.dtype)
        return flow, x0
