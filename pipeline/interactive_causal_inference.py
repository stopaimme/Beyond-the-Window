# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
# SPDX-License-Identifier: Apache-2.0
# Modified/integrated for Beyond-the-Window.

from typing import List, Optional
import torch
from utils.wan_wrapper import WanDiffusionWrapper, WanTextEncoder, WanVAEWrapper
from utils.memory import gpu, get_cuda_free_memory_gb, move_model_to_device_with_memory_preservation
from pipeline.causal_inference import CausalInferencePipeline
from utils.stream_cache import attention_cache_frames
import torch.distributed as dist

class InteractiveCausalInferencePipeline(CausalInferencePipeline):

    def __init__(self, args, device, *, generator: Optional[WanDiffusionWrapper]=None, text_encoder: Optional[WanTextEncoder]=None, vae: Optional[WanVAEWrapper]=None):
        super().__init__(args, device, generator=generator, text_encoder=text_encoder, vae=vae)
        self.global_sink = getattr(args, 'global_sink', False)
        if getattr(args, 'apr_enabled', False):
            raise ValueError('APR is not supported by the released direct-memory pipeline')
        self.inference_recache_mode = getattr(args, 'inference_recache_mode', 'full')
        if self.inference_recache_mode not in ('full', 'local_only', 'none'):
            raise ValueError('Unknown inference_recache_mode')
        if self.inference_recache_mode != 'full' and not getattr(self.generator, 'direct_memory', False):
            raise ValueError('Recache ablations require the direct-memory inference pipeline')

    def _recache_after_switch(self, output, current_start_frame, new_conditional_dict):
        mode = getattr(self, 'inference_recache_mode', 'full')
        if mode == 'none':
            for entry in self.crossattn_cache:
                entry['k'].zero_()
                entry['v'].zero_()
                entry['is_init'] = False
            return
        if getattr(self.generator, 'direct_memory', False):
            from utils.stream_cache import replay_direct_context, direct_memory_bank, rebuild_direct_recent_memory
            if mode == 'local_only':
                bank = direct_memory_bank(self.generator)
                if bank is None or not bank.memory_recache:
                    raise ValueError('local_only requires a checkpoint configured for recent memory recache')
                if getattr(self, 'disable_memory_recache', False):
                    raise ValueError('Do not combine local_only with legacy disable_memory_recache')
                if current_start_frame == 0:
                    for entry in self.crossattn_cache:
                        entry['k'].zero_()
                        entry['v'].zero_()
                        entry['is_init'] = False
                    return
                return rebuild_direct_recent_memory(self, bank, output[:, :current_start_frame],
                                                    current_start_frame, new_conditional_dict, rebuild_memory=False)
            return replay_direct_context(self, output[:, :current_start_frame], current_start_frame, new_conditional_dict)
        raise ValueError('Prompt-switch recache requires direct_memory=True')


    def inference(self, noise: torch.Tensor, *, text_prompts_list: List[List[str]], switch_frame_indices: List[int], return_latents: bool=False, low_memory: bool=False):
        batch_size, num_output_frames, num_channels, height, width = noise.shape
        assert len(text_prompts_list) >= 1, 'text_prompts_list must not be empty'
        assert len(switch_frame_indices) == len(text_prompts_list) - 1, 'length of switch_frame_indices should be one less than text_prompts_list'
        assert num_output_frames % self.num_frame_per_block == 0
        num_blocks = num_output_frames // self.num_frame_per_block
        print(text_prompts_list)
        cond_list = [self.text_encoder(text_prompts=p) for p in text_prompts_list]
        if low_memory:
            gpu_memory_preservation = get_cuda_free_memory_gb(gpu) + 5
            move_model_to_device_with_memory_preservation(self.text_encoder, target_device=gpu, preserved_memory_gb=gpu_memory_preservation)
        output_device = torch.device('cpu') if low_memory else noise.device
        output = torch.zeros([batch_size, num_output_frames, num_channels, height, width], device=output_device, dtype=noise.dtype)
        local_attn_cfg = getattr(self.args.model_kwargs, 'local_attn_size', -1)
        kv_policy = ''
        if local_attn_cfg != -1:
            kv_cache_size = attention_cache_frames(self.generator, local_attn_cfg) * self.frame_seq_length
            kv_policy = f'int->local, size={local_attn_cfg}'
        else:
            kv_cache_size = num_output_frames * self.frame_seq_length
            kv_policy = 'global (-1)'
        print(f'kv_cache_size: {kv_cache_size} (policy: {kv_policy}, frame_seq_length: {self.frame_seq_length}, num_output_frames: {num_output_frames})')
        self._initialize_kv_cache(batch_size, dtype=noise.dtype, device=noise.device, kv_cache_size_override=kv_cache_size)
        self._initialize_crossattn_cache(batch_size=batch_size, dtype=noise.dtype, device=noise.device)
        current_start_frame = 0
        self.generator.model.local_attn_size = self.local_attn_size
        print(f'[inference] local_attn_size set on model: {self.generator.model.local_attn_size}')
        self._set_all_modules_max_attention_size(self.local_attn_size)
        all_num_frames = [self.num_frame_per_block] * num_blocks
        segment_idx = 0
        next_switch_pos = switch_frame_indices[segment_idx] if segment_idx < len(switch_frame_indices) else None
        for current_num_frames in all_num_frames:
            if next_switch_pos is not None and current_start_frame >= next_switch_pos:
                segment_idx += 1
                self._recache_after_switch(output, current_start_frame, cond_list[segment_idx])
                next_switch_pos = switch_frame_indices[segment_idx] if segment_idx < len(switch_frame_indices) else None
                print(f'segment_idx: {segment_idx}')
                print(f'text_prompts_list[segment_idx]: {text_prompts_list[segment_idx]}')
            cond_in_use = cond_list[segment_idx]
            noisy_input = noise[:, current_start_frame:current_start_frame + current_num_frames]
            for index, current_timestep in enumerate(self.denoising_step_list):
                timestep = torch.ones([batch_size, current_num_frames], device=noise.device, dtype=torch.int64) * current_timestep
                if index < len(self.denoising_step_list) - 1:
                    _, denoised_pred = self.generator(noisy_image_or_video=noisy_input, conditional_dict=cond_in_use, timestep=timestep, kv_cache=self.kv_cache1, crossattn_cache=self.crossattn_cache, current_start=current_start_frame * self.frame_seq_length)
                    next_timestep = self.denoising_step_list[index + 1]
                    noisy_input = self.scheduler.add_noise(denoised_pred.flatten(0, 1), torch.randn_like(denoised_pred.flatten(0, 1)), next_timestep * torch.ones([batch_size * current_num_frames], device=noise.device, dtype=torch.long)).unflatten(0, denoised_pred.shape[:2])
                else:
                    _, denoised_pred = self.generator(noisy_image_or_video=noisy_input, conditional_dict=cond_in_use, timestep=timestep, kv_cache=self.kv_cache1, crossattn_cache=self.crossattn_cache, current_start=current_start_frame * self.frame_seq_length)
            output[:, current_start_frame:current_start_frame + current_num_frames] = denoised_pred.to(output.device)
            context_timestep = torch.ones_like(timestep) * self.args.context_noise
            self.generator(noisy_image_or_video=denoised_pred, conditional_dict=cond_in_use, timestep=context_timestep, kv_cache=self.kv_cache1, crossattn_cache=self.crossattn_cache, current_start=current_start_frame * self.frame_seq_length, memory_commit=True)
            current_start_frame += current_num_frames
        video = self.vae.decode_to_pixel(output.to(noise.device), use_cache=False)
        video = (video * 0.5 + 0.5).clamp(0, 1)
        if return_latents:
            return (video, output)
        return video
