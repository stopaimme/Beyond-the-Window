# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
# SPDX-License-Identifier: Apache-2.0
# Modified/integrated for Beyond-the-Window.

from pipeline.streaming_training import StreamingTrainingPipeline
from typing import List, Optional, Tuple
import torch
import torch.distributed as dist

class StreamingSwitchTrainingPipeline(StreamingTrainingPipeline):

    def __init__(self, *args, **kwargs):
        if kwargs.get('apr_enabled', False):
            raise ValueError('APR is not supported by the released direct-memory pipeline')
        kwargs.pop('apr_enabled', False)
        kwargs.pop('apr_alpha_max', None)
        kwargs.pop('apr_d_window', None)
        kwargs.pop('apr_blend_sink', False)
        _global_sink = kwargs.pop('global_sink', False)
        self.train_recache_mode = kwargs.pop('train_recache_mode', 'full')
        if self.train_recache_mode not in ('full', 'none'):
            raise ValueError('train_recache_mode must be full or none')
        super().__init__(*args, **kwargs)
        if self.train_recache_mode == 'none' and not getattr(self.generator, 'direct_memory', False):
            raise ValueError('Training without recache requires direct memory')
        self.global_sink = _global_sink
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f'[StreamingSwitchTrainingPipeline] global_sink={self.global_sink} (config-driven, Opt 14 kwargs.pop fix active)')

    def generate_chunk_with_cache(self, noise: torch.Tensor, conditional_dict: dict, *, current_start_frame: int=0, requires_grad: bool=True, switch_frame_index: Optional[int]=None, switch_conditional_dict: Optional[dict]=None, switch_recache_frames: Optional[torch.Tensor]=None, return_sim_step: bool=False, memory_grad_start_frame: Optional[int]=None) -> Tuple[torch.Tensor, Optional[int], Optional[int]]:
        if switch_conditional_dict is None or switch_frame_index is None:
            return super().generate_chunk_with_cache(noise=noise, conditional_dict=conditional_dict, current_start_frame=current_start_frame, requires_grad=requires_grad, return_sim_step=return_sim_step, memory_grad_start_frame=memory_grad_start_frame)
        if memory_grad_start_frame is not None:
            raise ValueError('Explicit history writer gradient horizon is only supported without a prompt switch')
        batch_size, chunk_frames, num_channels, height, width = noise.shape
        assert chunk_frames % self.num_frame_per_block == 0
        num_blocks = chunk_frames // self.num_frame_per_block
        all_num_frames = [self.num_frame_per_block] * num_blocks
        output = torch.zeros_like(noise)
        num_denoising_steps = len(self.denoising_step_list)
        exit_flags = self.generate_and_sync_list(len(all_num_frames), num_denoising_steps, device=noise.device)
        if not requires_grad:
            start_gradient_frame_index = chunk_frames
        else:
            start_gradient_frame_index = switch_frame_index
        local_start_frame = 0
        self.generator.model.local_attn_size = int(self.local_attn_size)
        self._set_all_modules_max_attention_size(int(self.local_attn_size))
        using_second = False
        cond_in_use = conditional_dict
        for block_index, current_num_frames in enumerate(all_num_frames):
            if not using_second and local_start_frame >= switch_frame_index:
                self._recache_after_switch(output[:, :local_start_frame, ...], current_start_frame + local_start_frame, switch_conditional_dict, local_start_frame, switch_recache_frames, memory_grad=requires_grad)
                cond_in_use = switch_conditional_dict
                using_second = True
            noisy_input = noise[:, local_start_frame:local_start_frame + current_num_frames]
            memory_grad = local_start_frame >= start_gradient_frame_index
            for step_idx, current_timestep in enumerate(self.denoising_step_list):
                exit_flag = step_idx == exit_flags[0] if self.same_step_across_blocks else step_idx == exit_flags[block_index]
                timestep = torch.ones([batch_size, current_num_frames], device=noise.device, dtype=torch.int64) * current_timestep
                if not exit_flag:
                    with torch.no_grad():
                        _, denoised_pred = self.generator(noisy_image_or_video=noisy_input, conditional_dict=cond_in_use, timestep=timestep, kv_cache=self.kv_cache1, crossattn_cache=self.crossattn_cache, current_start=(current_start_frame + local_start_frame) * self.frame_seq_length, memory_grad=memory_grad)
                        if step_idx < len(self.denoising_step_list) - 1:
                            next_timestep = self.denoising_step_list[step_idx + 1]
                            noisy_input = self.scheduler.add_noise(denoised_pred.flatten(0, 1), torch.randn_like(denoised_pred.flatten(0, 1)), next_timestep * torch.ones([batch_size * current_num_frames], device=noise.device, dtype=torch.long)).unflatten(0, denoised_pred.shape[:2])
                else:
                    enable_grad = local_start_frame >= start_gradient_frame_index
                    context_manager = torch.enable_grad() if enable_grad else torch.no_grad()
                    with context_manager:
                        _, denoised_pred = self.generator(noisy_image_or_video=noisy_input, conditional_dict=cond_in_use, timestep=timestep, kv_cache=self.kv_cache1, crossattn_cache=self.crossattn_cache, current_start=(current_start_frame + local_start_frame) * self.frame_seq_length, memory_grad=memory_grad)
                    break
            output[:, local_start_frame:local_start_frame + current_num_frames] = denoised_pred
            context_timestep = torch.ones_like(timestep) * self.context_noise
            context_noisy = self.scheduler.add_noise(denoised_pred.flatten(0, 1), torch.randn_like(denoised_pred.flatten(0, 1)), context_timestep.flatten(0, 1)).unflatten(0, denoised_pred.shape[:2])
            with torch.no_grad():
                self.generator(noisy_image_or_video=context_noisy, conditional_dict=cond_in_use, timestep=context_timestep, kv_cache=self.kv_cache1, crossattn_cache=self.crossattn_cache, current_start=(current_start_frame + local_start_frame) * self.frame_seq_length, memory_commit=True, memory_grad=enable_grad)
            local_start_frame += current_num_frames
        if not self.same_step_across_blocks:
            denoised_timestep_from, denoised_timestep_to = (None, None)
        elif exit_flags[0] == len(self.denoising_step_list) - 1:
            denoised_timestep_to = 0
            denoised_timestep_from = 1000 - torch.argmin((self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0]].cuda()).abs(), dim=0).item()
        else:
            denoised_timestep_to = 1000 - torch.argmin((self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0] + 1].cuda()).abs(), dim=0).item()
            denoised_timestep_from = 1000 - torch.argmin((self.scheduler.timesteps.cuda() - self.denoising_step_list[exit_flags[0]].cuda()).abs(), dim=0).item()
        if return_sim_step:
            return (output, denoised_timestep_from, denoised_timestep_to, exit_flags[0] + 1)
        return (output, denoised_timestep_from, denoised_timestep_to)

    def _recache_after_switch(self, output, current_start_frame, new_conditional_dict, local_start_frame=None, switch_recache_frames=None, memory_grad=False):
        if self.train_recache_mode == 'none':
            with torch.no_grad():
                for entry in self.crossattn_cache:
                    entry['k'].zero_()
                    entry['v'].zero_()
                    entry['is_init'] = False
            return
        if getattr(self.generator, 'direct_memory', False):
            from utils.stream_cache import replay_direct_context
            frames = torch.cat((switch_recache_frames, output), dim=1) if switch_recache_frames is not None else output
            return replay_direct_context(self, frames, current_start_frame, new_conditional_dict, memory_grad=memory_grad)
        raise ValueError('Prompt-switch recache requires direct_memory=True')
