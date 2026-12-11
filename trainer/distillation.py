# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
# Modified/integrated for Beyond-the-Window.

import gc
import json
import numpy as np
import logging
import random
import re
from pathlib import Path
from utils.dataset import TextDataset, TwoTextDataset, cycle
from utils.distributed import EMA_FSDP, fsdp_wrap, fsdp_state_dict, launch_distributed_job
from utils.misc import set_seed, merge_dict_list
from utils.training_memory import saved_tensor_offload, detach_log_tensors, offload_training_activations
from utils.tracking import prepare_tracking_config
from utils.stream_cache import release_direct_pipeline_cache, validate_local_kv_checkpoint
import torch.distributed as dist
from omegaconf import OmegaConf
from model import DMD, DMDSwitch
from model.streaming_training import StreamingTrainingModel
import torch
import wandb
import time
import os
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig, FullOptimStateDictConfig
from torchvision.io import write_video
import peft
import safetensors.torch
from pipeline import CausalInferencePipeline, SwitchCausalInferencePipeline
try:
    from one_logger_utils import OneLoggerUtils
except ImportError:
    OneLoggerUtils = None
import time


from utils.checkpoint_compat import normalize_memory_checkpoint

def _validate_score_model_config(checkpoint, expected_config):
    saved_config = checkpoint.get('score_model_config')
    if saved_config != expected_config:
        raise ValueError(
            'Score model configuration mismatch: '
            f'checkpoint={saved_config!r}, current={expected_config!r}. '
            'Legacy bidirectional and AR score checkpoints cannot be mixed on resume.'
        )


class Trainer:

    def __init__(self, config):
        prepare_tracking_config(config)
        self.config = config
        if config.model_kwargs.get('local_kv_only', False) and config.get('memory_kwargs', {}).get('enabled', False):
            raise ValueError('local_kv_only must disable memory_kwargs.enabled')
        self.freeze_generator_backbone = bool(getattr(config, 'freeze_generator_backbone', False))
        if self.freeze_generator_backbone:
            memory_config = getattr(config, 'memory_kwargs', {})
            if (config.distribution_loss not in ('dmd', 'dmd_switch')
                    or not memory_config.get('enabled', False)
                    or memory_config.get('type', 'query') != 'direct'
                    or not config.model_kwargs.get('direct_memory', False)):
                raise ValueError('freeze_generator_backbone requires DMD with enabled direct memory')
            if not float(config.lr) > 0:
                raise ValueError('Keep lr positive: it sets the memory learning-rate base even with a frozen backbone')
        self.step = 0
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        launch_distributed_job()
        global_rank = dist.get_rank()
        self.world_size = dist.get_world_size()
        self.dtype = torch.bfloat16 if config.mixed_precision else torch.float32
        self.device = torch.cuda.current_device()
        self.is_main_process = global_rank == 0
        self.causal = config.causal
        self.disable_wandb = config.disable_wandb
        if config.seed == 0:
            random_seed = torch.randint(0, 10000000, (1,), device=self.device)
            dist.broadcast(random_seed, src=0)
            config.seed = random_seed.item()
        set_seed(config.seed + global_rank)
        self.use_one_logger = getattr(config, 'use_one_logger', False)
        if self.is_main_process and (not self.disable_wandb):
            # W&B reads WANDB_API_KEY or the user's local login; never serialize a key.
            wandb.init(config=OmegaConf.to_container(config, resolve=True), name=config.config_name, mode=os.environ.get('WANDB_MODE', 'online'), entity=config.wandb_entity, project=config.wandb_project, dir=config.wandb_save_dir)
        self.output_path = config.logdir
        app_start_time = time.time_ns() / 1000000
        if self.use_one_logger and OneLoggerUtils is not None and (dist.get_rank() == 0) and (not self.disable_wandb):
            app_tag_run_name = f'dmd_{config.real_name[:6]}_local_attn_size_{config.model_kwargs.local_attn_size}_lr_{config.lr}'
            app_tag_run_version = '0.0.0'
            app_tag = f'{app_tag_run_name}_{app_tag_run_version}_{config.batch_size}_{dist.get_world_size()}'
            one_logger_config = {'enable_for_current_rank': True, 'one_logger_async': True, 'one_logger_project': getattr(config, 'one_logger_project', 'beyond-the-window'), 'log_every_n_train_iterations': getattr(config, 'log_iters', 10), 'app_tag_run_version': app_tag_run_version, 'summary_data_schema_version': '1.0.0', 'app_run_type': 'training', 'app_tag': app_tag, 'app_tag_run_name': app_tag_run_name, 'one_logger_run_name': app_tag_run_name, 'world_size': dist.get_world_size(), 'global_batch_size': config.batch_size * getattr(config, 'gradient_accumulation_steps', 1) * dist.get_world_size(), 'batch_size': config.batch_size, 'train_iterations_target': getattr(config, 'max_iters', 0), 'train_samples_target': getattr(config, 'max_iters', 0) * config.batch_size if getattr(config, 'max_iters', 0) else 0, 'is_train_iterations_enabled': True, 'is_baseline_run': False, 'is_test_iterations_enabled': False, 'is_validation_iterations_enabled': True, 'is_save_checkpoint_enabled': True, 'is_log_throughput_enabled': False, 'micro_batch_size': config.batch_size, 'seq_length': getattr(config, 'image_or_video_shape')[1] * getattr(config, 'image_or_video_shape')[3] * getattr(config, 'image_or_video_shape')[4], 'save_checkpoint_strategy': 'sync'}
            self.one_logger = OneLoggerUtils(one_logger_config)
            self.one_logger.on_app_start(app_start_time=app_start_time)
        else:
            self.one_logger = None
        if self.one_logger is not None:
            self.one_logger.on_model_init_start()
        if config.distribution_loss == 'causvid':
            self.model = CausVid(config, device=self.device)
        elif config.distribution_loss == 'dmd':
            self.model = DMD(config, device=self.device)
        elif config.distribution_loss == 'dmd_switch':
            self.model = DMDSwitch(config, device=self.device)
        elif config.distribution_loss == 'dmd_window':
            self.model = DMDWindow(config, device=self.device)
        elif config.distribution_loss == 'sid':
            self.model = SiD(config, device=self.device)
        else:
            raise ValueError('Invalid distribution matching loss')
        self.fake_score_state_dict_cpu = self.model.fake_score.state_dict()
        auto_resume = getattr(config, 'auto_resume', True)
        self.is_lora_enabled = False
        self.lora_config = None
        if hasattr(config, 'adapter') and config.adapter is not None:
            self.is_lora_enabled = True
            self.lora_config = config.adapter
            if self.is_main_process:
                print(f'LoRA enabled with config: {self.lora_config}')
                print('Loading base model and applying LoRA before FSDP wrapping...')
            base_checkpoint_path = getattr(config, 'generator_ckpt', None)
            if base_checkpoint_path:
                if self.is_main_process:
                    print(f'Loading base model from {base_checkpoint_path} (before applying LoRA)')
                base_checkpoint = normalize_memory_checkpoint(torch.load(base_checkpoint_path, map_location='cpu'))
                validate_local_kv_checkpoint(config, base_checkpoint)
                gen_key = 'generator' if 'generator' in base_checkpoint else 'model' if 'model' in base_checkpoint else None
                init_from_ema = getattr(config, 'init_from_ema', False)
                use_ema_source = init_from_ema and 'generator_ema' in base_checkpoint
                if init_from_ema and not use_ema_source:
                    raise ValueError(f"init_from_ema=true requires generator_ema in {base_checkpoint_path}; refusing live-weight fallback")
                if init_from_ema and gen_key is None:
                    raise ValueError('EMA base initialization also requires generator/model for live memory parameters')
                if gen_key is not None:
                    src = 'generator_ema' if use_ema_source else gen_key
                    if self.is_main_process:
                        print(f'Loading pretrained generator from {base_checkpoint_path} (source key: {src})')
                    encoder_source = base_checkpoint[gen_key]
                    encoder_keys = {k.replace('_fsdp_wrapped_module.', ''): v for k, v in encoder_source.items() if 'state_memory' in k}
                    self._pending_encoder_state = encoder_keys
                    main_source = base_checkpoint['generator_ema'] if use_ema_source else encoder_source
                    gen_state = {k.replace('_fsdp_wrapped_module.', ''): v for k, v in main_source.items() if 'state_memory' not in k}
                    result = self.model.generator.load_state_dict(gen_state, strict=False)
                    if use_ema_source and (result.missing_keys or result.unexpected_keys):
                        raise ValueError(f'Incomplete EMA backbone initialization: missing={result.missing_keys}, unexpected={result.unexpected_keys}')
                    if self.is_main_process:
                        if result.missing_keys:
                            print(f'Missing keys (will be randomly initialized): {result.missing_keys}')
                        if result.unexpected_keys:
                            print(f'Unexpected keys (ignored): {result.unexpected_keys}')
                        print('Generator weights loaded successfully')
                elif self.is_main_process:
                    print('Warning: Generator checkpoint not found in base model.')
                if getattr(self.model, 'ar_score_enabled', False):
                    if self.is_main_process:
                        print('[AR score] Skipping base checkpoint critic; preserving the TF fake-score base.')
                elif not getattr(getattr(self, 'config', None), 'load_base_critic', True):
                    if self.is_main_process:
                        print('[Score] Skipping base checkpoint critic; preserving original Wan fake-score weights.')
                elif 'critic' in base_checkpoint:
                    if self.is_main_process:
                        print(f'Loading pretrained critic from {base_checkpoint_path}')
                    result = self.model.fake_score.load_state_dict(base_checkpoint['critic'], strict=True)
                    if self.is_main_process:
                        print('Critic weights loaded successfully')
                elif self.is_main_process:
                    print('Warning: Critic checkpoint not found in base model.')
            elif self.is_main_process:
                raise ValueError('No base model checkpoint specified for LoRA training.')
            if 'step' in base_checkpoint:
                self.step = base_checkpoint['step']
                if self.is_main_process:
                    print(f'base_checkpoint step: {self.step}')
            elif self.is_main_process:
                print('Warning: Step not found in checkpoint, starting from step 0.')
            if self.is_main_process:
                print('Applying LoRA to models...')
            self.model.generator.model = self._configure_lora_for_model(self.model.generator.model, 'generator')
            if getattr(self.lora_config, 'apply_to_critic', True):
                self.model.fake_score.model = self._configure_lora_for_model(self.model.fake_score.model, 'fake_score')
                if self.is_main_process:
                    print('LoRA applied to both generator and critic')
            elif self.is_main_process:
                print('LoRA applied to generator only')
            lora_checkpoint_path = None
            if auto_resume and self.output_path:
                latest_checkpoint = self.find_latest_checkpoint(self.output_path)
                if latest_checkpoint:
                    try:
                        checkpoint = normalize_memory_checkpoint(torch.load(latest_checkpoint, map_location='cpu'))
                        validate_local_kv_checkpoint(config, checkpoint, resume=True)
                        if bool(checkpoint.get('freeze_generator_backbone', False)) != self.freeze_generator_backbone:
                            raise ValueError('Backbone freeze mode differs from auto-resume checkpoint; use a new logdir and explicit lora_ckpt')
                        _validate_score_model_config(checkpoint, getattr(self.model, 'score_model_config', None))
                        if 'generator_lora' in checkpoint and 'critic_lora' in checkpoint:
                            lora_checkpoint_path = latest_checkpoint
                            if self.is_main_process:
                                print(f'Auto resume: Found LoRA checkpoint at {lora_checkpoint_path}')
                        else:
                            raise ValueError(f'Checkpoint {latest_checkpoint} is not a LoRA checkpoint. Found keys: {list(checkpoint.keys())}')
                    except Exception as e:
                        if self.is_main_process:
                            print(f'Error validating checkpoint: {e}')
                        raise e
                elif self.is_main_process:
                    print('Auto resume: No LoRA checkpoint found in logdir')
            elif auto_resume:
                if self.is_main_process:
                    print('Auto resume enabled but no logdir specified for LoRA')
            elif self.is_main_process:
                print('Auto resume disabled for LoRA')
            if lora_checkpoint_path is None:
                lora_ckpt_path = getattr(config, 'lora_ckpt', None)
                if lora_ckpt_path:
                    try:
                        checkpoint = normalize_memory_checkpoint(torch.load(lora_ckpt_path, map_location='cpu'))
                        _validate_score_model_config(checkpoint, getattr(self.model, 'score_model_config', None))
                        if 'generator_lora' in checkpoint and 'critic_lora' in checkpoint:
                            lora_checkpoint_path = lora_ckpt_path
                            if self.is_main_process:
                                print(f'Using explicit LoRA checkpoint: {lora_checkpoint_path}')
                        else:
                            raise ValueError(f'Explicit LoRA checkpoint {lora_ckpt_path} is not a valid LoRA checkpoint. Found keys: {list(checkpoint.keys())}')
                    except Exception as e:
                        if self.is_main_process:
                            print(f'Error loading explicit LoRA checkpoint: {e}')
                        raise e
                elif self.is_main_process:
                    print('No LoRA checkpoint specified, starting LoRA training from scratch')
            if lora_checkpoint_path:
                if self.is_main_process:
                    print(f'Loading LoRA checkpoint from {lora_checkpoint_path} (before FSDP wrapping)')
                lora_checkpoint = normalize_memory_checkpoint(torch.load(lora_checkpoint_path, map_location='cpu'))
                validate_local_kv_checkpoint(config, lora_checkpoint)
                saved_score_config = lora_checkpoint.get('score_model_config')
                current_score_config = getattr(self.model, 'score_model_config', None)
                if saved_score_config != current_score_config:
                    raise ValueError(
                        'Score model configuration mismatch: '
                        f'checkpoint={saved_score_config!r}, current={current_score_config!r}. '
                        'Legacy bidirectional and AR score checkpoints cannot be mixed on resume.'
                    )
                from utils.lora_utils import set_lora_adapter_state_dict
                if 'generator_lora' in lora_checkpoint:
                    if self.is_main_process:
                        print(f"Loading LoRA generator weights: {len(lora_checkpoint['generator_lora'])} keys in checkpoint")
                    set_lora_adapter_state_dict(self.model.generator.model, lora_checkpoint['generator_lora'])
                if 'critic_lora' in lora_checkpoint:
                    if self.is_main_process:
                        print(f"Loading LoRA critic weights: {len(lora_checkpoint['critic_lora'])} keys in checkpoint")
                    set_lora_adapter_state_dict(self.model.fake_score.model, lora_checkpoint['critic_lora'])
                if 'state_memory' in lora_checkpoint:
                    self._pending_encoder_state_lora = lora_checkpoint['state_memory']
                if 'encoder_optimizer' in lora_checkpoint:
                    self._pending_encoder_optim_state = lora_checkpoint['encoder_optimizer']
                if 'step' in lora_checkpoint:
                    self.step = lora_checkpoint['step']
                    if self.is_main_process:
                        print(f'Resuming LoRA training from step {self.step}')
            elif self.is_main_process:
                print('No LoRA checkpoint to load, starting from scratch')
        if self.freeze_generator_backbone:
            self.model.generator.requires_grad_(False)
            if self.is_main_process:
                print('[MemoryOnly] Student backbone and generator LoRA frozen; memory and critic remain trainable.')
        prefetch = getattr(config, 'fsdp_backward_prefetch', 'pre')
        self.model.generator = fsdp_wrap(self.model.generator, sharding_strategy=config.sharding_strategy, mixed_precision=config.mixed_precision, wrap_strategy=config.generator_fsdp_wrap_strategy, backward_prefetch=prefetch)
        self.model.real_score = fsdp_wrap(self.model.real_score, sharding_strategy=config.sharding_strategy, mixed_precision=config.mixed_precision, wrap_strategy=config.real_score_fsdp_wrap_strategy, cpu_offload=getattr(config, 'real_score_cpu_offload', False), backward_prefetch=prefetch)
        self.model.fake_score = fsdp_wrap(self.model.fake_score, sharding_strategy=config.sharding_strategy, mixed_precision=config.mixed_precision, wrap_strategy=config.fake_score_fsdp_wrap_strategy, backward_prefetch=prefetch)
        self.model.text_encoder = fsdp_wrap(self.model.text_encoder, sharding_strategy=config.sharding_strategy, mixed_precision=config.mixed_precision, wrap_strategy=config.text_encoder_fsdp_wrap_strategy, cpu_offload=getattr(config, 'text_encoder_cpu_offload', False), backward_prefetch=prefetch)
        self.model.vae.cpu_offload = bool(getattr(config, 'vae_cpu_offload', False))
        self.model.vae = self.model.vae.to(device='cpu' if self.model.vae.cpu_offload else self.device, dtype=torch.bfloat16 if config.mixed_precision else torch.float32)
        memory_kwargs = getattr(config, 'memory_kwargs', None)
        _mem_enabled = memory_kwargs.get('enabled', False) if isinstance(memory_kwargs, dict) else getattr(memory_kwargs, 'enabled', False) if memory_kwargs is not None else False
        self.state_memory = None
        if _mem_enabled:
            from model.memory_factory import build_memory_encoder, get_memory_type
            is_direct = get_memory_type(memory_kwargs) == 'direct'
            if is_direct != bool(getattr(config, 'model_kwargs', {}).get('direct_memory', False)):
                raise ValueError('memory_kwargs.type=direct and model_kwargs.direct_memory must be enabled together')
            if is_direct and getattr(config, 'context_noise', 0) != 0:
                raise ValueError('Direct memory training requires context_noise=0')
            memory_dtype = torch.bfloat16 if config.mixed_precision else torch.float32
            if is_direct and getattr(memory_kwargs, 'param_dtype', 'follow_model') == 'float32':
                memory_dtype = torch.float32
            self.state_memory = build_memory_encoder(memory_kwargs).to(device=self.device, dtype=memory_dtype)
            if is_direct:
                self.state_memory.configure_attention(
                    config.model_kwargs.local_attn_size, config.model_kwargs.get('sink_size', 0),
                    config.model_kwargs.get('relative_rope_pmax', 21))
            if self.is_main_process:
                print(f'[Memory] type={get_memory_type(memory_kwargs)} module={type(self.state_memory).__name__} params={sum((p.numel() for p in self.state_memory.parameters())) / 1e6:.2f}M')
                print(f'[Memory] {self.state_memory.extra_repr()}' if hasattr(self.state_memory, 'extra_repr') else '')
                for n, p in self.state_memory.named_parameters():
                    break
            pending = getattr(self, '_pending_encoder_state', {})
            prefix = 'model.state_memory.'
            enc_state = {k[len(prefix):]: v for k, v in pending.items() if k.startswith(prefix)}
            if is_direct and self.is_lora_enabled:
                if getattr(getattr(self, 'config', None), 'allow_memory_recache_init', False):
                    enc_state = self.state_memory.prepare_recache_base_state(enc_state)
                self.state_memory.validate_checkpoint_state(enc_state)
            if enc_state:
                self.state_memory.load_state_dict(enc_state, strict=False)
            if self.is_lora_enabled and lora_checkpoint_path:
                from utils.lora_utils import restore_lora_memory
                restore_lora_memory(self.state_memory, lora_checkpoint)
            if dist.is_initialized():
                for p in self.state_memory.parameters():
                    dist.broadcast(p.data, src=0)
            gen = self.model.generator
            if hasattr(gen, '_fsdp_wrapped_module'):
                wrapper = gen._fsdp_wrapped_module
                causal_model_or_fsdp = wrapper.model
                from torch.distributed.fsdp import FullyShardedDataParallel as _FSDP
                if isinstance(causal_model_or_fsdp, _FSDP):
                    inner = causal_model_or_fsdp._fsdp_wrapped_module
                else:
                    inner = causal_model_or_fsdp
                if hasattr(inner, 'base_model') and hasattr(inner.base_model, 'model'):
                    inner = inner.base_model.model
            else:
                inner = gen.model
            object.__setattr__(inner, 'state_memory', self.state_memory)
        _use_sink_memory = memory_kwargs.get('use_sink_memory', False) if isinstance(memory_kwargs, dict) else getattr(memory_kwargs, 'use_sink_memory', False) if memory_kwargs is not None else False
        if _use_sink_memory:
            raise ValueError('Learned sink memory is not part of the released method')
        rename_param = lambda name: name.replace('_fsdp_wrapped_module.', '').replace('_checkpoint_wrapped_module.', '').replace('_orig_mod.', '')
        self.name_to_trainable_params = {}
        for n, p in self.model.generator.named_parameters():
            if not p.requires_grad:
                continue
            renamed_n = rename_param(n)
            self.name_to_trainable_params[renamed_n] = p
        ema_weight = config.ema_weight
        self.generator_ema = None
        if ema_weight is not None and ema_weight > 0.0 and not self.freeze_generator_backbone:
            if self.is_lora_enabled:
                if self.is_main_process:
                    print(f'EMA disabled in LoRA mode (LoRA provides efficient parameter updates without EMA)')
                self.generator_ema = None
            else:
                print(f'Setting up EMA with weight {ema_weight}')
                self.generator_ema = EMA_FSDP(self.model.generator, decay=ema_weight)
        print(f'[INIT-DBG] rank={dist.get_rank()} EMA done', flush=True)
        if self.one_logger is not None:
            self.one_logger.on_model_init_end()
        if self.one_logger is not None:
            self.one_logger.on_optimizer_init_start()
        self.generator_optimizer = None
        if not self.freeze_generator_backbone:
            self.generator_optimizer = torch.optim.AdamW([p for p in self.model.generator.parameters() if p.requires_grad], lr=config.lr, betas=(config.beta1, config.beta2), weight_decay=config.weight_decay, foreach=False if getattr(config, 'optimizer_low_memory', False) else None)
        else:
            if any(p.requires_grad for p in self.model.generator.parameters()):
                raise RuntimeError('Frozen student still has trainable backbone parameters')
            if self.state_memory is None or not any(p.requires_grad for p in self.state_memory.parameters()):
                raise RuntimeError('Memory-only DMD requires trainable external memory')
        print(f'[INIT-DBG] rank={dist.get_rank()} generator optimizer done', flush=True)
        self.encoder_optimizer = None
        if self.state_memory is not None:
            enc_lr_mult = memory_kwargs.get('encoder_lr_multiplier', 5.0) if isinstance(memory_kwargs, dict) else getattr(memory_kwargs, 'encoder_lr_multiplier', 5.0)
            enc_params = (self.state_memory.optimizer_param_groups(config.lr)
                          if getattr(self.state_memory, 'is_direct', False)
                          else [p for p in self.state_memory.parameters() if p.requires_grad])
            self.encoder_optimizer = torch.optim.AdamW(enc_params, lr=config.lr * enc_lr_mult, betas=(config.beta1, config.beta2), weight_decay=config.weight_decay, foreach=False if getattr(config, 'optimizer_low_memory', False) else None)
            pending_optim = getattr(self, '_pending_encoder_optim_state', None)
            if pending_optim:
                self.encoder_optimizer.load_state_dict(pending_optim)
        self.critic_optimizer = torch.optim.AdamW([param for param in self.model.fake_score.parameters() if param.requires_grad], lr=config.lr_critic if hasattr(config, 'lr_critic') else config.lr, betas=(config.beta1_critic, config.beta2_critic), weight_decay=config.weight_decay, foreach=False if getattr(config, 'optimizer_low_memory', False) else None)
        print(f'[INIT-DBG] rank={dist.get_rank()} all optimizers done', flush=True)
        if self.one_logger is not None:
            self.one_logger.on_optimizer_init_end()
        if self.one_logger is not None:
            self.one_logger.on_dataloader_init_start()
        if self.config.i2v:
            dataset = ShardingLMDBDataset(config.data_path, max_pair=int(100000000.0))
        elif self.config.distribution_loss == 'dmd_switch':
            dataset = TwoTextDataset(config.data_path, config.switch_prompt_path)
        else:
            dataset = TextDataset(config.data_path)
        sampler = torch.utils.data.distributed.DistributedSampler(dataset, shuffle=True, drop_last=True)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=config.batch_size, sampler=sampler, num_workers=8)
        if dist.get_rank() == 0:
            print('DATASET SIZE %d' % len(dataset))
        self.dataloader = cycle(dataloader)
        print(f'[INIT-DBG] rank={dist.get_rank()} dataloader done', flush=True)
        self.fixed_vis_batch = None
        self.vis_interval = getattr(config, 'vis_interval', -1)
        if (self.vis_interval > 0 and len(getattr(config, 'vis_video_lengths', [])) > 0
                and config.get('vis_interactive') and not config.no_visualize):
            self.vis_video_lengths = list(config.vis_video_lengths)
            self._setup_interactive_vis_data()
            self._setup_visualizer()
        elif self.vis_interval > 0 and len(getattr(config, 'vis_video_lengths', [])) > 0 and not config.no_visualize:
            val_data_path = getattr(config, 'val_data_path', None) or config.data_path
            if self.config.i2v:
                val_dataset = ShardingLMDBDataset(val_data_path, max_pair=int(100000000.0))
            elif self.config.distribution_loss == 'dmd_switch':
                val_dataset = TwoTextDataset(val_data_path, config.val_switch_prompt_path)
            else:
                val_dataset = TextDataset(val_data_path)
            if dist.get_rank() == 0:
                print('VAL DATASET SIZE %d' % len(val_dataset))
            sampler = torch.utils.data.distributed.DistributedSampler(val_dataset, shuffle=False, drop_last=False)
            val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=getattr(config, 'val_batch_size', 1), sampler=sampler, num_workers=8)
            try:
                self.fixed_vis_batch = next(iter(val_dataloader))
            except StopIteration:
                self.fixed_vis_batch = None
            self.vis_video_lengths = getattr(config, 'vis_video_lengths', [])
            if self.vis_interval > 0 and len(self.vis_video_lengths) > 0:
                self._setup_visualizer()
        if self.one_logger is not None:
            self.one_logger.on_dataloader_init_end()
        if self.one_logger is not None:
            self.one_logger.on_load_checkpoint_start()
        if not self.is_lora_enabled:
            checkpoint_path = None
            resume_from_logdir = False
            if auto_resume and self.output_path:
                latest_checkpoint = self.find_latest_checkpoint(self.output_path)
                if latest_checkpoint:
                    checkpoint_path = latest_checkpoint
                    resume_from_logdir = True
                    if self.is_main_process:
                        print(f'Auto resume: Found latest checkpoint at {checkpoint_path}')
                elif self.is_main_process:
                    print('Auto resume: No checkpoint found in logdir, starting from scratch')
            elif auto_resume:
                if self.is_main_process:
                    print('Auto resume enabled but no logdir specified, starting from scratch')
            elif self.is_main_process:
                print('Auto resume disabled, starting from scratch')
            if checkpoint_path is None:
                if getattr(config, 'generator_ckpt', False):
                    checkpoint_path = config.generator_ckpt
                    if self.is_main_process:
                        print(f'Using explicit checkpoint: {checkpoint_path}')
            if checkpoint_path:
                print(f'[INIT-DBG] rank={dist.get_rank()} loading checkpoint from {checkpoint_path}...', flush=True)
                if self.is_main_process:
                    print(f'Loading checkpoint from {checkpoint_path}')
                checkpoint = normalize_memory_checkpoint(torch.load(checkpoint_path, map_location='cpu'))
                validate_local_kv_checkpoint(config, checkpoint, resume=resume_from_logdir)
                if config.model_kwargs.get('local_kv_only', False) and not any(key in checkpoint for key in ('generator', 'model')):
                    raise ValueError('local_kv_only requires a full generator base checkpoint')
                if config.get('initialize_generator_only', False) and not resume_from_logdir:
                    checkpoint = {k: v for k, v in checkpoint.items() if k in ('generator', 'model')}
                print(f'[INIT-DBG] rank={dist.get_rank()} checkpoint torch.load done', flush=True)
                if resume_from_logdir and bool(checkpoint.get('freeze_generator_backbone', False)) != self.freeze_generator_backbone:
                    raise ValueError('Backbone freeze mode differs from auto-resume checkpoint; use a new logdir and explicit checkpoint_path')
                if resume_from_logdir or 'score_model_config' in checkpoint:
                    _validate_score_model_config(checkpoint, getattr(self.model, 'score_model_config', None))
                skip_base_critic = not resume_from_logdir and (
                    not getattr(getattr(self, 'config', None), 'load_base_critic', True)
                    or (getattr(self.model, 'ar_score_enabled', False)
                        and 'score_model_config' not in checkpoint)
                )
                bank = self.state_memory
                if getattr(bank, 'is_direct', False) and bank.layers[0].output_projection in ('separate_zero', 'separate_random'):
                    raw = checkpoint.get('generator', checkpoint.get('model', {}))
                    prefix = 'model.state_memory.'
                    memory_state = {k[len(prefix):]: v for k, v in raw.items() if k.startswith(prefix)}
                    if memory_state or resume_from_logdir or 'encoder_optimizer' in checkpoint:
                        bank.validate_checkpoint_state(memory_state)
                    elif not raw:
                        raise RuntimeError('Separate projection initialization requires a generator checkpoint')
                    elif self.is_main_process:
                        print(f'[Memory] Base generator initialization: output projection mode={bank.layers[0].output_projection}')
                if 'generator' in checkpoint:
                    if self.is_main_process:
                        print(f'Loading pretrained generator from {checkpoint_path}')
                    gen_sd = checkpoint['generator']
                    enc_keys = {k: v for k, v in gen_sd.items() if 'state_memory' in k}
                    if enc_keys:
                        gen_sd = {k: v for k, v in gen_sd.items() if 'state_memory' not in k}
                        self._pending_encoder_state = enc_keys
                    missing, unexpected = self.model.generator.load_state_dict(gen_sd, strict=False)
                    if config.model_kwargs.get('local_kv_only', False) and (missing or unexpected):
                        raise ValueError(f'Incomplete local-KV-only backbone initialization: missing={missing}, unexpected={unexpected}')
                    print(f'[INIT-DBG] rank={dist.get_rank()} generator load_state_dict done', flush=True)
                    if self.is_main_process and missing:
                        print(f'Missing keys (will be randomly initialized): {missing}')
                    if self.is_main_process and unexpected:
                        print(f'Unexpected keys (ignored): {unexpected}')
                elif 'model' in checkpoint:
                    if self.is_main_process:
                        print(f'Loading pretrained generator from {checkpoint_path}')
                    gen_sd = checkpoint['model']
                    self._pending_encoder_state = {k: v for k, v in gen_sd.items() if 'state_memory' in k}
                    gen_sd = {k: v for k, v in gen_sd.items() if 'state_memory' not in k}
                    missing, unexpected = self.model.generator.load_state_dict(gen_sd, strict=False)
                    if config.model_kwargs.get('local_kv_only', False) and (missing or unexpected):
                        raise ValueError(f'Incomplete local-KV-only backbone initialization: missing={missing}, unexpected={unexpected}')
                    if self.is_main_process and missing:
                        print(f'Missing keys (will be randomly initialized): {missing}')
                    if self.is_main_process and unexpected:
                        print(f'Unexpected keys (ignored): {unexpected}')
                elif self.is_main_process:
                    print('Warning: Generator checkpoint not found.')
                if skip_base_critic:
                    if self.is_main_process:
                        print('[Score] Skipping base checkpoint critic; preserving the configured fake-score base.')
                elif 'critic' in checkpoint:
                    if self.is_main_process:
                        print(f'Loading pretrained critic from {checkpoint_path}')
                    self.model.fake_score.load_state_dict(checkpoint['critic'], strict=True)
                elif self.is_main_process:
                    print('Warning: Critic checkpoint not found.')
                if 'generator_ema' in checkpoint and self.generator_ema is not None:
                    if self.is_main_process:
                        print(f'Loading pretrained EMA from {checkpoint_path}')
                    self.generator_ema.load_state_dict(checkpoint['generator_ema'])
                elif self.is_main_process:
                    print('Warning: EMA checkpoint not found or EMA not initialized.')
                if self.generator_optimizer is None:
                    if self.is_main_process:
                        print('[MemoryOnly] Skipping backbone optimizer restoration; memory/critic restoration remains enabled.')
                elif checkpoint.get('generator_optimizer') is not None:
                    if self.is_main_process:
                        print('Resuming generator optimizer...')
                    gen_osd = FSDP.optim_state_dict_to_load(self.model.generator, self.generator_optimizer, checkpoint['generator_optimizer'])
                    self.generator_optimizer.load_state_dict(gen_osd)
                elif self.is_main_process:
                    print('Warning: Generator optimizer checkpoint not found; using a fresh optimizer.')
                if skip_base_critic:
                    if self.is_main_process:
                        print('[Score] Skipping base critic optimizer; keeping a fresh fake-score optimizer.')
                elif 'critic_optimizer' in checkpoint:
                    if self.is_main_process:
                        print('Resuming critic optimizer...')
                    crit_osd = FSDP.optim_state_dict_to_load(self.model.fake_score, self.critic_optimizer, checkpoint['critic_optimizer'])
                    self.critic_optimizer.load_state_dict(crit_osd)
                elif self.is_main_process:
                    print('Warning: Critic optimizer checkpoint not found.')
                if 'encoder_optimizer' in checkpoint:
                    self._pending_encoder_optim_state = checkpoint['encoder_optimizer']
                if 'step' in checkpoint:
                    self.step = checkpoint['step']
                    if self.is_main_process:
                        print(f'Resuming from step {self.step}')
                elif self.is_main_process:
                    print('Warning: Step not found in checkpoint, starting from step 0.')
        if getattr(self.state_memory, 'is_direct', False) and not self.is_lora_enabled:
            pending = getattr(self, '_pending_encoder_state', {})
            prefix = 'model.state_memory.'
            enc_state = {k[len(prefix):]: v for k, v in pending.items() if k.startswith(prefix)}
            if enc_state:
                result = self.state_memory.load_state_dict(enc_state, strict=False)
                if self.is_main_process:
                    print(f'[DirectMemory] restored state: missing={len(result.missing_keys)}, unexpected={len(result.unexpected_keys)}')
            pending_optim = getattr(self, '_pending_encoder_optim_state', None)
            if pending_optim:
                self.encoder_optimizer.load_state_dict(pending_optim)
        if self.encoder_optimizer is not None:
            memory_base_lr = (self.generator_optimizer.param_groups[0]['lr']
                              if self.generator_optimizer is not None else float(self.config.lr))
            bank = getattr(self, 'state_memory', None)
            if getattr(bank, 'is_direct', False):
                bank.configure_optimizer_lrs(self.encoder_optimizer, memory_base_lr)
                if bank.param_dtype == 'float32':
                    if any(p.dtype != torch.float32 for p in bank.parameters()):
                        raise RuntimeError('FP32 memory parameters were downcast before optimizer setup')
                    for state in self.encoder_optimizer.state.values():
                        for name in ('exp_avg', 'exp_avg_sq'):
                            if name in state and state[name].dtype != torch.float32:
                                raise RuntimeError(f'FP32 memory optimizer has non-FP32 {name}')
                if self.is_main_process:
                    print(f'[Memory] parameter dtype={next(bank.parameters()).dtype}; lr_policy={bank.optimizer_lr_policy}')
                    for group in self.encoder_optimizer.param_groups:
                        print(f"[Memory] {group.get('name', 'memory_internal')} lr={group['lr']}")
            else:
                for group in self.encoder_optimizer.param_groups:
                    if group.get('name') in ('memory_output_projection', 'memory_query_projection'):
                        group['lr'] = self.generator_optimizer.param_groups[0]['lr']
                        if self.is_main_process:
                            print(f"[Memory] {group['name']} lr={group['lr']}")
        if hasattr(config, 'optimizer_low_memory'):
            for optimizer in (self.generator_optimizer, self.critic_optimizer, self.encoder_optimizer):
                if optimizer is not None:
                    for group in optimizer.param_groups:
                        group['foreach'] = False if config.optimizer_low_memory else None
        print(f'[INIT-DBG] rank={dist.get_rank()} checkpoint loading phase done', flush=True)
        if self.one_logger is not None:
            self.one_logger.on_load_checkpoint_end()
        if self.step < config.ema_start_step:
            self.generator_ema = None
        self.max_grad_norm_generator = getattr(config, 'max_grad_norm_generator', 10.0)
        self.max_grad_norm_critic = getattr(config, 'max_grad_norm_critic', 10.0)
        self.gradient_accumulation_steps = getattr(config, 'gradient_accumulation_steps', 1)
        self.streaming_training = getattr(config, 'streaming_training', False)
        self.streaming_chunk_size = getattr(config, 'streaming_chunk_size', 21)
        self.streaming_max_length = getattr(config, 'streaming_max_length', 63)
        if self.streaming_training:
            self.streaming_model = StreamingTrainingModel(self.model, config)
            if self.is_main_process:
                print(f'streaming training enabled: chunk_size={self.streaming_chunk_size}, max_length={self.streaming_max_length}')
        else:
            self.streaming_model = None
        self.streaming_active = False
        if self.is_main_process:
            print(f'Gradient accumulation steps: {self.gradient_accumulation_steps}')
            if self.gradient_accumulation_steps > 1:
                print(f'Effective batch size: {config.batch_size * self.gradient_accumulation_steps * self.world_size}')
            if self.streaming_training:
                print(f'streaming training enabled: chunk_size={self.streaming_chunk_size}, max_length={self.streaming_max_length}')
        if self.one_logger is not None:
            self.one_logger.on_train_start(train_iterations_start=self.step, train_samples_start=self.step * self.config.batch_size)

    def _move_optimizer_to_device(self, optimizer, device):
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)

    def find_latest_checkpoint(self, logdir):
        if not os.path.exists(logdir):
            return None
        checkpoint_dirs = []
        for item in os.listdir(logdir):
            if item.startswith('checkpoint_model_') and os.path.isdir(os.path.join(logdir, item)):
                try:
                    step_str = item.replace('checkpoint_model_', '')
                    step = int(step_str)
                    checkpoint_path = os.path.join(logdir, item, 'model.pt')
                    if os.path.exists(checkpoint_path):
                        checkpoint_dirs.append((step, checkpoint_path))
                except ValueError:
                    continue
        if not checkpoint_dirs:
            return None
        checkpoint_dirs.sort(key=lambda x: x[0])
        latest_step, latest_path = checkpoint_dirs[-1]
        return latest_path

    def get_all_checkpoints(self, logdir):
        if not os.path.exists(logdir):
            return []
        checkpoint_dirs = []
        for item in os.listdir(logdir):
            if item.startswith('checkpoint_model_') and os.path.isdir(os.path.join(logdir, item)):
                try:
                    step_str = item.replace('checkpoint_model_', '')
                    step = int(step_str)
                    checkpoint_dir_path = os.path.join(logdir, item)
                    checkpoint_file_path = os.path.join(checkpoint_dir_path, 'model.pt')
                    if os.path.exists(checkpoint_file_path):
                        checkpoint_dirs.append((step, checkpoint_dir_path, item))
                except ValueError:
                    continue
        checkpoint_dirs.sort(key=lambda x: x[0])
        return checkpoint_dirs

    def cleanup_old_checkpoints(self, logdir, max_checkpoints):
        if max_checkpoints <= 0:
            return
        if not self.is_main_process:
            return
        checkpoints = self.get_all_checkpoints(logdir)
        if len(checkpoints) > max_checkpoints:
            num_to_remove = len(checkpoints) - max_checkpoints
            checkpoints_to_remove = checkpoints[:num_to_remove]
            print(f'Checkpoint cleanup: Found {len(checkpoints)} checkpoints, removing {num_to_remove} oldest ones (keeping {max_checkpoints})')
            import shutil
            removed_count = 0
            for step, checkpoint_dir_path, dir_name in checkpoints_to_remove:
                try:
                    print(f'  Removing: {dir_name} (step {step})')
                    shutil.rmtree(checkpoint_dir_path)
                    removed_count += 1
                except Exception as e:
                    print(f'  Warning: Failed to remove checkpoint {dir_name}: {e}')
            print(f'Checkpoint cleanup completed: removed {removed_count}/{num_to_remove} old checkpoints')
        elif len(checkpoints) > 0:
            print(f'Checkpoint cleanup: Found {len(checkpoints)} checkpoints (max: {max_checkpoints}, no cleanup needed)')

    def _get_switch_frame_index(self, max_length=None):
        if getattr(self.config, 'switch_mode', 'fixed') == 'random':
            block = self.config.num_frame_per_block
            min_idx = self.config.min_switch_frame_index
            max_idx = self.config.max_switch_frame_index
            if min_idx == max_idx:
                switch_idx = min_idx
            else:
                choices = list(range(min_idx, max_idx, block))
                if max_length is not None:
                    choices = [choice for choice in choices if choice < max_length]
                if len(choices) == 0:
                    if max_length is not None:
                        raise ValueError(f'No valid switch choices available (all choices >= max_length {max_length})')
                    else:
                        switch_idx = block
                elif dist.get_rank() == 0:
                    switch_idx = random.choice(choices)
                else:
                    switch_idx = 0
                switch_idx_tensor = torch.tensor(switch_idx, device=self.device)
                dist.broadcast(switch_idx_tensor, src=0)
                switch_idx = switch_idx_tensor.item()
        elif getattr(self.config, 'switch_mode', 'fixed') == 'fixed':
            switch_idx = getattr(self.config, 'fixed_switch_index', 21)
            if max_length is not None:
                assert max_length > switch_idx, f'max_length {max_length} is not greater than switch_idx {switch_idx}'
        elif getattr(self.config, 'switch_mode', 'fixed') == 'random_choice':
            switch_choices = getattr(self.config, 'switch_choices', [])
            if len(switch_choices) == 0:
                raise ValueError('switch_choices is empty')
            else:
                if max_length is not None:
                    switch_choices = [choice for choice in switch_choices if choice < max_length]
                    if len(switch_choices) == 0:
                        raise ValueError(f'No valid switch choices available (all choices >= max_length {max_length})')
                if dist.get_rank() == 0:
                    switch_idx = random.choice(switch_choices)
                else:
                    switch_idx = 0
            switch_idx_tensor = torch.tensor(switch_idx, device=self.device)
            dist.broadcast(switch_idx_tensor, src=0)
            switch_idx = switch_idx_tensor.item()
        else:
            raise ValueError(f"Invalid switch_mode: {getattr(self.config, 'switch_mode', 'fixed')}")
        return switch_idx

    def save(self):
        print('Start gathering distributed model states...')
        if getattr(self, 'one_logger', None) is not None and self.is_main_process:
            self.one_logger.on_save_checkpoint_start(global_step=self.step)
        if self.is_lora_enabled:
            gen_lora_sd = self._gather_lora_state_dict(self.model.generator)
            crit_lora_sd = self._gather_lora_state_dict(self.model.fake_score)
            state_dict = {'generator_lora': gen_lora_sd, 'critic_lora': crit_lora_sd, 'step': self.step}
            if self.state_memory is not None:
                state_dict['state_memory'] = self.state_memory.state_dict()
            if self.encoder_optimizer is not None:
                state_dict['encoder_optimizer'] = self.encoder_optimizer.state_dict()
        else:
            with FSDP.state_dict_type(self.model.generator, StateDictType.FULL_STATE_DICT, FullStateDictConfig(rank0_only=True, offload_to_cpu=True), FullOptimStateDictConfig(rank0_only=True)):
                generator_state_dict = self.model.generator.state_dict()
                generator_opim_state_dict = (FSDP.optim_state_dict(self.model.generator, self.generator_optimizer)
                                            if self.generator_optimizer is not None else None)
            with FSDP.state_dict_type(self.model.fake_score, StateDictType.FULL_STATE_DICT, FullStateDictConfig(rank0_only=True, offload_to_cpu=True), FullOptimStateDictConfig(rank0_only=True)):
                critic_state_dict = self.model.fake_score.state_dict()
                critic_opim_state_dict = FSDP.optim_state_dict(self.model.fake_score, self.critic_optimizer)
            if self.config.ema_start_step < self.step and self.generator_ema is not None:
                state_dict = {'generator': generator_state_dict, 'critic': critic_state_dict, 'generator_ema': self.generator_ema.state_dict(), 'generator_optimizer': generator_opim_state_dict, 'critic_optimizer': critic_opim_state_dict, 'step': self.step}
            else:
                state_dict = {'generator': generator_state_dict, 'critic': critic_state_dict, 'generator_optimizer': generator_opim_state_dict, 'critic_optimizer': critic_opim_state_dict, 'step': self.step}
        if self.config.model_kwargs.get('local_kv_only', False):
            state_dict['local_kv_only'] = True
        score_model_config = getattr(self.model, 'score_model_config', None)
        if score_model_config is not None:
            state_dict['score_model_config'] = score_model_config
        if self.state_memory is not None and (not self.is_lora_enabled):
            enc_sd = self.state_memory.state_dict()
            enc_sd_prefixed = {f'model.state_memory.{k}': v for k, v in enc_sd.items()}
            state_dict['generator'].update(enc_sd_prefixed)
        if self.encoder_optimizer is not None and (not self.is_lora_enabled):
            state_dict['encoder_optimizer'] = self.encoder_optimizer.state_dict()
        if getattr(self, 'freeze_generator_backbone', False):
            state_dict['freeze_generator_backbone'] = True
            state_dict.pop('generator_optimizer', None)
        if self.is_main_process:
            checkpoint_dir = os.path.join(self.output_path, f'checkpoint_model_{self.step:06d}')
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_file = os.path.join(checkpoint_dir, 'model.pt')
            torch.save(state_dict, checkpoint_file)
            print('Model saved to', checkpoint_file)
            max_checkpoints = getattr(self.config, 'max_checkpoints', 0)
            if max_checkpoints > 0:
                self.cleanup_old_checkpoints(self.output_path, max_checkpoints)
        torch.cuda.empty_cache()
        import gc
        gc.collect()
        if self.one_logger is not None:
            self.one_logger.on_save_checkpoint_success(global_step=self.step)
            self.one_logger.on_save_checkpoint_end(global_step=self.step)

    def fwdbwd_one_step(self, batch, train_generator):
        self._mark_train_phase('generator_text_encoder' if train_generator else 'critic_text_encoder')
        self.model.eval()
        if self.step % 5 == 0:
            from utils.debug_option import maybe_empty_cache
            maybe_empty_cache()
        text_prompts = batch['prompts']
        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(text_prompts=text_prompts)
            if not getattr(self, 'unconditional_dict', None):
                unconditional_dict = self.model.text_encoder(text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach() for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict
        if train_generator:
            self._mark_train_phase('generator_forward_loss')
            with saved_tensor_offload(getattr(self.config, 'activation_cpu_offload', False)):
                generator_loss, generator_log_dict = self.model.generator_loss(image_or_video_shape=image_or_video_shape, conditional_dict=conditional_dict, unconditional_dict=unconditional_dict, clean_latent=None, initial_latent=None, text_prompts=text_prompts)
            scaled_generator_loss = generator_loss / self.gradient_accumulation_steps
            self._mark_train_phase('generator_backward')
            if scaled_generator_loss.requires_grad:
                scaled_generator_loss.backward()
            elif not getattr(self, 'freeze_generator_backbone', False):
                raise RuntimeError('Generator loss has no gradient graph')
            elif self.is_main_process:
                print('[MemoryOnly] No differentiable memory read in this microstep; retaining accumulated gradients.')
            generator_log_dict.update({'generator_loss': generator_loss, 'generator_grad_norm': torch.tensor(0.0, device=self.device)})
            return detach_log_tensors(generator_log_dict)
        else:
            generator_log_dict = {}
        self._mark_train_phase('critic_forward_loss')
        with saved_tensor_offload(getattr(self.config, 'activation_cpu_offload', False)):
            critic_loss, critic_log_dict = self.model.critic_loss(image_or_video_shape=image_or_video_shape, conditional_dict=conditional_dict, unconditional_dict=unconditional_dict, clean_latent=None, initial_latent=None)
        scaled_critic_loss = critic_loss / self.gradient_accumulation_steps
        self._mark_train_phase('critic_backward')
        scaled_critic_loss.backward()
        critic_log_dict.update({'critic_loss': critic_loss, 'critic_grad_norm': torch.tensor(0.0, device=self.device)})
        return detach_log_tensors(critic_log_dict)

    def generate_video(self, pipeline, num_frames, prompts, image=None):
        batch_size = len(prompts)
        if image is not None:
            image = image.squeeze(0).unsqueeze(0).unsqueeze(2).to(device='cuda', dtype=torch.bfloat16)
            initial_latent = pipeline.vae.encode_to_latent(image).to(device='cuda', dtype=torch.bfloat16)
            initial_latent = initial_latent.repeat(batch_size, 1, 1, 1, 1)
            sampled_noise = torch.randn([batch_size, num_frames - 1, 16, 60, 104], device='cuda', dtype=self.dtype)
        else:
            initial_latent = None
            sampled_noise = torch.randn([batch_size, num_frames, 16, 60, 104], device=self.device, dtype=self.dtype)
        with torch.no_grad():
            video, _ = pipeline.inference(noise=sampled_noise, text_prompts=prompts, return_latents=True)
        current_video = video.permute(0, 1, 3, 4, 2).cpu().numpy() * 255.0
        pipeline.vae.model.clear_cache()
        return current_video

    def generate_video_with_switch(self, pipeline, num_frames, prompts, switch_prompts, switch_frame_index, image=None):
        batch_size = len(prompts)
        if image is not None:
            image = image.squeeze(0).unsqueeze(0).unsqueeze(2).to(device='cuda', dtype=torch.bfloat16)
            initial_latent = pipeline.vae.encode_to_latent(image).to(device='cuda', dtype=torch.bfloat16)
            initial_latent = initial_latent.repeat(batch_size, 1, 1, 1, 1)
            sampled_noise = torch.randn([batch_size, num_frames - 1, 16, 60, 104], device='cuda', dtype=self.dtype)
        else:
            initial_latent = None
            sampled_noise = torch.randn([batch_size, num_frames, 16, 60, 104], device=self.device, dtype=self.dtype)
        with torch.no_grad():
            video, _ = pipeline.inference(noise=sampled_noise, text_prompts_first=prompts, text_prompts_second=switch_prompts, switch_frame_index=switch_frame_index, return_latents=True)
        current_video = video.permute(0, 1, 3, 4, 2).cpu().numpy() * 255.0
        pipeline.vae.model.clear_cache()
        return current_video

    def start_new_sequence(self):
        batch = next(self.dataloader)
        text_prompts = batch['prompts']
        if self.config.i2v:
            image_latent = batch['ode_latent'][:, -1][:, 0:1].to(device=self.device, dtype=self.dtype)
        else:
            image_latent = None
        batch_size = len(text_prompts)
        image_or_video_shape = list(self.config.image_or_video_shape)
        image_or_video_shape[0] = batch_size
        with torch.no_grad():
            conditional_dict = self.model.text_encoder(text_prompts=text_prompts)
            if not getattr(self, 'unconditional_dict', None):
                unconditional_dict = self.model.text_encoder(text_prompts=[self.config.negative_prompt] * batch_size)
                unconditional_dict = {k: v.detach() for k, v in unconditional_dict.items()}
                self.unconditional_dict = unconditional_dict
            else:
                unconditional_dict = self.unconditional_dict
        if self.streaming_model.possible_max_length is not None:
            if dist.is_initialized():
                if dist.get_rank() == 0:
                    import random
                    selected_idx = random.randint(0, len(self.streaming_model.possible_max_length) - 1)
                else:
                    selected_idx = 0
                selected_idx_tensor = torch.tensor(selected_idx, device=self.device, dtype=torch.int32)
                dist.broadcast(selected_idx_tensor, src=0)
                selected_idx = selected_idx_tensor.item()
            else:
                import random
                selected_idx = random.randint(0, len(self.streaming_model.possible_max_length) - 1)
            temp_max_length = self.streaming_model.possible_max_length[selected_idx]
        else:
            temp_max_length = self.streaming_model.max_length
        switch_conditional_dict = None
        switch_frame_index = None
        if isinstance(self.model, DMDSwitch) and 'switch_prompts' in batch:
            with torch.no_grad():
                switch_conditional_dict = self.model.text_encoder(text_prompts=batch['switch_prompts'])
            switch_frame_index = self._get_switch_frame_index(temp_max_length)
        self.streaming_model.setup_sequence(conditional_dict=conditional_dict, unconditional_dict=unconditional_dict, initial_latent=image_latent, switch_conditional_dict=switch_conditional_dict, switch_frame_index=switch_frame_index, temp_max_length=temp_max_length, text_prompts=text_prompts, switch_text_prompts=batch.get('switch_prompts', None))
        self.streaming_active = True

    @offload_training_activations
    def fwdbwd_one_step_streaming(self, train_generator):
        self.model.eval()
        if self.step % 5 == 0:
            from utils.debug_option import maybe_empty_cache
            maybe_empty_cache()
        if not self.streaming_active:
            self.start_new_sequence()
        if not self.streaming_model.can_generate_more():
            self.streaming_active = False
            self.start_new_sequence()
        self.kv_cache_before_generator_rollout = None
        self.kv_cache_after_generator_rollout = None
        self.kv_cache_after_generator_backward = None
        self.kv_cache_before_critic_rollout = None
        self.kv_cache_after_critic_rollout = None
        self.kv_cache_after_critic_backward = None
        if train_generator:
            train_first_chunk = getattr(self.config, 'train_first_chunk', False)
            if train_first_chunk:
                generated_chunk, chunk_info = self.streaming_model.generate_next_chunk(requires_grad=True)
            else:
                current_seq_length = self.streaming_model.state.get('current_length')
                if current_seq_length == 0:
                    generated_chunk, chunk_info = self.streaming_model.generate_next_chunk(requires_grad=False)
                generated_chunk, chunk_info = self.streaming_model.generate_next_chunk(requires_grad=True)
            generator_loss, generator_log_dict = self.streaming_model.compute_generator_loss(chunk=generated_chunk, chunk_info=chunk_info)
            scaled_generator_loss = generator_loss / self.gradient_accumulation_steps
            self._mark_train_phase('streaming_generator_backward')
            if scaled_generator_loss.requires_grad:
                scaled_generator_loss.backward()
            elif not getattr(self, 'freeze_generator_backbone', False):
                raise RuntimeError('Generator loss has no gradient graph')
            elif self.is_main_process:
                print('[MemoryOnly] No differentiable memory read in this microstep; retaining accumulated gradients.')
            generator_log_dict.update({'generator_loss': generator_loss, 'generator_grad_norm': torch.tensor(0.0, device=self.device)})
            return detach_log_tensors(generator_log_dict)
        else:
            train_first_chunk = getattr(self.config, 'train_first_chunk', False)
            if train_first_chunk:
                generated_chunk, chunk_info = self.streaming_model.generate_next_chunk(requires_grad=False)
            else:
                current_seq_length = self.streaming_model.state.get('current_length')
                if current_seq_length == 0:
                    generated_chunk, chunk_info = self.streaming_model.generate_next_chunk(requires_grad=False)
                generated_chunk, chunk_info = self.streaming_model.generate_next_chunk(requires_grad=False)
            if generated_chunk.requires_grad:
                generated_chunk = generated_chunk.detach()
            critic_loss, critic_log_dict = self.streaming_model.compute_critic_loss(chunk=generated_chunk, chunk_info=chunk_info)
            scaled_critic_loss = critic_loss / self.gradient_accumulation_steps
            scaled_critic_loss.backward()
            critic_log_dict.update({'critic_loss': critic_loss, 'critic_grad_norm': torch.tensor(0.0, device=self.device)})
            return detach_log_tensors(critic_log_dict)

    def _mark_train_phase(self, phase):
        self._train_phase = phase
        cuda = torch.cuda.is_available()
        if cuda and phase.endswith('_done') and getattr(self.config, 'empty_cache_between_phases', False):
            torch.cuda.empty_cache()
        trace = os.environ.get('TRAIN_TRACE', '0') == '1'
        if trace:
            rank = dist.get_rank() if dist.is_initialized() else os.environ.get('RANK', '?')
            print(f'[TrainTrace] rank={rank} step={self.step} microstep={getattr(self, "_accumulation_step", "?")} phase={phase}', flush=True)
        if cuda and getattr(self.config, 'memory_profile', False) and (trace or self.step == 0):
            rank = dist.get_rank() if dist.is_initialized() else os.environ.get('RANK', '?')
            free, total = torch.cuda.mem_get_info()
            gib = 1024 ** 3
            print(f'[MemoryUsage] rank={rank} step={self.step} phase={phase} '
                  f'allocated={torch.cuda.memory_allocated()/gib:.2f}GiB '
                  f'reserved={torch.cuda.memory_reserved()/gib:.2f}GiB '
                  f'peak={torch.cuda.max_memory_allocated()/gib:.2f}GiB '
                  f'device_free={free/gib:.2f}/{total/gib:.2f}GiB', flush=True)

    def _sync_memory_gradients(self):
        if self.state_memory is not None:
            from utils.distributed import sync_module_gradients
            self._mark_train_phase('memory_grad_sync')
            sync_module_gradients(self.state_memory)

    def train(self):
        print(f'[INIT-DBG] rank={dist.get_rank()} entering training loop, start_step={self.step}', flush=True)
        self._train_phase = 'start'
        self._accumulation_step = 0
        start_step = self.step
        try:
            while True:
                iteration_start = time.perf_counter()
                profile_memory = bool(getattr(self.config, 'memory_profile', False)) and torch.cuda.is_available()
                if profile_memory:
                    torch.cuda.reset_peak_memory_stats()
                TRAIN_GENERATOR = self.step % self.config.dfake_gen_update_ratio == 0
                memory_bank = self.state_memory if getattr(self.state_memory, 'is_direct', False) else None
                if memory_bank is not None:
                    interval = memory_bank.diagnostics_interval
                    memory_bank.begin_diagnostics(self.is_main_process and TRAIN_GENERATOR and interval > 0 and self.step % interval == 0)
                if hasattr(self, 'model') and self.model is not None:
                    self.model.current_step = self.step
                if self.one_logger is not None:
                    self.one_logger.on_train_batch_start()
                if self.streaming_training:
                    if TRAIN_GENERATOR:
                        if self.generator_optimizer is not None:
                            self.generator_optimizer.zero_grad(set_to_none=True)
                        if self.encoder_optimizer is not None:
                            self.encoder_optimizer.zero_grad(set_to_none=True)
                    self.critic_optimizer.zero_grad(set_to_none=True)
                    accumulated_generator_logs = []
                    accumulated_critic_logs = []
                    for accumulation_step in range(self.gradient_accumulation_steps):
                        self._accumulation_step = accumulation_step
                        if TRAIN_GENERATOR:
                            self._mark_train_phase('streaming_generator_start')
                            extra_gen = self.fwdbwd_one_step_streaming(True)
                            accumulated_generator_logs.append(extra_gen)
                            self._mark_train_phase('streaming_generator_done')
                        self._mark_train_phase('streaming_critic_start')
                        extra_crit = self.fwdbwd_one_step_streaming(False)
                        accumulated_critic_logs.append(extra_crit)
                        self._mark_train_phase('streaming_critic_done')
                    if TRAIN_GENERATOR:
                        self._sync_memory_gradients()
                        self._mark_train_phase('generator_optimizer')
                        generator_grad_norm = (self.model.generator.clip_grad_norm_(self.max_grad_norm_generator)
                                               if self.generator_optimizer is not None else torch.tensor(0.0, device=self.device))
                        generator_log_dict = merge_dict_list(accumulated_generator_logs)
                        generator_log_dict['generator_grad_norm'] = generator_grad_norm
                        if self.generator_optimizer is not None:
                            self.generator_optimizer.step()
                            self.generator_optimizer.zero_grad(set_to_none=True)
                        if self.encoder_optimizer is not None:
                            self.encoder_optimizer.step()
                            self.encoder_optimizer.zero_grad(set_to_none=True)
                        if self.generator_ema is not None:
                            self.generator_ema.update(self.model.generator)
                    else:
                        generator_log_dict = {}
                    critic_grad_norm = self.model.fake_score.clip_grad_norm_(self.max_grad_norm_critic)
                    critic_log_dict = merge_dict_list(accumulated_critic_logs)
                    critic_log_dict['critic_grad_norm'] = critic_grad_norm
                    self.critic_optimizer.step()
                    self.critic_optimizer.zero_grad(set_to_none=True)
                    self.step += 1
                else:
                    if TRAIN_GENERATOR:
                        if self.generator_optimizer is not None:
                            self.generator_optimizer.zero_grad(set_to_none=True)
                        if self.encoder_optimizer is not None:
                            self.encoder_optimizer.zero_grad(set_to_none=True)
                    self.critic_optimizer.zero_grad(set_to_none=True)
                    accumulated_generator_logs = []
                    accumulated_critic_logs = []
                    for accumulation_step in range(self.gradient_accumulation_steps):
                        self._accumulation_step = accumulation_step
                        self._mark_train_phase('dataloader')
                        batch = next(self.dataloader)
                        if TRAIN_GENERATOR:
                            extra_gen = self.fwdbwd_one_step(batch, True)
                            accumulated_generator_logs.append(extra_gen)
                            self._mark_train_phase('generator_done')
                        extra_crit = self.fwdbwd_one_step(batch, False)
                        accumulated_critic_logs.append(extra_crit)
                        self._mark_train_phase('critic_done')
                    if TRAIN_GENERATOR:
                        self._sync_memory_gradients()
                        self._mark_train_phase('generator_optimizer')
                        generator_grad_norm = (self.model.generator.clip_grad_norm_(self.max_grad_norm_generator)
                                               if self.generator_optimizer is not None else torch.tensor(0.0, device=self.device))
                        generator_log_dict = merge_dict_list(accumulated_generator_logs)
                        generator_log_dict['generator_grad_norm'] = generator_grad_norm
                        if self.generator_optimizer is not None:
                            self.generator_optimizer.step()
                            self.generator_optimizer.zero_grad(set_to_none=True)
                        if self.encoder_optimizer is not None:
                            self.encoder_optimizer.step()
                            self.encoder_optimizer.zero_grad(set_to_none=True)
                        if self.generator_ema is not None:
                            self.generator_ema.update(self.model.generator)
                    else:
                        generator_log_dict = {}
                    critic_grad_norm = self.model.fake_score.clip_grad_norm_(self.max_grad_norm_critic)
                    critic_log_dict = merge_dict_list(accumulated_critic_logs)
                    critic_log_dict['critic_grad_norm'] = critic_grad_norm
                    self.critic_optimizer.step()
                    self.critic_optimizer.zero_grad(set_to_none=True)
                    self.step += 1
                if self.one_logger is not None:
                    self.one_logger.on_train_batch_end()
                if (self.step >= self.config.ema_start_step and self.generator_ema is None
                        and not getattr(self, 'freeze_generator_backbone', False) and (self.config.ema_weight > 0)):
                    if not self.is_lora_enabled:
                        self.generator_ema = EMA_FSDP(self.model.generator, decay=self.config.ema_weight)
                        if self.is_main_process:
                            print(f'EMA created at step {self.step} with weight {self.config.ema_weight}')
                    elif self.is_main_process:
                        print(f'EMA creation skipped at step {self.step} (disabled in LoRA mode)')
                if self.is_main_process:
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    iteration_time = time.perf_counter() - iteration_start
                    iteration_kind = 'generator_critic' if TRAIN_GENERATOR else 'critic_only'
                    iteration_metrics = {f'performance/{iteration_kind}_seconds': iteration_time}
                    if profile_memory:
                        gib = 1024 ** 3
                        iteration_metrics['memory_rank0/iteration_peak_allocated_gib'] = torch.cuda.max_memory_allocated() / gib
                        iteration_metrics['memory_rank0/iteration_peak_reserved_gib'] = torch.cuda.max_memory_reserved() / gib
                        iteration_metrics['memory_rank0/end_free_gib'] = torch.cuda.mem_get_info()[0] / gib
                        print(f'[IterationProfile] step={self.step} kind={iteration_kind} seconds={iteration_time:.3f} '
                              f'peak_allocated={iteration_metrics["memory_rank0/iteration_peak_allocated_gib"]:.2f}GiB '
                              f'peak_reserved={iteration_metrics["memory_rank0/iteration_peak_reserved_gib"]:.2f}GiB '
                              f'end_free={iteration_metrics["memory_rank0/end_free_gib"]:.2f}GiB rank=0', flush=True)
                if not self.config.no_save and self.step - start_step > 0 and (self.step % self.config.log_iters == 0):
                    torch.cuda.empty_cache()
                    self.save()
                    torch.cuda.empty_cache()
                memory_metrics = memory_bank.finish_diagnostics() if memory_bank is not None else {}
                if self.is_main_process:
                    wandb_loss_dict = {**memory_metrics, **iteration_metrics}
                    if memory_metrics:
                        summary = ', '.join(f'{k}={v:.4g}' for k, v in memory_metrics.items())
                        print(f'[MemoryDiag] step={self.step} rank0 samples: {summary}')
                    if TRAIN_GENERATOR and generator_log_dict:
                        wandb_loss_dict.update({'generator_loss': generator_log_dict['generator_loss'].mean().item(), 'generator_grad_norm': generator_log_dict['generator_grad_norm'].mean().item(), 'dmdtrain_gradient_norm': generator_log_dict['dmdtrain_gradient_norm'].mean().item()})
                    wandb_loss_dict.update({'critic_loss': critic_log_dict['critic_loss'].mean().item(), 'critic_grad_norm': critic_log_dict['critic_grad_norm'].mean().item()})
                    if not self.disable_wandb:
                        wandb.log(wandb_loss_dict, step=self.step)
                _tri_enabled = getattr(getattr(self.config, 'model_kwargs', OmegaConf.create({})), 'tri_rope_cont', False)
                if _tri_enabled and self.step % self.config.log_iters == 0:
                    from wan.modules.causal_model import CausalWanSelfAttention as _CWSA
                    _ds = int(getattr(_CWSA, '_delta_sum', 0))
                    _dc = int(getattr(_CWSA, '_delta_count', 0))
                    _da = int(getattr(_CWSA, '_delta_at_cap', 0))
                    _stats_t = torch.tensor([_ds, _dc, _da], dtype=torch.long, device=torch.cuda.current_device())
                    if dist.is_initialized():
                        dist.all_reduce(_stats_t, op=dist.ReduceOp.SUM)
                    _ds, _dc, _da = _stats_t.tolist()
                    if _dc > 0 and self.is_main_process and (not self.disable_wandb):
                        wandb.log({'trirope/delta_mean': _ds / _dc, 'trirope/cap_ratio': _da / _dc, 'trirope/total_attn_calls': _dc}, step=self.step)
                    _CWSA._delta_sum = 0
                    _CWSA._delta_count = 0
                    _CWSA._delta_at_cap = 0
                _rr_enabled = getattr(getattr(self.config, 'model_kwargs', OmegaConf.create({})), 'relative_rope', False)
                if _rr_enabled and self.step % self.config.log_iters == 0:
                    from wan.modules.causal_model import CausalWanSelfAttention as _CWSA2
                    _qs = int(getattr(_CWSA2, '_rr_q_last_sum', 0))
                    _tc = int(getattr(_CWSA2, '_rr_total_count', 0))
                    _bc = int(getattr(_CWSA2, '_rr_bulk_count', 0))
                    _lc = int(getattr(_CWSA2, '_rr_long_count', 0))
                    _rr_stats_t = torch.tensor([_qs, _tc, _bc, _lc], dtype=torch.long, device=torch.cuda.current_device())
                    if dist.is_initialized():
                        dist.all_reduce(_rr_stats_t, op=dist.ReduceOp.SUM)
                    _qs, _tc, _bc, _lc = _rr_stats_t.tolist()
                    try:
                        import model.streaming_training as _st_mod
                        _sd = float(getattr(_st_mod, '_last_recache_sink_delta', 0.0))
                    except Exception:
                        _sd = 0.0
                    if _tc > 0 and self.is_main_process and (not self.disable_wandb):
                        wandb.log({'relative_rope/q_last_pos_mean': _qs / _tc, 'relative_rope/bulk_forward_ratio': _bc / _tc, 'relative_rope/long_phase_ratio': _lc / _tc, 'relative_rope/total_attn_calls': _tc, 'recache/sink_norm_delta_max': _sd}, step=self.step)
                    _CWSA2._rr_q_last_sum = 0
                    _CWSA2._rr_total_count = 0
                    _CWSA2._rr_bulk_count = 0
                    _CWSA2._rr_long_count = 0
                if self.step % self.config.gc_interval == 0:
                    if dist.get_rank() == 0:
                        logging.info('DistGarbageCollector: Running GC.')
                    gc.collect()
                    torch.cuda.empty_cache()
                if self.is_main_process:
                    if not self.disable_wandb:
                        wandb.log({'per iteration time': iteration_time}, step=self.step)
                    if TRAIN_GENERATOR and generator_log_dict:
                        print(f"step {self.step}, per iteration time {iteration_time}, generator_loss {generator_log_dict['generator_loss'].mean().item()}, generator_grad_norm {generator_log_dict['generator_grad_norm'].mean().item()}, dmdtrain_gradient_norm {generator_log_dict['dmdtrain_gradient_norm'].mean().item()}, critic_loss {critic_log_dict['critic_loss'].mean().item()}, critic_grad_norm {critic_log_dict['critic_grad_norm'].mean().item()}")
                    else:
                        print(f"step {self.step}, per iteration time {iteration_time}, critic_loss {critic_log_dict['critic_loss'].mean().item()}, critic_grad_norm {critic_log_dict['critic_grad_norm'].mean().item()}")
                if self.vis_interval > 0 and self.step % self.vis_interval == 0:
                    if self.one_logger is not None:
                        self.one_logger.on_validation_start()
                    try:
                        self._visualize()
                    except Exception as e:
                        print(f'[Warning] Visualization failed at step {self.step}: {e}')
                    if self.one_logger is not None:
                        self.one_logger.on_validation_end()
                if self.step > self.config.max_iters:
                    break
            if self.one_logger is not None:
                self.one_logger.on_train_end()
                self.one_logger.on_app_end()
        except Exception as e:
            import traceback
            rank = dist.get_rank() if dist.is_initialized() else os.environ.get('RANK', '?')
            phase = getattr(self, '_train_phase', 'unknown')
            microstep = getattr(self, '_accumulation_step', '?')
            print(f'[ERROR] rank={rank} step={self.step} microstep={microstep} phase={phase}: {e}', flush=True)
            traceback.print_exc()
            raise
        finally:
            if self.one_logger is not None:
                try:
                    self.one_logger.on_train_end()
                    self.one_logger.on_app_end()
                except Exception as cleanup_e:
                    if self.is_main_process:
                        print(f'[WARNING] Failed to clean up one_logger: {cleanup_e}')

    def _configure_lora_for_model(self, transformer, model_name):
        target_linear_modules = set()
        if model_name == 'generator':
            adapter_target_modules = ['CausalWanAttentionBlock']
        elif model_name == 'fake_score':
            adapter_target_modules = ['WanAttentionBlock', 'CausalWanAttentionBlock']
        else:
            raise ValueError(f'Invalid model name: {model_name}')
        for name, module in transformer.named_modules():
            if module.__class__.__name__ in adapter_target_modules:
                for full_submodule_name, submodule in module.named_modules(prefix=name):
                    if isinstance(submodule, torch.nn.Linear):
                        target_linear_modules.add(full_submodule_name)
        target_linear_modules = list(target_linear_modules)
        if self.is_main_process:
            print(f'LoRA target modules for {model_name}: {len(target_linear_modules)} Linear layers')
            if getattr(self.lora_config, 'verbose', False):
                for module_name in sorted(target_linear_modules):
                    print(f'  - {module_name}')
        adapter_type = self.lora_config.get('type', 'lora')
        if adapter_type == 'lora':
            peft_config = peft.LoraConfig(r=self.lora_config.get('rank', 16), lora_alpha=self.lora_config.get('alpha', None) or self.lora_config.get('rank', 16), lora_dropout=self.lora_config.get('dropout', 0.0), target_modules=target_linear_modules)
        else:
            raise NotImplementedError(f'Adapter type {adapter_type} is not implemented')
        lora_model = peft.get_peft_model(transformer, peft_config)
        from utils.lora_utils import record_lora_state_schema
        record_lora_state_schema(lora_model)
        if self.is_main_process:
            print('peft_config', peft_config)
            lora_model.print_trainable_parameters()
        return lora_model

    def _gather_lora_state_dict(self, model):
        from utils.lora_utils import gather_lora_state_dict
        return gather_lora_state_dict(model, model_prefix='model.')

    def _setup_interactive_vis_data(self):
        options = self.config.vis_interactive
        if self.config.i2v:
            raise ValueError('Interactive visualization currently requires text-to-video')
        switches = list(options.switch_frame_indices)
        block = int(self.config.num_frame_per_block)
        if (block <= 0 or any(type(t) is not int or t <= 0 or t % block for t in switches)
                or switches != sorted(set(switches))):
            raise ValueError('Interactive visualization switches must be increasing, positive, block-aligned latent indices')
        if any(type(n) is not int or n <= 0 or n % block or (switches and n <= switches[-1])
               for n in self.vis_video_lengths):
            raise ValueError('Interactive visualization lengths must be block-aligned and exceed all switches')
        path = Path(options.prompt_path).resolve()
        records = []
        with path.open(encoding='utf-8') as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f'Invalid interactive visualization JSON at {path}:{line_number}') from exc
                prompts = record.get('prompts') if isinstance(record, dict) else None
                if (not isinstance(prompts, list) or len(prompts) != len(switches) + 1
                        or any(not isinstance(p, str) or not p.strip() for p in prompts)):
                    raise ValueError(f'Expected {len(switches) + 1} nonempty prompts at {path}:{line_number}')
                records.append(prompts)
        if not records:
            raise ValueError(f'Empty interactive visualization prompt file: {path}')
        seed = options.get('seed', 42)
        if type(seed) is not int or seed < 0 or seed + len(records) > 2**32:
            raise ValueError('Interactive visualization sample seeds must fit in uint32')
        rank, world = dist.get_rank(), dist.get_world_size()
        rounds = (len(records) + world - 1) // world
        self.fixed_vis_batch = []
        # FSDP requires equal forward counts even when there are fewer samples than ranks.
        for round_index in range(rounds):
            slot = round_index * world + rank
            index = slot % len(records)
            self.fixed_vis_batch.append(dict(sample_index=index, prompts=records[index],
                                             seed=seed + index, write_output=slot < len(records)))
        self.vis_switch_frame_indices = switches
        self.vis_prompt_path = str(path)
        if self.is_main_process:
            print(f'[Vis] interactive samples={len(records)}, switches={switches}, seeds={seed}..{seed + len(records) - 1}', flush=True)

    def _setup_visualizer(self):
        if self.config.get('vis_interactive'):
            from pipeline.interactive_causal_inference import InteractiveCausalInferencePipeline
            vis_config = self.config
            if self.config.get('trainer') == 'mixed_dmd':
                from omegaconf import OmegaConf
                vis_config = OmegaConf.merge(self.config, dict(inference_recache_mode=self.config.get('train_recache_mode', 'full')))
            self.vis_pipeline = InteractiveCausalInferencePipeline(args=vis_config, device=self.device, generator=self.model.generator, text_encoder=self.model.text_encoder, vae=self.model.vae)
        elif 'switch' in self.config.distribution_loss:
            self.vis_pipeline = SwitchCausalInferencePipeline(args=self.config, device=self.device, generator=self.model.generator, text_encoder=self.model.text_encoder, vae=self.model.vae)
        else:
            self.vis_pipeline = CausalInferencePipeline(args=self.config, device=self.device, generator=self.model.generator, text_encoder=self.model.text_encoder, vae=self.model.vae)
        self.vis_output_dir = os.path.join(self.output_path, 'vis')
        os.makedirs(self.vis_output_dir, exist_ok=True)
        if self.config.vis_ema:
            raise NotImplementedError('Visualization with EMA is not implemented')

    def _visualize(self):
        try:
            return self._visualize_impl()
        finally:
            release_direct_pipeline_cache(getattr(self, 'vis_pipeline', None))

    def _visualize_interactive(self):
        pipeline = self.vis_pipeline
        device = torch.device(self.device)
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        modes = {module: module.training for module in pipeline.modules()}
        bank = getattr(self, 'state_memory', None)
        if bank is not None:
            modes.update({module: module.training for module in bank.modules()})
        step_dir = Path(self.vis_output_dir) / f'step_{self.step:07d}'
        step_dir.mkdir(parents=True, exist_ok=True)
        try:
            for module in modes:
                module.training = False
            if self.one_logger is not None:
                self.one_logger.on_validation_batch_start()
            with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
                for length in self.vis_video_lengths:
                    for sample in self.fixed_vis_batch:
                        seed = sample['seed']
                        random.seed(seed)
                        np.random.seed(seed)
                        torch.default_generator.manual_seed(seed)
                        if cuda_devices:
                            with torch.cuda.device(device):
                                torch.cuda.manual_seed(seed)
                        noise = video = video_tensor = None
                        try:
                            release_direct_pipeline_cache(pipeline)
                            noise = torch.randn([1, length, *self.config.image_or_video_shape[2:]],
                                                device=device, dtype=self.dtype)
                            video = pipeline.inference(noise=noise,
                                text_prompts_list=[[prompt] for prompt in sample['prompts']],
                                switch_frame_indices=self.vis_switch_frame_indices, return_latents=False)
                            if sample['write_output']:
                                mode = '_lora' if self.is_lora_enabled else ''
                                name = f"sample_{sample['sample_index']:03d}_seed_{seed}_len_{length}{mode}_interactive"
                                path = step_dir / f'{name}.mp4'
                                video_tensor = (video[0].permute(0, 2, 3, 1).clamp(0, 1) * 255).to(device='cpu', dtype=torch.uint8)
                                write_video(str(path), video_tensor, fps=16)
                                metadata = dict(step=self.step, sample_index=sample['sample_index'], seed=seed,
                                    prompt_path=self.vis_prompt_path, prompts=sample['prompts'],
                                    switch_frame_indices=self.vis_switch_frame_indices,
                                    num_latent_frames=length, fps=16, weights='live',
                                    recache_mode=getattr(pipeline, 'inference_recache_mode', 'full'))
                                path.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                        finally:
                            release_direct_pipeline_cache(pipeline)
                            pipeline.vae.model.clear_cache()
                            del noise, video, video_tensor
                            torch.cuda.empty_cache()
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            for module, training in modes.items():
                module.training = training
            if self.one_logger is not None:
                self.one_logger.on_validation_batch_end()

    def _visualize_impl(self):
        if self.vis_interval <= 0 or not hasattr(self, 'vis_pipeline'):
            return
        if not getattr(self, 'fixed_vis_batch', None):
            print('[Warning] No fixed validation batch available for visualization.')
            return
        if self.config.get('vis_interactive'):
            return self._visualize_interactive()
        if self.one_logger is not None:
            self.one_logger.on_validation_batch_start()
        step_vis_dir = os.path.join(self.vis_output_dir, f'step_{self.step:07d}')
        os.makedirs(step_vis_dir, exist_ok=True)
        batch = self.fixed_vis_batch
        if isinstance(self.vis_pipeline, SwitchCausalInferencePipeline):
            prompts = batch['prompts']
            switch_prompts = batch['switch_prompts']
            switch_frame_index = self._get_switch_frame_index()
        else:
            prompts = batch['prompts']
        image = None
        if self.config.i2v and 'image' in batch:
            image = batch['image']
        mode_info = ''
        if self.is_lora_enabled:
            mode_info = '_lora'
            if self.is_main_process:
                print(f'Generating videos in LoRA mode (step {self.step})')
        for vid_len in self.vis_video_lengths:
            print(f'Generating video of length {vid_len}')
            if isinstance(self.vis_pipeline, SwitchCausalInferencePipeline):
                videos = self.generate_video_with_switch(self.vis_pipeline, vid_len, prompts, switch_prompts, switch_frame_index, image=image)
            else:
                videos = self.generate_video(self.vis_pipeline, vid_len, prompts, image=image)
            for idx, video_np in enumerate(videos):
                if isinstance(self.vis_pipeline, SwitchCausalInferencePipeline):
                    video_name = f'step_{self.step:07d}_rank_{dist.get_rank()}_sample_{idx}_len_{vid_len}{mode_info}_switch_frame_{switch_frame_index}.mp4'
                else:
                    video_name = f'step_{self.step:07d}_rank_{dist.get_rank()}_sample_{idx}_len_{vid_len}{mode_info}.mp4'
                out_path = os.path.join(step_vis_dir, video_name)
                video_tensor = torch.from_numpy(video_np.astype('uint8'))
                write_video(out_path, video_tensor, fps=16)
            del videos, video_np, video_tensor
            torch.cuda.empty_cache()
        if self.one_logger is not None:
            self.one_logger.on_validation_batch_end()
        torch.cuda.empty_cache()
        import gc
        gc.collect()
