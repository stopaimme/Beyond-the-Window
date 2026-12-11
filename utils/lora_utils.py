# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
# SPDX-License-Identifier: Apache-2.0
# Modified/integrated for Beyond-the-Window.

from collections.abc import Mapping

import torch
import torch.distributed as dist
import peft
from peft import get_peft_model_state_dict
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig

def configure_lora_for_model(transformer, model_name, lora_config, is_main_process=True):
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
    if is_main_process:
        print(f'LoRA target modules for {model_name}: {len(target_linear_modules)} Linear layers')
        if getattr(lora_config, 'verbose', False):
            for module_name in sorted(target_linear_modules):
                print(f'  - {module_name}')
    adapter_type = lora_config.get('type', 'lora')
    if adapter_type == 'lora':
        peft_config = peft.LoraConfig(r=lora_config.get('rank', 16), lora_alpha=lora_config.get('alpha', None) or lora_config.get('rank', 16), lora_dropout=lora_config.get('dropout', 0.0), target_modules=target_linear_modules)
    else:
        raise NotImplementedError(f'Adapter type {adapter_type} is not implemented')
    lora_model = peft.get_peft_model(transformer, peft_config)
    record_lora_state_schema(lora_model)
    if is_main_process:
        print('peft_config', peft_config)
        lora_model.print_trainable_parameters()
    return lora_model

def set_lora_adapter_state_dict(lora_model, lora_state_dict, **kwargs):
    """Load adapter-only weights without traversing separately saved direct memory.

    PEFT calls recursive model.load_state_dict(strict=False); direct memory still
    requires complete weights/metadata, which are restored separately afterwards.
    Only registered direct banks are excluded, and their registration/identity is
    restored even on failure. Use during initialization, not concurrent forwards.
    """
    from utils.checkpoint_compat import normalize_memory_checkpoint
    lora_state_dict = normalize_memory_checkpoint(lora_state_dict)
    if isinstance(lora_state_dict, Mapping) and any('state_memory' in key.split('.') for key in lora_state_dict):
        raise ValueError('Pass adapter-only weights; restore state_memory separately')
    schema = getattr(lora_model, '_btw_lora_state_shapes', None)
    validate_lora_state_dict(lora_state_dict, schema)
    banks = [(parent, name, child) for parent in lora_model.modules()
             for name, child in parent._modules.items()
             if child is not None and getattr(child, 'is_direct', False) is True]
    try:
        for parent, name, _ in banks:
            parent._modules[name] = None
        return peft.set_peft_model_state_dict(lora_model, lora_state_dict, **kwargs)
    finally:
        for parent, name, child in banks:
            parent._modules[name] = child


def restore_lora_memory(bank, checkpoint):
    """Restore Stage-2 memory, never silently reuse Stage-1 direct-memory weights."""
    from utils.checkpoint_compat import normalize_memory_checkpoint
    checkpoint = normalize_memory_checkpoint(checkpoint)
    if getattr(bank, 'is_direct', False):
        if not isinstance(checkpoint, dict) or not checkpoint.get('generator_lora'):
            raise ValueError('Direct-memory Stage-2 checkpoint must contain generator_lora weights')
        state = checkpoint.get('state_memory')
        if not isinstance(state, dict) or not state:
            raise ValueError('Direct-memory Stage-2 checkpoint must contain state_memory weights')
        return bank.load_state_dict(state, strict=True)
    if bank is not None and isinstance(checkpoint, dict) and 'state_memory' in checkpoint:
        return bank.load_state_dict(checkpoint['state_memory'], strict=False)


def validate_lora_state_dict(state, expected_shapes=None):
    if not isinstance(state, Mapping) or not state:
        raise ValueError('LoRA checkpoint is empty or not a state dict; trained adapter weights were not saved')
    invalid = [name for name, value in state.items()
               if not isinstance(value, torch.Tensor) or value.numel() == 0]
    if invalid:
        raise ValueError(f'LoRA checkpoint contains invalid or empty tensors: {invalid[:8]}')
    if expected_shapes is not None:
        missing = sorted(set(expected_shapes) - set(state))
        unexpected = sorted(set(state) - set(expected_shapes))
        wrong_shapes = [name for name in set(expected_shapes) & set(state)
                        if tuple(state[name].shape) != tuple(expected_shapes[name])]
        if missing or unexpected or wrong_shapes:
            raise ValueError(f'Incomplete or incompatible LoRA checkpoint: missing={missing[:8]}, '
                             f'unexpected={unexpected[:8]}, wrong_shapes={wrong_shapes[:8]}')


def record_lora_state_schema(lora_model):
    """Record only adapter key/shape metadata before FSDP shards parameters."""
    names = list(lora_model.peft_config)
    if len(names) != 1:
        raise ValueError('This training path requires exactly one LoRA adapter')
    adapter_name = names[0]
    full = lora_model.state_dict()
    source_names = {id(value): name for name, value in full.items() if isinstance(value, torch.Tensor)}
    state = get_peft_model_state_dict(lora_model, state_dict=full, adapter_name=adapter_name)
    validate_lora_state_dict(state)
    if any(id(value) not in source_names for value in state.values()):
        raise ValueError('This adapter export transforms tensors; cannot record its unsharded source keys')
    lora_model._btw_lora_adapter_name = adapter_name
    lora_model._btw_lora_state_shapes = {name: tuple(value.shape) for name, value in state.items()}
    lora_model._btw_lora_source_keys = {name: source_names[id(value)] for name, value in state.items()}


def gather_lora_state_dict(model, *, model_prefix=''):
    """All ranks gather from the FSDP root, then rank 0 extracts the PEFT subtree.

    model_prefix is the registered path from the unwrapped root to PeftModel.
    Nonzero ranks legitimately return {}; rank 0 must return a complete adapter.
    """
    sharded = isinstance(model, FSDP)
    if sharded:
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT,
                                  FullStateDictConfig(rank0_only=True, offload_to_cpu=True)):
            full = model.state_dict()
    else:
        full = model.state_dict()
    main = not dist.is_initialized() or dist.get_rank() == 0
    result, error = {}, None
    if main:
        try:
            target = model
            while isinstance(target, FSDP):
                target = target.module
            for part in model_prefix.rstrip('.').split('.') if model_prefix else ():
                target = getattr(target, part)
                while isinstance(target, FSDP):
                    target = target.module
            schema = getattr(target, '_btw_lora_state_shapes', None)
            source_keys = getattr(target, '_btw_lora_source_keys', None)
            if not schema or not source_keys:
                raise ValueError('Missing pre-FSDP LoRA schema; call record_lora_state_schema before wrapping')
            missing = [model_prefix + key for key in source_keys.values() if model_prefix + key not in full]
            if missing:
                raise ValueError(f'Root FULL_STATE_DICT is missing adapter parameters: {missing[:8]}')
            result = {name: full[model_prefix + key] for name, key in source_keys.items()}
            validate_lora_state_dict(result, schema)
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
    if dist.is_initialized():
        status = [error]
        dist.broadcast_object_list(status, src=0)
        error = status[0]
    if error is not None:
        raise RuntimeError(f'Refusing to save invalid LoRA checkpoint: {error}')
    return result

def load_lora_checkpoint(lora_model, lora_state_dict, model_name, is_main_process=True):
    if is_main_process:
        print(f'Loading LoRA {model_name} weights: {len(lora_state_dict)} keys in checkpoint')
    result = set_lora_adapter_state_dict(lora_model, lora_state_dict)
    if is_main_process:
        print(f'LoRA {model_name} weights loaded successfully')
    return result
