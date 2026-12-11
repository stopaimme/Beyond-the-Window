"""Legacy full/EMA/LoRA weights remain readable without relaxing model validation."""

from collections import OrderedDict
import importlib.util
from pathlib import Path

import pytest
from omegaconf import OmegaConf

from utils.checkpoint_compat import normalize_memory_checkpoint
from utils.stream_cache import validate_local_kv_checkpoint


ROOT = Path(__file__).resolve().parents[1]


def test_full_ema_lora_and_metadata_names_without_mutation():
    weight = object()
    generator = OrderedDict({'model.query_memory_encoder.weight': weight})
    generator._metadata = {'model.query_memory_encoder': {'version': 1}}
    optimizer = {'state': {0: {'momentum': weight}}, 'param_groups': [{'params': [0]}]}
    original = dict(generator=generator, generator_ema=generator,
                    query_memory_encoder={'weight': weight},
                    generator_optimizer=optimizer, step=400)
    result = normalize_memory_checkpoint(original)
    for branch in ('generator', 'generator_ema'):
        assert result[branch]['model.state_memory.weight'] is weight
        assert result[branch]._metadata == {'model.state_memory': {'version': 1}}
    assert result['state_memory']['weight'] is weight
    assert result['generator_optimizer']['state'][0]['momentum'] is weight
    assert result['generator_optimizer']['param_groups'] == [{'params': [0]}]
    assert result['step'] == 400
    assert 'query_memory_encoder' in original
    assert 'model.query_memory_encoder.weight' in generator


@pytest.mark.parametrize('keys', [
    ('query_memory_encoder', 'state_memory'),
    ('model.query_memory_encoder.weight', 'model.state_memory.weight'),
])
def test_ambiguous_aliases_are_rejected(keys):
    with pytest.raises(ValueError, match='Ambiguous'):
        normalize_memory_checkpoint(dict.fromkeys(keys, 1))


def test_alias_conversion_does_not_accept_unrelated_tags_or_names():
    original = {'attention_layout': {'rope_mode': 'unknown', 'recent_frames': 9},
                'query_memory_encoder_extra.weight': 1}
    assert normalize_memory_checkpoint(original) == original


def test_no_memory_ablation_still_rejects_legacy_memory_weights():
    config = OmegaConf.create({'model_kwargs': {'local_kv_only': True}})
    with pytest.raises(ValueError, match='refuses pretrained memory'):
        validate_local_kv_checkpoint(config, {'generator': {'model.query_memory_encoder.weight': 1}})


@pytest.fixture
def bank_factory():
    pytest.importorskip('torch')
    # Load the bank without importing GPU-only model package entry points.
    spec = importlib.util.spec_from_file_location('compat_direct_memory', ROOT / 'model/direct_memory.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def create(mixed=False):
        recipe = 'on_commit_no_sink_mixed_dmd.yaml' if mixed else 'on_commit_no_sink_dmd_short.yaml'
        config = OmegaConf.load(ROOT / 'configs' / recipe).memory_kwargs
        config.num_layers, config.num_heads, config.head_dim = 1, 2, 8
        config.diagnostics_layers = [0]
        bank = module.DirectMemory(config)
        bank.configure_attention(9, 3, 21)
        return bank
    return create


def legacy_state(bank):
    state = bank.state_dict()
    signature = state['_extra_state']
    signature['attention_layout']['rope_mode'] = 'echo_relative'
    return state


def test_real_bank_loads_legacy_layout_and_saves_new_layout(bank_factory):
    import torch
    source, target = bank_factory(), bank_factory()
    saved = legacy_state(source)
    target.load_state_dict(saved, strict=True)
    assert target.state_dict()['_extra_state']['attention_layout']['rope_mode'] == 'bounded_relative'
    for name, tensor in source.named_parameters():
        torch.testing.assert_close(tensor, dict(target.named_parameters())[name], rtol=0, atol=0)
    assert saved['_extra_state']['attention_layout']['rope_mode'] == 'echo_relative'


def test_real_bank_still_rejects_layout_mismatch_and_missing_weights(bank_factory):
    bank = bank_factory()
    wrong = legacy_state(bank)
    wrong['_extra_state']['attention_layout']['recent_frames'] = 6
    with pytest.raises(RuntimeError, match='mismatch'):
        bank.load_state_dict(wrong, strict=True)
    incomplete = legacy_state(bank)
    incomplete.pop(next(iter(dict(bank.named_parameters()))))
    with pytest.raises(RuntimeError, match='Incomplete'):
        bank.load_state_dict(incomplete, strict=False)


def test_short_to_mixed_migration_accepts_legacy_layout_only_with_matching_policy(bank_factory):
    short, mixed = bank_factory(), bank_factory(mixed=True)
    saved = legacy_state(short)
    converted = mixed.prepare_recache_base_state(saved)
    mixed.load_state_dict(converted, strict=True)
    assert converted['_extra_state'] == mixed.get_extra_state()
    assert saved['_extra_state']['prompt_switch'] == 'preserve_state'
    wrong = legacy_state(short)
    wrong['_extra_state']['attention_layout']['recent_frames'] = 6
    with pytest.raises(RuntimeError, match='matching preserve-state weights'):
        mixed.prepare_recache_base_state(wrong)
