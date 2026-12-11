"""CPU checks for supported memory backends and generation plans."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]


def load(name, relative):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


factory = load('release_memory_factory', 'model/memory_factory.py')


@pytest.mark.parametrize('kind', ['query', 'linear', 'unknown'])
def test_removed_backends_fail_before_importing_models(kind):
    with pytest.raises(ValueError, match='Unsupported memory type'):
        factory.build_memory_encoder({'type': kind})


def test_direct_factory_preserves_config_and_rejects_learned_sink(monkeypatch):
    stub = ModuleType('model.direct_memory')
    stub.DirectMemory = lambda config: config
    monkeypatch.setitem(sys.modules, 'model.direct_memory', stub)
    config = factory.build_memory_encoder({'type': 'direct', 'write_policy': 'on_commit'})
    assert config.write_policy == 'on_commit'
    config = SimpleNamespace(type='direct', write_sink=False)
    assert factory.build_memory_encoder(config) is config
    with pytest.raises(ValueError, match='Learned sink memory'):
        factory.build_memory_encoder({'type': 'direct', 'use_sink_memory': True})


def test_all_released_enabled_memory_configs_use_direct():
    for path in (ROOT / 'configs').glob('*.yaml'):
        config = OmegaConf.load(path)
        memory = config.get('memory_kwargs', {})
        if memory.get('enabled', False):
            assert memory.get('type') == 'direct', path.name
            assert not memory.get('use_sink_memory', False), path.name


def test_direct_memory_pair_plan_keeps_matching_seeds(tmp_path):
    benchmark = load('release_vbench', 'inference/stream_long/inference_vbench.py')
    prompts = tmp_path / 'prompts.txt'
    prompts.write_text('A clock on a desk.\n')
    checkpoint = tmp_path / 'model.pt'
    checkpoint.write_bytes(b'planner fixture')  # No weight deserialization in the planner.
    output = tmp_path / 'output'
    args = benchmark.parse_args([
        '--config_path', str(ROOT / 'configs/short_inference.yaml'),
        '--checkpoint_path', str(checkpoint), '--prompt_file', str(prompts),
        '--paired_memory_outputs', '--output_folder', str(output), '--dry_run',
    ])
    _, manifest = benchmark.prepare_plan(args)
    first, second = manifest['tasks']
    assert first['seed'] == second['seed']
    assert first['zero_memory_output'] is False
    assert second['zero_memory_output'] is True
    assert not output.exists()


def test_interactive_methods_keep_main_and_external_baselines():
    benchmark = load('release_interactive', 'scripts/generate_interactive_benchmark.py')
    assert set(benchmark.METHODS) == {'ours-on-commit', 'ours-no-memory', 'longlive', 'memflow'}
    assert benchmark.METHODS['ours-on-commit'][1] == 'configs/mixed_interactive.yaml'
