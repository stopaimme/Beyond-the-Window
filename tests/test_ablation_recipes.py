"""CPU-only checks for initialization and checkpoint isolation of paper ablations."""

import importlib.util
from pathlib import Path

import pytest
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ablation', ROOT / 'scripts/train_memory_ablation.py')
ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablation)


def recipe(stage, root, *extra, variant='no_adaptation'):
    args, extras = ablation.parse_args([
        '--variant', variant, '--stage', stage, '--experiment_root', str(root), *extra,
    ])
    cfg, path = ablation.build_config(args)
    return args, extras, cfg, path


@pytest.mark.parametrize('stage', ['short', 'long'])
def test_no_adaptation_preserves_main_training_recipe(stage, tmp_path):
    _, _, cfg, path = recipe(stage, tmp_path / 'experiment')
    base = OmegaConf.to_container(OmegaConf.load(ROOT / 'configs' / ablation.TEMPLATES[stage]))
    actual = OmegaConf.to_container(cfg)
    # Only initialization and run bookkeeping may differ from the paper method.
    overrides = {'generator_ckpt', 'logdir', 'wandb_project', 'use_one_logger'}
    if stage == 'short':
        overrides |= {'initialize_generator_only', 'load_base_critic'}
        assert cfg.initialize_generator_only is True
        assert cfg.load_base_critic is False
        assert cfg.generator_ckpt == str(ROOT / 'checkpoints/causal-forcing/chunkwise/causal_forcing.pt')
    else:
        assert cfg.generator_ckpt == str(tmp_path / 'experiment/short/checkpoint_model_000400/model.pt')
        assert cfg.trainer == 'mixed_dmd'
    assert {k: v for k, v in actual.items() if k not in overrides} == {
        k: v for k, v in base.items() if k not in overrides
    }
    assert cfg.memory_kwargs.enabled is True
    assert cfg.logdir == str(tmp_path / 'experiment' / stage)
    assert path == tmp_path / 'experiment/_configs' / (stage + '.yaml')


@pytest.mark.parametrize('stage', ['a1', 'a2'])
def test_no_adaptation_rejects_adaptation_stages(stage, tmp_path):
    with pytest.raises(ValueError, match='skips A1/A2'):
        recipe(stage, tmp_path)


def test_no_adaptation_custom_checkpoint_chain(tmp_path):
    causal = tmp_path / 'custom-causal.pt'
    short = tmp_path / 'short/checkpoint_model_000400/model.pt'
    _, _, cfg, _ = recipe('short', tmp_path, '--ode_checkpoint', str(causal))
    assert cfg.generator_ckpt == str(causal)
    _, _, cfg, _ = recipe('long', tmp_path, '--short_checkpoint', str(short))
    assert cfg.generator_ckpt == str(short)


@pytest.mark.parametrize('stage', ['short', 'long'])
def test_no_adaptation_dry_run_has_no_side_effects(stage, tmp_path, monkeypatch, capsys):
    root = tmp_path / 'never-created'

    def fail_launch(*args, **kwargs):
        pytest.fail('Dry run attempted to launch training')

    monkeypatch.setattr(ablation.subprocess, 'run', fail_launch)
    ablation.main(['--variant', 'no_adaptation', '--stage', stage,
                   '--experiment_root', str(root), '--dry_run'])
    assert not root.exists()
    output = capsys.readouterr().out
    assert 'Skip A1/A2' in output
    assert 'train_direct_init.sh' in output


def test_no_adaptation_launch_uses_isolated_config(tmp_path, monkeypatch):
    monkeypatch.setenv('INIT_MEMORY', '/unrelated-adaptation-state.pt')
    monkeypatch.setenv('LR', '100')
    args, extras, cfg, path = recipe('short', tmp_path)
    command, env = ablation.launch_command(args, cfg, path, extras)
    assert command == ['bash', str(ROOT / 'scripts/train_direct_init.sh'), '--no-one-logger']
    assert env['CONFIG'] == str(path)
    assert env['LOGDIR'] == str(tmp_path / 'short')
    assert 'INIT_MEMORY' not in env
    assert 'LR' not in env
    with pytest.raises(ValueError, match='locked recipe'):
        ablation.launch_command(args, cfg, path, ['--checkpoint_path=unrelated.pt'])


def test_existing_memory_ablation_modes_still_differ(tmp_path):
    _, _, absent, _ = recipe('short', tmp_path, variant='no_memory')
    assert absent.model_kwargs.local_kv_only is True
    assert absent.memory_kwargs.enabled is False
    assert absent.initialize_generator_only is True
    _, _, identity, _ = recipe('short', tmp_path, variant='identity_vdn_decay')
    assert identity.memory_kwargs.enabled is True
    assert identity.memory_kwargs.vda_prior == 'identity'
    assert identity.memory_kwargs.decay_mode == 'vdn_hidden'
    assert identity.generator_ckpt == str(tmp_path / 'a2/checkpoint_model_000500/model.pt')
