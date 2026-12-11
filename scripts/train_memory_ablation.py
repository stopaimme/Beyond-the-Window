"""Isolated paper ablations: no adaptation, no memory, or identity-P VDA with decay."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
TEMPLATES = {
    'a1': 'on_commit_no_sink_a1.yaml',
    'a2': 'on_commit_no_sink_a2_low_lr.yaml',
    'short': 'on_commit_no_sink_dmd_short.yaml',
    'long': 'on_commit_no_sink_mixed_dmd.yaml',
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant', required=True, choices=('no_adaptation', 'no_memory', 'identity_vdn_decay'))
    p.add_argument('--stage', required=True, choices=tuple(TEMPLATES))
    p.add_argument('--experiment_root', type=Path, help='Separate experiment root; never reuse the main method log directory')
    p.add_argument('--ode_checkpoint', type=Path, default=ROOT / 'checkpoints/causal-forcing/chunkwise/causal_forcing.pt')
    p.add_argument('--a1_checkpoint', type=Path)
    p.add_argument('--a2_checkpoint', type=Path)
    p.add_argument('--short_checkpoint', type=Path)
    p.add_argument('--dry_run', action='store_true', help='Print resolved recipe and command, no output/model/data reads')
    return p.parse_known_args(argv)


def resolve(path):
    return str(Path(path).expanduser().resolve())


def build_config(args):
    if args.variant == 'no_adaptation' and args.stage in ('a1', 'a2'):
        raise ValueError('No-adaptation ablation skips A1/A2; run short DMD, then long (mixed) DMD')
    if args.variant == 'no_memory' and args.stage in ('a1', 'a2'):
        raise ValueError('No-memory ablation starts directly at short DMD; there is no memory to adapt')
    root = (args.experiment_root or ROOT / 'logs/ablations' / args.variant).resolve()
    cfg = OmegaConf.load(ROOT / 'configs' / TEMPLATES[args.stage])
    cfg.logdir = str(root / args.stage)
    if args.stage in ('a1', 'a2'):
        cfg.teacher_checkpoint = resolve(args.ode_checkpoint)
        if args.stage == 'a2':
            cfg.init_memory = resolve(args.a1_checkpoint or root / 'a1/checkpoint_model_000200/state.pt')
    elif args.stage == 'short':
        cfg.generator_ckpt = resolve(args.ode_checkpoint if args.variant in ('no_adaptation', 'no_memory')
                                      else args.a2_checkpoint or root / 'a2/checkpoint_model_000500/model.pt')
    else:
        cfg.generator_ckpt = resolve(args.short_checkpoint or root / 'short/checkpoint_model_000400/model.pt')
    if args.variant == 'no_memory':
        cfg.model_kwargs.local_kv_only = True
        cfg.memory_kwargs = dict(enabled=False)
        cfg.allow_memory_recache_init = False
        cfg.global_sink = True
    elif args.variant == 'identity_vdn_decay':
        cfg.memory_kwargs.vda_prior = 'identity'
        cfg.memory_kwargs.decay_mode = 'vdn_hidden'
    if args.variant in ('no_adaptation', 'no_memory') and args.stage == 'short':
        # Initialize from Causal Forcing, without importing its training progress,
        # optimizers, EMA or critic. Auto-resume within this experiment is unchanged.
        cfg.initialize_generator_only = True
        cfg.load_base_critic = False
    if args.stage in ('short', 'long'):
        cfg.wandb_project = 'Beyond-the-Window-ablation-' + args.variant
        cfg.use_one_logger = False
    config_path = root / '_configs' / (args.stage + '.yaml')
    return cfg, config_path


def launch_command(args, config, path, extras):
    reserved = {'--config_path', '--logdir', '--checkpoint_path', '--lora_ckpt', '--init_memory',
                '--stage', '--train_recache_mode', '--wandb-save-dir'}
    if any(arg.split('=')[0] in reserved for arg in extras):
        raise ValueError('Use the ablation stage/checkpoint options, not passthrough overrides of the locked recipe')
    env = dict(os.environ, CONFIG=str(path), PYTHON=sys.executable, LOGDIR=str(config.logdir))
    for key in ('DRY_RUN', 'INIT_MEMORY', 'LR', 'MAX_ITERS'):
        env.pop(key, None)
    if args.stage == 'a2':
        env['INIT_MEMORY'] = str(config.init_memory)
    if args.stage in ('a1', 'a2'):
        command = ['bash', str(ROOT / 'scripts/train_memory_adaptation.sh'), args.stage, *extras]
    else:
        command = ['bash', str(ROOT / 'scripts/train_direct_init.sh'), '--no-one-logger', *extras]
    return command, env


def main(argv=None):
    args, extras = parse_args(argv)
    cfg, path = build_config(args)
    command, env = launch_command(args, cfg, path, extras)
    print(f'Ablation={args.variant}, stage={args.stage}, logdir={cfg.logdir}', flush=True)
    if args.variant == 'no_memory':
        print('No memory module/parameters; same sink3 + recent9 direct cache and relative RoPE. Long stage keeps mixed A/B DMD.', flush=True)
    elif args.variant == 'no_adaptation':
        print('Skip A1/A2: Causal Forcing -> short DMD -> mixed DMD. Keep the main method memory architecture and training hyperparameters.', flush=True)
    else:
        print('P=I; original VDN hidden-KDA alpha initialization, pooled once per 3-latent chunk. All other adapter options inherited.', flush=True)
    if args.dry_run:
        print(OmegaConf.to_yaml(cfg))
        print('CONFIG=' + str(path), 'LOGDIR=' + str(cfg.logdir), ' '.join(command))
        print('DRY RUN: no model import, checkpoint/data read, directory creation or training')
        return
    required = [cfg.teacher_checkpoint] if args.stage in ('a1', 'a2') else [cfg.generator_ckpt]
    if args.stage == 'a2':
        required.append(cfg.init_memory)
    for file in required:
        if not Path(file).is_file():
            raise FileNotFoundError(f'Complete the preceding stage or override its checkpoint: {file}')
    if path.exists():
        if OmegaConf.to_container(OmegaConf.load(path), resolve=True) != OmegaConf.to_container(cfg, resolve=True):
            raise ValueError('Resolved ablation recipe changed; use a new experiment_root')
    else:
        logdir = Path(cfg.logdir)
        if logdir.exists() and any(logdir.iterdir()):
            raise ValueError('Nonempty training directory without an ablation recipe; use a new experiment_root')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream:
            stream.write(OmegaConf.to_yaml(cfg))
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == '__main__':
    main()
