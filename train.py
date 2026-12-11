# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
# Modified/integrated for Beyond-the-Window.

import argparse
import os
from omegaconf import OmegaConf
import wandb
from utils.tracking import prepare_tracking_config
from torch.distributed.elastic.multiprocessing.errors import record

@record
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_path', type=str, required=True)
    parser.add_argument('--checkpoint_path', type=str, default=None, help='Override generator_ckpt (Stage-1 full checkpoint for LoRA tuning)')
    parser.add_argument('--lora_ckpt', type=str, default=None, help='Override Stage-2 LoRA checkpoint; logdir auto-resume still takes precedence')
    parser.add_argument('--no_save', action='store_true')
    parser.add_argument('--no_visualize', action='store_true')
    parser.add_argument('--logdir', type=str, default='', help='Path to the directory to save logs')
    parser.add_argument('--wandb-save-dir', type=str, default='', help='Path to the directory to save wandb logs')
    parser.add_argument('--disable-wandb', action='store_true')
    parser.add_argument('--no-auto-resume', action='store_true', help='Disable auto resume from latest checkpoint in logdir')
    logging_group = parser.add_mutually_exclusive_group()
    logging_group.add_argument('--use-one-logger', action='store_true', help='Enable optional One Logger integration')
    logging_group.add_argument('--no-one-logger', action='store_true', help='Keep optional One Logger disabled (default)')
    parser.add_argument('--train_recache_mode', choices=('full', 'none'), default=None,
                        help='Mixed-DMD prompt-switch policy; none preserves local KV and state memory')
    args = parser.parse_args()
    config = OmegaConf.load(args.config_path)
    default_config = OmegaConf.load('configs/default_config.yaml')
    config = OmegaConf.merge(default_config, config)
    if args.checkpoint_path:
        config.generator_ckpt = args.checkpoint_path
    if args.lora_ckpt:
        config.lora_ckpt = args.lora_ckpt
    if args.train_recache_mode is not None:
        config.train_recache_mode = args.train_recache_mode
    if config.get('train_recache_mode', 'full') != 'full' and config.trainer != 'mixed_dmd':
        raise ValueError('train_recache_mode=none is supported by mixed_dmd training')
    config.no_save = args.no_save
    config.no_visualize = args.no_visualize
    config_name = os.path.basename(args.config_path).split('.')[0]
    config.config_name = config_name
    config.logdir = args.logdir
    config.wandb_save_dir = args.wandb_save_dir
    config.disable_wandb = args.disable_wandb
    config.auto_resume = not args.no_auto_resume
    config.use_one_logger = args.use_one_logger
    prepare_tracking_config(config)
    if config.trainer == 'score_distillation':
        from trainer import ScoreDistillationTrainer
        trainer = ScoreDistillationTrainer(config)
    elif config.trainer == 'mixed_dmd':
        from trainer.mixed_dmd import MixedDMDTrainer
        trainer = MixedDMDTrainer(config)
    else:
        raise ValueError(f'Unknown trainer: {config.trainer}')
    trainer.train()
    wandb.finish()
if __name__ == '__main__':
    main()
