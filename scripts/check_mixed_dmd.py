"""CPU-only mixed-DMD data/config preflight; no model weights or GPU allocations."""
import argparse
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from omegaconf import OmegaConf
from utils.mira_dataset import MiraLatentDataset
from utils.mixed_dmd import validate_config, choose_nk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/on_commit_no_sink_mixed_dmd.yaml')
    parser.add_argument('--samples', type=int, default=2)
    args = parser.parse_args()
    cfg = OmegaConf.merge(OmegaConf.load(ROOT / 'configs/default_config.yaml'), OmegaConf.load(args.config))
    cfg.use_one_logger = False
    opts = validate_config(cfg)
    for name in ('generator_ckpt', 'data_path', 'switch_prompt_path', 'val_data_path', 'val_switch_prompt_path'):
        path = Path(cfg[name])
        if not (path if path.is_absolute() else ROOT / path).is_file():
            raise FileNotFoundError(path)
    dataset = MiraLatentDataset(opts['latent_root'], opts['caption_csv'], cfg.image_or_video_shape[-2:], min_frames=1)
    print('MIRA intersection:', dataset.stats)
    print('Dataset fingerprint:', dataset.fingerprint)
    rng = random.Random(cfg.seed)
    for index in range(min(args.samples, len(dataset))):
        record, latent = dataset.open_sample(index)
        n, k = choose_nk(latent.shape[1], opts, rng, 'cpu')
        prefix = dataset.prefix(latent, n)
        print(f'{record["latent"]}: shape={tuple(latent.shape)}, prefix={tuple(prefix.shape)}, N={n}, K={k}, caption_chars={len(record["prompt"])}')
        if opts.get('gt_fm', {}).get('enabled', False):
            from utils.gt_flow_matching import fm_weight
            target = dataset.target(record, n + 18 * k)
            if target is None:
                raise ValueError('Sampled N/K failed the complete-GT constraint')
            k_max = max(opts['k_choices'])
            print('GT FM:', tuple(target.shape), 'absolute start=', n + 18 * k,
                  'K_max=', k_max, 'weight=', fm_weight(opts['gt_fm'], k, k_max))
    print('A/B selection:', opts['a_probability'], '/', 1 - opts['a_probability'], '(one A accumulated update / one complete B sequence)')
    print('LR:', cfg.lr, 'memory:', cfg.lr * cfg.memory_kwargs.encoder_lr_multiplier,
          cfg.lr * cfg.memory_kwargs.projection_lr_multiplier)
    print('Preflight complete; no pretrained weights loaded and no GPU training started.')


if __name__ == '__main__':
    main()
