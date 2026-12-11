"""Paired Wan latent/text tensors from extracted VidProM shards."""

from pathlib import Path
import hashlib
import itertools

import torch
from torch.utils.data import Dataset


def discover_samples(root, limit=0):
    root = Path(root).expanduser().resolve(strict=True)
    files = root.glob('shard-*/*/*.latent.pt')
    if limit:
        files = itertools.islice(files, limit)
    paths = sorted(str(path.relative_to(root)) for path in files)
    if not paths:
        raise ValueError(f'No shard-*/*/*.latent.pt samples found in {root}')
    return paths


def validation_sample(path):
    return int(hashlib.sha256(path.encode()).hexdigest()[:8], 16) % 100 == 0


class WanAdaptationDataset(Dataset):
    """Input contract: normalized [16,F,H,W] latent and [L,4096] T5 embedding."""

    def __init__(self, root, samples, frames=21, latent_shape=(60, 104), text_length=512):
        self.root = Path(root).expanduser().resolve(strict=True)
        self.samples = list(samples)
        self.frames, self.latent_shape, self.text_length = frames, tuple(latent_shape), text_length
        if not self.samples:
            raise ValueError('Empty adaptation dataset split')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        relative = self.samples[index]
        latent_path = (self.root / relative).resolve(strict=True)
        if not latent_path.is_relative_to(self.root):
            raise ValueError('Sample path escapes dataset root')
        embedding_path = latent_path.with_name(latent_path.name.removesuffix('.latent.pt') + '.embed.pt')
        latent = torch.load(latent_path, map_location='cpu', weights_only=True)
        text = torch.load(embedding_path, map_location='cpu', weights_only=True)
        if (not isinstance(latent, torch.Tensor) or not latent.is_floating_point() or latent.ndim != 4
                or latent.shape[0] != 16 or latent.shape[1] < self.frames
                or tuple(latent.shape[2:]) != self.latent_shape):
            raise ValueError(f'{latent_path}: expected floating [16,F>={self.frames},{self.latent_shape}], got {getattr(latent, "shape", type(latent))}')
        if (not isinstance(text, torch.Tensor) or not text.is_floating_point() or text.ndim != 2
                or text.shape[1] != 4096 or not 0 < text.shape[0] <= self.text_length):
            raise ValueError(f'{embedding_path}: expected floating [L<=512,4096], got {getattr(text, "shape", type(text))}')
        latent = latent[:, :self.frames].contiguous()
        if not torch.isfinite(latent).all() or not torch.isfinite(text).all():
            raise ValueError(f'Non-finite latent/text sample: {relative}')
        return dict(latents=latent.permute(1, 0, 2, 3).contiguous(), prompt_embeds=text, sample_id=relative)
