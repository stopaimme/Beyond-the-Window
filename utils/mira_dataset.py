"""MIRA latent/caption intersection and deterministic resumable rank-sharded sampling."""

import csv
import hashlib
import json
import stat as stat_module
from pathlib import Path, PurePosixPath

import torch
from tqdm import tqdm


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def latent_relative(video_path):
    path = PurePosixPath(video_path)
    if len(path.parts) != 3 or path.parts[0] != 'video_clips' or '..' in path.parts or path.suffix.lower() != '.mp4':
        raise ValueError(f'Unexpected MIRA file_path: {video_path}')
    return f'shard-{path.parent.name}/{path.stem}/{path.stem}.latent.pt'


class MiraLatentDataset:
    """Only on-disk latents are training samples; clip_id is NOT a unique key.

    mmap reads only a selected prefix into RAM, keeping original absolute time
    zero (the sink). No GT future is exposed to the rollout or score models.
    """
    def __init__(self, root, caption_csv, spatial_shape=(60, 104), min_frames=12):
        self.root = Path(root).expanduser().resolve(strict=True)
        self.csv = Path(caption_csv).expanduser().resolve(strict=True)
        self.spatial_shape = tuple(spatial_shape)
        self.min_frames = min_frames
        self.records, seen = [], set()
        missing, empty, csv_rows = 0, 0, 0
        with self.csv.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream)
            if not {'file_path', 'dense_caption'}.issubset(reader.fieldnames or []):
                raise ValueError('CSV must contain file_path and dense_caption')
            for row in tqdm(reader, desc='MIRA caption/latent intersection', unit='row', mininterval=2):
                csv_rows += 1
                relative = latent_relative(row['file_path'])
                if relative in seen:
                    raise ValueError(f'Duplicate CSV file_path: {row["file_path"]}')
                seen.add(relative)
                path = self.root / relative
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    missing += 1
                    continue
                if not stat_module.S_ISREG(stat.st_mode):
                    raise ValueError(f'Expected a latent file: {path}')
                caption = (row['dense_caption'] or '').strip()
                if not caption:
                    empty += 1
                    continue
                self.records.append(dict(latent=relative, prompt=caption, size=stat.st_size, mtime_ns=stat.st_mtime_ns))
        self.records.sort(key=lambda r: r['latent'])
        self.stats = dict(csv_rows=csv_rows, matched=len(self.records), missing_latents=missing, empty_captions=empty)
        if not self.records:
            raise ValueError(f'No captioned latent intersection: {self.stats}')
        self.fingerprint = hashlib.sha256(json.dumps(dict(csv_sha256=file_digest(self.csv),
            root=str(self.root), records=self.records), ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def __len__(self):
        return len(self.records)

    def open_sample(self, index):
        record = self.records[index]
        return record, self._open_record(record)

    def _open_record(self, record):
        path = self.root / record['latent']
        if not path.resolve().is_relative_to(self.root):
            raise ValueError(f'Latent path escapes dataset root: {path}')
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (record['size'], record['mtime_ns']):
            raise ValueError(f'Latent changed after indexing: {path}')
        latent = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
        if (not isinstance(latent, torch.Tensor) or not latent.is_floating_point() or latent.ndim != 4
                or latent.shape[0] != 16 or tuple(latent.shape[2:]) != self.spatial_shape):
            raise ValueError(f'{path}: expected normalized floating [16,T,{self.spatial_shape}], got {getattr(latent, "shape", None)}')
        if latent.shape[1] < self.min_frames:
            raise ValueError(f'{path}: fewer than {self.min_frames} latent frames')
        return latent

    def target(self, record, start, frames=18):
        """GT at absolute latent time after N+18*K; do not pad missing future."""
        if start < 0 or frames <= 0:
            raise ValueError('Invalid GT target range')
        latent = self._open_record(record)
        if start + frames > latent.shape[1]:
            return None
        result = latent[:, start:start + frames].permute(1, 0, 2, 3).contiguous().clone()
        if not torch.isfinite(result).all():
            raise ValueError('Non-finite GT target')
        return result.unsqueeze(0)

    @staticmethod
    def prefix(latent, frames):
        if frames <= 0 or frames > latent.shape[1]:
            raise ValueError('Invalid clean prefix length')
        result = latent[:, :frames].permute(1, 0, 2, 3).contiguous().clone()
        if not torch.isfinite(result).all():
            raise ValueError('Non-finite clean prefix')
        return result.unsqueeze(0)


class ShardedCursor:
    """No prefetch/global RNG consumption; checkpoint positions refer to consumed items."""
    def __init__(self, size, seed, rank=0, world_size=1):
        if size < world_size or not 0 <= rank < world_size:
            raise ValueError('Need at least one sample per rank')
        self.size, self.seed, self.rank, self.world_size = size, seed, rank, world_size
        self.epoch, self.offset = 0, 0
        self._order = None

    def next(self):
        count = self.size // self.world_size
        if self.offset == count:
            self.epoch += 1
            self.offset = 0
            self._order = None
        if self._order is None:
            rng = torch.Generator().manual_seed(self.seed + self.epoch)
            self._order = torch.randperm(self.size, generator=rng).tolist()[self.rank:count * self.world_size:self.world_size]
        index = self._order[self.offset]
        self.offset += 1
        return index

    def state_dict(self):
        return dict(size=self.size, seed=self.seed, rank=self.rank, world_size=self.world_size,
                    epoch=self.epoch, offset=self.offset)

    def load_state_dict(self, state):
        for key in ('size', 'seed', 'rank', 'world_size'):
            if state[key] != getattr(self, key):
                raise ValueError(f'Data cursor mismatch: {key}')
        if state['epoch'] < 0 or not 0 <= state['offset'] <= self.size // self.world_size:
            raise ValueError('Invalid cursor position')
        self.epoch, self.offset, self._order = state['epoch'], state['offset'], None


def iteration_roles(remaining, accumulation, generator_update):
    """Never enter another B sequence to fill accumulation; singleton tail is C-only."""
    if remaining < 1 or accumulation < 1:
        raise ValueError('Empty iteration')
    roles = []
    for _ in range(accumulation):
        if not remaining:
            break
        if generator_update and remaining >= 2:
            roles.append('G')
            remaining -= 1
        roles.append('C')
        remaining -= 1
    return roles
