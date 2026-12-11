# Modified/integrated for Beyond-the-Window.

import sys
from pathlib import Path
_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT in sys.path:
    sys.path.remove(_PROJECT_ROOT)
sys.path.insert(0, _PROJECT_ROOT)

import argparse
import os
from typing import List
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from tqdm import tqdm
from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from torchvision.io import write_video
from torchvision import transforms
from einops import rearrange
from utils.misc import set_seed
from utils.distributed import barrier
from utils.memory import get_cuda_free_memory_gb, DynamicSwapInstaller
from pipeline.interactive_causal_inference import InteractiveCausalInferencePipeline
from utils.dataset import MultiTextDataset
import json
import glob
import secrets
from utils.vbench_generation import atomic_json


from utils.checkpoint_compat import normalize_memory_checkpoint

def get_video_seed(path, identity):
    if path.is_file():
        record = json.loads(path.read_text(encoding='utf-8'))
        seed = record.get('seed')
        if (record.get('identity') != identity or type(seed) is not int or not 0 <= seed < 2 ** 32):
            raise ValueError(f'Incompatible per-video seed record: {path}; use a new output folder')
        return seed
    path.parent.mkdir(parents=True, exist_ok=True)
    seed = secrets.randbits(32)
    atomic_json(path, dict(seed=seed, identity=identity))
    return seed


def generate_random_seed_samples(pipeline, config, prompts_list, switch_frame_indices, index_str, device):
    output = Path(config.output_folder)
    keys = ('model_name', 'model_kwargs', 'memory_kwargs', 'adapter', 'use_ema',
            'num_frame_per_block', 'denoising_step_list', 'warp_denoising_step',
            'num_output_frames', 'context_noise', 'global_sink', 'allow_memory_recache_init',
            'apr_enabled', 'apr_blend_sink')
    resolved = OmegaConf.to_container(config, resolve=True)
    settings = {key: resolved[key] for key in keys if key in resolved}
    for key in ('generator_ckpt', 'lora_ckpt'):
        settings[key] = str(Path(resolved[key]).resolve()) if resolved.get(key) else None
    settings.update(inference_recache_mode=getattr(pipeline, 'inference_recache_mode', 'full'),
                    disable_memory_recache=getattr(pipeline, 'disable_memory_recache', False))
    for sample_idx in range(int(config.num_samples)):
        target = output / f'{index_str}-{sample_idx}.mp4'
        if target.is_file():
            print(f'Video already exists: {target}, skipping')
            continue
        identity = dict(filename=target.name, prompts=json.loads(json.dumps(prompts_list)),
                        switch_frame_indices=list(switch_frame_indices), fps=16, settings=settings)
        seed_path = output / '_metadata/seeds' / f'{target.stem}.json'
        seed = get_video_seed(seed_path, identity)
        print(f'[VideoSeed] {target.name}: {seed}; record={seed_path}', flush=True)
        temporary = output / f'.{target.stem}.{os.getpid()}.partial.mp4'
        try:
            set_seed(seed)
            noise = torch.randn([1, config.num_output_frames, 16, 60, 104], device=device, dtype=torch.bfloat16)
            video = pipeline.inference(noise=noise, text_prompts_list=prompts_list,
                                       switch_frame_indices=switch_frame_indices, return_latents=False)
            current_video = rearrange(video, 'b t c h w -> b t h w c').cpu() * 255.0
            write_video(str(temporary), current_video[0].to(torch.uint8), fps=16)
            os.replace(temporary, target)
            del noise, video, current_video
        finally:
            temporary.unlink(missing_ok=True)


parser = argparse.ArgumentParser('Interactive causal inference')
parser.add_argument('--config_path', type=str, help='Path to the config file')
parser.add_argument('--checkpoint_path', type=str, default=None, help='Override config generator_ckpt')
parser.add_argument('--lora_ckpt', type=str, default=None, help='Override config lora_ckpt')
parser.add_argument('--data_path', type=str, default=None, help='Override config data_path')
parser.add_argument('--output_folder', type=str, default=None, help='Override config output_folder')
parser.add_argument('--use_ema', action='store_true', help='Override config use_ema')
parser.add_argument('--disable_memory_recache', action='store_true',
                    help='Preserve direct memory across prompt switches; still refresh recent KV. Keep checkpoint memory_recache config unchanged.')
parser.add_argument('--seed', type=int, default=None, help='Override config seed')
parser.add_argument('--random_seed_per_video', action='store_true',
                    help='Draw and record an independent seed for each video; process samples one at a time')
args = parser.parse_args()
config = OmegaConf.load(args.config_path)
if args.checkpoint_path:
    config.generator_ckpt = args.checkpoint_path
if args.lora_ckpt:
    config.lora_ckpt = args.lora_ckpt
if args.data_path:
    config.data_path = args.data_path
if args.output_folder:
    config.output_folder = args.output_folder
if args.use_ema:
    config.use_ema = True
if args.seed is not None:
    config.seed = args.seed
if 'LOCAL_RANK' in os.environ:
    os.environ['NCCL_CROSS_NIC'] = '1'
    os.environ['NCCL_DEBUG'] = os.environ.get('NCCL_DEBUG', 'INFO')
    os.environ['NCCL_TIMEOUT'] = os.environ.get('NCCL_TIMEOUT', '1800')
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    rank = int(os.environ.get('RANK', str(local_rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')
    if not dist.is_initialized():
        dist.init_process_group(backend='nccl', rank=rank, world_size=world_size, timeout=torch.distributed.constants.default_pg_timeout)
    set_seed(config.seed + local_rank)
    print(f'[Rank {rank}] Initialized distributed processing on device {device}')
else:
    local_rank = 0
    rank = 0
    device = torch.device('cuda')
    set_seed(config.seed)
    print(f'Single GPU mode on device {device}')
low_memory = get_cuda_free_memory_gb(device) < 40
torch.set_grad_enabled(False)
pipeline = InteractiveCausalInferencePipeline(config, device=device)
if config.generator_ckpt:
    state_dict = normalize_memory_checkpoint(torch.load(config.generator_ckpt, map_location='cpu'))
    raw_gen_state_dict = state_dict['generator_ema' if config.use_ema else 'generator']
    if getattr(config, 'allow_memory_recache_init', False):
        from utils.stream_cache import prepare_direct_recache_base
        raw_gen_state_dict = dict(raw_gen_state_dict)
        if config.use_ema:
            raw_gen_state_dict.update({k: v for k, v in state_dict.get('generator', {}).items() if 'state_memory' in k})
        raw_gen_state_dict = {k.replace('_fsdp_wrapped_module.', ''): v for k, v in raw_gen_state_dict.items()}
        raw_gen_state_dict = prepare_direct_recache_base(pipeline.generator, raw_gen_state_dict, config)
    if config.use_ema:
        enc = {k: v for k, v in state_dict.get('generator', {}).items() if 'state_memory' in k}
        raw_gen_state_dict = dict(raw_gen_state_dict)
        if not getattr(config, 'allow_memory_recache_init', False):
            raw_gen_state_dict.update(enc)

        def _clean_key(name: str) -> str:
            return name.replace('_fsdp_wrapped_module.', '')
        cleaned_state_dict = {_clean_key(k): v for k, v in raw_gen_state_dict.items()}
        missing, unexpected = pipeline.generator.load_state_dict(cleaned_state_dict, strict=False)
        if local_rank == 0:
            if missing:
                print(f'[Warning] {len(missing)} parameters missing: {missing[:8]} ...')
            if unexpected:
                print(f'[Warning] {len(unexpected)} unexpected params: {unexpected[:8]} ...')
    else:
        missing, unexpected = pipeline.generator.load_state_dict(raw_gen_state_dict, strict=False)
        if local_rank == 0:
            if missing:
                print(f'[Warning] {len(missing)} parameters missing: {missing[:8]} ...')
            if unexpected:
                print(f'[Warning] {len(unexpected)} unexpected params: {unexpected[:8]} ...')
pipeline.is_lora_enabled = False
if getattr(config, 'adapter', None):
    from utils.lora_utils import configure_lora_for_model, restore_lora_memory, set_lora_adapter_state_dict
    if local_rank == 0:
        print(f'LoRA enabled with config: {config.adapter}')
        print('Applying LoRA to generator (inference)...')
    pipeline.generator.model = configure_lora_for_model(pipeline.generator.model, model_name='generator', lora_config=config.adapter, is_main_process=local_rank == 0)
    lora_ckpt_path = getattr(config, 'lora_ckpt', None)
    if lora_ckpt_path:
        if local_rank == 0:
            print(f'Loading LoRA checkpoint from {lora_ckpt_path}')
        lora_checkpoint = normalize_memory_checkpoint(torch.load(lora_ckpt_path, map_location='cpu'))
        if isinstance(lora_checkpoint, dict) and 'generator_lora' in lora_checkpoint:
            set_lora_adapter_state_dict(pipeline.generator.model, lora_checkpoint['generator_lora'])
        else:
            set_lora_adapter_state_dict(pipeline.generator.model, lora_checkpoint)
        if local_rank == 0:
            print('LoRA weights loaded for generator')
        restore_lora_memory(getattr(pipeline.generator.model, 'state_memory', None), lora_checkpoint)
    elif local_rank == 0:
        print('No LoRA checkpoint specified; using base weights with LoRA adapters initialized')
    pipeline.is_lora_enabled = True
from utils.stream_cache import direct_memory_bank
memory_bank = direct_memory_bank(pipeline.generator)
if args.disable_memory_recache and memory_bank is None:
    raise ValueError('--disable_memory_recache requires direct memory')
pipeline.disable_memory_recache = args.disable_memory_recache
if memory_bank is not None and local_rank == 0:
    print(f'[MemoryRecache] checkpoint={memory_bank.memory_recache}; '
          f'inference={memory_bank.memory_recache and not pipeline.disable_memory_recache}; '
          'recent KV refresh remains enabled; use separate output folders for ablations')
print('dtype', pipeline.generator.model.dtype)
pipeline = pipeline.to(dtype=torch.bfloat16)
if low_memory:
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
pipeline.generator.to(device=device)
pipeline.vae.to(device=device)
if isinstance(config.switch_frame_indices, int):
    switch_frame_indices: List[int] = [int(config.switch_frame_indices)]
else:
    switch_frame_indices: List[int] = [int(x) for x in str(config.switch_frame_indices).split(',') if str(x).strip()]
dataset = MultiTextDataset(config.data_path)
num_segments = len(dataset[0]['prompts_list'])
assert len(switch_frame_indices) == num_segments - 1, 'The number of switch_frame_indices should be the number of prompt segments minus 1'
print('Number of segments:', num_segments)
print('Switch frame indices:', switch_frame_indices)
num_prompts_total = len(dataset)
print(f'Number of prompt lines: {num_prompts_total}')
if dist.is_initialized():
    sampler = DistributedSampler(dataset, shuffle=False, drop_last=True)
else:
    sampler = SequentialSampler(dataset)
dataloader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, drop_last=False)
if local_rank == 0:
    os.makedirs(config.output_folder, exist_ok=True)
if dist.is_initialized():
    dist.barrier()
manifest = {}
for i, batch_data in tqdm(enumerate(dataloader), disable=local_rank != 0):
    idx = batch_data['idx'].item()
    prompts_list: List[str] = batch_data['prompts_list']
    index_str = f'{idx:05d}'

    def _unwrap(p):
        while isinstance(p, list) and len(p) == 1:
            p = p[0]
        return p
    manifest[index_str] = [_unwrap(p) for p in prompts_list]
    if args.random_seed_per_video:
        if idx < num_prompts_total:
            generate_random_seed_samples(pipeline, config, prompts_list, switch_frame_indices, index_str, device)
        if config.inference_iter != -1 and i >= config.inference_iter:
            break
        continue
    first_output = os.path.join(config.output_folder, f'{index_str}-0.mp4')
    if idx < num_prompts_total and os.path.exists(first_output):
        print(f'Video already exists: {first_output}, skipping')
        continue
    sampled_noise = torch.randn([config.num_samples, config.num_output_frames, 16, 60, 104], device=device, dtype=torch.bfloat16)
    video = pipeline.inference(noise=sampled_noise, text_prompts_list=prompts_list, switch_frame_indices=switch_frame_indices, return_latents=False)
    current_video = rearrange(video, 'b t c h w -> b t h w c').cpu() * 255.0
    if idx < num_prompts_total:
        for sample_idx in range(config.num_samples):
            output_path = os.path.join(config.output_folder, f'{index_str}-{sample_idx}.mp4')
            write_video(output_path, current_video[sample_idx].to(torch.uint8), fps=16)
    if config.inference_iter != -1 and i >= config.inference_iter:
        break
if dist.is_initialized():
    rank_manifest_path = os.path.join(config.output_folder, f'.manifest_rank{rank}.json')
    with open(rank_manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    dist.barrier()
    if local_rank == 0:
        merged = {}
        manifest_path = os.path.join(config.output_folder, 'manifest.json')
        if os.path.exists(manifest_path):
            with open(manifest_path) as f:
                merged = json.load(f)
        for rfile in sorted(glob.glob(os.path.join(config.output_folder, '.manifest_rank*.json'))):
            with open(rfile) as f:
                merged.update(json.load(f))
            os.remove(rfile)
        with open(manifest_path, 'w', encoding='utf-8') as f:
            json.dump(merged, f, indent=2, ensure_ascii=False)
else:
    manifest_path = os.path.join(config.output_folder, 'manifest.json')
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            existing = json.load(f)
        existing.update(manifest)
        manifest = existing
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
if dist.is_initialized():
    dist.destroy_process_group()
