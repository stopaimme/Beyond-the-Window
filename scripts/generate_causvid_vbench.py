"""Native CausVid AR sampling with the same VBench tasks and seeds as memory-enabled."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import os
from pathlib import Path
import random
import sys
import traceback

from omegaconf import OmegaConf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
# Share bookkeeping, reference validation and encoding without importing project model packages.
_spec = importlib.util.spec_from_file_location('causvid_vbench_shared', ROOT / 'scripts/generate_longlive_vbench.py')
SHARED = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SHARED)
BOOK = SHARED.BOOK


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--causvid_dir', type=Path, default=ROOT.parent / 'CausVid')
    parser.add_argument('--assets_root', type=Path, default=ROOT, help='Directory containing wan_models/; reuse shared Wan base assets without copying')
    parser.add_argument('--config_path', type=Path, help='Default: CausVid/configs/wan_causal_dmd.yaml')
    parser.add_argument('--checkpoint_path', type=Path, help='Default: CausVid/autoregressive_checkpoint/model.pt; NOT an ODE checkpoint')
    parser.add_argument('--prompts_dir', type=Path, default=ROOT.parent / 'VBench/prompts')
    parser.add_argument('--prompt_mode', choices=('raw', 'extended'), default='extended')
    parser.add_argument('--extended_prompt_path', type=Path)
    parser.add_argument('--original_prompt_path', type=Path)
    parser.add_argument('--reference_manifest', type=Path)
    parser.add_argument('--output_folder', required=True)
    parser.add_argument('--num_gpus', type=int, default=8)
    parser.add_argument('--num_output_frames', type=int, default=21, help='This entry matches the native 21-latent / 81-pixel-frame sampler')
    parser.add_argument('--fps', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--flickering_samples', type=int, choices=(5, 25), default=25)
    parser.add_argument('--dimensions', nargs='+', choices=sorted(BOOK.DIMENSION_SUITES))
    parser.add_argument('--max_videos', type=int, help='Smoke run; reference is checked BEFORE truncation')
    ema = parser.add_mutually_exclusive_group()
    ema.add_argument('--use_ema', action='store_true', dest='use_ema')
    ema.add_argument('--no_ema', action='store_false', dest='use_ema')
    parser.set_defaults(use_ema=False)
    parser.add_argument('--no_mmap_checkpoint', action='store_true')
    parser.add_argument('--dry_run', action='store_true', help='No model imports, weight reads, downloads or output writes')
    return parser.parse_args(argv)


def prepare_plan(args):
    repo = args.causvid_dir.resolve(strict=True)
    args.causvid_dir = repo
    args.assets_root = args.assets_root.resolve(strict=True)
    args.output_folder = str(Path(args.output_folder).resolve())
    args.checkpoint_path = (args.checkpoint_path or repo / 'autoregressive_checkpoint/model.pt').resolve()
    path = args.config_path.resolve(strict=True) if args.config_path else repo / 'configs/wan_causal_dmd.yaml'
    loaded = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    keys = ('model_name', 'generator_name', 'denoising_step_list', 'warp_denoising_step', 'num_frame_per_block')
    config = {key: loaded[key] for key in keys if key in loaded}
    if config.get('model_name') != 'wan' or config.get('generator_name') != 'causal_wan':
        raise ValueError('Use the native CausVid Wan AR config, not an memory-enabled/bidirectional config')
    if loaded.get('adapter') or loaded.get('memory_kwargs', {}).get('enabled', False):
        raise ValueError('CausVid AR uses a full generator checkpoint, not LoRA or learned memory')
    if args.use_ema:
        raise ValueError('Native CausVid AR loads generator, not generator_ema; use --no_ema')
    if args.num_output_frames != 21 or args.fps != 16:
        raise ValueError('This native CausVid VBench entry requires 21 latent frames and 16 FPS')
    if args.num_gpus <= 0 or not 0 <= args.seed < 2**32:
        raise ValueError('Require positive num_gpus and seed in [0, 2**32)')
    if args.max_videos is not None and args.max_videos <= 0:
        raise ValueError('max_videos must be positive')
    if config.get('num_frame_per_block') != 3:
        raise ValueError('The released CausVid AR sampler uses 3 latent frames per block')
    steps = config.get('denoising_step_list', [])
    if (len(steps) < 2 or steps[-1] != 0 or any(not isinstance(t, int) or not 0 <= t <= 1000 for t in steps)
            or any(a <= b for a, b in zip(steps, steps[1:]))):
        raise ValueError('CausVid requires descending denoising steps ending in 0')
    if not isinstance(config.get('warp_denoising_step'), bool):
        raise ValueError('Set warp_denoising_step explicitly in the CausVid config')
    tasks = BOOK.plan_tasks(args.prompts_dir, args.seed, args.dimensions, flickering_samples=args.flickering_samples)
    prompts = dict(mode='raw')
    if args.prompt_mode == 'extended':
        extended = args.extended_prompt_path or ROOT.parent / 'Self-Forcing/prompts/vbench/all_dimension_extended.txt'
        original = args.original_prompt_path or extended.with_name('all_dimension.txt')
        tasks, prompts = BOOK.attach_extended_prompts(tasks, original, extended, args.prompts_dir / 'all_dimension.txt')
    elif args.original_prompt_path is not None or args.extended_prompt_path is not None:
        raise ValueError('Prompt mapping files require prompt_mode=extended')
    files = [args.checkpoint_path] + SHARED.asset_files(args.assets_root)
    resources = [BOOK.artifact_identity(p) if p.is_file() else dict(path=str(p), missing=True) for p in files]
    missing = [entry['path'] for entry in resources if entry.get('missing')]
    if missing and not args.dry_run:
        raise FileNotFoundError('Missing CausVid resources (no automatic downloads):\n' + '\n'.join(missing))
    sources = sorted((repo / 'causvid').rglob('*.py')) + [repo / 'minimal_inference/autoregressive_inference.py']
    manifest = dict(schema=1, benchmark='VBench-1', backend='official_causvid_ar', causvid_dir=str(repo),
        assets_root=str(args.assets_root), model_config=config, resources=resources, checkpoint_key='generator', use_ema=False,
        base_seed=args.seed, prompts=prompts, num_output_frames=21, pixel_frames=81, width=832, height=480,
        fps=16, dtype='bfloat16', codec='libx264', quality=8, decoder='causvid_full_vae',
        flickering_samples=args.flickering_samples, dimensions=sorted(args.dimensions or BOOK.DIMENSION_SUITES),
        source_hashes={str(p.relative_to(repo)): BOOK.file_digest(p) for p in sources},
        controller_sha256=BOOK.file_digest(Path(__file__)),
        shared_runner_sha256=BOOK.file_digest(ROOT / 'scripts/generate_longlive_vbench.py'),
        bookkeeping_sha256=BOOK.file_digest(ROOT / 'utils/vbench_generation.py'),
        smoke_test=args.max_videos is not None, tasks=tasks)
    if args.reference_manifest:
        manifest['reference_alignment'] = SHARED.verify_reference(manifest, args.reference_manifest)
    if args.max_videos is not None:
        manifest['tasks'] = tasks[:args.max_videos]
    manifest['task_plan_sha256'] = BOOK.json_digest(manifest['tasks'])
    return config, manifest, missing


def activate_repository(repo, assets_root):
    repo = Path(repo).resolve()
    if 'causvid' in sys.modules:
        SHARED.check_origin('causvid', repo)
    SHARED.activate_repository(repo)
    os.chdir(assets_root)


def verify_origins(repo):
    for name in ('causvid', 'causvid.models.wan.causal_inference', 'causvid.models.wan.wan_wrapper',
                 'causvid.models.wan.causal_model', 'causvid.models.wan.wan_base.modules.vae'):
        SHARED.check_origin(name, Path(repo).resolve())
        print(f'[Source] {name}: {sys.modules[name].__file__}', flush=True)


def load_checkpoint(pipeline, path, mmap=True):
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=mmap)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get('generator'), dict):
        raise ValueError('CausVid AR checkpoint must contain generator; no EMA/model fallback')
    pipeline.generator.load_state_dict(checkpoint['generator'], strict=True)


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def generate_one(pipeline, task, args, device, run_id):
    import torch
    output = Path(args.output_folder)
    temporary = output / '_metadata/partial' / f'{task["id"]}.mp4'
    set_seed(task['seed'])
    try:
        noise = torch.randn(1, 21, 16, 60, 104, device=device, dtype=torch.bfloat16)
        video = pipeline.inference(noise=noise, text_prompts=[task.get('generation_prompt', task['prompt'])],
                                   start_latents=None, return_latents=False)
        SHARED.write_video(video, temporary, 81, 16)
        BOOK.validate_video(temporary, 81, 16)
        BOOK.publish_video(output, task, run_id, temporary, 81, 16)
    finally:
        temporary.unlink(missing_ok=True)
        pipeline.kv_cache1 = None
        pipeline.kv_cache2 = None
        pipeline.crossattn_cache = None
        pipeline.vae.model.clear_cache()


def worker(rank, tasks, config, args, run_id, events):
    log_path = Path(args.output_folder) / '_metadata' / f'worker-{rank}.log'
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_tokens[rank]
                activate_repository(args.causvid_dir, args.assets_root)
                import torch
                import cv2
                torch.set_num_threads(1)
                cv2.setNumThreads(1)
                torch.cuda.set_device(0)
                torch.set_grad_enabled(False)
                from causvid.models.wan.causal_inference import InferencePipeline
                verify_origins(args.causvid_dir)
                set_seed(args.seed)
                device = torch.device('cuda:0')
                print(f'[Init] GPU={args.gpu_tokens[rank]}; torch={torch.__version__}; CausVid AR', flush=True)
                pipeline = InferencePipeline(OmegaConf.create(config), device=device)
                pipeline.eval().to(device=device, dtype=torch.bfloat16)
                load_checkpoint(pipeline, args.checkpoint_path, mmap=not args.no_mmap_checkpoint)
                events.put(('ready', rank, len(tasks)))
                for task in tasks:
                    print(f'[Sample] id={task["id"]} seed={task["seed"]}', flush=True)
                    generate_one(pipeline, task, args, device, run_id)
                    events.put(('done', rank, task['id']))
            except BaseException:
                traceback.print_exc()
                raise
    except BaseException as exc:
        events.put(('error', rank, f'{type(exc).__name__}: {exc}; see {log_path}'))
        raise


def main(argv=None):
    args = parse_args(argv)
    config, manifest, missing = prepare_plan(args)
    tasks = manifest['tasks']
    print(f'CausVid AR: {len(tasks)} videos, {len({t["prompt"] for t in tasks})} prompts; mode={args.prompt_mode}')
    print('81 frames, 16 FPS, 832x480; native CausVid schedule and generator weights (no EMA/LoRA)')
    print('Per GPU:', [len(s) for s in BOOK.partition_tasks(tasks, args.num_gpus)])
    print('Task plan SHA256:', manifest['task_plan_sha256'])
    if 'reference_alignment' in manifest:
        print(f'Reference alignment OK: {manifest["reference_alignment"]["matched_tasks"]} tasks; '
              'all prompts, sample indices, filenames and per-video seeds match')
    if missing:
        print('MISSING resources:\n' + '\n'.join(missing))
    if args.dry_run:
        print('DRY RUN: no model import, weight read, download or output write')
        return
    if int(os.getenv('WORLD_SIZE', '1')) > 1:
        raise ValueError('Run with python/bash, not torchrun; this entry starts its own workers')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.num_gpus:
        raise RuntimeError(f'Requested {args.num_gpus} GPUs; visible={torch.cuda.device_count()}')
    visible = os.getenv('CUDA_VISIBLE_DEVICES')
    tokens = visible.split(',') if visible is not None else [str(i) for i in range(torch.cuda.device_count())]
    args.gpu_tokens = [token.strip() for token in tokens[:args.num_gpus]]
    if len(args.gpu_tokens) != args.num_gpus or any(not t or t == '-1' for t in args.gpu_tokens):
        raise ValueError('Invalid GPU visibility mapping')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    manifest.update(torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                    gpu_types=sorted({torch.cuda.get_device_name(i) for i in range(args.num_gpus)}))
    sys.path.insert(0, str(ROOT))
    from inference.stream_long.inference_vbench import run_workers
    with BOOK.run_lock(args.output_folder):
        run_id = BOOK.prepare_run(args.output_folder, manifest)
        pending = [t for t in tqdm(tasks, desc='Verify resume', unit='video') if not BOOK.completed_task(args.output_folder, t, run_id)]
        if pending:
            run_workers(BOOK.partition_tasks(pending, args.num_gpus), config, args, run_id,
                        len(tasks), len(tasks) - len(pending), target=worker)
    print(f'Finished {len(tasks)} videos: {args.output_folder}/videos. No scoring or content filtering was run.')


if __name__ == '__main__':
    main()
