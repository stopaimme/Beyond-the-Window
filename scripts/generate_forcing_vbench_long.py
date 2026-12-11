"""VBench-long with native SF/CF sliding windows or official (Causal-Forcing / Rolling Forcing) rolling inference."""

import argparse
import ast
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
_spec = importlib.util.spec_from_file_location('forcing_long_shared', ROOT / 'scripts/generate_longlive_vbench.py')
SHARED = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SHARED)
BOOK = SHARED.BOOK
ROLLING_METHOD = 'causal-forcing-rolling'
ROLLING_FORCING_METHOD = 'rolling-forcing'
# Official rolling methods -> their exact released warped denoising schedules (window = steps x 3 latents).
ROLLING_METHODS = {
    ROLLING_METHOD: [1000, 750, 500, 250],
    ROLLING_FORCING_METHOD: [1000, 800, 600, 400, 200],
}
ROLLING_BACKENDS = {
    ROLLING_METHOD: 'causal_forcing_official_rolling',
    ROLLING_FORCING_METHOD: 'rolling_forcing_official',
}
METHODS = {
    'self-forcing': ('Self-Forcing', 'self_forcing_dmd.yaml', 'checkpoints/self_forcing_dmd.pt', True),
    'causal-forcing': ('Causal-Forcing', 'causal_forcing_dmd_chunkwise.yaml', 'checkpoints/causal-forcing/chunkwise/causal_forcing.pt', False),
    ROLLING_METHOD: ('Causal-Forcing/long_video', 'rolling_forcing_dmd.yaml', 'checkpoints/causal-forcing/chunkwise/longvideo.pt', True),
    ROLLING_FORCING_METHOD: ('RollingForcing', 'rolling_forcing_dmd.yaml', '../RollingForcing/checkpoints/rolling_forcing_dmd.pt', True),
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=sorted(METHODS))
    parser.add_argument('--repo_dir', type=Path)
    parser.add_argument('--assets_root', type=Path, default=ROOT)
    parser.add_argument('--checkpoint_path', type=Path)
    parser.add_argument('--config_path', type=Path)
    parser.add_argument('--output_folder', required=True)
    parser.add_argument('--prompts_dir', type=Path, default=ROOT.parent / 'VBench/prompts')
    parser.add_argument('--prompt_mode', choices=('raw', 'extended'), default='extended')
    parser.add_argument('--extended_prompt_path', type=Path)
    parser.add_argument('--original_prompt_path', type=Path)
    parser.add_argument('--reference_manifest', type=Path)
    parser.add_argument('--num_gpus', type=int, default=8)
    parser.add_argument('--num_output_frames', type=int, default=240, help='Latent frames: 240 -> 957 pixel frames')
    parser.add_argument('--fps', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--local_attn_size', type=int, default=21, help='Finite native sliding window, INCLUDING current block')
    parser.add_argument('--flickering_samples', type=int, choices=(5,), default=5)
    parser.add_argument('--decode_chunk_size', type=int, default=21)
    parser.add_argument('--max_videos', type=int, help='Smoke run only; reference verified before truncation')
    parser.add_argument('--low_memory', choices=('on', 'off', 'auto'), default=None,
                        help='Native SF/CF default: on. Official rolling: off only (full official VAE decode).')
    parser.add_argument('--no_mmap_checkpoint', action='store_true')
    ema = parser.add_mutually_exclusive_group()
    ema.add_argument('--use_ema', dest='use_ema', action='store_true')
    ema.add_argument('--no_ema', dest='use_ema', action='store_false')
    parser.set_defaults(use_ema=None)
    parser.add_argument('--dry_run', action='store_true')
    return parser.parse_args(argv)


def prepare_plan(args):
    dirname, cfgname, checkpoint, ema = METHODS[args.method]
    args.repo_dir = (args.repo_dir or ROOT.parent / dirname).resolve(strict=True)
    args.assets_root = args.assets_root.resolve(strict=True)
    args.checkpoint_path = (args.checkpoint_path or ROOT / checkpoint).resolve()
    args.output_folder = str(Path(args.output_folder).resolve())
    config_path = args.config_path.resolve(strict=True) if args.config_path else args.repo_dir / 'configs' / cfgname
    merged = OmegaConf.merge(OmegaConf.load(args.repo_dir / 'configs/default_config.yaml'), OmegaConf.load(config_path))
    loaded = OmegaConf.to_container(merged, resolve=True)
    if loaded.get('adapter') or loaded.get('memory_kwargs', {}).get('enabled', False):
        raise ValueError('Use the native full-checkpoint baseline, not LoRA/learned memory')
    keys = ('model_kwargs', 'denoising_step_list', 'denoising_step_list_first_chunk', 'warp_denoising_step',
            'num_frame_per_block', 'independent_first_frame', 'context_noise')
    config = {key: loaded[key] for key in keys if key in loaded}
    block = config.get('num_frame_per_block')
    if block != 3 or config.get('independent_first_frame', False):
        raise ValueError('This comparison uses chunkwise 3-latent-frame checkpoints')
    if not 0 < args.num_output_frames <= 1024 or args.num_output_frames % block:
        raise ValueError('num_output_frames must be a positive multiple of 3 within the native RoPE limit 1024')
    if not block <= args.local_attn_size <= 1024 or args.local_attn_size % block:
        raise ValueError('Use a finite block-aligned local_attn_size (default 21); -1 has only a 21-frame cache')
    if min(args.num_gpus, args.fps, args.decode_chunk_size) <= 0 or not 0 <= args.seed < 2**32:
        raise ValueError('Invalid GPU/FPS/decode chunk/seed settings')
    if args.max_videos is not None and args.max_videos <= 0:
        raise ValueError('max_videos must be positive')
    steps = config.get('denoising_step_list', [])
    if not steps or any(not isinstance(t, int) or not 0 < t <= 1000 for t in steps):
        raise ValueError('Expected a positive native denoising_step_list')
    model = config.setdefault('model_kwargs', {})
    if set(model) - {'model_name', 'timestep_shift', 'local_attn_size', 'sink_size'}:
        raise ValueError('Unsupported model_kwargs for the native SF/CF baseline')
    if model.get('model_name', 'Wan2.1-T2V-1.3B') != 'Wan2.1-T2V-1.3B':
        raise ValueError('This entry supports Wan2.1-T2V-1.3B only')
    rolling = args.method in ROLLING_METHODS
    args.low_memory = args.low_memory or ('off' if rolling else 'on')
    if rolling:
        if args.local_attn_size != 21:
            raise ValueError('Official rolling attention hard-codes a 21-frame budget; do not override it')
        if (model.get('local_attn_size', -1) != -1 or model.get('sink_size', 0) != 0
                or model.get('timestep_shift') != 5.0):
            raise ValueError('Keep official rolling model_kwargs unchanged; its 3-frame anchor is internal')
        if steps != ROLLING_METHODS[args.method] or not config.get('warp_denoising_step') or config.get('context_noise') != 0:
            raise ValueError(f'Official {args.method} inference requires its released warped schedule '
                             f'{ROLLING_METHODS[args.method]} and clean context')
        if args.num_output_frames < block * len(steps):
            raise ValueError(f'Official rolling needs at least one full {block * len(steps)}-latent rolling window')
        if args.low_memory != 'off':
            raise ValueError('Official rolling uses full GPU models and full VAE decode; use --low_memory off')
        if args.decode_chunk_size != 21:
            raise ValueError('decode_chunk_size does not apply to official rolling full VAE decode')
    else:
        model.update(local_attn_size=args.local_attn_size, sink_size=0)
    args.use_ema = ema if args.use_ema is None else args.use_ema
    pipeline_path = args.repo_dir / ('pipeline/rolling_forcing_inference.py' if rolling else 'pipeline/causal_inference.py')
    tree = ast.parse(pipeline_path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CausalInferencePipeline')
    inference_name = 'inference_rolling_forcing' if rolling else 'inference'
    infer = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == inference_name), None)
    if infer is None:
        raise ValueError(f'{pipeline_path} must implement {inference_name}')
    if not rolling and 'return_latents_only' not in [a.arg for a in infer.args.args]:
        raise ValueError(f'{pipeline_path} needs the optional return_latents_only interface for bounded-memory decoding')
    tasks = BOOK.plan_tasks(args.prompts_dir, args.seed, flickering_samples=5)
    prompts = dict(mode='raw')
    if args.prompt_mode == 'extended':
        extended = args.extended_prompt_path or ROOT.parent / 'Self-Forcing/prompts/vbench/all_dimension_extended.txt'
        original = args.original_prompt_path or extended.with_name('all_dimension.txt')
        tasks, prompts = BOOK.attach_extended_prompts(tasks, original, extended, args.prompts_dir / 'all_dimension.txt')
    elif args.extended_prompt_path is not None or args.original_prompt_path is not None:
        raise ValueError('Prompt mappings require prompt_mode=extended')
    files = [args.checkpoint_path] + SHARED.asset_files(args.assets_root)
    resources = [BOOK.artifact_identity(p) if p.is_file() else dict(path=str(p), missing=True) for p in files]
    missing = [entry['path'] for entry in resources if entry.get('missing')]
    if missing and not args.dry_run:
        raise FileNotFoundError('Missing baseline resources; no automatic downloads:\n' + '\n'.join(missing))
    sources = [args.repo_dir / 'inference.py']
    for directory in ('pipeline', 'utils', 'wan', 'demo_utils'):
        sources.extend(sorted((args.repo_dir / directory).rglob('*.py')))
    manifest = dict(schema=1, benchmark='VBench-1', backend=args.method.replace('-', '_') + '_sliding_window_extrapolation',
        repo_dir=str(args.repo_dir), assets_root=str(args.assets_root), model_config=config, resources=resources,
        checkpoint_key='generator_ema' if args.use_ema else 'generator', use_ema=args.use_ema,
        base_seed=args.seed, prompts=prompts, num_output_frames=args.num_output_frames,
        pixel_frames=4 * args.num_output_frames - 3, width=832, height=480, fps=args.fps, dtype='bfloat16',
        codec='libx264', quality=8, decoder='native_cached_vae', decode_chunk_size=args.decode_chunk_size,
        low_memory=args.low_memory, flickering_samples=5, dimensions=sorted(BOOK.DIMENSION_SUITES),
        extrapolation=dict(local_attn_size=args.local_attn_size, sink_size=0, position='native_absolute_rope', rolling_forcing=False),
        source_hashes={str(p.relative_to(args.repo_dir)): BOOK.file_digest(p) for p in sources},
        controller_sha256=BOOK.file_digest(Path(__file__)),
        shared_runner_sha256=BOOK.file_digest(ROOT / 'scripts/generate_longlive_vbench.py'),
        bookkeeping_sha256=BOOK.file_digest(ROOT / 'utils/vbench_generation.py'), smoke_test=args.max_videos is not None, tasks=tasks)
    if rolling:
        manifest.update(backend=ROLLING_BACKENDS[args.method], decoder='official_full_vae', decode_chunk_size=None,
            pipeline_entry='pipeline.rolling_forcing_inference.CausalInferencePipeline.inference_rolling_forcing',
            extrapolation=dict(local_attn_size=21, sink_size=3, kv_cache_frames=24,
                position='native_absolute_rope_with_repositioned_anchor', rolling_forcing=True,
                rolling_window_blocks=len(steps), rolling_window_frames=block * len(steps)))
    if args.reference_manifest:
        manifest['reference_alignment'] = SHARED.verify_reference(manifest, args.reference_manifest)
    if args.max_videos is not None:
        manifest['tasks'] = tasks[:args.max_videos]
    manifest['task_plan_sha256'] = BOOK.json_digest(manifest['tasks'])
    return config, manifest, missing


def activate_repository(repo, assets_root):
    SHARED.activate_repository(repo)
    os.chdir(assets_root)


def pipeline_module(method):
    return 'pipeline.rolling_forcing_inference' if method in ROLLING_METHODS else 'pipeline.causal_inference'


def verify_origins(repo, method='causal-forcing'):
    names = [pipeline_module(method), 'utils.wan_wrapper', 'wan.modules.causal_model', 'wan.modules.vae']
    if method not in ROLLING_METHODS:
        names.append('demo_utils.memory')
    for name in names:
        SHARED.check_origin(name, Path(repo).resolve())
        print(f'[Source] {name}: {sys.modules[name].__file__}', flush=True)


def load_checkpoint(pipeline, path, use_ema, mmap=True):
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=mmap)
    key = 'generator_ema' if use_ema else 'generator'
    if not isinstance(checkpoint, dict) or key not in checkpoint:
        raise ValueError(f'Checkpoint has no {key}; no fallback to other weights')
    state = {k.replace('_fsdp_wrapped_module.', ''): v for k, v in checkpoint[key].items()}
    pipeline.generator.load_state_dict(state, strict=True)


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def decode_and_write(pipeline, latents, path, chunk_size, fps):
    import imageio.v2 as imageio
    import torch
    if latents.ndim != 5 or latents.shape[0] != 1 or tuple(latents.shape[2:]) != (16, 60, 104):
        raise ValueError('Expected [1,T,16,60,104] latents')
    expected = 4 * latents.shape[1] - 3
    frames = 0
    pipeline.vae.model.clear_cache()
    try:
        with imageio.get_writer(str(path), fps=fps, codec='libx264', quality=8, macro_block_size=None) as writer:
            for start in range(0, latents.shape[1], chunk_size):
                decoded = pipeline.vae.decode_to_pixel(latents[:, start:start + chunk_size], use_cache=True)
                length = min(chunk_size, latents.shape[1] - start)
                expected_chunk = 4 * length - (3 if start == 0 else 0)
                if tuple(decoded.shape) != (1, expected_chunk, 3, 480, 832) or not torch.isfinite(decoded).all():
                    raise RuntimeError('Native cached VAE returned invalid frames')
                pixels = decoded.float().clamp(-1, 1).mul_(.5).add_(.5).mul_(255).to(torch.uint8).cpu()
                for frame in pixels[0]:
                    writer.append_data(frame.permute(1, 2, 0).contiguous().numpy())
                frames += expected_chunk
                del decoded, pixels
        if frames != expected:
            raise RuntimeError(f'VAE frame count {frames} != {expected}')
        return frames
    finally:
        pipeline.vae.model.clear_cache()


def write_official_video(video, path, expected_frames, fps):
    import imageio.v2 as imageio
    import torch
    if tuple(video.shape) != (1, expected_frames, 3, 480, 832):
        raise RuntimeError(f'Incomplete official rolling decode: {tuple(video.shape)}')
    with imageio.get_writer(str(path), fps=fps, codec='libx264', quality=8, macro_block_size=None) as writer:
        for frame in video[0]:
            if not torch.isfinite(frame).all():
                raise RuntimeError('Official rolling VAE returned non-finite pixels')
            pixels = frame.float().clamp(0, 1).mul(255).to(torch.uint8).cpu()
            writer.append_data(pixels.permute(1, 2, 0).contiguous().numpy())
    return expected_frames


def release_cache(pipeline, rolling):
    if rolling:
        pipeline.kv_cache_clean = None
    else:
        pipeline.kv_cache1 = None
    pipeline.crossattn_cache = None


def generate_one(pipeline, task, args, device, low_memory, run_id):
    import torch
    output = Path(args.output_folder)
    temporary = output / '_metadata/partial' / f'{task["id"]}.mp4'
    rolling = args.method in ROLLING_METHODS
    set_seed(task['seed'])
    try:
        if rolling:
            release_cache(pipeline, rolling=True)
            pipeline.vae.model.clear_cache()
        noise = torch.randn(1, args.num_output_frames, 16, 60, 104, device=device, dtype=torch.bfloat16)
        if rolling:
            video = pipeline.inference_rolling_forcing(noise=noise,
                text_prompts=[task.get('generation_prompt', task['prompt'])],
                initial_latent=None, return_latents=False)
            del noise
            release_cache(pipeline, rolling=True)
            frames = write_official_video(video, temporary, 4 * args.num_output_frames - 3, args.fps)
            del video
        else:
            latents = pipeline.inference(noise=noise, text_prompts=[task.get('generation_prompt', task['prompt'])],
                initial_latent=None, return_latents_only=True, low_memory=low_memory)
            if tuple(latents.shape) != tuple(noise.shape):
                raise RuntimeError(f'Incomplete rollout: expected {tuple(noise.shape)}, got {tuple(latents.shape)}')
            del noise
            release_cache(pipeline, rolling=False)
            frames = decode_and_write(pipeline, latents, temporary, args.decode_chunk_size, args.fps)
        BOOK.validate_video(temporary, frames, args.fps)
        BOOK.publish_video(output, task, run_id, temporary, frames, args.fps)
    finally:
        temporary.unlink(missing_ok=True)
        release_cache(pipeline, rolling)
        pipeline.vae.model.clear_cache()


def worker(rank, tasks, config, args, run_id, events):
    log_path = Path(args.output_folder) / '_metadata' / f'worker-{rank}.log'
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_tokens[rank]
                activate_repository(args.repo_dir, args.assets_root)
                import torch
                import cv2
                torch.set_num_threads(1)
                cv2.setNumThreads(1)
                torch.cuda.set_device(0)
                torch.set_grad_enabled(False)
                native = importlib.import_module(pipeline_module(args.method))
                rolling = args.method in ROLLING_METHODS
                if not rolling:
                    from demo_utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb
                verify_origins(args.repo_dir, args.method)
                device = torch.device('cuda:0')
                print(f'[Init] {args.method}; GPU={args.gpu_tokens[rank]}; torch={torch.__version__}', flush=True)
                set_seed(args.seed)
                low_memory = False
                if not rolling:
                    low_memory = args.low_memory == 'on' or (args.low_memory == 'auto' and get_cuda_free_memory_gb(device) < 40)
                pipeline = native.CausalInferencePipeline(OmegaConf.create(config), device=device)
                load_checkpoint(pipeline, args.checkpoint_path, args.use_ema, mmap=not args.no_mmap_checkpoint)
                pipeline.eval().to(dtype=torch.bfloat16)
                if low_memory:
                    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
                else:
                    pipeline.text_encoder.to(device=device)
                pipeline.generator.to(device=device)
                pipeline.vae.to(device=device)
                events.put(('ready', rank, len(tasks)))
                for task in tasks:
                    print(f'[Sample] id={task["id"]} seed={task["seed"]}', flush=True)
                    generate_one(pipeline, task, args, device, low_memory, run_id)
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
    print(f'{args.method}: {len(tasks)} videos, {len({t["prompt"] for t in tasks})} prompts; 5 samples/prompt; EMA={args.use_ema}')
    if args.method in ROLLING_METHODS:
        window = manifest['extrapolation']['rolling_window_frames']
        print(f'{manifest["pixel_frames"]} frames / {args.fps} FPS; official {args.method} ({args.repo_dir.name}); '
              f'{len(ROLLING_METHODS[args.method])}-step {window}-latent rolling window; 3-frame anchor; full official VAE decode')
        expected = 'chunkwise/longvideo.pt' if args.method == ROLLING_METHOD else 'checkpoints/rolling_forcing_dmd.pt'
        print(f'Checkpoint: {args.checkpoint_path}; key={manifest["checkpoint_key"]}. Expected official {expected}.')
    else:
        print(f'{manifest["pixel_frames"]} frames / {args.fps} FPS; native sliding window={args.local_attn_size}; no sink/memory; NOT Rolling Forcing')
    print('Per GPU:', [len(s) for s in BOOK.partition_tasks(tasks, args.num_gpus)])
    print('Task plan SHA256:', manifest['task_plan_sha256'])
    if args.reference_manifest:
        print(f'Reference alignment OK: {manifest["reference_alignment"]["matched_tasks"]} tasks, including per-video seeds')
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
    args.gpu_tokens = [t.strip() for t in tokens[:args.num_gpus]]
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
    print(f'Finished {len(tasks)} videos: {args.output_folder}/videos. No scoring was run.')


if __name__ == '__main__':
    main()
