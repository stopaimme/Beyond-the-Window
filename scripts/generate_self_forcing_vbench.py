"""Official Self-Forcing inference in isolated GPU workers, with VBench naming."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import os
from pathlib import Path
import sys
import traceback

from omegaconf import OmegaConf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
# Do not import this project's canonical `utils` package in spawned workers: upstream
# Self-Forcing has different packages named utils, wan, model and pipeline.
_spec = importlib.util.spec_from_file_location('sf_vbench_bookkeeping', ROOT / 'utils/vbench_generation.py')
BOOK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BOOK)


def prompt_mapping(repo, mode, tasks):
    raw_path = repo / 'prompts/vbench/all_dimension.txt'
    raw = raw_path.read_text(encoding='utf-8-sig').splitlines()
    if not raw or any(not text.strip() for text in raw):
        raise ValueError('Official raw prompts must be nonempty, one per line')
    metadata = dict(mode=mode, original_sha256=BOOK.file_digest(raw_path))
    if mode == 'extended':
        extended_path = repo / 'prompts/vbench/all_dimension_extended.txt'
        extended = extended_path.read_text(encoding='utf-8-sig').splitlines()
        if len(extended) != len(raw) or any(not text.strip() for text in extended):
            raise ValueError('Original and extended prompts must have matching nonempty lines')
        metadata['extended_sha256'] = BOOK.file_digest(extended_path)
    else:
        extended = raw
    mapping, conflicts = {}, set()
    for original, enriched in zip(raw, extended):
        original, enriched = original.strip(), enriched.strip()
        if original in mapping and mapping[original] != enriched:
            conflicts.add(original)
        mapping.setdefault(original, enriched)
    missing = {task['prompt'] for task in tasks} - mapping.keys()
    if missing:
        raise ValueError(f'{len(missing)} VBench prompts have no Self-Forcing mapping')
    metadata.update(duplicate_policy='first_original_occurrence', conflicting_duplicates=len(conflicts))
    return [dict(task, generation_prompt=mapping[task['prompt']]) for task in tasks], metadata


def asset_files(assets_root):
    base = assets_root / 'wan_models/Wan2.1-T2V-1.3B'
    required = [base / 'config.json', base / 'models_t5_umt5-xxl-enc-bf16.pth', base / 'Wan2.1_VAE.pth',
                base / 'google/umt5-xxl/tokenizer_config.json', base / 'google/umt5-xxl/special_tokens_map.json',
                base / 'google/umt5-xxl/spiece.model']
    index = base / 'diffusion_pytorch_model.safetensors.index.json'
    if index.is_file():
        import json
        required.append(index)
        required.extend(base / name for name in sorted(set(json.loads(index.read_text())['weight_map'].values())))
    else:
        required.append(base / 'diffusion_pytorch_model.safetensors')
    return required


def resource_identity(path):
    return BOOK.artifact_identity(path) if path.is_file() else dict(path=str(path), missing=True)


def prepare_plan(args):
    repo = args.self_forcing_dir.resolve(strict=True)
    args.self_forcing_dir = repo
    args.assets_root = args.assets_root.resolve(strict=True)
    args.output_folder = str(Path(args.output_folder).resolve())
    args.checkpoint_path = args.checkpoint_path.resolve()
    config_path = args.config_path.resolve() if args.config_path else repo / 'configs/self_forcing_dmd.yaml'
    merged = OmegaConf.merge(OmegaConf.load(repo / 'configs/default_config.yaml'), OmegaConf.load(config_path))
    keys = ('model_kwargs', 'denoising_step_list', 'warp_denoising_step', 'num_frame_per_block',
            'independent_first_frame', 'context_noise')
    plain = OmegaConf.to_container(merged, resolve=True)
    config = {key: plain[key] for key in keys if key in plain}
    if not config.get('denoising_step_list') or config.get('independent_first_frame', False):
        raise ValueError('This control uses the chunk-wise, few-step T2V Self-Forcing model')
    if args.num_gpus <= 0 or not 0 <= args.seed < 2 ** 32:
        raise ValueError('Require positive num_gpus and a seed in [0, 2**32)')
    if int(config['num_frame_per_block']) <= 0 or 21 % int(config['num_frame_per_block']):
        raise ValueError('The 21 latent frames must form complete chunks')
    tasks = BOOK.plan_tasks(args.prompts_dir, args.seed, max_videos=args.max_videos)
    tasks, prompts = prompt_mapping(repo, args.prompt_mode, tasks)
    sources = [repo / 'inference.py']
    for directory in ('pipeline', 'utils', 'wan', 'demo_utils'):
        sources.extend(sorted((repo / directory).rglob('*.py')))
    resources = [args.checkpoint_path] + asset_files(args.assets_root)
    identities = [resource_identity(p) for p in resources]
    missing = [r['path'] for r in identities if r.get('missing')]
    if missing and not args.dry_run:
        raise FileNotFoundError('Missing Self-Forcing resources (no downloads are started):\n' + '\n'.join(missing))
    manifest = dict(schema=1, benchmark='VBench-1', backend='official_self_forcing', model_config=config,
                    checkpoint=identities[0], base_assets=identities[1:], self_forcing_dir=str(repo),
                    source_hashes={str(p.relative_to(repo)): BOOK.file_digest(p) for p in sources},
                    controller_sha256=BOOK.file_digest(Path(__file__)),
                    bookkeeping_sha256=BOOK.file_digest(ROOT / 'utils/vbench_generation.py'),
                    checkpoint_key='generator_ema' if args.use_ema else 'generator',
                    use_ema=args.use_ema, prompts=prompts, base_seed=args.seed,
                    num_output_frames=21, pixel_frames=81, width=832, height=480, fps=16,
                    dtype='bfloat16', decoder='official_full_vae', video_writer=args.video_writer,
                    codec='libx264', writer_settings='quality=8' if args.video_writer == 'matched' else 'torchvision_defaults',
                    low_memory=args.low_memory, smoke_test=args.max_videos is not None,
                    dimensions=sorted(BOOK.DIMENSION_SUITES), tasks=tasks)
    return config, manifest, missing


def activate_repository(repo, assets_root):
    """No sys.modules surgery: a contaminated worker must fail rather than mix models."""
    repo = Path(repo).resolve()
    for name in ('utils', 'wan', 'pipeline', 'model', 'demo_utils'):
        module = sys.modules.get(name)
        if module is not None:
            origin = getattr(module, '__file__', None)
            if origin is None or repo not in Path(origin).resolve().parents:
                raise RuntimeError(f'Import isolation violated: {name} came from {origin}')
    sys.path[:] = [str(repo)] + [entry for entry in sys.path if entry and Path(entry).resolve() not in
                                (ROOT, ROOT / 'scripts', repo, Path(assets_root).resolve())]
    os.chdir(assets_root)


def verify_origins(repo):
    repo = Path(repo).resolve()
    for name in ('pipeline.causal_inference', 'utils.wan_wrapper', 'wan.modules.causal_model', 'demo_utils.memory'):
        module = sys.modules[name]
        if repo not in Path(module.__file__).resolve().parents:
            raise RuntimeError(f'Wrong baseline implementation imported: {name} from {module.__file__}')
        print(f'[Source] {name}: {module.__file__}', flush=True)


def load_checkpoint(pipeline, path, use_ema, mmap=True):
    import torch
    checkpoint = torch.load(path, map_location='cpu', weights_only=True, mmap=mmap)
    key = 'generator_ema' if use_ema else 'generator'
    if key not in checkpoint:
        raise ValueError(f'Self-Forcing checkpoint has no {key}; no fallback to other weights')
    pipeline.generator.load_state_dict(checkpoint[key], strict=True)


def write_video(video, path, writer):
    import torch
    if tuple(video.shape) != (1, 81, 3, 480, 832):
        raise ValueError(f'Expected [1,81,3,480,832], received {tuple(video.shape)}')
    if not torch.isfinite(video).all() or video.min() < 0 or video.max() > 1:
        raise ValueError('Official pipeline returned invalid pixels')
    frames = video[0].permute(0, 2, 3, 1).cpu()
    if writer == 'official':
        from torchvision.io import write_video as save
        save(str(path), 255.0 * frames, fps=16)
    else:
        import imageio.v2 as imageio
        frames = (frames * 255).to(torch.uint8).numpy()
        with imageio.get_writer(str(path), fps=16, codec='libx264', quality=8, macro_block_size=None) as stream:
            for frame in frames:
                stream.append_data(frame)


def generate_one(pipeline, task, args, device, low_memory, run_id):
    import torch
    from utils.misc import set_seed
    output = Path(args.output_folder)
    temporary = output / '_metadata/partial' / f"{task['id']}.mp4"
    set_seed(task['seed'])
    try:
        noise = torch.randn(1, 21, 16, 60, 104, device=device, dtype=torch.bfloat16)
        video, _ = pipeline.inference(noise=noise, text_prompts=[task['generation_prompt']],
                                      initial_latent=None, return_latents=True, low_memory=low_memory)
        write_video(video, temporary, args.video_writer)
        BOOK.validate_video(temporary, 81, 16)
        BOOK.publish_video(output, task, run_id, temporary, 81, 16)
    finally:
        temporary.unlink(missing_ok=True)
        pipeline.vae.model.clear_cache()


def worker(rank, tasks, config, args, run_id, events):
    log_path = Path(args.output_folder) / '_metadata' / f'worker-{rank}.log'
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                # Bind before importing upstream modules that capture current_device().
                os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_tokens[rank]
                activate_repository(args.self_forcing_dir, args.assets_root)
                import torch
                import cv2
                torch.set_num_threads(1)
                cv2.setNumThreads(1)
                torch.cuda.set_device(0)
                torch.set_grad_enabled(False)
                from pipeline.causal_inference import CausalInferencePipeline
                from demo_utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb
                from utils.misc import set_seed
                verify_origins(args.self_forcing_dir)
                device = torch.device('cuda:0')
                print(f'[Init] GPU={args.gpu_tokens[rank]} torch={torch.__version__}; constructing official pipeline', flush=True)
                set_seed(args.seed)
                low_memory = args.low_memory == 'on' or (args.low_memory == 'auto' and get_cuda_free_memory_gb(device) < 40)
                pipeline = CausalInferencePipeline(OmegaConf.create(config), device=device)
                print('[Init] Loading published Self-Forcing weights', flush=True)
                load_checkpoint(pipeline, args.checkpoint_path, args.use_ema, mmap=not args.no_mmap_checkpoint)
                print('[Init] Moving models to GPU', flush=True)
                pipeline.eval().to(dtype=torch.bfloat16)
                if low_memory:
                    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
                else:
                    pipeline.text_encoder.to(device=device)
                pipeline.generator.to(device=device)
                pipeline.vae.to(device=device)
                events.put(('ready', rank, len(tasks)))
                for task in tasks:
                    print(f"[Sample] id={task['id']} seed={task['seed']} mode={args.prompt_mode}", flush=True)
                    generate_one(pipeline, task, args, device, low_memory, run_id)
                    events.put(('done', rank, task['id']))
            except BaseException:
                traceback.print_exc()
                raise
    except BaseException as exc:
        events.put(('error', rank, f'{type(exc).__name__}: {exc}; see {log_path}'))
        raise


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self_forcing_dir', type=Path, default=ROOT.parent / 'Self-Forcing')
    parser.add_argument('--assets_root', type=Path, default=ROOT, help='Directory containing wan_models/; code still comes only from Self-Forcing')
    parser.add_argument('--config_path', type=Path)
    parser.add_argument('--checkpoint_path', type=Path, default=ROOT / 'checkpoints/self_forcing_dmd.pt')
    parser.add_argument('--prompts_dir', type=Path, default=ROOT.parent / 'VBench/prompts')
    parser.add_argument('--output_folder', required=True)
    parser.add_argument('--prompt_mode', choices=('raw', 'extended'), default='extended')
    parser.add_argument('--num_gpus', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_videos', type=int, help='Smoke test only; must use a separate output directory')
    ema = parser.add_mutually_exclusive_group()
    ema.add_argument('--use_ema', dest='use_ema', action='store_true')
    ema.add_argument('--no_ema', dest='use_ema', action='store_false')
    parser.set_defaults(use_ema=True)
    parser.add_argument('--video_writer', choices=('matched', 'official'), default='matched', help='matched: shared VBench encoding; official: torchvision defaults')
    parser.add_argument('--low_memory', choices=('auto', 'on', 'off'), default='auto')
    parser.add_argument('--no_mmap_checkpoint', action='store_true')
    parser.add_argument('--dry_run', action='store_true')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    config, manifest, missing = prepare_plan(args)
    tasks = manifest['tasks']
    print(f"Official Self-Forcing: {len(tasks)} videos, {len({t['prompt'] for t in tasks})} prompts; mode={args.prompt_mode}; EMA={args.use_ema}")
    print('81 frames, 16 FPS, 832x480, original full VAE; no learned memory or SWA modifications.')
    print('Per GPU:', [len(s) for s in BOOK.partition_tasks(tasks, args.num_gpus)])
    print('Prompt duplicate policy:', manifest['prompts']['duplicate_policy'], 'conflicts:', manifest['prompts']['conflicting_duplicates'])
    if missing:
        print('MISSING resources:\n' + '\n'.join(missing))
    if args.dry_run:
        print('DRY RUN: no model import, checkpoint load, download or output writes. Missing resources must be prepared before generation.')
        return
    if int(os.getenv('WORLD_SIZE', '1')) > 1:
        raise ValueError('Run with python/bash, not torchrun: this entry starts its own workers')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.num_gpus:
        raise RuntimeError(f'Requested {args.num_gpus} GPUs; visible={torch.cuda.device_count()}')
    visible = os.getenv('CUDA_VISIBLE_DEVICES')
    tokens = visible.split(',') if visible is not None else [str(i) for i in range(torch.cuda.device_count())]
    args.gpu_tokens = [token.strip() for token in tokens[:args.num_gpus]]
    if len(args.gpu_tokens) != args.num_gpus or any(not token or token == '-1' for token in args.gpu_tokens):
        raise ValueError('Invalid GPU visibility mapping')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    manifest.update(torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                    gpu_types=sorted({torch.cuda.get_device_name(i) for i in range(args.num_gpus)}))
    # Controller-only imports: spawn workers reimport this file without importing project utils.
    sys.path.insert(0, str(ROOT))
    from inference.stream_long.inference_vbench import run_workers
    with BOOK.run_lock(args.output_folder):
        run_id = BOOK.prepare_run(args.output_folder, manifest)
        pending = [t for t in tqdm(tasks, desc='Verify resume', unit='video') if not BOOK.completed_task(args.output_folder, t, run_id)]
        if pending:
            run_workers(BOOK.partition_tasks(pending, args.num_gpus), config, args, run_id,
                        len(tasks), len(tasks) - len(pending), target=worker)
    print(f'Finished {len(tasks)} videos: {args.output_folder}/videos. No VBench scoring was started.')


if __name__ == '__main__':
    main()
