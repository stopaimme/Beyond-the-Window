"""Native LongLive1.0 / MemFlow inference with canonical VBench prompts, names and per-video seeds."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

from omegaconf import OmegaConf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
# Workers must not import this project's packages with the same names as LongLive's.
_spec = importlib.util.spec_from_file_location('longlive_vbench_bookkeeping', ROOT / 'utils/vbench_generation.py')
BOOK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BOOK)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=('longlive', 'memflow'), default='longlive')
    parser.add_argument('--longlive_dir', '--repo_dir', dest='longlive_dir', type=Path)
    parser.add_argument('--assets_root', type=Path, help='Wan asset root; defaults to the LongLive repo or this repository for MemFlow')
    parser.add_argument('--config_path', type=Path, help='Default: the selected repository official single-prompt inference YAML')
    parser.add_argument('--checkpoint_path', type=Path, help='Override the full base checkpoint, not the LoRA')
    parser.add_argument('--lora_ckpt', type=Path)
    parser.add_argument('--prompts_dir', type=Path, default=ROOT.parent / 'VBench/prompts')
    parser.add_argument('--prompt_mode', choices=('raw', 'extended'), default='extended')
    parser.add_argument('--extended_prompt_path', type=Path)
    parser.add_argument('--original_prompt_path', type=Path)
    parser.add_argument('--reference_manifest', type=Path, help='Fail before loading models if any sampling setting or task differs')
    parser.add_argument('--output_folder', required=True)
    parser.add_argument('--num_gpus', type=int, default=8)
    parser.add_argument('--num_output_frames', type=int, default=21, help='Latent frames; 21 yields 81 pixel frames')
    parser.add_argument('--fps', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--flickering_samples', type=int, choices=(5, 25), default=25)
    parser.add_argument('--dimensions', nargs='+', choices=sorted(BOOK.DIMENSION_SUITES))
    parser.add_argument('--max_videos', type=int, help='Smoke test only; reference alignment is checked before truncation')
    ema = parser.add_mutually_exclusive_group()
    ema.add_argument('--use_ema', dest='use_ema', action='store_true')
    ema.add_argument('--no_ema', dest='use_ema', action='store_false')
    parser.set_defaults(use_ema=None)
    parser.add_argument('--low_memory', choices=('on', 'off', 'auto'), default='on')
    parser.add_argument('--no_mmap_checkpoint', action='store_true')
    parser.add_argument('--dry_run', action='store_true', help='No model imports, weight reads, downloads or output writes')
    return parser.parse_args(argv)


def asset_files(repo):
    base = repo / 'wan_models/Wan2.1-T2V-1.3B'
    files = [base / name for name in ('config.json', 'models_t5_umt5-xxl-enc-bf16.pth', 'Wan2.1_VAE.pth',
             'google/umt5-xxl/tokenizer_config.json', 'google/umt5-xxl/special_tokens_map.json', 'google/umt5-xxl/spiece.model')]
    index = base / 'diffusion_pytorch_model.safetensors.index.json'
    if index.is_file():
        files.append(index)
        files.extend(base / name for name in sorted(set(json.loads(index.read_text())['weight_map'].values())))
    else:
        files.append(base / 'diffusion_pytorch_model.safetensors')
    return files


def verify_reference(manifest, path):
    reference = json.loads(Path(path).read_text(encoding='utf-8'))
    for field in ('benchmark', 'base_seed', 'num_output_frames', 'pixel_frames', 'width', 'height',
                  'fps', 'dtype', 'codec', 'quality', 'dimensions'):
        if reference.get(field) != manifest[field]:
            raise ValueError(f'Reference sampling mismatch: {field}')
    if reference.get('flickering_samples', 25) != manifest['flickering_samples']:
        raise ValueError('Reference sampling mismatch: flickering_samples')
    if reference.get('prompts', {}).get('mode', 'raw') != manifest['prompts']['mode']:
        raise ValueError('Reference sampling mismatch: prompt_mode')
    expected = reference.get('tasks', [])
    if len(expected) != len(manifest['tasks']):
        raise ValueError(f'Reference task count mismatch: {len(expected)} != {len(manifest["tasks"])}')
    for current, previous in zip(manifest['tasks'], expected):
        for field in ('id', 'prompt', 'sample_index', 'seed', 'filename', 'dimensions'):
            if current[field] != previous.get(field):
                raise ValueError(f'Reference task mismatch: id={current["id"]}, field={field}')
        if current.get('generation_prompt', current['prompt']) != previous.get('generation_prompt', previous['prompt']):
            raise ValueError(f'Reference task mismatch: id={current["id"]}, field=generation_prompt')
    return dict(path=str(Path(path).resolve()), sha256=BOOK.file_digest(path), matched_tasks=len(expected))


def prepare_plan(args):
    memflow = args.method == 'memflow'
    default_repo = ROOT.parent / ('MemFlow' if memflow else 'LongLive/LongLive1.0')
    repo = (args.longlive_dir or default_repo).resolve(strict=True)
    args.longlive_dir = repo
    args.assets_root = (args.assets_root or (ROOT if memflow else repo)).resolve(strict=True)
    args.output_folder = str(Path(args.output_folder).resolve())
    cfgname = 'configs/inference.yaml' if memflow else 'configs/longlive_inference.yaml'
    config_path = args.config_path.resolve(strict=True) if args.config_path else repo / cfgname
    loaded = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    keys = ('model_name', 'model_kwargs', 'denoising_step_list', 'warp_denoising_step',
            'num_frame_per_block', 'context_noise', 'global_sink', 'adapter')
    config = {key: loaded[key] for key in keys if key in loaded}
    if config.get('model_name', 'Wan2.1-T2V-1.3B') != 'Wan2.1-T2V-1.3B':
        raise ValueError('This entry supports LongLive1.0 Wan2.1-T2V-1.3B only')
    if config.get('model_kwargs', {}).get('direct_memory', False) or loaded.get('memory_kwargs', {}).get('enabled', False):
        raise ValueError('Use a LongLive configuration, not an learned memory configuration')
    if config.get('model_kwargs', {}).get('use_infinite_attention', False):
        raise ValueError('Use the standard LongLive1.0 causal model, not the infinity backend')
    if not config.get('denoising_step_list'):
        raise ValueError('A few-step denoising schedule is required')
    bank_config = config.get('model_kwargs', {})
    if memflow and any(field not in bank_config for field in ('bank_size', 'record_interval', 'SMA')):
        raise ValueError('MemFlow requires its native memory-bank configuration')
    if not memflow and any(field in bank_config for field in ('bank_size', 'record_interval', 'SMA')):
        raise ValueError('Use --method memflow for a MemFlow memory-bank configuration')
    if min(args.num_gpus, args.num_output_frames, args.fps) <= 0 or not 0 <= args.seed < 2 ** 32:
        raise ValueError('Require positive GPU/frame/FPS values and seed in [0, 2**32)')
    block = int(config.get('num_frame_per_block', 1))
    if block <= 0 or args.num_output_frames % block:
        raise ValueError('num_output_frames must be divisible by num_frame_per_block')
    if args.max_videos is not None and args.max_videos <= 0:
        raise ValueError('max_videos must be positive')
    for field, override in (('generator_ckpt', args.checkpoint_path), ('lora_ckpt', args.lora_ckpt)):
        value = override if override is not None else loaded.get(field)
        if value:
            path = Path(value)
            config[field] = str((path if path.is_absolute() else (Path.cwd() if override is not None else repo) / path).resolve())
    if not config.get('generator_ckpt'):
        raise ValueError('A full LongLive base checkpoint is required')
    if bool(config.get('adapter')) != bool(config.get('lora_ckpt')):
        raise ValueError('LoRA requires both adapter configuration and a trained lora_ckpt')
    args.use_ema = bool(loaded.get('use_ema', False)) if args.use_ema is None else args.use_ema
    config.update(use_ema=args.use_ema, seed=args.seed, num_samples=1,
                  num_output_frames=args.num_output_frames, distributed=False)
    tasks = BOOK.plan_tasks(args.prompts_dir, args.seed, args.dimensions, flickering_samples=args.flickering_samples)
    prompts = dict(mode='raw')
    if args.prompt_mode == 'extended':
        extended = args.extended_prompt_path or ROOT.parent / 'Self-Forcing/prompts/vbench/all_dimension_extended.txt'
        original = args.original_prompt_path or extended.with_name('all_dimension.txt')
        tasks, prompts = BOOK.attach_extended_prompts(tasks, original, extended, args.prompts_dir / 'all_dimension.txt')
    elif args.extended_prompt_path is not None or args.original_prompt_path is not None:
        raise ValueError('Prompt mapping paths require prompt_mode=extended')
    files = [Path(config['generator_ckpt'])]
    if config.get('lora_ckpt'):
        files.append(Path(config['lora_ckpt']))
    files.extend(asset_files(args.assets_root))
    identities = [BOOK.artifact_identity(p) if p.is_file() else dict(path=str(p), missing=True) for p in files]
    missing = [entry['path'] for entry in identities if entry.get('missing')]
    if missing and not args.dry_run:
        raise FileNotFoundError('Missing LongLive resources (no downloads are started):\n' + '\n'.join(missing))
    sources = [repo / 'inference.py']
    for directory in ('pipeline', 'utils', 'wan'):
        sources.extend(sorted((repo / directory).rglob('*.py')))
    manifest = dict(schema=1, benchmark='VBench-1', backend='official_longlive_1.0', longlive_dir=str(repo),
                    model_config=config, resources=identities, use_ema=args.use_ema, base_seed=args.seed,
                    prompts=prompts, num_output_frames=args.num_output_frames, pixel_frames=4 * args.num_output_frames - 3,
                    width=832, height=480, fps=args.fps, dtype='bfloat16', codec='libx264', quality=8,
                    decoder='longlive_full_vae', low_memory=args.low_memory,
                    flickering_samples=args.flickering_samples, dimensions=sorted(args.dimensions or BOOK.DIMENSION_SUITES),
                    source_hashes={str(p.relative_to(repo)): BOOK.file_digest(p) for p in sources},
                    controller_sha256=BOOK.file_digest(Path(__file__)),
                    bookkeeping_sha256=BOOK.file_digest(ROOT / 'utils/vbench_generation.py'),
                    smoke_test=args.max_videos is not None, tasks=tasks)
    if memflow:
        manifest.pop('longlive_dir')
        manifest.update(method='memflow', backend='official_memflow', repo_dir=str(repo),
                        config_path=str(config_path), assets_root=str(args.assets_root), decoder='memflow_full_vae')
    elif args.assets_root != repo:
        manifest['assets_root'] = str(args.assets_root)
    if args.reference_manifest:
        manifest['reference_alignment'] = verify_reference(manifest, args.reference_manifest)
    if args.max_videos is not None:
        manifest['tasks'] = tasks[:args.max_videos]
    manifest['task_plan_sha256'] = BOOK.json_digest(manifest['tasks'])
    return config, manifest, missing


def check_origin(name, repo):
    module = sys.modules.get(name)
    if module is None:
        raise RuntimeError(f'Missing expected LongLive module: {name}')
    origin = getattr(module, '__file__', None)
    paths = [origin] if origin else list(getattr(module, '__path__', ()))
    if not paths or any(repo not in Path(p).resolve().parents for p in paths):
        raise RuntimeError(f'Import isolation violated: {name} came from {paths}')


def activate_repository(repo):
    repo = Path(repo).resolve()
    names = ('utils', 'wan', 'pipeline', 'model', 'demo_utils')
    for name in names:
        if name in sys.modules:
            check_origin(name, repo)
    keep = []
    for entry in sys.path:
        path = Path(entry).resolve()
        if not entry or path in (ROOT, ROOT / 'scripts', repo):
            continue
        if path.name not in ('site-packages', 'dist-packages') and any((path / name).is_dir() for name in names):
            continue
        keep.append(entry)
    sys.path[:] = [str(repo)] + keep
    os.chdir(repo)


def verify_origins(repo):
    repo = Path(repo).resolve()
    for name in ('utils', 'pipeline.causal_inference', 'utils.wan_wrapper', 'utils.memory', 'wan.modules.causal_model'):
        check_origin(name, repo)
        print(f'[Source] {name}: {getattr(sys.modules[name], "__file__", None)}', flush=True)


def load_checkpoints(pipeline, config, mmap=True):
    import torch
    checkpoint = torch.load(config.generator_ckpt, map_location='cpu', weights_only=True, mmap=mmap)
    key = 'generator_ema' if config.use_ema else 'generator'
    if 'generator' not in checkpoint and 'generator_ema' not in checkpoint and not config.use_ema:
        key = 'model'
    if key not in checkpoint:
        raise ValueError(f'LongLive checkpoint has no {key}; no fallback to different weights')
    state = {k.replace('_fsdp_wrapped_module.', ''): v for k, v in checkpoint[key].items()}
    pipeline.generator.load_state_dict(state, strict=True)
    print(f'[Checkpoint] base_key={key}; base={config.generator_ckpt}', flush=True)
    del state, checkpoint
    pipeline.is_lora_enabled = False
    if config.get('adapter'):
        from utils.lora_utils import configure_lora_for_model
        import peft
        pipeline.generator.model = configure_lora_for_model(pipeline.generator.model, model_name='generator',
                                                           lora_config=config.adapter, is_main_process=True)
        checkpoint = torch.load(config.lora_ckpt, map_location='cpu', weights_only=True, mmap=mmap)
        state = checkpoint.get('generator_lora', checkpoint)
        expected = peft.get_peft_model_state_dict(pipeline.generator.model)
        if set(state) != set(expected):
            raise ValueError(f'LongLive LoRA key mismatch: missing={len(set(expected) - set(state))}, '
                             f'unexpected={len(set(state) - set(expected))}')
        if any(not isinstance(state[k], torch.Tensor) or state[k].shape != expected[k].shape for k in expected):
            raise ValueError('LongLive LoRA tensor shape mismatch')
        result = peft.set_peft_model_state_dict(pipeline.generator.model, state)
        if result.unexpected_keys or any('lora_' in k for k in result.missing_keys):
            raise ValueError('LongLive LoRA parameters were not fully loaded')
        pipeline.is_lora_enabled = True
        print(f'[Checkpoint] LoRA={config.lora_ckpt}', flush=True)


def write_video(video, path, frames, fps):
    import imageio.v2 as imageio
    import torch
    if tuple(video.shape) != (1, frames, 3, 480, 832):
        raise ValueError(f'Unexpected LongLive video shape: {tuple(video.shape)}')
    with imageio.get_writer(str(path), fps=fps, codec='libx264', quality=8, macro_block_size=None) as stream:
        for frame in video[0]:
            if not torch.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
                raise ValueError('LongLive returned invalid pixels')
            stream.append_data((frame.permute(1, 2, 0).cpu() * 255).to(torch.uint8).numpy())


def generate_one(pipeline, task, args, device, low_memory, run_id):
    import torch
    from utils.misc import set_seed
    output = Path(args.output_folder)
    temporary = output / '_metadata/partial' / f'{task["id"]}.mp4'
    frames = 4 * args.num_output_frames - 3
    set_seed(task['seed'])
    try:
        noise = torch.randn(1, args.num_output_frames, 16, 60, 104, device=device, dtype=torch.bfloat16)
        video = pipeline.inference(noise=noise, text_prompts=[task.get('generation_prompt', task['prompt'])],
                                   return_latents=False, low_memory=low_memory, profile=False)
        write_video(video, temporary, frames, args.fps)
        BOOK.validate_video(temporary, frames, args.fps)
        BOOK.publish_video(output, task, run_id, temporary, frames, args.fps)
    finally:
        temporary.unlink(missing_ok=True)
        pipeline.kv_cache1 = None
        pipeline.crossattn_cache = None
        if hasattr(pipeline, 'kv_bank1'):
            pipeline.kv_bank1 = None
        pipeline.vae.model.clear_cache()


def worker(rank, tasks, config, args, run_id, events):
    log_path = Path(args.output_folder) / '_metadata' / f'worker-{rank}.log'
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_tokens[rank]
                activate_repository(args.longlive_dir)
                os.chdir(args.assets_root)
                import torch
                import cv2
                torch.set_num_threads(1)
                cv2.setNumThreads(1)
                torch.cuda.set_device(0)
                torch.set_grad_enabled(False)
                from pipeline.causal_inference import CausalInferencePipeline
                from utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb
                from utils.misc import set_seed
                verify_origins(args.longlive_dir)
                device = torch.device('cuda:0')
                print(f'[Init] GPU={args.gpu_tokens[rank]}; torch={torch.__version__}', flush=True)
                set_seed(args.seed)
                low_memory = args.low_memory == 'on' or (args.low_memory == 'auto' and get_cuda_free_memory_gb(device) < 40)
                pipeline = CausalInferencePipeline(OmegaConf.create(config), device=device)
                load_checkpoints(pipeline, OmegaConf.create(config), mmap=not args.no_mmap_checkpoint)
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
    method = 'MemFlow' if args.method == 'memflow' else 'LongLive1.0'
    print(f'{method}: {len(tasks)} videos, {len({t["prompt"] for t in tasks})} prompts; '
          f'prompt_mode={args.prompt_mode}; base EMA={args.use_ema}')
    print(f'{manifest["pixel_frames"]} frames, {args.fps} FPS, 832x480; original {method} model and VAE')
    print(f'Base: {config["generator_ckpt"]}; LoRA: {config.get("lora_ckpt")}; assets: {args.assets_root}')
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
    if len(args.gpu_tokens) != args.num_gpus or any(not token or token == '-1' for token in args.gpu_tokens):
        raise ValueError('Invalid GPU visibility mapping')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    manifest.update(torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                    gpu_types=sorted({torch.cuda.get_device_name(i) for i in range(args.num_gpus)}))
    # Controller only: spawned workers import this entry without this project's utils/pipeline.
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
