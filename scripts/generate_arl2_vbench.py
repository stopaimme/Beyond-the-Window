"""Official ARL2 hybrid inference with canonical VBench 30s tasks and per-video seeds."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import faulthandler
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback

from omegaconf import OmegaConf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SHARED = load(ROOT / 'scripts/generate_longlive_vbench.py', 'arl2_vbench_shared')
FORCING = load(ROOT / 'scripts/generate_forcing_vbench_long.py', 'arl2_vbench_forcing')
BOOK = SHARED.BOOK
VARIANTS = {
    '50pct': [2, 4, 6, 7, 8, 9, 11, 13, 14, 16, 23, 24, 25, 27, 28],
    '75pct': [0, 1, 2, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 20, 21, 23, 24, 25, 26, 27, 28, 29],
}
STEPS = [1000, 750, 500, 250]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo_dir', type=Path, default=ROOT.parent / 'ARL2')
    p.add_argument('--config_path', type=Path)
    p.add_argument('--checkpoint_path', type=Path)
    p.add_argument('--variant', choices=sorted(VARIANTS), default='50pct')
    p.add_argument('--hybrid_layers', type=int, nargs='+', help='Override official layer list; use with an exactly matching checkpoint')
    p.add_argument('--ffn_lora_all_layers', action='store_true')
    p.add_argument('--lora_rank', type=int, default=16)
    p.add_argument('--lora_alpha', type=float, default=32.0)
    p.add_argument('--assets_root', type=Path, default=ROOT)
    p.add_argument('--prompts_dir', type=Path, default=ROOT.parent / 'VBench/prompts')
    p.add_argument('--prompt_mode', choices=('raw', 'extended'), default='extended')
    p.add_argument('--extended_prompt_path', type=Path)
    p.add_argument('--original_prompt_path', type=Path)
    p.add_argument('--reference_manifest', type=Path,
                   default=ROOT / 'videos/vbench-long-longlive-30s-extended-5samples/_metadata/manifest.json')
    p.add_argument('--output_folder', required=True)
    p.add_argument('--num_gpus', type=int, default=8)
    p.add_argument('--num_output_frames', type=int, default=120, help='Latent frames; 120 -> 477 decoded frames')
    p.add_argument('--fps', type=int, default=16)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--flickering_samples', type=int, choices=(5,), default=5)
    p.add_argument('--decode_chunk_size', type=int, default=21)
    p.add_argument('--local_attn_size', type=int, default=-1, help='ARL2 full-KV mode; -1 keeps all generated latent frames')
    p.add_argument('--sink_size', type=int, default=0)
    p.add_argument('--max_videos', type=int, help='Smoke test only; reference checked before truncation')
    p.add_argument('--low_memory', choices=('auto', 'on', 'off'), default='auto')
    p.add_argument('--no_mmap_checkpoint', action='store_true')
    ema = p.add_mutually_exclusive_group()
    ema.add_argument('--use_ema', dest='use_ema', action='store_true')
    ema.add_argument('--no_ema', dest='use_ema', action='store_false')
    p.set_defaults(use_ema=False)
    p.add_argument('--dry_run', action='store_true', help='No model imports, weight reads, downloads or output writes')
    return p.parse_args(argv)


def prepare_plan(args):
    repo = args.repo_dir.resolve(strict=True)
    args.repo_dir = repo
    args.assets_root = args.assets_root.resolve(strict=True)
    args.prompts_dir = args.prompts_dir.resolve(strict=True)
    args.output_folder = str(Path(args.output_folder).resolve())
    args.config_path = (args.config_path or repo / 'configs/causal_forcing_dmd_chunkwise.yaml').resolve(strict=True)
    if args.checkpoint_path:
        args.checkpoint_path = args.checkpoint_path.resolve()
    else:
        args.checkpoint_path = (repo / f'checkpoints/arl2_{args.variant}.pt').resolve()
    hybrid_layers = args.hybrid_layers or VARIANTS[args.variant]
    if len(set(hybrid_layers)) != len(hybrid_layers) or any(not 0 <= layer < 30 for layer in hybrid_layers):
        raise ValueError('hybrid_layers must contain unique indices in [0, 30)')
    args.hybrid_layers = sorted(hybrid_layers)
    if min(args.num_gpus, args.num_output_frames, args.fps, args.decode_chunk_size) <= 0 or not 0 <= args.seed < 2 ** 32:
        raise ValueError('Positive GPU/frame/FPS/chunk counts and seed in [0, 2**32) required')
    if args.local_attn_size != -1 and (args.local_attn_size <= 0 or args.local_attn_size % 3):
        raise ValueError('local_attn_size must be -1 or a positive multiple of 3')
    if args.sink_size < 0 or (args.local_attn_size != -1 and args.sink_size >= args.local_attn_size):
        raise ValueError('Invalid sink_size for the selected local attention window')
    if args.max_videos is not None and args.max_videos <= 0:
        raise ValueError('max_videos must be positive')
    if args.lora_rank <= 0 or args.lora_alpha <= 0:
        raise ValueError('LoRA rank and alpha must be positive')
    default = OmegaConf.load(repo / 'configs/default_config.yaml')
    task_config = OmegaConf.load(args.config_path)
    merged = OmegaConf.to_container(OmegaConf.merge(default, task_config), resolve=True)
    if merged.get('denoising_step_list') != STEPS or not merged.get('warp_denoising_step'):
        raise ValueError('Expected the official ARL2 four-step warped causal-forcing schedule')
    if merged.get('num_frame_per_block') != 3 or merged.get('independent_first_frame', False):
        raise ValueError('Expected chunkwise three-latent-frame ARL2 configuration')
    if merged.get('context_noise') != 0 or merged.get('i2v', False):
        raise ValueError('Expected clean context and text-to-video inference')
    if args.num_output_frames % merged['num_frame_per_block'] or args.decode_chunk_size % merged['num_frame_per_block']:
        raise ValueError('num_output_frames and decode_chunk_size must be multiples of the three-latent-frame block')
    model_kwargs = dict(merged.get('model_kwargs', {}))
    if model_kwargs.get('timestep_shift') != 5.0:
        raise ValueError('Expected the official timestep_shift=5.0 ARL2 configuration')
    model_kwargs.update(model_name='Wan2.1-T2V-1.3B', timestep_shift=5.0,
                        local_attn_size=args.local_attn_size, sink_size=args.sink_size)
    config = {key: merged[key] for key in merged if key not in ('model_kwargs', 'seed', 'num_samples')}
    config.update(model_kwargs=model_kwargs, seed=args.seed, num_samples=1, distributed=False,
                  num_output_frames=args.num_output_frames, use_ema=args.use_ema,
                  checkpoint_path=str(args.checkpoint_path))
    tasks = BOOK.plan_tasks(args.prompts_dir, args.seed, sorted(BOOK.DIMENSION_SUITES),
                            flickering_samples=args.flickering_samples)
    prompts = dict(mode='raw')
    if args.prompt_mode == 'extended':
        extended = args.extended_prompt_path or ROOT.parent / 'Self-Forcing/prompts/vbench/all_dimension_extended.txt'
        original = args.original_prompt_path or extended.with_name('all_dimension.txt')
        tasks, prompts = BOOK.attach_extended_prompts(tasks, original, extended, args.prompts_dir / 'all_dimension.txt')
    elif args.extended_prompt_path or args.original_prompt_path:
        raise ValueError('Extended prompt paths require prompt_mode=extended')
    files = [args.checkpoint_path, args.config_path, repo / 'configs/default_config.yaml',
             *SHARED.asset_files(args.assets_root)]
    resources = [BOOK.artifact_identity(path) if path.is_file() else dict(path=str(path), missing=True) for path in files]
    missing = [record['path'] for record in resources if record.get('missing')]
    sources = [repo / 'inference.py', repo / 'README.md']
    for name in ('pipeline', 'utils', 'wan', 'demo_utils'):
        sources.extend(sorted((repo / name).rglob('*.py')))
    manifest = dict(schema=1, benchmark='VBench-1', method=f'arl2-{args.variant}', backend='official_arl2_full_kv',
                    repo_dir=str(repo), config_path=str(args.config_path), assets_root=str(args.assets_root),
                    model_config=config, resources=resources, use_ema=args.use_ema,
                    checkpoint_key='generator_ema' if args.use_ema else 'generator',
                    hybrid_layers=list(args.hybrid_layers), hybrid_layer_count=len(args.hybrid_layers),
                    lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                    ffn_lora_all_layers=args.ffn_lora_all_layers, base_seed=args.seed,
                    seed_protocol='canonical 25-candidate VBench plan filtered to sample_index < 5, then seeded per video',
                    noise_protocol='set_seed(task.seed); CUDA torch.randn BF16 [1,T,16,60,104]', prompts=prompts,
                    num_output_frames=args.num_output_frames, pixel_frames=4 * args.num_output_frames - 3,
                    width=832, height=480, fps=args.fps, dtype='bfloat16', codec='libx264', quality=8,
                    decoder='arl2_cached_vae', decode_chunk_size=args.decode_chunk_size,
                    flickering_samples=args.flickering_samples, dimensions=sorted(BOOK.DIMENSION_SUITES),
                    low_memory=args.low_memory,
                    source_hashes={str(path.relative_to(repo)): BOOK.file_digest(path) for path in sorted(set(sources))},
                    controller_sha256=BOOK.file_digest(Path(__file__)),
                    shared_controller_sha256=BOOK.file_digest(ROOT / 'scripts/generate_longlive_vbench.py'),
                    forcing_controller_sha256=BOOK.file_digest(ROOT / 'scripts/generate_forcing_vbench_long.py'),
                    bookkeeping_sha256=BOOK.file_digest(ROOT / 'utils/vbench_generation.py'),
                    smoke_test=args.max_videos is not None, tasks=tasks)
    if args.reference_manifest:
        reference = args.reference_manifest.resolve(strict=True)
        manifest['reference_alignment'] = SHARED.verify_reference(manifest, reference)
    if args.max_videos is not None:
        manifest['tasks'] = tasks[:args.max_videos]
    manifest['task_plan_sha256'] = BOOK.json_digest(manifest['tasks'])
    if missing and not args.dry_run:
        raise FileNotFoundError('Missing ARL2/Wan resources; no downloads are started:\n' + '\n'.join(missing))
    return config, manifest, missing


def check_dependencies():
    for name in ('fla', 'triton', 'easydict'):
        if importlib.util.find_spec(name) is None:
            raise ImportError(f'ARL2 inference requires {name}; run in the ARL2 environment')
    if importlib.util.find_spec('flash_attn') is None:
        print('[ARL2] flash-attn not found; using the official PyTorch SDPA fallback', flush=True)


def verify_origins(repo):
    for name in ('utils', 'wan', 'pipeline', 'demo_utils', 'pipeline.causal_inference',
                 'wan.modules.hybrid_attention', 'wan.modules.causal_model', 'utils.wan_wrapper', 'utils.lora'):
        SHARED.check_origin(name, repo)
        print(f'[Source] {name}: {getattr(sys.modules[name], "__file__", None)}', flush=True)


def inject_hybrid_layers(pipeline, args, config):
    from wan.modules.hybrid_attention import HybridBlockAttention
    from wan.modules.causal_model import CausalWanSelfAttention
    from utils.lora import apply_lora_to_ffn
    model = pipeline.generator.model
    for index in args.hybrid_layers:
        block = model.blocks[index]
        if not isinstance(block.self_attn, CausalWanSelfAttention):
            raise ValueError(f'Block {index} is not CausalWanSelfAttention; wrong checkpoint or repeated injection')
        hybrid = HybridBlockAttention.from_teacher(block.self_attn, num_frame_per_block=config['num_frame_per_block'])
        hybrid.enable_gdn_lora(rank=args.lora_rank, alpha=args.lora_alpha)
        block.self_attn = hybrid
        if not args.ffn_lora_all_layers:
            apply_lora_to_ffn(block, rank=args.lora_rank, alpha=args.lora_alpha)
    if args.ffn_lora_all_layers:
        for block in model.blocks:
            apply_lora_to_ffn(block, rank=args.lora_rank, alpha=args.lora_alpha)
    print(f'[ARL2] hybrid layers={args.hybrid_layers}; FFN LoRA all={args.ffn_lora_all_layers}; '
          f'rank={args.lora_rank}; alpha={args.lora_alpha}', flush=True)


def reset_pipeline_cache(pipeline, failed=False):
    if failed or not isinstance(getattr(pipeline, 'kv_cache1', None), (list, tuple)) or \
            not isinstance(getattr(pipeline, 'crossattn_cache', None), (list, tuple)):
        pipeline.kv_cache1 = None
        pipeline.crossattn_cache = None
        return
    for cache in pipeline.kv_cache1:
        if not isinstance(cache, dict):
            pipeline.kv_cache1 = None
            pipeline.crossattn_cache = None
            return
        if 'global_end_index' in cache:
            cache['global_end_index'].zero_()
        if 'local_end_index' in cache:
            cache['local_end_index'].zero_()
        cache['gdn_state'] = None
        cache['update_state'] = False
    for cache in pipeline.crossattn_cache:
        if not isinstance(cache, dict):
            pipeline.kv_cache1 = None
            pipeline.crossattn_cache = None
            return
        cache['is_init'] = False


def strip_prefixes(state):
    result = {}
    for key, value in state.items():
        for prefix in ('model._fsdp_wrapped_module.', '_fsdp_wrapped_module.', '_checkpoint_wrapped_module.'):
            key = key.replace(prefix, '')
        result[key] = value
    return result


def load_checkpoint(pipeline, args):
    import torch
    raw = torch.load(args.checkpoint_path, map_location='cpu', weights_only=False,
                     mmap=not args.no_mmap_checkpoint)
    key = 'generator_ema' if args.use_ema else 'generator'
    if key not in raw:
        raise ValueError(f'ARL2 checkpoint has no {key}; no fallback to different weights')
    state = raw[key]
    try:
        pipeline.generator.load_state_dict(state)
        strict = True
        missing, unexpected = [], []
    except RuntimeError:
        state = strip_prefixes(state)
        result = pipeline.generator.load_state_dict(state, strict=False)
        strict = False
        missing, unexpected = list(result.missing_keys), list(result.unexpected_keys)
        params = {name for name, _ in pipeline.generator.named_parameters()}
        missing_params = sorted(name for name in missing if name in params)
        hybrid_tokens = ('a_proj', 'b_proj', 'A_log', 'dt_bias', 'phi_q', 'phi_k', 'phi_v', 'gate_proj',
                         'lora_q_', 'lora_k_', 'lora_v_', 'ffn.0.lora_', 'ffn.2.lora_')
        unexpected_hybrid = sorted(name for name in unexpected if any(token in name for token in hybrid_tokens))
        if missing_params or unexpected_hybrid:
            raise ValueError('ARL2 checkpoint/layer mismatch: '
                             f'missing trainable={len(missing_params)} {missing_params[:5]}, '
                             f'unexpected hybrid={len(unexpected_hybrid)} {unexpected_hybrid[:5]}')
        print(f'[Checkpoint] strict=False after prefix stripping; missing={len(missing)}, unexpected={len(unexpected)}', flush=True)
    del raw, state
    print(f'[Checkpoint] key={key}; strict={strict}; path={args.checkpoint_path}', flush=True)


def generate_one(pipeline, task, args, device, low_memory, run_id):
    import torch
    output = Path(args.output_folder)
    temporary = output / '_metadata/partial' / f'{task["id"]}.mp4'
    expected_shape = (1, args.num_output_frames, 16, 60, 104)
    frames = 4 * args.num_output_frames - 3
    FORCING.set_seed(task['seed'])
    original_decode = pipeline.vae.decode_to_pixel
    captured = {}
    def capture(latent, use_cache=False):
        captured['latent'] = latent
        return torch.zeros((1, 1, 1, 1, 1), device=latent.device, dtype=latent.dtype)
    pipeline.vae.decode_to_pixel = capture
    success = False
    try:
        noise = torch.randn(*expected_shape, device=device, dtype=torch.bfloat16)
        _, latents = pipeline.inference(noise=noise,
                                        text_prompts=[task.get('generation_prompt', task['prompt'])],
                                        initial_latent=None, return_latents=True, low_memory=low_memory)
        if tuple(latents.shape) != expected_shape:
            raise RuntimeError(f'Incomplete ARL2 rollout: expected {expected_shape}, got {tuple(latents.shape)}')
        if captured.get('latent') is not latents:
            raise RuntimeError('ARL2 inference did not use the latent-capture VAE hook')
        del noise
        pipeline.vae.decode_to_pixel = original_decode
        written = FORCING.decode_and_write(pipeline, latents, temporary, args.decode_chunk_size, args.fps)
        del latents
        if written != frames:
            raise RuntimeError(f'Decoded {written} frames, expected {frames}')
        BOOK.validate_video(temporary, frames, args.fps)
        BOOK.publish_video(output, task, run_id, temporary, frames, args.fps)
        success = True
    finally:
        pipeline.vae.decode_to_pixel = original_decode
        temporary.unlink(missing_ok=True)
        pipeline.vae.model.clear_cache()
        reset_pipeline_cache(pipeline, failed=not success)


@contextmanager
def worker_log(path):
    with path.open('a', encoding='utf-8', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        faulthandler.enable(file=log, all_threads=True)
        try:
            print(f'[Diagnostics] fatal signal tracebacks -> {path}; Python={sys.executable}', flush=True)
            for package in ('torch', 'triton', 'flash-linear-attention', 'fla-core', 'fla', 'flash-attn', 'transformers'):
                try:
                    version = importlib.metadata.version(package)
                except importlib.metadata.PackageNotFoundError:
                    version = 'not installed'
                print(f'[Package] {package}={version}', flush=True)
            yield
        finally:
            faulthandler.disable()


def worker(rank, tasks, config, args, run_id, events):
    log_path = Path(args.output_folder) / '_metadata' / f'worker-{rank}.log'
    try:
        with worker_log(log_path):
            try:
                os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_tokens[rank]
                os.environ['HF_HUB_OFFLINE'] = '1'
                os.environ['TRANSFORMERS_OFFLINE'] = '1'
                SHARED.activate_repository(args.repo_dir)
                os.chdir(args.assets_root)
                import torch
                import cv2
                torch.set_num_threads(1)
                cv2.setNumThreads(1)
                torch.cuda.set_device(0)
                torch.set_grad_enabled(False)
                check_dependencies()
                for name in ('pipeline.causal_inference', 'wan.modules.hybrid_attention',
                             'wan.modules.causal_model', 'utils.wan_wrapper', 'utils.lora', 'demo_utils.memory'):
                    importlib.import_module(name)
                verify_origins(args.repo_dir)
                attention_module = importlib.import_module('wan.modules.attention')
                print(f'[Backend] CUDA={torch.version.cuda}; GPU={torch.cuda.get_device_name(0)}; '
                      f'FA2={attention_module.FLASH_ATTN_2_AVAILABLE}; '
                      f'FA3={attention_module.FLASH_ATTN_3_AVAILABLE}; '
                      f'FLA={getattr(sys.modules.get("fla"), "__file__", None)}', flush=True)
                from pipeline.causal_inference import CausalInferencePipeline
                from demo_utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller
                device = torch.device('cuda:0')
                low_memory = args.low_memory == 'on' or (args.low_memory == 'auto' and get_cuda_free_memory_gb(gpu) < 40)
                pipeline = CausalInferencePipeline(OmegaConf.create(config), device=device)
                inject_hybrid_layers(pipeline, args, config)
                load_checkpoint(pipeline, args)
                pipeline = pipeline.to(dtype=torch.bfloat16).eval()
                if low_memory:
                    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
                else:
                    pipeline.text_encoder.to(device=device)
                pipeline.generator.to(device=device)
                pipeline.vae.to(device=device)
                print(f'[Init] ARL2 {args.variant}; GPU={args.gpu_tokens[rank]}; torch={torch.__version__}; '
                      f'low_memory={low_memory}; local_attn={config["model_kwargs"]["local_attn_size"]}', flush=True)
                events.put(('ready', rank, len(tasks)))
                for task in tasks:
                    print(f'[Sample] id={task["id"]}; sample={task["sample_index"]}; seed={task["seed"]}', flush=True)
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
    print(f'ARL2 {args.variant}: {len(tasks)} videos; {manifest["pixel_frames"]} frames / {args.fps} FPS; '
          f'extended prompts; EMA={args.use_ema}')
    print(f'Hybrid layers ({len(args.hybrid_layers)}): {args.hybrid_layers}; full-KV={args.local_attn_size == -1}; '
          f'sink={args.sink_size}; cached VAE decode chunk={args.decode_chunk_size}')
    print(f'Checkpoint: {args.checkpoint_path}; assets: {args.assets_root}')
    print('Per GPU:', [len(part) for part in BOOK.partition_tasks(tasks, args.num_gpus)])
    print('Task plan SHA256:', manifest['task_plan_sha256'])
    if 'reference_alignment' in manifest:
        print(f'Reference alignment OK: {manifest["reference_alignment"]["matched_tasks"]} tasks including per-video seeds')
    if missing:
        print('MISSING resources:\n' + '\n'.join(missing))
    if args.dry_run:
        print('DRY RUN: no model imports, weight reads, downloads or output writes')
        return
    if int(os.getenv('WORLD_SIZE', '1')) > 1:
        raise ValueError('Run with python/bash, not torchrun; this entry starts independent GPU workers')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.num_gpus:
        raise RuntimeError(f'Requested {args.num_gpus} GPUs; visible={torch.cuda.device_count()}')
    visible = os.getenv('CUDA_VISIBLE_DEVICES')
    tokens = visible.split(',') if visible is not None else [str(index) for index in range(torch.cuda.device_count())]
    args.gpu_tokens = [token.strip() for token in tokens[:args.num_gpus]]
    if len(set(args.gpu_tokens)) != args.num_gpus or any(not token or token == '-1' for token in args.gpu_tokens):
        raise ValueError('Invalid GPU visibility mapping')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    manifest.update(torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                    gpu_types=sorted({torch.cuda.get_device_name(index) for index in range(args.num_gpus)}))
    sys.path.insert(0, str(ROOT))
    from inference.stream_long.inference_vbench import run_workers
    with BOOK.run_lock(args.output_folder):
        run_id = BOOK.prepare_run(args.output_folder, manifest)
        pending = [task for task in tqdm(tasks, desc='Verify resume', unit='video')
                   if not BOOK.completed_task(args.output_folder, task, run_id)]
        if pending:
            run_workers(BOOK.partition_tasks(pending, args.num_gpus), config, args, run_id,
                        len(tasks), len(tasks) - len(pending), target=worker)
    print(f'Finished {len(tasks)} videos: {args.output_folder}/videos. No evaluation was run.')


if __name__ == '__main__':
    main()
