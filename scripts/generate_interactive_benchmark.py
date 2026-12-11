"""MemFlow multi-prompt benchmark with a shared per-video seed plan for baselines and our on-commit method.

Each method uses its matching InteractiveCausalInferencePipeline and checkpoint loading. Only the task
plan, per-video seeds, initial noise, switch points and video writing are shared, so video k of every method
starts from bit-identical noise regardless of method, GPU count or worker assignment.
"""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import traceback

from omegaconf import OmegaConf
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('interactive_bench_shared', ROOT / 'scripts/generate_longlive_vbench.py')
SHARED = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SHARED)
BOOK = SHARED.BOOK

METHODS = {
    'memflow': (ROOT.parent / 'MemFlow', 'configs/interactive_benchmark.yaml'),
    'longlive': (ROOT.parent / 'LongLive/LongLive1.0', 'configs/longlive_interactive_benchmark.yaml'),
    'ours-on-commit': (ROOT, 'configs/mixed_interactive.yaml'),
    'ours-no-memory': (ROOT, 'configs/ablation_no_memory_long_inference.yaml'),
}
DEFAULT_BENCHMARK = ROOT.parent / 'MemFlow/prompts/interactive_benchmark.jsonl'
SWITCH_FRAME_INDICES = [40, 80, 120, 160, 200]  # MemFlow official; all pipelines switch at the next 3-latent block
NUM_OUTPUT_FRAMES = 240
SEED_PROTOCOL = 'random.Random(base_seed).sample(range(2**32), rows*samples); index = sample_index*rows + prompt_index'
NOISE_PROTOCOL = 'torch.Generator(cpu).manual_seed(seed); randn float32 [1,240,16,60,104] -> cuda bfloat16'
PROTOCOL_FIELDS = ('benchmark', 'base_seed', 'samples_per_prompt', 'seed_protocol', 'noise_protocol',
                   'switch_frame_indices', 'num_output_frames', 'pixel_frames', 'width', 'height', 'fps',
                   'codec', 'quality')
TASK_FIELDS = ('id', 'prompt_index', 'sample_index', 'prompts', 'seed', 'filename')


from utils.checkpoint_compat import normalize_memory_checkpoint

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=sorted(METHODS))
    parser.add_argument('--repo_dir', type=Path)
    parser.add_argument('--config_path', type=Path)
    parser.add_argument('--checkpoint_path', type=Path, help='Override generator_ckpt (full base checkpoint)')
    parser.add_argument('--lora_ckpt', type=Path, help='Override lora_ckpt')
    parser.add_argument('--assets_root', type=Path, default=ROOT, help='Directory containing wan_models/Wan2.1-T2V-1.3B')
    parser.add_argument('--benchmark_path', type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument('--output_folder', required=True)
    parser.add_argument('--num_gpus', type=int, default=4)
    parser.add_argument('--samples_per_prompt', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--fps', type=int, default=16)
    parser.add_argument('--reference_manifest', type=Path, help='Fail unless prompts, seeds and protocol match another method')
    parser.add_argument('--max_videos', type=int, help='Smoke test only; reference alignment is checked before truncation')
    parser.add_argument('--recache_mode', choices=('full', 'local_only', 'none'), default='full',
                        help='ours-on-commit: full/local_only/none; ours-no-memory: full replays local KV, none keeps KV; always switch text')
    ema = parser.add_mutually_exclusive_group()
    ema.add_argument('--use_ema', dest='use_ema', action='store_true')
    ema.add_argument('--no_ema', dest='use_ema', action='store_false')
    parser.set_defaults(use_ema=None)
    parser.add_argument('--no_mmap_checkpoint', action='store_true')
    parser.add_argument('--dry_run', action='store_true', help='No model import, weight read or output write')
    return parser.parse_args(argv)


def effective_switches(indices, block=3):
    return [-(-index // block) * block for index in indices]


def plan_benchmark(path, seed=42, samples=5):
    """Seeds depend only on the benchmark file, base seed and (prompt, sample); sample s keeps its seed if samples grows."""
    if not 0 <= seed < 2 ** 32 or samples <= 0:
        raise ValueError('Require seed in [0, 2**32) and positive samples_per_prompt')
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        prompts = json.loads(line).get('prompts')
        if (not isinstance(prompts, list) or len(prompts) != len(SWITCH_FRAME_INDICES) + 1
                or any(not isinstance(p, str) or not p.strip() for p in prompts)):
            raise ValueError(f'Line {number}: expected {len(SWITCH_FRAME_INDICES) + 1} nonempty prompts')
        rows.append([p.strip() for p in prompts])
    if not rows:
        raise ValueError(f'Empty benchmark: {path}')
    count = len(rows)
    seeds = random.Random(seed).sample(range(2 ** 32), count * samples)
    tasks = [dict(id=sample * count + row, prompt_index=row, sample_index=sample, prompts=rows[row],
                  seed=seeds[sample * count + row], filename=f'{row:03d}-{sample}.mp4')
             for sample in range(samples) for row in range(count)]
    return tasks, count


def make_noise(seed, frames=NUM_OUTPUT_FRAMES):
    import torch
    generator = torch.Generator(device='cpu').manual_seed(seed)
    return torch.randn(1, frames, 16, 60, 104, generator=generator, dtype=torch.float32)


def resolve(value, base):
    path = Path(value)
    return str((path if path.is_absolute() else base / path).resolve())


def prepare_plan(args):
    repo, cfgname = METHODS[args.method]
    args.repo_dir = (args.repo_dir or repo).resolve(strict=True)
    args.assets_root = args.assets_root.resolve(strict=True)
    args.benchmark_path = args.benchmark_path.resolve(strict=True)
    args.output_folder = str(Path(args.output_folder).resolve())
    config_path = args.config_path.resolve(strict=True) if args.config_path else args.repo_dir / cfgname
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if config.get('model_name', 'Wan2.1-T2V-1.3B') != 'Wan2.1-T2V-1.3B' or config.get('num_frame_per_block') != 3:
        raise ValueError('Benchmark requires Wan2.1-T2V-1.3B with 3-latent blocks')
    if not config.get('denoising_step_list'):
        raise ValueError('A few-step denoising schedule is required')
    ours = args.method == 'ours-on-commit'
    no_memory = args.method == 'ours-no-memory'
    direct = bool(config.get('model_kwargs', {}).get('direct_memory', False))
    local_only = bool(config.get('model_kwargs', {}).get('local_kv_only', False))
    memory = config.get('memory_kwargs', {})
    memory_enabled = bool(memory.get('enabled', False))
    if ours and (not direct or local_only or not memory_enabled or memory.get('type') != 'direct'
                 or memory.get('write_policy') != 'on_commit' or memory.get('write_sink') is not False
                 or not memory.get('memory_recache') or not config.get('adapter') or not (args.lora_ckpt or config.get('lora_ckpt'))):
        raise ValueError('ours-on-commit requires direct on_commit/no-sink memory with recache and Stage-2 LoRA')
    if no_memory and (not direct or not local_only or memory_enabled or memory.get('use_sink_memory', False)
                      or config.get('allow_memory_recache_init', False) or not config.get('global_sink')
                      or not config.get('adapter') or not (args.lora_ckpt or config.get('lora_ckpt'))):
        raise ValueError('ours-no-memory requires direct local_kv_only, disabled memory, fixed sink and Stage-2 LoRA')
    if not (ours or no_memory) and (direct or memory_enabled or local_only):
        raise ValueError('MemFlow/LongLive must not use learned memory or direct_memory configurations')
    if args.recache_mode != 'full' and not (ours or no_memory):
        raise ValueError('--recache_mode ablations are only supported for ours-on-commit and ours-no-memory')
    if no_memory and args.recache_mode == 'local_only':
        raise ValueError('ours-no-memory uses full to rebuild local KV or none to keep it; local_only requires a memory bank')
    if ours or no_memory:
        config['inference_recache_mode'] = args.recache_mode
    if min(args.num_gpus, args.fps) <= 0 or (args.max_videos is not None and args.max_videos <= 0):
        raise ValueError('num_gpus, fps and max_videos must be positive')
    for field, override in (('generator_ckpt', args.checkpoint_path), ('lora_ckpt', args.lora_ckpt)):
        if override is not None:
            config[field] = resolve(override, Path.cwd())
        elif config.get(field):
            config[field] = resolve(config[field], args.repo_dir)
    if not config.get('generator_ckpt'):
        raise ValueError('A full base checkpoint (generator_ckpt) is required')
    if bool(config.get('adapter')) != bool(config.get('lora_ckpt')):
        raise ValueError('LoRA requires both adapter configuration and lora_ckpt')
    args.use_ema = bool(config.get('use_ema', False)) if args.use_ema is None else args.use_ema
    config.update(use_ema=args.use_ema, seed=args.seed, num_samples=1, num_output_frames=NUM_OUTPUT_FRAMES,
                  switch_frame_indices=', '.join(map(str, SWITCH_FRAME_INDICES)))
    for field in ('data_path', 'output_folder'):
        config.pop(field, None)
    tasks, rows = plan_benchmark(args.benchmark_path, args.seed, args.samples_per_prompt)
    files = [Path(config['generator_ckpt'])] + ([Path(config['lora_ckpt'])] if config.get('lora_ckpt') else [])
    files += SHARED.asset_files(args.assets_root)
    resources = [BOOK.artifact_identity(p) if p.is_file() else dict(path=str(p), missing=True) for p in files]
    missing = [entry['path'] for entry in resources if entry.get('missing')]
    if missing and not args.dry_run:
        raise FileNotFoundError('Missing resources (no downloads are started):\n' + '\n'.join(missing))
    sources = [p for d in ('pipeline', 'utils', 'wan', 'model') for p in sorted((args.repo_dir / d).rglob('*.py'))]
    manifest = dict(schema=1, benchmark=dict(name='MemFlow-interactive', path=str(args.benchmark_path),
                                             sha256=BOOK.file_digest(args.benchmark_path), prompt_rows=rows),
                    method=args.method, repo_dir=str(args.repo_dir), config_path=str(config_path),
                    assets_root=str(args.assets_root), model_config=config, resources=resources, use_ema=args.use_ema,
                    base_seed=args.seed, samples_per_prompt=args.samples_per_prompt, seed_protocol=SEED_PROTOCOL,
                    noise_protocol=NOISE_PROTOCOL, switch_frame_indices=SWITCH_FRAME_INDICES,
                    effective_switch_frames=effective_switches(SWITCH_FRAME_INDICES),
                    num_output_frames=NUM_OUTPUT_FRAMES, pixel_frames=4 * NUM_OUTPUT_FRAMES - 3, width=832, height=480,
                    fps=args.fps, dtype='bfloat16', codec='libx264', quality=8, decoder='official_full_vae',
                    source_hashes={str(p.relative_to(args.repo_dir)): BOOK.file_digest(p) for p in sources},
                    controller_sha256=BOOK.file_digest(Path(__file__)),
                    bookkeeping_sha256=BOOK.file_digest(ROOT / 'utils/vbench_generation.py'),
                    smoke_test=args.max_videos is not None, tasks=tasks)
    if args.reference_manifest:
        manifest['reference_alignment'] = verify_reference(manifest, args.reference_manifest)
    if args.max_videos is not None:
        manifest['tasks'] = tasks[:args.max_videos]
    manifest['task_plan_sha256'] = BOOK.json_digest([{k: t[k] for k in TASK_FIELDS} for t in manifest['tasks']])
    return config, manifest, missing


def verify_reference(manifest, path):
    reference = json.loads(Path(path).read_text(encoding='utf-8'))
    for field in PROTOCOL_FIELDS:
        current, previous = manifest[field], reference.get(field)
        if field == 'benchmark':
            current, previous = current['sha256'], (previous or {}).get('sha256')
        if current != previous:
            raise ValueError(f'Reference protocol mismatch: {field}')
    expected = reference.get('tasks', [])
    if len(expected) != len(manifest['tasks']):
        raise ValueError(f'Reference task count mismatch: {len(expected)} != {len(manifest["tasks"])}')
    for current, previous in zip(manifest['tasks'], expected):
        for field in TASK_FIELDS:
            if current[field] != previous.get(field):
                raise ValueError(f'Reference task mismatch: id={current["id"]}, field={field}')
    return dict(path=str(Path(path).resolve()), sha256=BOOK.file_digest(path), method=reference.get('method'),
                matched_tasks=len(expected))


def set_seed(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_project_checkpoint(pipeline, config, mmap=True, *, expect_direct=False, expect_local_kv=False):
    """Load trusted local training checkpoints, including non-tensor training metadata."""
    import torch
    from utils.lora_utils import configure_lora_for_model, restore_lora_memory, set_lora_adapter_state_dict
    from utils.stream_cache import prepare_direct_recache_base
    state_dict = normalize_memory_checkpoint(torch.load(config.generator_ckpt, map_location='cpu', mmap=mmap, weights_only=False))
    if expect_local_kv or state_dict.get('local_kv_only', False):
        from utils.stream_cache import validate_local_kv_checkpoint
        validate_local_kv_checkpoint(config, state_dict, resume=expect_local_kv)
    key = 'generator_ema' if config.use_ema else 'generator'
    if key not in state_dict:
        raise ValueError(f'Generator checkpoint has no {key}; no fallback to other weights')
    raw = dict(state_dict[key])
    memory = {k: v for k, v in state_dict.get('generator', {}).items() if 'state_memory' in k}
    if config.get('allow_memory_recache_init', False):
        if config.use_ema:
            raw.update(memory)
        raw = {k.replace('_fsdp_wrapped_module.', ''): v for k, v in raw.items()}
        raw = prepare_direct_recache_base(pipeline.generator, raw, config)
    elif config.use_ema:
        raw.update(memory)
    raw = {k.replace('_fsdp_wrapped_module.', ''): v for k, v in raw.items()}
    missing, unexpected = pipeline.generator.load_state_dict(raw, strict=expect_direct or expect_local_kv)
    print(f'[Checkpoint] base_key={key}; missing={len(missing)} {missing[:8]}; unexpected={len(unexpected)} {unexpected[:8]}', flush=True)
    del raw, state_dict
    pipeline.is_lora_enabled = False
    if config.get('adapter'):
        pipeline.generator.model = configure_lora_for_model(pipeline.generator.model, model_name='generator',
                                                           lora_config=config.adapter, is_main_process=True)
        lora = normalize_memory_checkpoint(torch.load(config.lora_ckpt, map_location='cpu', mmap=mmap, weights_only=False))
        if expect_local_kv or lora.get('local_kv_only', False):
            from utils.stream_cache import validate_local_kv_checkpoint
            validate_local_kv_checkpoint(config, lora, resume=expect_local_kv)
        set_lora_adapter_state_dict(pipeline.generator.model, lora['generator_lora'] if isinstance(lora, dict) and 'generator_lora' in lora else lora)
        restore_lora_memory(getattr(pipeline.generator.model, 'state_memory', None), lora)
        pipeline.is_lora_enabled = True
        print(f'[Checkpoint] LoRA={config.lora_ckpt}', flush=True)
    bank = getattr(pipeline.generator.model, 'state_memory', None)
    if expect_local_kv:
        if bank is not None or not getattr(pipeline.generator, 'local_kv_only', False):
            raise RuntimeError('ours-no-memory requires local_kv_only with no memory encoder')
    elif expect_direct:
        if (bank is None or not getattr(bank, 'is_direct', False) or bank.write_policy != 'on_commit'
                or bank.write_sink or not bank.memory_recache):
            raise RuntimeError('ours-on-commit requires a restored on_commit/no-sink direct bank with recache')
    pipeline.disable_memory_recache = False
    print(f'[MemoryRecache] encoder={type(bank).__name__}; '
          f'checkpoint={getattr(bank, "memory_recache", False)}; '
          f'write_policy={getattr(bank, "write_policy", None)}', flush=True)


def write_video(video, path, frames, fps):
    import imageio.v2 as imageio
    import torch
    if tuple(video.shape) != (1, frames, 3, 480, 832):
        raise RuntimeError(f'Unexpected video shape: {tuple(video.shape)}')
    with imageio.get_writer(str(path), fps=fps, codec='libx264', quality=8, macro_block_size=None) as stream:
        for frame in video[0]:
            if not torch.isfinite(frame).all():
                raise RuntimeError('Pipeline returned non-finite pixels')
            pixels = frame.float().clamp(0, 1).mul(255).to(torch.uint8).cpu()
            stream.append_data(pixels.permute(1, 2, 0).contiguous().numpy())


def release(pipeline):
    if getattr(getattr(pipeline, 'generator', None), 'direct_memory', False):
        from utils.stream_cache import release_direct_pipeline_cache
        release_direct_pipeline_cache(pipeline)
    for name in ('kv_cache1', 'crossattn_cache', 'kv_bank1'):
        if hasattr(pipeline, name):
            setattr(pipeline, name, None)
    pipeline.vae.model.clear_cache()


def generate_one(pipeline, task, args, device, run_id):
    import torch
    output = Path(args.output_folder)
    temporary = output / '_metadata/partial' / task['filename']
    frames = 4 * NUM_OUTPUT_FRAMES - 3
    try:
        set_seed(task['seed'])
        noise = make_noise(task['seed']).to(device=device, dtype=torch.bfloat16)
        video = pipeline.inference(noise=noise, text_prompts_list=[[p] for p in task['prompts']],
                                   switch_frame_indices=list(SWITCH_FRAME_INDICES), return_latents=False)
        del noise
        write_video(video, temporary, frames, args.fps)
        del video
        BOOK.validate_video(temporary, frames, args.fps)
        BOOK.publish_video(output, task, run_id, temporary, frames, args.fps)
    finally:
        temporary.unlink(missing_ok=True)
        release(pipeline)


def worker(rank, tasks, config, args, run_id, events):
    log_path = Path(args.output_folder) / '_metadata' / f'worker-{rank}.log'
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_tokens[rank]
                SHARED.activate_repository(args.repo_dir)
                os.chdir(args.assets_root)
                import torch
                import cv2
                torch.set_num_threads(1)
                cv2.setNumThreads(1)
                torch.cuda.set_device(0)
                torch.set_grad_enabled(False)
                native = importlib.import_module('pipeline.interactive_causal_inference')
                for name in ('pipeline.interactive_causal_inference', 'utils.wan_wrapper'):
                    SHARED.check_origin(name, args.repo_dir)
                    print(f'[Source] {name}: {sys.modules[name].__file__}', flush=True)
                device = torch.device('cuda:0')
                print(f'[Init] {args.method}; GPU={args.gpu_tokens[rank]}; torch={torch.__version__}', flush=True)
                cfg = OmegaConf.create(config)
                pipeline = native.InteractiveCausalInferencePipeline(cfg, device=device)
                if args.method in ('ours-on-commit', 'ours-no-memory'):
                    load_project_checkpoint(pipeline, cfg, mmap=not args.no_mmap_checkpoint,
                              expect_direct=args.method == 'ours-on-commit',
                              expect_local_kv=args.method == 'ours-no-memory')
                else:
                    SHARED.load_checkpoints(pipeline, cfg, mmap=not args.no_mmap_checkpoint)
                if cfg.get('adapter'):
                    SHARED.check_origin('utils.lora_utils', args.repo_dir)
                pipeline.eval().to(dtype=torch.bfloat16)
                pipeline.text_encoder.to(device=device)
                pipeline.generator.to(device=device)
                pipeline.vae.to(device=device)
                events.put(('ready', rank, len(tasks)))
                for task in tasks:
                    print(f'[Sample] id={task["id"]} prompt={task["prompt_index"]} sample={task["sample_index"]} '
                          f'seed={task["seed"]}', flush=True)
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
    print(f'{args.method}: {len(tasks)} videos = {manifest["benchmark"]["prompt_rows"]} scripts x '
          f'{args.samples_per_prompt} samples; EMA={args.use_ema}; repo={args.repo_dir}')
    print(f'{manifest["pixel_frames"]} frames / {args.fps} FPS; switches {SWITCH_FRAME_INDICES} '
          f'(effective {manifest["effective_switch_frames"]}); shared per-video seeds, base_seed={args.seed}')
    print(f'Checkpoint: {config["generator_ckpt"]}' + (f'; LoRA: {config["lora_ckpt"]}' if config.get('lora_ckpt') else ''))
    if args.method in ('ours-on-commit', 'ours-no-memory'):
        print(f'Prompt-switch recache: {args.recache_mode}; checkpoint memory policy unchanged')
    print('Per GPU:', [len(s) for s in BOOK.partition_tasks(tasks, args.num_gpus)])
    print('Task plan SHA256 (identical across methods):', manifest['task_plan_sha256'])
    if 'reference_alignment' in manifest:
        alignment = manifest['reference_alignment']
        print(f'Reference alignment OK vs {alignment["method"]}: {alignment["matched_tasks"]} tasks incl. seeds')
    if missing:
        print('MISSING resources:\n' + '\n'.join(missing))
    if args.dry_run:
        print('DRY RUN: no model import, weight read or output write')
        return
    if int(os.getenv('WORLD_SIZE', '1')) > 1:
        raise ValueError('Run with python, not torchrun; this entry starts its own workers')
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
    print(f'Finished {len(tasks)} videos: {args.output_folder}/videos ({{prompt:03d}}-{{sample}}.mp4). No scoring was run.')


if __name__ == '__main__':
    main()
