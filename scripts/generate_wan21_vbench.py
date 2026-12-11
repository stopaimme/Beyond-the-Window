"""Original bidirectional Wan2.1-T2V-1.3B with VBench seeds verified against an existing 5/25-sample run."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import sys
import traceback

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('wan_benchmark_shared', ROOT / 'scripts/generate_longlive_vbench.py')
SHARED = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(SHARED)
BOOK = SHARED.BOOK


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wan_dir', type=Path, default=ROOT.parent / 'Wan2.1')
    p.add_argument('--ckpt_dir', type=Path, default=ROOT / 'wan_models/Wan2.1-T2V-1.3B',
                   help='Original official model directory, not an AR checkpoint or LoRA')
    p.add_argument('--reference_manifest', type=Path, required=True,
                   help='Old generation manifest; select sample_index 0..4 for every prompt')
    p.add_argument('--prompts_dir', type=Path, default=ROOT.parent / 'VBench/prompts')
    p.add_argument('--prompt_mode', choices=('raw', 'extended'), default='extended')
    p.add_argument('--extended_prompt_path', type=Path)
    p.add_argument('--original_prompt_path', type=Path)
    p.add_argument('--output_folder', required=True)
    p.add_argument('--num_gpus', type=int, default=8)
    p.add_argument('--num_output_frames', type=int, default=21,
                   help='Latent-frame convention shared with this project; 21 -> 81 decoded frames for native Wan frame_num')
    p.add_argument('--fps', type=int, default=16)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--flickering_samples', type=int, choices=(5,), default=5)
    p.add_argument('--sample_solver', choices=('unipc', 'dpm++'), default='unipc')
    p.add_argument('--sample_steps', type=int, default=50)
    p.add_argument('--sample_shift', type=float, default=8., help='README-recommended 1.3B example value')
    p.add_argument('--sample_guide_scale', type=float, default=6., help='README-recommended 1.3B guidance')
    p.add_argument('--offload_model', choices=('on', 'off'), default='on')
    p.add_argument('--t5_cpu', action='store_true')
    p.add_argument('--max_videos', type=int, help='Smoke test only, reference checked before truncation')
    p.add_argument('--dry_run', action='store_true', help='No torch/model imports, weights read, output writes or downloads')
    return p.parse_args(argv)


def asset_files(checkpoint_dir):
    root = Path(checkpoint_dir)
    names = ('config.json', 'models_t5_umt5-xxl-enc-bf16.pth', 'Wan2.1_VAE.pth',
             'google/umt5-xxl/tokenizer_config.json', 'google/umt5-xxl/special_tokens_map.json', 'google/umt5-xxl/spiece.model')
    files = [root / name for name in names]
    index = root / 'diffusion_pytorch_model.safetensors.index.json'
    if index.is_file():
        files.append(index)
        for name in sorted(set(json.loads(index.read_text())['weight_map'].values())):
            shard = (root / name).resolve()
            if root.resolve() not in shard.parents:
                raise ValueError('Unsafe shard path in model index')
            files.append(shard)
    else:
        files.append(root / 'diffusion_pytorch_model.safetensors')
    return files


def verify_reference(manifest, path):
    reference = json.loads(Path(path).read_text(encoding='utf-8'))
    if reference.get('smoke_test'):
        raise ValueError('Reference must be a complete generation plan, not a smoke test')
    for field in ('benchmark', 'base_seed', 'num_output_frames', 'pixel_frames', 'width', 'height', 'fps', 'codec', 'quality', 'dimensions'):
        if manifest[field] != reference.get(field):
            raise ValueError(f'Reference sampling mismatch: {field}')
    if reference.get('prompts', {}).get('mode', 'raw') != manifest['prompts']['mode']:
        raise ValueError('Reference prompt mode mismatch')
    previous = {}
    for task in reference.get('tasks', []):
        sample = task.get('sample_index')
        if type(sample) is not int or sample < 0:
            raise ValueError('Invalid reference sample index')
        if sample >= 5:
            continue
        key = (task['prompt'], sample)
        if key in previous:
            raise ValueError('Duplicate prompt/sample pair in reference')
        previous[key] = task
    if len(previous) != len(manifest['tasks']):
        raise ValueError(f'Reference first-five count mismatch: {len(previous)} != {len(manifest["tasks"])}')
    for task in manifest['tasks']:
        key = (task['prompt'], task['sample_index'])
        prior = previous.get(key)
        if prior is None:
            raise ValueError(f'Missing reference task: id={task["id"]}')
        for field in ('id', 'prompt', 'sample_index', 'seed', 'filename', 'dimensions'):
            if task[field] != prior.get(field):
                raise ValueError(f'Reference task mismatch: id={task["id"]}, field={field}')
        if task.get('generation_prompt', task['prompt']) != prior.get('generation_prompt', prior['prompt']):
            raise ValueError(f'Reference task mismatch: id={task["id"]}, field=generation_prompt')
    return dict(path=str(Path(path).resolve()), sha256=BOOK.file_digest(path),
                reference_tasks=len(reference['tasks']), matched_tasks=len(previous), selected_sample_indices=list(range(5)),
                task_plan_sha256=BOOK.json_digest(manifest['tasks']))


def prepare_plan(args):
    args.wan_dir = args.wan_dir.resolve(strict=True)
    args.ckpt_dir = args.ckpt_dir.resolve(strict=True)
    args.prompts_dir = args.prompts_dir.resolve(strict=True)
    args.reference_manifest = args.reference_manifest.resolve(strict=True)
    args.output_folder = str(Path(args.output_folder).resolve())
    if min(args.num_gpus, args.num_output_frames, args.fps, args.sample_steps) < 1 or not 0 <= args.seed < 2 ** 32:
        raise ValueError('Positive GPU/frame/FPS/step counts and seed in [0, 2**32) required')
    if (not math.isfinite(args.sample_shift) or args.sample_shift <= 0
            or not math.isfinite(args.sample_guide_scale) or args.sample_guide_scale < 0):
        raise ValueError('Invalid diffusion shift or guidance scale')
    if args.max_videos is not None and args.max_videos <= 0:
        raise ValueError('max_videos must be positive')
    for name in ('wan/text2video.py', 'wan/modules/model.py', 'wan/configs/wan_t2v_1_3B.py'):
        if not (args.wan_dir / name).is_file():
            raise FileNotFoundError(f'Missing native Wan source: {args.wan_dir / name}')
    config = json.loads((args.ckpt_dir / 'config.json').read_text())
    expected = dict(model_type='t2v', dim=1536, num_heads=12, num_layers=30, in_dim=16, out_dim=16)
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError('Expected original bidirectional Wan2.1-T2V-1.3B model configuration')
    tasks = BOOK.plan_tasks(args.prompts_dir, seed=args.seed, flickering_samples=5)
    prompts = dict(mode='raw')
    if args.prompt_mode == 'extended':
        extended = args.extended_prompt_path or ROOT.parent / 'Self-Forcing/prompts/vbench/all_dimension_extended.txt'
        original = args.original_prompt_path or extended.with_name('all_dimension.txt')
        tasks, prompts = BOOK.attach_extended_prompts(tasks, original, extended, args.prompts_dir / 'all_dimension.txt')
    elif args.extended_prompt_path or args.original_prompt_path:
        raise ValueError('Extended prompt mapping requires prompt_mode=extended')
    sources = sorted((args.wan_dir / 'wan').rglob('*.py'))
    files = asset_files(args.ckpt_dir)
    resources = [BOOK.artifact_identity(p) if p.is_file() else dict(path=str(p), missing=True) for p in files]
    missing = [r['path'] for r in resources if r.get('missing')]
    if missing and not args.dry_run:
        raise FileNotFoundError('Missing Wan resources; no downloads are started:\n' + '\n'.join(missing))
    native = dict(size=[832, 480], frame_num=4 * args.num_output_frames - 3,
                  shift=args.sample_shift, sample_solver=args.sample_solver, sampling_steps=args.sample_steps,
                  guide_scale=args.sample_guide_scale, offload_model=args.offload_model == 'on', t5_cpu=args.t5_cpu,
                  n_prompt='official config default', prompt_extension=False)
    manifest = dict(schema=1, benchmark='VBench-1', method='wan2.1-t2v-1.3b', backend='official_wan21_bidirectional',
                    repo_dir=str(args.wan_dir), checkpoint_dir=str(args.ckpt_dir), model_config=config, sampling=native,
                    resources=resources, use_ema=False, lora=None, base_seed=args.seed,
                    seed_protocol='canonical 25-candidate plan filtered by sample_index < 5; matched to reference manifest',
                    noise_protocol='official Wan per-video CUDA Generator; float32 latent [16,T,60,104]',
                    prompts=prompts, num_output_frames=args.num_output_frames, pixel_frames=native['frame_num'],
                    width=832, height=480, fps=args.fps, dtype='bfloat16', noise_dtype='float32', decoder='official_full_vae',
                    codec='libx264', quality=8, flickering_samples=5, dimensions=sorted(BOOK.DIMENSION_SUITES),
                    source_hashes={str(p.relative_to(args.wan_dir)): BOOK.file_digest(p) for p in sources},
                    controller_sha256=BOOK.file_digest(Path(__file__)),
                    shared_controller_sha256=BOOK.file_digest(ROOT / 'scripts/generate_longlive_vbench.py'),
                    bookkeeping_sha256=BOOK.file_digest(ROOT / 'utils/vbench_generation.py'),
                    smoke_test=args.max_videos is not None, tasks=tasks)
    manifest['reference_alignment'] = verify_reference(manifest, args.reference_manifest)
    if args.max_videos is not None:
        manifest['tasks'] = tasks[:args.max_videos]
    manifest['task_plan_sha256'] = BOOK.json_digest(manifest['tasks'])
    return manifest, missing


def verify_origins(repo):
    for name in ('wan', 'wan.text2video', 'wan.modules.model', 'wan.modules.vae', 'wan.configs.wan_t2v_1_3B'):
        SHARED.check_origin(name, repo)
        print(f'[Source] {name}: {sys.modules[name].__file__}', flush=True)


def generate_one(pipeline, task, args, run_id):
    import numpy as np
    import torch
    seed = task['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    output = Path(args.output_folder)
    temporary = output / '_metadata/partial' / f'{task["id"]}.mp4'
    try:
        video = pipeline.generate(input_prompt=task.get('generation_prompt', task['prompt']), size=(832, 480),
                                  frame_num=4 * args.num_output_frames - 3, shift=args.sample_shift,
                                  sample_solver=args.sample_solver, sampling_steps=args.sample_steps,
                                  guide_scale=args.sample_guide_scale, seed=seed, offload_model=args.offload_model == 'on')
        expected = (3, 4 * args.num_output_frames - 3, 480, 832)
        if video is None or tuple(video.shape) != expected:
            raise ValueError(f'Unexpected native Wan output shape; expected {expected}')
        if not torch.isfinite(video).all() or video.min() < -1 or video.max() > 1:
            raise ValueError('Native Wan returned invalid pixels')
        SHARED.write_video(video.permute(1, 0, 2, 3).unsqueeze(0).add(1).mul(.5), temporary,
                           expected[1], args.fps)
        del video
        BOOK.validate_video(temporary, expected[1], args.fps)
        BOOK.publish_video(output, task, run_id, temporary, expected[1], args.fps)
    finally:
        temporary.unlink(missing_ok=True)


def worker(rank, tasks, config, args, run_id, events):
    log_path = Path(args.output_folder) / '_metadata' / f'worker-{rank}.log'
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_tokens[rank]
                SHARED.activate_repository(args.wan_dir)
                import torch
                from wan.text2video import WanT2V
                from wan.configs.wan_t2v_1_3B import t2v_1_3B
                torch.set_num_threads(1)
                torch.set_grad_enabled(False)
                torch.cuda.set_device(0)
                verify_origins(args.wan_dir)
                pipeline = WanT2V(config=t2v_1_3B, checkpoint_dir=str(args.ckpt_dir), device_id=0, rank=0,
                                  t5_fsdp=False, dit_fsdp=False, use_usp=False, t5_cpu=args.t5_cpu)
                print(f'[Model] Official bidirectional WanT2V; {args.sample_steps} steps; shift={args.sample_shift}; '
                      f'guidance={args.sample_guide_scale}; negative prompt={pipeline.sample_neg_prompt!r}', flush=True)
                events.put(('ready', rank, len(tasks)))
                for task in tasks:
                    print(f'[Sample] id={task["id"]}; sample_index={task["sample_index"]}; seed={task["seed"]}', flush=True)
                    generate_one(pipeline, task, args, run_id)
                    events.put(('done', rank, task['id']))
            except BaseException:
                traceback.print_exc()
                raise
    except BaseException as exc:
        events.put(('error', rank, f'{type(exc).__name__}: {exc}; see {log_path}'))
        raise


def main(argv=None):
    args = parse_args(argv)
    manifest, missing = prepare_plan(args)
    tasks = manifest['tasks']
    aligned = manifest['reference_alignment']
    print(f'Original bidirectional Wan2.1-T2V-1.3B: {len(tasks)} videos; {manifest["pixel_frames"]} frames / {args.fps} FPS')
    print(f'Official Wan pipeline: {args.sample_solver}, {args.sample_steps} steps, shift={args.sample_shift}, guidance={args.sample_guide_scale}; no AR checkpoint/LoRA')
    print(f'Reference first-five alignment OK: {aligned["matched_tasks"]}/{aligned["reference_tasks"]} tasks; sample indices 0..4, seeds/prompts/names unchanged')
    print('Per GPU:', [len(part) for part in BOOK.partition_tasks(tasks, args.num_gpus)])
    print('Task plan SHA256:', manifest['task_plan_sha256'])
    print('Checkpoint directory:', args.ckpt_dir)
    if missing:
        print('MISSING resources:\n' + '\n'.join(missing))
    if args.dry_run:
        print('DRY RUN: no model imports, weight reads, output writes or downloads')
        return
    if int(os.getenv('WORLD_SIZE', '1')) > 1:
        raise ValueError('Use python/bash, not torchrun; independent workers are started here')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.num_gpus:
        raise RuntimeError(f'Requested {args.num_gpus} GPUs; visible={torch.cuda.device_count()}')
    visible = os.getenv('CUDA_VISIBLE_DEVICES')
    tokens = visible.split(',') if visible is not None else [str(i) for i in range(torch.cuda.device_count())]
    args.gpu_tokens = [t.strip() for t in tokens[:args.num_gpus]]
    if len(set(args.gpu_tokens)) != args.num_gpus or any(not t or t == '-1' for t in args.gpu_tokens):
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
            run_workers(BOOK.partition_tasks(pending, args.num_gpus), {}, args, run_id,
                        len(tasks), len(tasks) - len(pending), target=worker)
    print(f'Finished {len(tasks)} videos: {args.output_folder}/videos. No evaluation or filtering was run.')


if __name__ == '__main__':
    main()
