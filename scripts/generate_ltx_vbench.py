"""Native LTX-Video 2B 0.9.6 dev VBench generation with reference-aligned first-five seeds."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import traceback

import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('ltx_vbench_bookkeeping', ROOT / 'utils/vbench_generation.py')
BOOK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BOOK)
CHECKPOINT_NAME = 'ltxv-2b-0.9.6-dev-04-25.safetensors'
NEGATIVE_PROMPT = 'worst quality, inconsistent motion, blurry, jittery, distorted'
OFFICIAL = dict(pipeline_type='base', checkpoint_path=CHECKPOINT_NAME, guidance_scale=3,
                stg_scale=1, rescaling_scale=0.7, skip_block_list=[19], num_inference_steps=40,
                stg_mode='attention_values', decode_timestep=0.05, decode_noise_scale=0.025,
                precision='bfloat16', sampler='from_checkpoint', stochastic_sampling=False)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ltx_dir', type=Path, default=ROOT.parent / 'LTX-Video')
    p.add_argument('--config_path', type=Path, help='Defaults to the official 0.9.6 dev YAML')
    p.add_argument('--checkpoint_path', type=Path, help='Local original 0.9.6 dev safetensors; not distilled')
    p.add_argument('--text_encoder_dir', type=Path, help='Local PixArt-XL-2-1024-MS root containing text_encoder/ and tokenizer/')
    p.add_argument('--reference_manifest', required=True, type=Path, help='Original 5/25-sample generation manifest')
    p.add_argument('--prompts_dir', type=Path, default=ROOT.parent / 'VBench/prompts')
    p.add_argument('--prompt_mode', choices=('raw', 'extended'), default='extended')
    p.add_argument('--extended_prompt_path', type=Path)
    p.add_argument('--original_prompt_path', type=Path)
    p.add_argument('--output_folder', required=True)
    p.add_argument('--num_gpus', type=int, default=8)
    p.add_argument('--num_frames', type=int, default=81, help='Decoded pixel frames, not Wan latent frames')
    p.add_argument('--width', type=int, default=768)
    p.add_argument('--height', type=int, default=512)
    p.add_argument('--fps', type=int, default=16, help='Both generation frame_rate and saved playback FPS')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--flickering_samples', type=int, choices=(5,), default=5)
    p.add_argument('--offload_to_cpu', action='store_true')
    p.add_argument('--max_videos', type=int, help='Smoke test only; reference checked before truncation')
    p.add_argument('--dry_run', action='store_true', help='Read-only plan, no model imports, weight reads or downloads')
    return p.parse_args(argv)


def text_assets(root):
    root = Path(root)
    encoder, tokenizer = root / 'text_encoder', root / 'tokenizer'
    files = [encoder / 'config.json', tokenizer / 'tokenizer_config.json', tokenizer / 'spiece.model']
    for name in ('special_tokens_map.json', 'added_tokens.json', 'tokenizer.json'):
        if (tokenizer / name).is_file():
            files.append(tokenizer / name)
    for weight_name in ('model.safetensors', 'pytorch_model.bin'):
        weight, index = encoder / weight_name, encoder / (weight_name + '.index.json')
        if weight.is_file():
            return files + [weight]
        if index.is_file():
            files.append(index)
            for name in sorted(set(json.loads(index.read_text())['weight_map'].values())):
                relative = Path(name)
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Unsafe text-encoder shard path')
                files.append(encoder / relative)
            return files
    return files + [encoder / 'model.safetensors']


def verify_reference(manifest, path):
    reference = json.loads(Path(path).read_text(encoding='utf-8'))
    if reference.get('smoke_test'):
        raise ValueError('Reference must be a complete benchmark plan')
    for key in ('benchmark', 'base_seed', 'pixel_frames', 'fps', 'codec', 'quality', 'dimensions'):
        if manifest[key] != reference.get(key):
            raise ValueError(f'Reference sampling mismatch: {key}')
    if manifest['prompts']['mode'] != reference.get('prompts', {}).get('mode', 'raw'):
        raise ValueError('Reference prompt mode mismatch')
    prior = {}
    for task in reference.get('tasks', []):
        index = task.get('sample_index')
        if type(index) is not int or index < 0:
            raise ValueError('Invalid reference sample index')
        if index >= 5:
            continue
        key = (task['prompt'], index)
        if key in prior:
            raise ValueError('Duplicate reference prompt/sample')
        prior[key] = task
    if len(prior) != len(manifest['tasks']):
        raise ValueError(f'Reference first-five count mismatch: {len(prior)} != {len(manifest["tasks"])}')
    for task in manifest['tasks']:
        old = prior.get((task['prompt'], task['sample_index']))
        if old is None:
            raise ValueError(f'Missing reference task: id={task["id"]}')
        for key in ('id', 'prompt', 'sample_index', 'seed', 'filename', 'dimensions'):
            if task[key] != old.get(key):
                raise ValueError(f'Reference task mismatch: id={task["id"]}, field={key}')
        if task.get('generation_prompt', task['prompt']) != old.get('generation_prompt', old['prompt']):
            raise ValueError(f'Reference task mismatch: id={task["id"]}, field=generation_prompt')
    if not all(isinstance(reference.get(k), int) and reference[k] > 0 for k in ('width', 'height')):
        raise ValueError('Reference is missing its output resolution')
    return dict(path=str(Path(path).resolve()), sha256=BOOK.file_digest(path), reference_tasks=len(reference['tasks']),
                matched_tasks=len(prior), sample_indices=list(range(5)), task_plan_sha256=BOOK.json_digest(manifest['tasks']),
                reference_resolution=[reference['width'], reference['height']],
                output_resolution=[manifest['width'], manifest['height']],
                resolution_policy='Explicit LTX resolution; only output resolution is exempt from cross-model protocol matching')


def prepare_plan(args):
    args.ltx_dir = args.ltx_dir.resolve(strict=True)
    args.reference_manifest = args.reference_manifest.resolve(strict=True)
    args.prompts_dir = args.prompts_dir.resolve(strict=True)
    args.config_path = (args.config_path or args.ltx_dir / 'configs/ltxv-2b-0.9.6-dev.yaml').resolve(strict=True)
    args.checkpoint_path = (args.checkpoint_path or args.ltx_dir / 'checkpoints' / CHECKPOINT_NAME).resolve()
    args.text_encoder_dir = (args.text_encoder_dir or args.ltx_dir / 'checkpoints/PixArt-XL-2-1024-MS').resolve()
    args.output_folder = str(Path(args.output_folder).resolve())
    if min(args.num_gpus, args.num_frames, args.width, args.height, args.fps) < 1 or not 0 <= args.seed < 2 ** 32:
        raise ValueError('Positive geometry, GPU/FPS counts and seed in [0, 2**32) required')
    if args.width % 32 or args.height % 32 or (args.num_frames - 1) % 8:
        raise ValueError('Native LTX requires dimensions divisible by 32 and decoded frame count 8n+1; no implicit padding/cropping')
    if args.max_videos is not None and args.max_videos <= 0:
        raise ValueError('max_videos must be positive')
    loaded = yaml.safe_load(args.config_path.read_text())
    if any(loaded.get(k) != v for k, v in OFFICIAL.items()):
        raise ValueError('Keep the official ltxv-2b-0.9.6-dev configuration; distilled/other versions are not supported here')
    if args.checkpoint_path.name != CHECKPOINT_NAME:
        raise ValueError(f'Expected original full model filename: {CHECKPOINT_NAME}')
    sources = sorted((args.ltx_dir / 'ltx_video').rglob('*.py'))
    if not (args.ltx_dir / 'ltx_video/inference.py').is_file():
        raise FileNotFoundError('Missing official LTX pipeline factory')
    tasks = BOOK.plan_tasks(args.prompts_dir, seed=args.seed, flickering_samples=5)
    prompts = dict(mode='raw')
    if args.prompt_mode == 'extended':
        extended = args.extended_prompt_path or ROOT.parent / 'Self-Forcing/prompts/vbench/all_dimension_extended.txt'
        original = args.original_prompt_path or extended.with_name('all_dimension.txt')
        tasks, prompts = BOOK.attach_extended_prompts(tasks, original, extended, args.prompts_dir / 'all_dimension.txt')
    elif args.extended_prompt_path or args.original_prompt_path:
        raise ValueError('Extended mapping requires prompt_mode=extended')
    files = [args.checkpoint_path, *text_assets(args.text_encoder_dir)]
    resources = [BOOK.artifact_identity(p) if p.is_file() else dict(path=str(p), missing=True) for p in files]
    missing = [r['path'] for r in resources if r.get('missing')]
    native = dict(OFFICIAL, height=args.height, width=args.width, num_frames=args.num_frames, frame_rate=args.fps,
                  text_encoder_model_name_or_path=str(args.text_encoder_dir), checkpoint_path=str(args.checkpoint_path),
                  negative_prompt=NEGATIVE_PROMPT, enhance_prompt=False, text_encoder_max_tokens=256,
                  num_images_per_prompt=1, offload_to_cpu=args.offload_to_cpu,
                  mixed_precision=False, vae_per_channel_normalize=True, image_cond_noise_scale=0.15)
    manifest = dict(schema=1, benchmark='VBench-1', method='ltxv-2b-0.9.6-dev', backend='official_ltx_video',
                    repo_dir=str(args.ltx_dir), config_path=str(args.config_path), sampling=native, resources=resources,
                    use_ema=False, base_seed=args.seed, prompts=prompts, pixel_frames=args.num_frames,
                    latent_frames=(args.num_frames - 1) // 8 + 1, width=args.width, height=args.height, fps=args.fps,
                    dtype='bfloat16', codec='libx264', quality=8, flickering_samples=5,
                    dimensions=sorted(BOOK.DIMENSION_SUITES), decoder='official_ltx_vae',
                    seed_protocol='25-candidate canonical plan filtered to sample_index < 5, then verified against reference',
                    noise_protocol='Native LTX CUDA Generator seeded per video; Python/NumPy/torch also reset for decoder noise',
                    prompt_enhancement='disabled to preserve shared extended prompt text; native tokenizer context 256',
                    source_hashes={str(p.relative_to(args.ltx_dir)): BOOK.file_digest(p) for p in sources},
                    config_sha256=BOOK.file_digest(args.config_path), controller_sha256=BOOK.file_digest(Path(__file__)),
                    bookkeeping_sha256=BOOK.file_digest(ROOT / 'utils/vbench_generation.py'),
                    smoke_test=args.max_videos is not None, tasks=tasks)
    manifest['reference_alignment'] = verify_reference(manifest, args.reference_manifest)
    if missing and not args.dry_run:
        raise FileNotFoundError('Missing local LTX/T5 resources; no downloads are started:\n' + '\n'.join(missing))
    if args.max_videos is not None:
        manifest['tasks'] = tasks[:args.max_videos]
    manifest['task_plan_sha256'] = BOOK.json_digest(manifest['tasks'])
    return manifest, missing


def activate_repository(repo):
    for name, module in list(sys.modules.items()):
        if name == 'ltx_video' or name.startswith('ltx_video.'):
            origin = getattr(module, '__file__', None)
            if not origin or repo not in Path(origin).resolve().parents:
                raise RuntimeError(f'Non-native LTX module already imported: {name}')
    sys.path[:] = [str(repo)] + [p for p in sys.path if p and Path(p).resolve() not in (ROOT, ROOT / 'scripts', repo)]
    os.chdir(repo)


def verify_origins(repo):
    for name in ('ltx_video.inference', 'ltx_video.pipelines.pipeline_ltx_video',
                 'ltx_video.models.transformers.transformer3d', 'ltx_video.models.autoencoders.causal_video_autoencoder'):
        module = sys.modules.get(name)
        origin = getattr(module, '__file__', None)
        if not origin or repo not in Path(origin).resolve().parents:
            raise RuntimeError(f'LTX import isolation violated: {name} from {origin}')
        print(f'[Source] {name}: {origin}', flush=True)


def write_video(video, path, args):
    import imageio.v2 as imageio
    import torch
    if tuple(video.shape) != (1, 3, args.num_frames, args.height, args.width):
        raise ValueError(f'Unexpected native LTX shape: {tuple(video.shape)}')
    with imageio.get_writer(str(path), fps=args.fps, codec='libx264', quality=8, macro_block_size=None) as writer:
        for frame in video[0].permute(1, 2, 3, 0):
            if not torch.isfinite(frame).all() or frame.min() < 0 or frame.max() > 1:
                raise ValueError('Invalid native LTX pixels')
            writer.append_data(frame.float().mul(255).to(torch.uint8).cpu().numpy())


def generate_one(pipeline, task, args, run_id, skip_strategy):
    import numpy as np
    import torch
    seed = task['seed']
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device='cuda:0').manual_seed(seed)
    config = {k: v for k, v in OFFICIAL.items() if k in ('guidance_scale', 'stg_scale', 'rescaling_scale',
              'skip_block_list', 'num_inference_steps', 'decode_timestep', 'decode_noise_scale', 'stochastic_sampling')}
    temporary = Path(args.output_folder) / '_metadata/partial' / f'{task["id"]}.mp4'
    try:
        result = pipeline(**config, prompt=task.get('generation_prompt', task['prompt']), negative_prompt=NEGATIVE_PROMPT,
                          skip_layer_strategy=skip_strategy, height=args.height, width=args.width,
                          num_frames=args.num_frames, frame_rate=args.fps, generator=generator,
                          output_type='pt', return_dict=True, num_images_per_prompt=1, text_encoder_max_tokens=256,
                          media_items=None, conditioning_items=None, is_video=True, vae_per_channel_normalize=True,
                          image_cond_noise_scale=0.15, mixed_precision=False, offload_to_cpu=args.offload_to_cpu,
                          device=torch.device('cuda:0'), enhance_prompt=False)
        write_video(result.images, temporary, args)
        del result
        BOOK.validate_video(temporary, args.num_frames, args.fps, width=args.width, height=args.height)
        BOOK.publish_video(args.output_folder, task, run_id, temporary, args.num_frames, args.fps)
    finally:
        temporary.unlink(missing_ok=True)


def worker(rank, tasks, config, args, run_id, events):
    log_path = Path(args.output_folder) / '_metadata' / f'worker-{rank}.log'
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_tokens[rank]
                os.environ['HF_HUB_OFFLINE'] = '1'
                os.environ['TRANSFORMERS_OFFLINE'] = '1'
                activate_repository(args.ltx_dir)
                import torch
                import cv2
                from ltx_video.inference import create_ltx_video_pipeline
                from ltx_video.utils.skip_layer_strategy import SkipLayerStrategy
                torch.set_num_threads(1)
                cv2.setNumThreads(1)
                torch.cuda.set_device(0)
                torch.set_grad_enabled(False)
                verify_origins(args.ltx_dir)
                pipeline = create_ltx_video_pipeline(ckpt_path=str(args.checkpoint_path), precision=OFFICIAL['precision'],
                            text_encoder_model_name_or_path=str(args.text_encoder_dir), sampler=OFFICIAL['sampler'],
                            device=torch.device('cuda:0'), enhance_prompt=False)
                for module in (pipeline.transformer, pipeline.vae, pipeline.text_encoder):
                    module.eval()
                print(f'[Model] Native 0.9.6 dev; 40 steps; CFG=3/STG=1; frame_rate={args.fps}; enhancement off', flush=True)
                events.put(('ready', rank, len(tasks)))
                for task in tasks:
                    print(f'[Sample] id={task["id"]}; sample={task["sample_index"]}; seed={task["seed"]}', flush=True)
                    generate_one(pipeline, task, args, run_id, SkipLayerStrategy.AttentionValues)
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
    tasks, aligned = manifest['tasks'], manifest['reference_alignment']
    print(f'LTX-Video 2B 0.9.6 dev: {len(tasks)} videos, {args.width}x{args.height}, {args.num_frames} decoded frames / {args.fps} FPS')
    print(f'Reference first-five alignment OK: {aligned["matched_tasks"]}/{aligned["reference_tasks"]}; prompt/seed/name unchanged')
    print(f'Resolution: reference {aligned["reference_resolution"]} -> LTX {aligned["output_resolution"]} (explicit difference)')
    print('Native sampler: 40 steps, CFG=3, STG=1, rescale=0.7; prompt enhancement disabled')
    print('Per GPU:', [len(p) for p in BOOK.partition_tasks(tasks, args.num_gpus)])
    print('Task plan SHA256:', manifest['task_plan_sha256'])
    if missing:
        print('MISSING local resources:\n' + '\n'.join(missing))
    if args.dry_run:
        print('DRY RUN: no model imports, weight reads, downloads or output writes')
        return
    if sys.version_info < (3, 10):
        raise RuntimeError('The official LTX-Video repository requires Python >= 3.10')
    if int(os.getenv('WORLD_SIZE', '1')) > 1:
        raise ValueError('Run with python/bash, not torchrun')
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < args.num_gpus:
        raise RuntimeError(f'Requested {args.num_gpus} GPUs; visible={torch.cuda.device_count()}')
    visible = os.getenv('CUDA_VISIBLE_DEVICES')
    tokens = visible.split(',') if visible is not None else [str(i) for i in range(torch.cuda.device_count())]
    args.gpu_tokens = [token.strip() for token in tokens[:args.num_gpus]]
    if len(set(args.gpu_tokens)) != args.num_gpus or any(not t or t == '-1' for t in args.gpu_tokens):
        raise ValueError('Invalid visible GPU mapping')
    versions = {}
    for package in ('diffusers', 'transformers', 'huggingface-hub', 'imageio', 'safetensors'):
        versions[package] = importlib.metadata.version(package)
    manifest.update(torch_version=str(torch.__version__), cuda_version=torch.version.cuda, package_versions=versions,
                    gpu_types=sorted({torch.cuda.get_device_name(i) for i in range(args.num_gpus)}))
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    sys.path.insert(0, str(ROOT))
    from inference.stream_long.inference_vbench import run_workers
    with BOOK.run_lock(args.output_folder):
        run_id = BOOK.prepare_run(args.output_folder, manifest)
        pending = [t for t in tqdm(tasks, desc='Verify resume', unit='video') if not BOOK.completed_task(args.output_folder, t, run_id)]
        if pending:
            run_workers(BOOK.partition_tasks(pending, args.num_gpus), {}, args, run_id,
                        len(tasks), len(tasks) - len(pending), target=worker)
    print(f'Finished {len(tasks)} videos: {args.output_folder}/videos. No scoring was run.')


if __name__ == '__main__':
    main()
