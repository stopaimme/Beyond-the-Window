"""VBench-1 video sampling: one independent inference process per visible GPU."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) in sys.path:
    sys.path.remove(str(ROOT))
sys.path.insert(0, str(ROOT))

import argparse
from contextlib import redirect_stderr, redirect_stdout
import multiprocessing as mp
import os
from queue import Empty
import traceback

from omegaconf import OmegaConf
from tqdm import tqdm

from utils.vbench_generation import (
    DIMENSION_SUITES, artifact_identity, attach_extended_prompts, completed_task, partition_tasks,
    plan_tasks, plan_prompt_file, prepare_run, publish_video, run_lock, validate_video,
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config_path', required=True, help='Matching inference YAML, not a training YAML')
    parser.add_argument('--checkpoint_path', required=True)
    parser.add_argument('--lora_ckpt')
    parser.add_argument('--prompts_dir', default=str(ROOT.parent / 'VBench' / 'prompts'))
    parser.add_argument('--prompt_file', type=Path, help='Custom TXT, one prompt per nonempty line; not VBench scoring')
    parser.add_argument('--paired_memory_outputs', action='store_true', help='With prompt_file, generate memory-on/zero-addition pairs on the same worker with identical seeds')
    parser.add_argument('--prompt_mode', choices=('raw', 'extended'), default='raw')
    parser.add_argument('--extended_prompt_path', type=Path)
    parser.add_argument('--original_prompt_path', type=Path, help='Original lines paired with extended_prompt_path; defaults to its sibling all_dimension.txt')
    parser.add_argument('--output_folder', required=True, help='Creates videos/ and _metadata/ underneath')
    parser.add_argument('--num_gpus', type=int, default=4, help='First N visible GPUs; respects CUDA_VISIBLE_DEVICES')
    parser.add_argument('--num_output_frames', type=int, default=21, help='Latent frames: 21 -> 81 pixel frames')
    parser.add_argument('--output_pixel_frames', type=int, help='Keep this many leading decoded frames at the original FPS')
    parser.add_argument('--fps', type=int, default=16, help='Output playback rate')
    parser.add_argument('--seed', type=int, default=42, help='Base seed for the recorded unique per-video seeds')
    parser.add_argument('--dimensions', nargs='+', choices=sorted(DIMENSION_SUITES))
    parser.add_argument('--flickering_samples', type=int, choices=(5, 25), default=25,
                        help='Videos per flickering prompt: 5 for the long benchmark protocol, 25 for legacy candidate filtering')
    parser.add_argument('--max_videos', type=int, help='Smoke-test only; use a separate output directory')
    parser.add_argument('--one_video_per_prompt', action='store_true', help='Keep sample_index=0; not the standard 5/25-sample scoring protocol')
    parser.add_argument('--gate_statistics', action='store_true', help='Record all-token VDA write logits, gate/gamma distributions and saturation')
    parser.add_argument('--zero_memory_output', action='store_true',
                        help='Zero only the post-projection additive memory output; keep local/SWA gates and memory reads/writes')
    parser.add_argument('--decode_chunk_size', type=int, default=21)
    parser.add_argument('--low_memory', choices=('auto', 'on', 'off'), default='auto')
    parser.add_argument('--no_mmap_checkpoint', action='store_true', help='For legacy checkpoints not saved with zip serialization')
    ema = parser.add_mutually_exclusive_group()
    ema.add_argument('--use_ema', action='store_true', dest='use_ema')
    ema.add_argument('--no_ema', action='store_false', dest='use_ema')
    parser.set_defaults(use_ema=None)
    parser.add_argument('--dry_run', action='store_true', help='Validate files and print workload; no GPU/model load or writes')
    return parser.parse_args(argv)


def prepare_plan(args):
    for name in ('num_gpus', 'num_output_frames', 'fps', 'decode_chunk_size'):
        if getattr(args, name) <= 0:
            raise ValueError(f'{name} must be positive')
    if not 0 <= args.seed < 2 ** 32:
        raise ValueError('seed must be in [0, 2**32)')
    config = OmegaConf.load(args.config_path)
    if int(config.num_frame_per_block) <= 0 or args.num_output_frames % int(config.num_frame_per_block):
        raise ValueError('num_output_frames must be divisible by num_frame_per_block')
    config.generator_ckpt = str(Path(args.checkpoint_path).resolve(strict=True))
    config.num_output_frames = args.num_output_frames
    config.num_samples = 1
    config.seed = args.seed
    config.distributed = False
    config.use_ema = config.get('use_ema', False) if args.use_ema is None else args.use_ema
    if args.lora_ckpt:
        config.lora_ckpt = str(Path(args.lora_ckpt).resolve(strict=True))
    if config.get('adapter') and not config.get('lora_ckpt'):
        raise ValueError('Evaluation with LoRA requires a trained lora_ckpt')
    if args.output_pixel_frames is not None and not 0 < args.output_pixel_frames <= 4 * args.num_output_frames - 3:
        raise ValueError('output_pixel_frames must be positive and no larger than the decoded video')
    if args.paired_memory_outputs:
        if args.prompt_file is None or args.zero_memory_output:
            raise ValueError('paired_memory_outputs requires prompt_file and cannot combine with zero_memory_output')
        if args.max_videos is not None and args.max_videos % 2:
            raise ValueError('max_videos must be even to preserve complete pairs')
    if args.zero_memory_output or args.paired_memory_outputs:
        memory = config.get('memory_kwargs', {})
        if (not config.get('model_kwargs', {}).get('direct_memory', False)
                or not memory.get('enabled', False) or memory.get('type') != 'direct'
                or memory.get('output_projection') not in ('separate_zero', 'separate_random')):
            raise ValueError('Memory ablation requires enabled direct memory with separate output projection')
    if args.gate_statistics:
        memory = config.get('memory_kwargs', {})
        if (not config.get('model_kwargs', {}).get('direct_memory', False)
                or not memory.get('enabled', False) or memory.get('type') != 'direct'
                or memory.get('state_type') != 'vda'
                or memory.get('vda_write_mode', 'sigmoid') not in ('sigmoid', 'scaled_exp', 'learned_layer_exp')):
            raise ValueError('--gate_statistics requires direct VDA sigmoid/scaled_exp/learned_layer_exp memory')
    prompt_info = None
    if args.prompt_file is not None:
        if (args.dimensions or args.prompt_mode != 'raw' or args.extended_prompt_path is not None
                or args.original_prompt_path is not None or args.flickering_samples != 25):
            raise ValueError('prompt_file cannot combine with VBench dimension/extended/flickering options')
        tasks, prompt_info = plan_prompt_file(args.prompt_file, args.seed, args.paired_memory_outputs)
    else:
        tasks = plan_tasks(args.prompts_dir, args.seed, args.dimensions,
                           flickering_samples=args.flickering_samples)
    if args.one_video_per_prompt:
        tasks = [task for task in tasks if task['sample_index'] == 0]
    if args.max_videos is not None:
        if args.max_videos <= 0:
            raise ValueError('max_videos must be positive')
        tasks = tasks[:args.max_videos]
    if not tasks:
        raise ValueError('No video tasks selected')
    if args.prompt_mode == 'extended':
        extended = args.extended_prompt_path or ROOT.parent / 'Self-Forcing/prompts/vbench/all_dimension_extended.txt'
        original = args.original_prompt_path or extended.with_name('all_dimension.txt')
        tasks, prompt_info = attach_extended_prompts(tasks, original, extended, Path(args.prompts_dir) / 'all_dimension.txt')
    elif args.extended_prompt_path is not None or args.original_prompt_path is not None:
        raise ValueError('Prompt mapping paths require --prompt_mode extended')
    fields = ('model_name', 'model_kwargs', 'memory_kwargs', 'denoising_step_list',
              'warp_denoising_step', 'num_frame_per_block', 'context_noise', 'adapter')
    plain = OmegaConf.to_container(config, resolve=True)
    model_config = {name: plain[name] for name in fields if name in plain}
    artifacts = dict(generator=artifact_identity(config.generator_ckpt))
    if config.get('lora_ckpt'):
        artifacts['lora'] = artifact_identity(config.lora_ckpt)
    manifest = dict(schema=1, benchmark='VBench-1', model_config=model_config,
                    checkpoints=artifacts, use_ema=bool(config.use_ema), base_seed=args.seed,
                    num_output_frames=args.num_output_frames, pixel_frames=4 * args.num_output_frames - 3,
                    width=832, height=480, fps=args.fps, dtype='bfloat16',
                    decode_chunk_size=args.decode_chunk_size, codec='libx264', quality=8,
                    dimensions=sorted(args.dimensions or DIMENSION_SUITES),
                    smoke_test=args.max_videos is not None, tasks=tasks)
    if config.get('model_kwargs', {}).get('direct_memory', False):
        manifest['context_cache_protocol'] = 'training_scheduler_v1'
    if args.flickering_samples != 25:
        manifest['flickering_samples'] = args.flickering_samples
    if prompt_info is not None:
        manifest['prompts'] = prompt_info
    if args.one_video_per_prompt:
        manifest['sampling_protocol'] = 'one_video_per_prompt_sample_index_0'
    if args.gate_statistics:
        manifest['gate_statistics'] = dict(schema=1, scope='all_fresh_clean_commits', quantiles='fixed_histogram_intervals')
    if args.zero_memory_output:
        manifest['memory_ablation'] = dict(schema=1, mode='zero_post_projection_addition',
                                          local_branch='unchanged', swa_gate='unchanged',
                                          memory_read_write='enabled')
    if args.prompt_file is not None:
        manifest.update(benchmark='Custom-prompts', dimensions=[],
                        sampling_protocol='one_seed_per_nonempty_line')
    if args.paired_memory_outputs:
        manifest['sampling_protocol'] = 'paired_memory_on_zero_same_seed_same_worker'
        manifest['memory_ablation'] = dict(schema=1, mode='paired_normal_and_zero_post_projection_addition',
                                          local_branch='unchanged', swa_gate='unchanged', memory_read_write='enabled')
    if args.output_pixel_frames is not None:
        manifest['raw_pixel_frames'] = manifest['pixel_frames']
        manifest['pixel_frames'] = args.output_pixel_frames
        manifest['trim'] = dict(mode='leading_frames', stop=args.output_pixel_frames)
    return plain, manifest


def enable_zero_memory_output(pipeline, enabled=True):
    """Set non-persistent inference flags after all checkpoint/LoRA loading."""
    bank = getattr(pipeline.generator.model, 'state_memory', None)
    if bank is None or not getattr(bank, 'is_direct', False) or not len(bank.layers):
        raise ValueError('Memory output ablation requires a direct memory bank')
    if any(layer.output_projection not in ('separate_zero', 'separate_random')
           or not hasattr(layer, 'output_proj') for layer in bank.layers):
        raise ValueError('Memory output ablation requires separate projection in every layer')
    for layer in bank.layers:
        layer.zero_additive_output = bool(enabled)
    print(f'[MemoryAblation] zero_additive_output={bool(enabled)} in {len(bank.layers)} layers; '
          'local/SWA gates, memory reads/writes and checkpoint weights unchanged', flush=True)




def generate_one(pipeline, task, args, device, low_memory, run_id):
    import torch
    from inference.stream_long.inference_long_stream import stream_decode_and_write
    from utils.misc import set_seed

    root = Path(args.output_folder)
    partial = root / '_metadata' / 'partial' / f"{task['id']}.mp4"
    if args.paired_memory_outputs:
        enable_zero_memory_output(pipeline, enabled=task['zero_memory_output'])
    set_seed(task['seed'])
    noise = torch.randn(1, args.num_output_frames, 16, 60, 104, device=device, dtype=torch.bfloat16)
    bank = getattr(pipeline.generator.model, 'state_memory', None)
    collector = None
    if args.gate_statistics:
        from utils.vda_gate_statistics import VDAGateStatistics, publish_statistics
        if bank is None or not getattr(bank, 'is_direct', False):
            raise ValueError('No direct memory bank available for gate statistics')
        collector = VDAGateStatistics()
        bank.gate_observer = collector
    try:
        latents = pipeline.inference(noise=noise, text_prompts=[task.get('generation_prompt', task['prompt'])],
                                     return_latents_only=True, low_memory=low_memory, profile=False)
        frames = stream_decode_and_write(pipeline, latents, str(partial),
                                         chunk_size=args.decode_chunk_size, fps=args.fps,
                                         codec='libx264', quality=8, max_output_frames=args.output_pixel_frames)
        expected = args.output_pixel_frames or 4 * args.num_output_frames - 3
        if frames != expected:
            raise RuntimeError(f'VAE produced {frames} frames, expected {expected}')
        validate_video(partial, expected, args.fps)
        if collector is not None:
            digest = publish_statistics(root, task, run_id, collector)
            publish_video(root, task, run_id, partial, frames, args.fps, gate_statistics_sha256=digest)
        else:
            publish_video(root, task, run_id, partial, frames, args.fps)
    finally:
        partial.unlink(missing_ok=True)
        if bank is not None:
            if collector is not None:
                bank.gate_observer = None
            bank.reset(batch_size=1, device=device, dtype=torch.bfloat16)
        pipeline.kv_cache1 = None
        pipeline.crossattn_cache = None
        pipeline.vae.model.clear_cache()


def worker(rank, tasks, config_dict, args, run_id, events):
    log_path = Path(args.output_folder) / '_metadata' / f'worker-{rank}.log'
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                import torch
                torch.set_num_threads(1)
                torch.cuda.set_device(rank)
                torch.set_grad_enabled(False)
                # Imports capture the current CUDA device; bind BEFORE loading Wan.
                from inference.stream_long.inference_long_stream import build_pipeline
                from utils.memory import DynamicSwapInstaller, get_cuda_free_memory_gb
                from utils.misc import set_seed
                import cv2
                cv2.setNumThreads(1)

                device = torch.device('cuda', rank)
                print(f'GPU {rank}: {torch.cuda.get_device_name(device)}; torch={torch.__version__}')
                config = OmegaConf.create(config_dict)
                set_seed(args.seed)
                free_gb = get_cuda_free_memory_gb(device)
                low_memory = args.low_memory == 'on' or (args.low_memory == 'auto' and free_gb < 40)
                pipeline = build_pipeline(config, device, bool(config.use_ema),
                                          mmap_checkpoint=not args.no_mmap_checkpoint, strict_checkpoint=True)
                pipeline.eval().to(dtype=torch.bfloat16)
                if low_memory:
                    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
                else:
                    pipeline.text_encoder.to(device=device)
                pipeline.generator.to(device=device)
                pipeline.vae.to(device=device)
                if args.zero_memory_output:
                    enable_zero_memory_output(pipeline)
                events.put(('ready', rank, len(tasks)))
                for task in tasks:
                    print(f"task={task['id']} seed={task['seed']} output={task['filename']}", flush=True)
                    generate_one(pipeline, task, args, device, low_memory, run_id)
                    events.put(('done', rank, task['id']))
            except BaseException:
                traceback.print_exc()
                raise
    except BaseException as exc:
        events.put(('error', rank, f'{type(exc).__name__}: {exc}; see {log_path}'))
        raise


def run_workers(shards, config, args, run_id, total, completed, target=worker):
    context = mp.get_context('spawn')
    events = context.Queue()
    processes = []
    ready = set()
    counts = [0] * len(shards)
    try:
        with tqdm(total=total, initial=completed, desc='VBench videos', unit='video', dynamic_ncols=True) as progress:
            for rank, tasks in enumerate(shards):
                if not tasks:
                    continue
                process = context.Process(target=target, args=(rank, tasks, config, args, run_id, events))
                process.start()
                processes.append(process)
            while True:
                try:
                    kind, rank, payload = events.get(timeout=1)
                except Empty:
                    failed = [p for p in processes if p.exitcode not in (None, 0)]
                    if failed:
                        raise RuntimeError(f'Generation worker exited with code {failed[0].exitcode}; see _metadata/worker-*.log')
                    if all(not p.is_alive() for p in processes):
                        break
                    progress.refresh()
                    continue
                if kind == 'error':
                    raise RuntimeError(f'GPU {rank}: {payload}')
                if kind == 'ready':
                    ready.add(rank)
                elif kind == 'done':
                    counts[rank] += 1
                    progress.update(1)
                progress.set_postfix_str(f'ready={len(ready)}/{len(processes)} completed/GPU={counts}')
            if progress.n != total:
                raise RuntimeError(f'Workers exited before all videos completed: {progress.n}/{total}')
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()
        events.close()
        events.join_thread()


def main(argv=None):
    args = parse_args(argv)
    os.chdir(ROOT)
    args.output_folder = str(Path(args.output_folder).resolve())
    config, manifest = prepare_plan(args)
    tasks = manifest['tasks']
    print("Generation prompts:", manifest.get('prompts', {}).get('mode', 'raw'))
    if manifest.get('prompts', {}).get('mode') == 'extended':
        print("Extended source:", manifest['prompts']['extended_path'], "; first-occurrence conflicts:", manifest['prompts']['conflicting_duplicates'])
    elif args.prompt_file is not None:
        print(f'Custom TXT: {args.prompt_file}; numeric filenames follow line numbers; not VBench scoring.')
    group_key = 'pair_id' if args.paired_memory_outputs else None
    counts = [len(shard) for shard in partition_tasks(tasks, args.num_gpus, group_key)]
    print(f"{manifest['benchmark']}: {len({t['prompt'] for t in tasks})} prompts, {len(tasks)} videos; per GPU: {counts}")
    print(f"{manifest['pixel_frames']} frames / {args.fps} FPS = {manifest['pixel_frames'] / args.fps:.3f}s; 832x480")
    print(f"Videos: {args.output_folder}/videos; seeds/logs: {args.output_folder}/_metadata")
    if args.paired_memory_outputs:
        print('PAIRED MEMORY: same seed and worker per pair; fresh video caches; only post-projection addition is toggled.')
    elif args.zero_memory_output:
        print('MEMORY ABLATION: zero post-projection addition only; local/SWA gates and memory reads/writes stay enabled.')
    if args.one_video_per_prompt:
        print('DIAGNOSTIC SAMPLING: one video per prompt, not the standard VBench 5/25-sample protocol.')
    if manifest['smoke_test']:
        print('SMOKE TEST ONLY: this subset is not a complete benchmark.')
    if args.dry_run:
        return
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        raise ValueError('Run this entry with python, not torchrun; it launches its own GPU workers')
    import torch
    if not torch.cuda.is_available() or args.num_gpus > torch.cuda.device_count():
        raise RuntimeError(f'Requested {args.num_gpus} GPUs but torch sees {torch.cuda.device_count()}; check CUDA_VISIBLE_DEVICES/container allocation')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    with run_lock(args.output_folder):
        run_id = prepare_run(args.output_folder, manifest)
        if args.gate_statistics:
            from utils.vda_gate_statistics import aggregate_statistics, completed_statistics
        pending = [task for task in tqdm(tasks, desc='Verify resume', unit='video')
                   if not completed_task(args.output_folder, task, run_id)
                   or (args.gate_statistics and not completed_statistics(args.output_folder, task, run_id))]
        completed = len(tasks) - len(pending)
        print(f'Already complete: {completed}; pending: {len(pending)}')
        if pending:
            run_workers(partition_tasks(pending, args.num_gpus, group_key), config, args, run_id, len(tasks), completed)
        if args.gate_statistics:
            aggregate_statistics(args.output_folder, manifest)
            print(f'Gate summary: {args.output_folder}/_metadata/gate_summary.json')
        print(f'Generation complete: {len(tasks)}/{len(tasks)} videos. Scores/static filtering have NOT been run.')


if __name__ == '__main__':
    main()
