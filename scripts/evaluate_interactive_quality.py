"""Five VBench-Long quality dimensions on complete interactive videos, with parallel preparation/scoring."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CLIP = load_script('interactive_quality_data', 'evaluate_interactive_clip.py')
LONG = load_script('interactive_quality_backend', 'evaluate_vbench_long.py')
BOOK = CLIP.BOOK
SPLIT = LONG.SPLIT
DIMENSIONS = ('subject_consistency', 'background_consistency', 'motion_smoothness', 'aesthetic_quality', 'imaging_quality')
PROTOCOL = 'interactive-vbench-long-five-full-video-v1'


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples', required=True, type=Path)
    p.add_argument('--output_path', required=True, type=Path)
    p.add_argument('--benchmark_path', type=Path, default=ROOT.parent / 'MemFlow/prompts/interactive_benchmark.jsonl')
    p.add_argument('--generation_manifest', type=Path)
    p.add_argument('--vbench_dir', type=Path, default=ROOT.parent / 'VBench')
    p.add_argument('--num_gpus', type=int, default=4)
    p.add_argument('--samples_per_prompt', type=int, default=5)
    p.add_argument('--prepare_workers', type=int, default=4)
    p.add_argument('--split_workers', type=int, default=8)
    p.add_argument('--split_backend', choices=('ffmpeg',), default='ffmpeg',
                   help='Parallel CPU FFmpeg splitting, suitable for H20; fixed encoding across compared methods')
    p.add_argument('--local_weights', action='store_true')
    p.add_argument('--prepare_only', action='store_true')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--dimension_worker', choices=DIMENSIONS, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if min(args.num_gpus, args.prepare_workers, args.split_workers, args.samples_per_prompt) < 1:
        p.error('Counts must be positive')
    options = ['--samples', str(args.samples), '--output_path', str(args.output_path),
               '--benchmark_path', str(args.benchmark_path), '--samples_per_prompt', str(args.samples_per_prompt)]
    if args.generation_manifest:
        options += ['--generation_manifest', str(args.generation_manifest)]
    data_args = CLIP.parse_args(options)
    for key in ('samples', 'output_path', 'benchmark_path', 'generation_manifest'):
        setattr(args, key, getattr(data_args, key))
    args.vbench_dir = args.vbench_dir.resolve(strict=True)
    args.data_args = data_args
    return args


def prepare_plan(args):
    import yaml
    data = CLIP.prepare_plan(args.data_args)
    files = [dict(name=t['filename'], dimensions=list(DIMENSIONS),
                  **{k: t[k] for k in ('bytes', 'mtime_ns', 'prompt_index', 'sample_index')}) for t in data['tasks']]
    config = args.vbench_dir / 'vbench2_beta_long/configs/clip_length_mix.yaml'
    lengths = yaml.safe_load(config.read_text())
    if any(lengths[d] != 2 for d in DIMENSIONS):
        raise ValueError('This quality protocol requires official two-second clips for all five dimensions')
    sources = [p for directory in ('vbench', 'vbench2_beta_long') for p in (args.vbench_dir / directory).rglob('*')
               if p.suffix in ('.py', '.yaml', '.json') and '__pycache__' not in p.parts]
    return dict(protocol=PROTOCOL, method=data['method'], samples=data['samples'], files=files,
                benchmark=data['benchmark'], generation_manifest=data['generation_manifest'],
                samples_per_prompt=args.samples_per_prompt, fps=data['fps'], frames=data['frames'],
                width=data['width'], height=data['height'], duration_seconds=data['frames'] / data['fps'],
                input_policy='complete_original_video_no_trimming_no_prompt_boundary_split',
                mode='long_custom_input', dimensions=list(DIMENSIONS), clip_seconds=2,
                split_backend=args.split_backend, split_encoding=SPLIT.ENCODINGS[args.split_backend],
                slow_fast=LONG.long_kwargs(args.vbench_dir), local_weights=args.local_weights,
                source_hashes={str(p.relative_to(args.vbench_dir)): BOOK.file_digest(p) for p in sorted(sources)},
                helper_hashes={p: BOOK.file_digest(ROOT / p) for p in (
                    'scripts/evaluate_vbench_long.py', 'scripts/evaluate_interactive_clip.py',
                    'utils/vbench_long_splitting.py', 'utils/vbench_generation.py')},
                controller_sha256=BOOK.file_digest(Path(__file__)),
                summary_policy='report_five_dimensions_separately_no_standard_16_dimension_total',
                caveat='LongLive-style five quality dimensions on MemFlow interactive scripts; not the original LongLive validation set')


def runtime_identity():
    names = ('torch', 'torchvision', 'numpy', 'Pillow', 'decord', 'dreamsim', 'pyiqa',
             'transformers', 'peft', 'timm', 'open-clip-torch', 'clip', 'av', 'moviepy')
    versions = {}
    for name in names:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'not-installed'
    result = subprocess.run(['ffmpeg', '-version'], capture_output=True, text=True, check=True)
    return dict(python=sys.version.split()[0], packages=versions, ffmpeg=result.stdout.splitlines()[0])


def prepare_video(args, entry, run):
    source = args.samples / entry['name']
    target = args.output_path / 'input' / entry['name']
    receipt = SPLIT.managed_path(args.output_path, args.output_path / 'video_receipts' / (BOOK.json_digest(entry['name']) + '.json'))
    signature = BOOK.json_digest(dict(entry=entry, policy=run['input_policy'], fps=run['fps'], frames=run['frames']))
    expected_stat = {key: entry[key] for key in ('bytes', 'mtime_ns')}
    if CLIP.stat_identity(source) != expected_stat:
        raise ValueError(f'Source video changed: {source}')
    if target.exists() or target.is_symlink():
        if not target.is_symlink() or target.resolve() != source.resolve():
            raise ValueError(f'Existing input is not the expected source symlink: {target}')
    if receipt.is_file() and target.is_file():
        record = json.loads(receipt.read_text())
        if record.get('signature') == signature:
            return record
    if (args.output_path / 'prepared.json').exists():
        raise ValueError('Missing/changed input receipt under an already prepared run')
    info = LONG.probe(source)
    expected = dict(frames=run['frames'], fps=str(Fraction(str(run['fps']))), width=run['width'], height=run['height'])
    if info != expected or Fraction(info['fps']).denominator != 1:
        raise ValueError(f'Video frame count/FPS/geometry differs from generation manifest: {source}, {info}')
    if not target.is_symlink():
        target.symlink_to(source)
    record = dict(signature=signature, name=entry['name'], source=info, evaluated=info,
                  trimmed=False, **expected_stat)
    BOOK.atomic_json(receipt, record)
    return record


def prepare_videos(args, run):
    work = args.output_path
    for folder in ('input', 'video_receipts', 'partial', 'dimensions'):
        SPLIT.managed_path(work, work / folder).mkdir(exist_ok=True)
    expected = {entry['name'] for entry in run['files']}
    if {p.name for p in (work / 'input').glob('*.mp4')} - expected:
        raise ValueError('Unexpected original videos in managed input directory')
    with ThreadPoolExecutor(max_workers=args.prepare_workers) as pool:
        futures = [pool.submit(prepare_video, args, e, run) for e in run['files']]
        prefixes = [f.result() for f in tqdm(as_completed(futures), total=len(futures), desc='Verify/link full videos')]
    if (work / 'input/split_clip').exists():
        if {p.name for p in (work / 'input/split_clip').iterdir()} - {Path(n).stem for n in expected}:
            raise ValueError('Unexpected source directories in split_clip')
    for prefix in prefixes:
        SPLIT.managed_path(work, work / 'input/split_clip' / Path(prefix['name']).stem)
    prepared = SPLIT.managed_path(work, work / 'prepared.json')
    if prepared.is_file():
        saved = json.loads(prepared.read_text())
        current = json.loads(json.dumps(LONG.clip_snapshot(work / 'input', run['files'])))
        if saved != dict(run_id=BOOK.json_digest(run), clips=current):
            raise ValueError('Prepared clip cache changed; use a new output_path')
        for prefix in prefixes:
            if not SPLIT.cached_video(work, prefix, 2, args.split_backend)[0]:
                raise ValueError(f'Invalid per-video split receipt: {prefix["name"]}')
        print('Reusing verified two-second clips; no re-encoding', flush=True)
        return
    SPLIT.prepare_clips(args, run, prefixes)
    BOOK.atomic_json(prepared, dict(run_id=BOOK.json_digest(run), clips=LONG.clip_snapshot(work / 'input', run['files'])))


def worker(args):
    LONG.isolate_scoring_imports(args.vbench_dir)
    import random
    import numpy as np
    import torch
    from vbench2_beta_long import VBenchLong
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    work, dim = args.output_path, args.dimension_worker
    run = json.loads((work / 'run.json').read_text())
    bench = VBenchLong(torch.device('cuda:0'), str(args.vbench_dir / 'vbench2_beta_long/VBench_full_info.json'),
                       str(work / 'dimensions' / dim))
    bench.evaluate(videos_path=str(work / 'input'), name='results', dimension_list=[dim],
                   mode='long_custom_input', local=run['local_weights'], read_frame=False, **run['slow_fast'])
    output = work / 'dimensions' / dim / 'results_eval_results.json'
    LONG.check_result(output, dim, run['files'])
    BOOK.atomic_json(output.parent / 'complete.json', dict(run_id=BOOK.json_digest(run), sha256=BOOK.file_digest(output)))


def child_command(args, dim):
    cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--samples', str(args.samples),
           '--output_path', str(args.output_path), '--vbench_dir', str(args.vbench_dir),
           '--benchmark_path', str(args.benchmark_path), '--generation_manifest', str(args.generation_manifest),
           '--dimension_worker', dim]
    return cmd


def run_dimensions(args, run):
    work, results, pending = args.output_path, {}, []
    for dim in DIMENSIONS:
        output = SPLIT.managed_path(work, work / 'dimensions' / dim / 'results_eval_results.json')
        receipt = SPLIT.managed_path(work, output.parent / 'complete.json')
        if receipt.is_file():
            record = json.loads(receipt.read_text())
            if record != dict(run_id=BOOK.json_digest(run), sha256=BOOK.file_digest(output)):
                raise ValueError(f'Changed/stale score receipt: {dim}')
            LONG.check_result(output, dim, run['files'])
            results[dim] = output
        else:
            pending.append(dim)
    if not pending:
        return results
    available = LONG.gpu_tokens(args.num_gpus)
    active = []
    try:
        with tqdm(total=5, initial=len(results), desc='Interactive quality dimensions') as progress:
            while pending or active:
                while pending and available:
                    busy = {LONG.resource_group(item[2]) for item in active}
                    index = next((i for i, d in enumerate(pending) if LONG.resource_group(d) not in busy), None)
                    if index is None:
                        break
                    dim, token = pending.pop(index), available.pop(0)
                    if dim in ('subject_consistency', 'background_consistency'):
                        cache = SPLIT.managed_path(work, work / 'input' / f'{dim}_cat_firstframes_videos')
                        if cache.exists():
                            shutil.rmtree(cache)
                    directory = SPLIT.managed_path(work, work / 'dimensions' / dim)
                    directory.mkdir(exist_ok=True)
                    logfile = SPLIT.managed_path(work, directory / 'process.log')
                    log = logfile.open('w')
                    try:
                        proc = subprocess.Popen(child_command(args, dim), cwd=args.vbench_dir,
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=token, OMP_NUM_THREADS='1'),
                            stdout=log, stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(args.lock_fd,))
                    except BaseException:
                        log.close()
                        raise
                    active.append((proc, log, dim, token))
                    tqdm.write(f'{dim}: GPU={token}; {logfile}')
                for proc, log, dim, token in active[:]:
                    code = proc.poll()
                    if code is None:
                        continue
                    log.close()
                    if code:
                        raise RuntimeError(f'{dim} exited {code}; see {work / "dimensions" / dim / "process.log"}')
                    output = work / 'dimensions' / dim / 'results_eval_results.json'
                    LONG.check_result(output, dim, run['files'])
                    record = json.loads((output.parent / 'complete.json').read_text())
                    if record != dict(run_id=BOOK.json_digest(run), sha256=BOOK.file_digest(output)):
                        raise ValueError(f'Worker did not publish matching completion receipt: {dim}')
                    results[dim] = output
                    active.remove((proc, log, dim, token))
                    available.append(token)
                    progress.update(1)
                if active:
                    time.sleep(1)
    finally:
        for proc, _, _, _ in active:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for proc, log, _, _ in active:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            log.close()
    return results


def aggregate(args, run, results):
    if set(results) != set(DIMENSIONS):
        raise ValueError('All five dimensions must finish; no zero-filled missing scores')
    merged, by_name = {}, {e['name']: dict(filename=e['name'], prompt_index=e['prompt_index'],
                                         sample_index=e['sample_index'], dimensions={}) for e in run['files']}
    for dim in DIMENSIONS:
        result = LONG.check_result(results[dim], dim, run['files'])
        merged.update(result)
        value = result[dim]
        details = value[2] if len(value) == 3 else value[1]
        for record in details:
            by_name[Path(record['video_path']).name]['dimensions'][dim] = record['video_results'] / (100 if dim == 'imaging_quality' else 1)
    report = dict(protocol=PROTOCOL, method=run['method'], videos=len(run['files']),
                  scripts=run['benchmark']['scripts'], samples_per_prompt=run['samples_per_prompt'],
                  duration_seconds=run['duration_seconds'], dimensions={d: merged[d][0] for d in DIMENSIONS},
                  split_backend=run['split_backend'], split_encoding=run['split_encoding'],
                  aggregation='equal-weight original-video means; no five-dimension composite or standard VBench total',
                  caveat=run['caveat'], run_id=BOOK.json_digest(run))
    BOOK.atomic_json(args.output_path / 'eval_results.json', merged)
    BOOK.atomic_json(args.output_path / 'per_video.json', list(by_name.values()))
    BOOK.atomic_json(args.output_path / 'scores.json', report)
    print(json.dumps(report['dimensions'], indent=2))
    print(f'Five-dimensional quality results: {args.output_path / "scores.json"}')
    return report


def main(argv=None):
    args = parse_args(argv)
    if args.dimension_worker:
        worker(args)
        return
    if int(os.getenv('WORLD_SIZE', '1')) > 1:
        raise ValueError('Use python/bash, not torchrun')
    run = prepare_plan(args)
    print(f'{len(run["files"])} interactive videos; full {run["frames"]} frames / {run["fps"]} FPS = {run["duration_seconds"]}s')
    print(f'Five quality dimensions: {DIMENSIONS}; split={args.split_backend}, workers={args.split_workers}; GPUs={args.num_gpus}')
    print('No 30-second trim, no flickering/static filter, no standard 16-dimension total')
    if args.dry_run:
        print('DRY RUN: no video decoding, model imports, downloads or output writes')
        return
    for executable in ('ffmpeg', 'ffprobe'):
        if shutil.which(executable) is None:
            raise FileNotFoundError(f'{executable} is required')
    if not args.prepare_only or args.split_backend == 'official':
        required = ('torch', 'torchvision', 'decord', 'scenedetect', 'moviepy', 'easydict', 'dreamsim', 'clip', 'pyiqa')
        missing = [name for name in required if importlib.util.find_spec(name) is None]
        if missing:
            raise ImportError('Missing evaluation dependencies: ' + ', '.join(missing))
    run['runtime'] = runtime_identity()
    with CLIP.evaluation_lock(args.output_path) as lock_fd:
        args.lock_fd = lock_fd
        work = args.output_path
        manifest = SPLIT.managed_path(work, work / 'run.json')
        for relative in ('input', 'input/split_clip', 'video_receipts', 'split_receipts', 'partial', 'dimensions', 'prepared.json',
                         'scores.json', 'eval_results.json', 'per_video.json'):
            SPLIT.managed_path(work, work / relative)
        if manifest.is_file():
            old = json.loads(manifest.read_text())
            if old != run:
                changes = LONG.manifest_changes(old, run)
                raise ValueError(f'Input, runtime or evaluation protocol changed ({changes}); use a new output_path')
        elif any(p.name != '.generation.lock' for p in work.iterdir()):
            raise ValueError('Nonempty output directory without matching run.json')
        else:
            BOOK.atomic_json(manifest, run)
        prepare_videos(args, run)
        if args.prepare_only:
            print('Preparation finished; rerun without --prepare_only for scoring')
            return
        aggregate(args, run, run_dimensions(args, run))


if __name__ == '__main__':
    main()
