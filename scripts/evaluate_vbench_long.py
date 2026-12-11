"""VBench-Long: bounded video prefixes, unfiltered five samples, parallel dimensions."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('standard_vbench_eval', ROOT / 'scripts/evaluate_vbench.py')
STANDARD = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(STANDARD)
DIMENSIONS = STANDARD.DIMENSIONS
atomic_json = STANDARD.atomic_json
file_digest = STANDARD.file_digest
json_digest = STANDARD.json_digest
SPLIT = importlib.import_module('utils.vbench_long_splitting')

PROTOCOL = 'VBench-Long-prefix-unfiltered-video-mean-v1'
INPUT_ENCODINGS = {
    'rgb_lossless': 'libx264rgb_crf0_rgb24_no_audio',
    'h264_playable': 'libx264_high_crf18_fast_yuv420p_faststart_all_inputs_v1',
}
SCORE_COMPATIBLE_CONTROLLERS = {'e743020514c86cb7eb85cbfb8ec68ed2ba7c51df0ad87a8edebb085302a8e42a'}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples', required=True, type=Path)
    p.add_argument('--output_path', required=True, type=Path)
    p.add_argument('--vbench_dir', type=Path, default=ROOT.parent / 'VBench')
    p.add_argument('--model_name', default='model')
    p.add_argument('--num_gpus', type=int, default=4, help='Independent single-GPU dimensions; not torchrun')
    p.add_argument('--max_seconds', type=float, default=30.0)
    p.add_argument('--input_encoding', choices=tuple(INPUT_ENCODINGS), default='rgb_lossless',
                   help='h264_playable re-encodes all input prefixes as High/yuv420p CRF18 for playback; changes the scoring input, so use a new output directory')
    p.add_argument('--prepare_workers', type=int, default=4, help='CPU prefix extraction workers')
    p.add_argument('--split_workers', type=int, default=4, help='Parallel video splitting jobs (NVENC: at most one per GPU)')
    p.add_argument('--split_backend', choices=('auto', 'ffmpeg', 'nvenc', 'official'), default='auto',
                   help='auto probes NVENC and falls back to CPU FFmpeg; official keeps Decord/torchvision encoding')
    p.add_argument('--expect_prompt_mode', choices=('raw', 'extended'))
    p.add_argument('--local_weights', action='store_true')
    p.add_argument('--dry_run', action='store_true', help='Read-only file/protocol checks, no video decoding or models')
    p.add_argument('--prepare_only', action='store_true', help='Prepare bounded inputs and clips without scoring')
    recovery = p.add_mutually_exclusive_group()
    recovery.add_argument('--refresh_scores', action='store_true',
                          help='Archive scores and reuse verified complete clips; only controller-code changes are allowed')
    recovery.add_argument('--revalidate_scores', action='store_true',
                          help='Reuse valid existing results after a known checker-only fix; verify clips and preserve raw scores')
    p.add_argument('--internal_stage', choices=('prepare',) + DIMENSIONS, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    args.samples = args.samples.resolve(strict=True)
    if (args.samples / 'videos').is_dir():
        args.samples /= 'videos'
    args.output_path = args.output_path.resolve()
    args.vbench_dir = args.vbench_dir.resolve(strict=True)
    if min(args.num_gpus, args.prepare_workers, args.split_workers) < 1 or not math.isfinite(args.max_seconds) or args.max_seconds <= 0:
        p.error('Require positive GPU/CPU worker counts and finite positive max_seconds')
    if args.output_path == args.samples or args.samples in args.output_path.parents:
        p.error('Use an output directory outside the source videos directory')
    return args


def inspect(args):
    full = json.loads((args.vbench_dir / 'vbench2_beta_long/VBench_full_info.json').read_text())
    labels = {}
    for item in full:
        for index in range(5):
            name = STANDARD.video_filename(item['prompt_en'], index)
            labels.setdefault(name, set()).update(set(item['dimension']) & set(DIMENSIONS))
    labels = {name: sorted(dims) for name, dims in sorted(labels.items()) if dims}
    if set().union(*(set(d) for d in labels.values())) != set(DIMENSIONS):
        raise ValueError('Long full-info file must cover all 16 dimensions')
    missing = [name for name in labels if not (args.samples / name).is_file()]
    if missing:
        raise ValueError(f'Missing {len(missing)} of {len(labels)} required videos (sample indices 0..4)')
    files = []
    for name, dimensions in labels.items():
        stat = (args.samples / name).stat()
        if not stat.st_size:
            raise ValueError(f'Empty video: {name}')
        files.append(dict(name=name, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, dimensions=dimensions))
    gen = args.samples.parent / '_metadata/manifest.json'
    if gen.is_file() and json.loads(gen.read_text()).get('smoke_test'):
        raise ValueError('Smoke-test generation cannot be scored as a complete benchmark')
    prompt_info = STANDARD.generation_prompt_info(args.samples, args.expect_prompt_mode)
    sources = [p for d in ('vbench', 'vbench2_beta_long', 'scripts') for p in (args.vbench_dir / d).rglob('*')
               if p.suffix in ('.py', '.yaml', '.json') and '__pycache__' not in p.parts]
    return dict(protocol=PROTOCOL, model=args.model_name, samples=str(args.samples), files=files,
                generation_prompts=prompt_info, generation_manifest=file_digest(gen) if gen.is_file() else None,
                max_seconds=args.max_seconds, short_video_policy='keep_all_frames_no_padding',
                prefix_encoding=INPUT_ENCODINGS[args.input_encoding], samples_per_prompt=5,
                flickering_selection='all_clips_of_original_samples_0_to_4_no_static_filter',
                aggregation='mean_clips_per_source_then_equal_mean_sources', slow_fast=True,
                semantic_splitting=False, local_weights=args.local_weights,
                split_backend=args.split_backend, split_encoding=SPLIT.ENCODINGS.get(args.split_backend, 'auto_pending_probe'),
                splitting_sha256=file_digest(Path(SPLIT.__file__)),
                source_hashes={str(p.relative_to(args.vbench_dir)): file_digest(p) for p in sorted(sources)},
                controller_sha256=file_digest(Path(__file__)))


def probe(path, count=False):
    command = ['ffprobe', '-v', 'error', '-select_streams', 'v:0']
    if count:
        command += ['-count_frames']
    command += ['-show_entries', 'stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,nb_read_frames',
                '-of', 'json', str(path)]
    streams = json.loads(subprocess.check_output(command))['streams']
    if len(streams) != 1:
        raise ValueError(f'Expected one video stream: {path}')
    s = streams[0]
    fps = Fraction(s['avg_frame_rate'])
    if fps <= 0 or abs(float(fps - Fraction(s['r_frame_rate']))) > 1e-5:
        raise ValueError(f'Only constant-frame-rate videos are supported: {path}')
    field = 'nb_read_frames' if count else 'nb_frames'
    if s.get(field, 'N/A') == 'N/A':
        if not count:
            return probe(path, count=True)
        raise ValueError(f'Could not determine frame count: {path}')
    frames = int(s[field])
    if frames <= 0:
        raise ValueError(f'No video frames: {path}')
    return dict(fps=str(fps), frames=frames, width=int(s['width']), height=int(s['height']))


def prefix_frame_count(info, seconds):
    limit = int(Fraction(str(seconds)) * Fraction(info['fps']))
    if limit < 1:
        raise ValueError('max_seconds is shorter than one frame')
    return min(info['frames'], limit)


def prefix_signature(entry, seconds, encoding='rgb_lossless'):
    value = dict(source=entry, seconds=seconds, protocol=PROTOCOL)
    if encoding != 'rgb_lossless':
        value['prefix_encoding'] = INPUT_ENCODINGS[encoding]
    return json_digest(value)


def prefix_command(source, target, frames, encoding='rgb_lossless'):
    common = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-threads', '1',
              '-i', str(source), '-map', '0:v:0', '-frames:v', str(frames), '-an', '-sn', '-dn']
    if encoding == 'rgb_lossless':
        codec = ['-c:v', 'libx264rgb', '-crf', '0', '-preset', 'fast', '-pix_fmt', 'rgb24']
    elif encoding == 'h264_playable':
        codec = ['-vf', f'trim=start_frame=0:end_frame={frames},setpts=PTS-STARTPTS',
                 '-c:v', 'libx264', '-profile:v', 'high', '-crf', '18', '-preset', 'fast',
                 '-pix_fmt', 'yuv420p', '-movflags', '+faststart']
    else:
        raise ValueError(f'Unknown input encoding: {encoding}')
    return common + codec + ['-threads', '1', '-fps_mode', 'passthrough', str(target)]


def prepare_prefix(args, entry):
    source = args.samples / entry['name']
    target = args.output_path / 'input' / entry['name']
    receipt = args.output_path / 'prefix_receipts' / (json_digest(entry['name']) + '.json')
    encoding = getattr(args, 'input_encoding', 'rgb_lossless')
    signature = prefix_signature(entry, args.max_seconds, encoding)
    if receipt.is_file() and target.is_file():
        record = json.loads(receipt.read_text())
        if record.get('signature') == signature and record.get('bytes') == target.stat().st_size and record.get('mtime_ns') == target.stat().st_mtime_ns:
            return record
    if (args.output_path / 'prepared.json').exists():
        raise ValueError(f'Prepared input changed: {target}; use a new OUTPUT_DIR')
    info = probe(source)
    if Fraction(info['fps']).denominator != 1:
        raise ValueError(f'Official Long splitter truncates noninteger FPS; refusing {source}')
    kept = prefix_frame_count(info, args.max_seconds)
    if encoding == 'h264_playable' and (info['width'] % 2 or info['height'] % 2):
        raise ValueError('Playable yuv420p encoding requires even width and height; refusing to resize evaluation inputs')
    if kept == info['frames'] and encoding == 'rgb_lossless':
        target.unlink(missing_ok=True)
        target.symlink_to(source)
    else:
        fd, temporary = tempfile.mkstemp(suffix='.mp4', dir=args.output_path / 'partial')
        os.close(fd)
        temporary = Path(temporary)
        try:
            subprocess.run(prefix_command(source, temporary, kept, encoding), check=True)
            check = probe(temporary, count=True)
            if check != dict(info, frames=kept):
                raise RuntimeError(f'Prefix frame count/FPS/resolution mismatch: {source}')
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    record = dict(signature=signature, name=entry['name'], source=info, evaluated=dict(info, frames=kept),
                  trimmed=kept < info['frames'], bytes=target.stat().st_size, mtime_ns=target.stat().st_mtime_ns)
    if encoding == 'h264_playable':
        record.update(input_encoding=encoding, source_start_frame=0, source_end_frame=kept, transcoded=True)
    atomic_json(receipt, record)
    return record


def clip_snapshot(root, files):
    records = []
    for entry in files:
        directory = root / 'split_clip' / Path(entry['name']).stem
        clips = sorted(directory.glob('*.mp4'))
        if not clips:
            raise RuntimeError(f'Missing clips: {directory}')
        for clip in clips:
            stat = clip.stat()
            if not stat.st_size:
                raise RuntimeError(f'Empty clip: {clip}')
            records.append((str(clip.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    return records


def long_kwargs(repo):
    cfg = repo / 'vbench2_beta_long/configs'
    return dict(clip_length_config=str(cfg / 'clip_length_mix.yaml'), use_semantic_splitting=False,
                static_filter_flag=False, num_of_samples_per_prompt=5, dev_flag=True, strict_coverage=True,
                sb_clip2clip_feat_extractor='dinov2', bg_clip2clip_feat_extractor='dreamsim',
                slow_fast_eval_config=str(cfg / 'slow_fast_params.yaml'),
                sb_mapping_file_path=str(cfg / 'subject_mapping_table.yaml'),
                bg_mapping_file_path=str(cfg / 'background_mapping_table.yaml'),
                w_inclip=0.5, w_clip2clip=0.5, imaging_quality_preprocessing_mode='longer')


def check_result(path, dimension, files):
    result = json.loads(Path(path).read_text())
    if set(result) != {dimension}:
        raise ValueError(f'Unexpected dimensions in {path}')
    value = result[dimension]
    if not isinstance(value, list) or len(value) not in (2, 3) or not isinstance(value[0], (int, float)) or not math.isfinite(value[0]):
        raise ValueError(f'Invalid Long result: {path}')
    conditional = dimension == 'color'
    if conditional and len(value) != 3:
        raise ValueError('color: require clip scores and per-video averages')
    details = value[2] if len(value) == 3 else value[1]
    expected = {f['name'] for f in files if dimension in f['dimensions']}
    names = [Path(v['video_path']).name for v in details]
    if (not names or len(names) != len(set(names)) or not set(names) <= expected
            or (not conditional and set(names) != expected)):
        raise ValueError(f'{dimension}: missing/duplicate long-video results; refusing partial scores')
    if any(not isinstance(v['video_results'], (int, float)) or not math.isfinite(v['video_results']) for v in details):
        raise ValueError(f'Nonfinite detail score: {path}')
    if len(value) == 3:
        expected_clips = {str(p) for f in files if dimension in f['dimensions']
                          for p in (Path(path).parents[2] / 'input/split_clip' / Path(f['name']).stem).glob('*.mp4')}
        actual_clips = [v['video_path'] for v in value[1]]
        if (not actual_clips or len(actual_clips) != len(set(actual_clips)) or not set(actual_clips) <= expected_clips
                or (not conditional and set(actual_clips) != expected_clips)):
            raise ValueError(f'{dimension}: not all clips were scored or unexpected/duplicate clips')
    if conditional:
        groups = {}
        for clip in value[1]:
            score = clip['video_results']
            if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError('color: invalid clip score')
            if 'cur_success_frame_rate' in clip and clip['cur_success_frame_rate'] != score:
                raise ValueError('color: inconsistent clip success rate')
            source = str(Path(clip['video_path']).parents[2] / (Path(clip['video_path']).parent.name + '.mp4'))
            groups.setdefault(source, []).append(score)
        if {v['video_path'] for v in details} != set(groups):
            raise ValueError('color: long-video results do not match eligible clips')
        for video in details:
            scores = groups[video['video_path']]
            if not math.isclose(sum(scores) / len(scores), video['video_results'], rel_tol=1e-6, abs_tol=1e-7):
                raise ValueError('color: incorrect eligible-clip mean')
    mean = sum(v['video_results'] for v in details) / len(details)
    if dimension == 'imaging_quality':
        mean /= 100
    if not math.isclose(mean, value[0], rel_tol=1e-6, abs_tol=1e-7):
        raise ValueError(f'{dimension}: overall score is not the equal-weight long-video mean')
    return result


def color_coverage(path, result, files):
    inputs = [f for f in files if 'color' in f['dimensions']]
    clip_root = Path(path).parents[2] / 'input/split_clip'
    total_clips = sum(len(list((clip_root / Path(f['name']).stem).glob('*.mp4'))) for f in inputs)
    valid_clips, valid_videos = len(result['color'][1]), len(result['color'][2])
    return dict(policy='official_color_conditional_on_object_with_color_description',
                input_videos=len(inputs), scored_videos=valid_videos, excluded_videos=len(inputs) - valid_videos,
                input_clips=total_clips, scored_clips=valid_clips, excluded_clips=total_clips - valid_clips,
                video_coverage=valid_videos / len(inputs), clip_coverage=valid_clips / total_clips,
                aggregation='mean_eligible_clips_per_video_then_mean_eligible_videos', zero_filled=False)


def isolate_scoring_imports(vbench_dir):
    """Worker-only: leave top-level utils available to Torch Hub repositories."""
    for name, module in list(sys.modules.items()):
        if name != 'utils' and not name.startswith('utils.'):
            continue
        source = getattr(module, '__file__', None)
        if source and (ROOT / 'utils') in Path(source).resolve().parents:
            del sys.modules[name]
    sys.path[:] = [p for p in sys.path if Path(p or os.getcwd()).resolve() != ROOT]
    sys.path.insert(0, str(vbench_dir))


def internal_stage(args):
    isolate_scoring_imports(args.vbench_dir)
    import torch
    from vbench2_beta_long import VBenchLong
    import random
    import numpy as np
    torch.set_num_threads(1)
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    work = args.output_path
    run = json.loads((work / 'run.json').read_text())
    full = args.vbench_dir / 'vbench2_beta_long/VBench_full_info.json'
    kwargs = long_kwargs(args.vbench_dir)
    if args.internal_stage == 'prepare':
        bench = VBenchLong(torch.device('cpu'), str(full), str(work / 'prepare'))
        bench.preprocess(str(work / 'input'), 'long_vbench_standard', **kwargs)
        clips = clip_snapshot(work / 'input', run['files'])
        atomic_json(work / 'prepared.json', dict(run_id=json_digest(run), clips=clips))
        return
    dim = args.internal_stage
    bench = VBenchLong(torch.device('cuda:0'), str(full), str(work / 'dimensions' / dim))
    bench.evaluate(videos_path=str(work / 'input'), name='results', dimension_list=[dim],
                   local=args.local_weights, read_frame=False, mode='long_vbench_standard', **kwargs)
    output = work / 'dimensions' / dim / 'results_eval_results.json'
    result = check_result(output, dim, run['files'])
    if dim == 'color':
        coverage = color_coverage(output, result, run['files'])
        atomic_json(output.parent / 'coverage.json', coverage)
        print(f'[Color coverage] {coverage}', flush=True)
    atomic_json(output.parent / 'complete.json', dict(run_id=json_digest(run), sha256=file_digest(output)))


def child_command(args, stage):
    cmd = [sys.executable, str(Path(__file__).resolve()), '--samples', str(args.samples),
           '--output_path', str(args.output_path), '--vbench_dir', str(args.vbench_dir),
           '--max_seconds', str(args.max_seconds), '--internal_stage', stage]
    if args.local_weights:
        cmd.append('--local_weights')
    return cmd


def gpu_tokens(count):
    visible = os.getenv('CUDA_VISIBLE_DEVICES')
    if visible is not None:
        tokens = [s.strip() for s in visible.split(',')]
    else:
        import torch
        tokens = [str(i) for i in range(torch.cuda.device_count())]
    if len(tokens) < count or any(not t or t == '-1' for t in tokens[:count]) or len(set(tokens[:count])) != count:
        raise ValueError('Not enough distinct visible GPUs for num_gpus')
    return tokens[:count]


def resource_group(dimension):
    if dimension in ('object_class', 'multiple_objects', 'color', 'spatial_relationship'):
        return 'grit'
    if dimension in ('temporal_style', 'overall_consistency'):
        return 'viclip'
    if dimension in ('subject_consistency', 'background_consistency', 'aesthetic_quality', 'appearance_style'):
        return 'foundation_models'
    return dimension


def run_dimensions(args, run):
    work = args.output_path
    pending, results = [], {}
    for dim in DIMENSIONS:
        output = work / 'dimensions' / dim / 'results_eval_results.json'
        receipt = output.parent / 'complete.json'
        if receipt.is_file() and output.is_file():
            record = json.loads(receipt.read_text())
            if record.get('run_id') == json_digest(run) and record.get('sha256') == file_digest(output):
                check_result(output, dim, run['files'])
                results[dim] = output
                continue
        pending.append(dim)
    if not pending:
        return results
    available = gpu_tokens(args.num_gpus)
    active = []
    try:
        with tqdm(total=len(DIMENSIONS), initial=len(results), desc='VBench-Long dimensions') as bar:
            while pending or active:
                while pending and available:
                    busy = {resource_group(item[2]) for item in active}
                    index = next((i for i, d in enumerate(pending) if resource_group(d) not in busy), None)
                    if index is None:
                        break
                    dim, token = pending.pop(index), available.pop(0)
                    if dim in ('subject_consistency', 'background_consistency'):
                        cache = work / 'input' / f'{dim}_cat_firstframes_videos'
                        if cache.exists():
                            shutil.rmtree(cache)
                    directory = work / 'dimensions' / dim
                    directory.mkdir(parents=True, exist_ok=True)
                    log = (directory / 'process.log').open('w')
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=token, OMP_NUM_THREADS='1')
                    process = subprocess.Popen(child_command(args, dim), cwd=args.vbench_dir,
                                               env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    active.append((process, token, dim, log))
                    tqdm.write(f'{dim}: GPU={token}; log={directory / "process.log"}')
                for item in active[:]:
                    process, token, dim, log = item
                    code = process.poll()
                    if code is None:
                        continue
                    log.close()
                    if code:
                        raise RuntimeError(f'{dim} exited {code}; see {work / "dimensions" / dim / "process.log"}')
                    output = work / 'dimensions' / dim / 'results_eval_results.json'
                    check_result(output, dim, run['files'])
                    results[dim] = output
                    active.remove(item)
                    available.append(token)
                    bar.update(1)
                if active:
                    time.sleep(1)
    finally:
        for process, _, _, log in active:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process, _, _, log in active:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            log.close()
    return results


def aggregate(args, run, results):
    if set(results) != set(DIMENSIONS):
        raise ValueError('Require all 16 dimensions; missing dimensions must not be filled with zero')
    merged = {}
    for dim in DIMENSIONS:
        merged.update(check_result(results[dim], dim, run['files']))
    work = args.output_path
    atomic_json(work / 'eval_results.json', merged)
    archive = work / 'evaluation_results.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('eval_results.json', json.dumps(merged, allow_nan=False))
    with tempfile.TemporaryDirectory(prefix='score-', dir=work) as directory:
        STANDARD.run_logged([sys.executable, str(args.vbench_dir / 'scripts/cal_final_score.py'),
                             '--zip_file', str(archive), '--model_name', directory],
                            args.vbench_dir, work / 'total_score.txt')
    scores = STANDARD.parse_scores((work / 'total_score.txt').read_text())
    warning = ('VBench-Long with corrected per-video aggregation, bounded prefixes and NO static flickering filter. '
               'Flickering includes real motion; not directly comparable to static-filtered scores. '
               'Color uses only eligible clips/videos, with coverage reported and no zero filling. '
               'Total uses the common VBench normalization/weights, not a separately calibrated Long leaderboard.')
    if run.get('prefix_encoding') == INPUT_ENCODINGS['h264_playable']:
        warning += ' All input videos were re-encoded to playback-compatible H.264/yuv420p CRF18; scores may differ from RGB-lossless inputs.'
    report = dict(model=args.model_name, benchmark='VBench-Long', protocol=run['protocol'],
                  prefix_encoding=run.get('prefix_encoding', INPUT_ENCODINGS['rgb_lossless']),
                  max_seconds=run['max_seconds'], flickering_selection=run['flickering_selection'],
                  split_backend=run.get('split_backend', 'official'),
                  split_encoding=run.get('split_encoding', SPLIT.ENCODINGS['official']),
                  dimensions={d: merged[d][0] for d in DIMENSIONS}, scores=scores, protocol_warning=warning,
                  color_coverage=color_coverage(results['color'], merged, run['files']))
    atomic_json(work / 'scores.json', report)
    with (work / 'total_score.txt').open('a') as f:
        f.write('\n' + warning + '\n')
    print(json.dumps(report['scores'], indent=2))
    print(f'Results: {work / "scores.json"}')


def manifest_changes(previous, current):
    return sorted(k for k in previous.keys() | current.keys()
                  if k not in previous or k not in current or previous[k] != current[k])


def validate_refresh_cache(args, previous, current):
    """Read-only verification; never repair or re-encode artifacts during a refresh."""
    import yaml
    changed = manifest_changes(previous, current)
    incompatible = set(changed) - {'controller_sha256'}
    if incompatible:
        raise ValueError('Cannot reuse clips: changed fields ' + ', '.join(sorted(incompatible))
                         + '. Restore the original settings or use a new OUTPUT_DIR')
    required = ('files', 'samples', 'max_seconds', 'protocol', 'prefix_encoding', 'split_backend',
                'split_encoding', 'splitting_sha256', 'source_hashes')
    if any(k not in previous for k in required) or previous['protocol'] != PROTOCOL:
        raise ValueError('Missing preprocessing identity; cannot verify old clips for reuse')
    work = args.output_path
    prepared = SPLIT.managed_path(work, work / 'prepared.json')
    if not prepared.is_file():
        raise ValueError('--refresh_scores requires completed preparation with prepared.json')
    saved = json.loads(prepared.read_text())
    if saved.get('run_id') not in (json_digest(previous), json_digest(current)):
        raise ValueError('Prepared clips belong to a different run')
    lengths = yaml.safe_load((args.vbench_dir / 'vbench2_beta_long/configs/clip_length_mix.yaml').read_text())
    for entry in tqdm(current['files'], desc='Verify cached videos', unit='video'):
        source = args.samples / entry['name']
        stat = source.stat()
        if (stat.st_size, stat.st_mtime_ns) != (entry['bytes'], entry['mtime_ns']):
            raise ValueError(f'Source changed during verification: {source}')
        receipt = SPLIT.managed_path(work, work / 'prefix_receipts' / (json_digest(entry['name']) + '.json'))
        if not receipt.is_file():
            raise ValueError(f'Missing prefix receipt: {entry["name"]}')
        prefix = json.loads(receipt.read_text())
        encoding = getattr(args, 'input_encoding', 'rgb_lossless')
        if current['prefix_encoding'] != INPUT_ENCODINGS[encoding]:
            raise ValueError('Requested input encoding differs from the cached protocol')
        expected_signature = prefix_signature(entry, args.max_seconds, encoding)
        target = work / 'input' / entry['name']
        if not target.is_file() or prefix.get('signature') != expected_signature or prefix.get('name') != entry['name']:
            raise ValueError(f'Prefix identity changed: {entry["name"]}')
        stat = target.stat()
        if (stat.st_size, stat.st_mtime_ns) != (prefix.get('bytes'), prefix.get('mtime_ns')):
            raise ValueError(f'Prefix artifact changed: {entry["name"]}')
        source_info = prefix['source']
        kept = prefix_frame_count(source_info, args.max_seconds)
        trimmed = kept < source_info['frames']
        transcoded = trimmed or encoding == 'h264_playable'
        if (prefix.get('evaluated') != dict(source_info, frames=kept) or prefix.get('trimmed') != trimmed
                or (transcoded and target.is_symlink()) or (not transcoded and target.resolve() != source.resolve())):
            raise ValueError(f'Prefix no longer matches requested frame range: {entry["name"]}')
        duration = max(lengths[d] for d in entry['dimensions'])
        complete, _ = SPLIT.cached_video(work, prefix, duration, current['split_backend'])
        if not complete:
            raise ValueError(f'Incomplete or changed clips: {entry["name"]}; refusing to reuse them')
    actual = json.loads(json.dumps(clip_snapshot(work / 'input', current['files'])))
    if saved.get('clips') != actual:
        raise ValueError('Prepared clip snapshot changed; cannot refresh scores')
    return saved


def revalidation_candidates(args, previous, current):
    if (previous['controller_sha256'] != current['controller_sha256']
            and previous['controller_sha256'] not in SCORE_COMPATIBLE_CONTROLLERS):
        raise ValueError('Unknown controller version for score reuse; use --refresh_scores to recompute')
    validate_refresh_cache(args, previous, current)
    work, eligible = args.output_path, {}
    for dim in DIMENSIONS:
        output = SPLIT.managed_path(work, work / 'dimensions' / dim / 'results_eval_results.json')
        receipt = SPLIT.managed_path(work, output.parent / 'complete.json')
        if not output.is_file():
            continue
        digest = file_digest(output)
        if receipt.is_file():
            record = json.loads(receipt.read_text())
            if record.get('run_id') not in (json_digest(previous), json_digest(current)) or record.get('sha256') != digest:
                raise ValueError(f'{dim}: result does not match completion receipt')
        elif dim == 'color':
            log = SPLIT.managed_path(work, output.parent / 'process.log')
            errors = ('ValueError: color: missing/duplicate long-video results; refusing partial scores',
                      'ValueError: color: not all clips were scored')
            if not log.is_file() or not any(line.strip() in errors for line in log.read_text().splitlines()):
                raise ValueError('Unreceipted color result has no evidence of the known checker-only failure')
        else:
            continue
        meta = SPLIT.managed_path(work, output.parent / 'results_full_info.json')
        if not meta.is_file():
            raise ValueError(f'{dim}: missing evaluation input metadata')
        rows = json.loads(meta.read_text())
        expected = {str(p) for f in current['files'] if dim in f['dimensions']
                    for p in (work / 'input/split_clip' / Path(f['name']).stem).glob('*.mp4')}
        observed = [p for row in rows if dim in row.get('dimension', []) for p in row['video_list']]
        if len(observed) != len(set(observed)) or set(observed) != expected:
            raise ValueError(f'{dim}: evaluation metadata does not cover the expected inputs')
        check_result(output, dim, current['files'])
        eligible[dim] = digest
    return eligible


def revalidate_scores(args, current):
    """Run under run_lock: preserve raw scores, change only validated completion receipts."""
    work = args.output_path
    manifest = SPLIT.managed_path(work, work / 'run.json')
    journal = SPLIT.managed_path(work, work / '.score_revalidation.json')
    if journal.is_file():
        transaction = json.loads(journal.read_text())
        if transaction['current'] != current:
            raise ValueError('Interrupted score revalidation requires its original command/code')
        previous = transaction['previous']
        if json.loads(manifest.read_text()) not in (previous, current):
            raise ValueError('Manifest does not match interrupted revalidation')
        relative = Path(transaction['backup'])
        if len(relative.parts) != 2 or relative.parts[0] != '_score_backups':
            raise ValueError('Invalid score revalidation backup path')
        backup = SPLIT.managed_path(work, work / relative)
        if not backup.is_dir():
            raise ValueError('Missing revalidation backup directory')
    else:
        if not manifest.is_file():
            raise ValueError('--revalidate_scores requires an existing run.json')
        previous, backup = json.loads(manifest.read_text()), None
    eligible = revalidation_candidates(args, previous, current)
    if backup is not None and transaction['eligible'] != eligible:
        raise ValueError('Saved scores changed during revalidation')
    summaries = ('scores.json', 'eval_results.json', 'total_score.txt', 'evaluation_results.zip')
    for name in summaries:
        SPLIT.managed_path(work, work / name)
    for dim in eligible:
        SPLIT.managed_path(work, work / 'dimensions' / dim / 'coverage.json')
    if backup is None:
        parent = SPLIT.managed_path(work, work / '_score_backups')
        parent.mkdir(exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix='revalidate-', dir=parent))
        atomic_json(backup / 'run.json', previous)
        shutil.copy2(work / 'prepared.json', backup / 'prepared.json')
        for dim in eligible:
            receipt = work / 'dimensions' / dim / 'complete.json'
            if receipt.is_file():
                shutil.copy2(receipt, backup / f'{dim}-complete.json')
        transaction = dict(previous=previous, current=current, eligible=eligible, backup=str(backup.relative_to(work)))
        atomic_json(journal, transaction)
    for name in summaries:
        source, target = work / name, SPLIT.managed_path(work, backup / name)
        if source.exists():
            if target.exists():
                raise ValueError(f'Revalidation backup already contains {name}')
            os.replace(source, target)
    for dim, digest in eligible.items():
        output = work / 'dimensions' / dim / 'results_eval_results.json'
        if dim == 'color':
            coverage = color_coverage(output, json.loads(output.read_text()), current['files'])
            atomic_json(output.parent / 'coverage.json', coverage)
            print(f'[Color coverage] {coverage}')
        atomic_json(output.parent / 'complete.json', dict(run_id=json_digest(current), sha256=digest,
                    revalidated_from=json_digest(previous)))
    prepared = json.loads((work / 'prepared.json').read_text())
    atomic_json(work / 'prepared.json', dict(prepared, run_id=json_digest(current)))
    atomic_json(manifest, current)
    journal.unlink()
    print(f'Revalidated {len(eligible)} existing dimensions without rescoring; metadata backed up to {backup}')


def refresh_scores(args, current):
    """Run under run_lock; journaled renames retain old results on interruption."""
    work = args.output_path
    manifest = SPLIT.managed_path(work, work / 'run.json')
    journal = SPLIT.managed_path(work, work / '.score_refresh.json')
    if journal.is_file():
        transaction = json.loads(journal.read_text())
        if transaction['current'] != current:
            raise ValueError('Interrupted score refresh has different settings; restore its command/code first')
        previous = transaction['previous']
        if json.loads(manifest.read_text()) not in (previous, current):
            raise ValueError('Manifest does not match interrupted score refresh')
        relative = Path(transaction['backup'])
        if len(relative.parts) != 2 or relative.parts[0] != '_score_backups':
            raise ValueError('Invalid score-refresh backup path')
        backup = SPLIT.managed_path(work, work / relative)
        if not backup.is_dir():
            raise ValueError('Missing score-refresh backup directory')
    else:
        if not manifest.is_file():
            raise ValueError('--refresh_scores requires an existing run.json and complete clip cache')
        previous = json.loads(manifest.read_text())
        backup = None
    saved = validate_refresh_cache(args, previous, current)
    artifacts = ('dimensions', 'scores.json', 'eval_results.json', 'total_score.txt', 'evaluation_results.zip')
    for name in artifacts:
        SPLIT.managed_path(work, work / name)
    if backup is None:
        parent = SPLIT.managed_path(work, work / '_score_backups')
        parent.mkdir(exist_ok=True)
        backup = Path(tempfile.mkdtemp(prefix='refresh-', dir=parent))
        transaction = dict(previous=previous, current=current, backup=str(backup.relative_to(work)))
        atomic_json(journal, transaction)
    for name in ('run.json', 'prepared.json', *artifacts):
        SPLIT.managed_path(work, backup / name)
    atomic_json(backup / 'run.json', previous)
    atomic_json(backup / 'prepared.json', dict(saved, run_id=json_digest(previous)))
    for name in artifacts:
        source, target = work / name, backup / name
        if source.exists():
            if target.exists():
                raise ValueError(f'Refresh backup already contains {name}; refusing to overwrite')
            os.replace(source, target)
    atomic_json(work / 'prepared.json', dict(saved, run_id=json_digest(current)))
    atomic_json(manifest, current)
    journal.unlink()
    print(f'Clip cache verified and retained. Previous scores/logs archived to {backup}. All 16 dimensions will be rescored.')


def main(argv=None):
    args = parse_args(argv)
    if args.internal_stage:
        internal_stage(args)
        return
    if int(os.getenv('WORLD_SIZE', '1')) > 1:
        raise ValueError('Run with bash/python, not torchrun')
    run = inspect(args)
    print(f'{len(run["files"])} videos; max {args.max_seconds}s; 5 samples/prompt; NO flickering filter')
    print(f'Per-video aggregation; {args.num_gpus} independent GPU dimensions; output={args.output_path}')
    print(f'Input encoding: {args.input_encoding} ({run["prefix_encoding"]})')
    if args.input_encoding == 'h264_playable':
        print('Playback-compatible input: ALL videos are encoded as H.264 High/yuv420p CRF18 with faststart. '
              'This is lossy; use identical input encoding across compared methods and a new output directory.')
    if args.dry_run:
        if args.refresh_scores or args.revalidate_scores:
            manifest = args.output_path / 'run.json'
            if not manifest.is_file():
                raise ValueError('Score recovery requires an existing run.json')
            previous = json.loads(manifest.read_text())
            if args.split_backend == 'auto':
                backend = previous.get('split_backend')
                if backend not in SPLIT.ENCODINGS:
                    raise ValueError('No saved concrete split backend; select --split_backend explicitly')
                run.update(split_backend=backend, split_encoding=SPLIT.ENCODINGS[backend])
            if args.revalidate_scores:
                eligible = revalidation_candidates(args, previous, run)
                print(f'Can reuse {len(eligible)} dimensions: {sorted(eligible)}; no results changed')
            else:
                validate_refresh_cache(args, previous, run)
                print('Score refresh precheck passed; no scores archived or changed')
        print('DRY RUN: no videos/models decoded, no output written. Duration checked during preparation.')
        return
    for program in ('ffmpeg', 'ffprobe'):
        if shutil.which(program) is None:
            raise FileNotFoundError(f'{program} is required')
    required = ('yaml',)
    if not args.prepare_only or args.split_backend == 'official':
        required += ('torch', 'torchvision', 'decord', 'easydict', 'scenedetect', 'moviepy', 'scipy')
    if not args.prepare_only:
        required += ('dreamsim', 'clip')
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError('Missing VBench-Long dependencies in this Python environment: ' + ', '.join(missing))
    if 'moviepy' in required and importlib.util.find_spec('moviepy.editor') is None:
        raise RuntimeError('This VBench-Long checkout requires moviepy.editor (MoviePy 1.x)')
    args.split_backend, args.split_gpu_tokens = SPLIT.select_backend(args.split_backend, args.num_gpus)
    run.update(split_backend=args.split_backend, split_encoding=SPLIT.ENCODINGS[args.split_backend])
    print(f'Clip encoding: {run["split_encoding"]}; use the same backend for all compared methods')
    work = args.output_path
    with STANDARD.run_lock(work):
        for relative in ('input', 'partial', 'prefix_receipts', 'split_receipts', 'split_logs',
                         'input/split_clip', 'dimensions', 'run.json', 'prepared.json'):
            SPLIT.managed_path(work, work / relative)
        for dim in DIMENSIONS:
            SPLIT.managed_path(work, work / 'dimensions' / dim)
            SPLIT.managed_path(work, work / 'input' / f'{dim}_cat_firstframes_videos')
        manifest = work / 'run.json'
        if (work / '.score_refresh.json').exists() and not args.refresh_scores:
            raise ValueError('Interrupted score refresh; rerun with --refresh_scores to finish it')
        if (work / '.score_revalidation.json').exists() and not args.revalidate_scores:
            raise ValueError('Interrupted score revalidation; rerun with --revalidate_scores to finish it')
        if args.refresh_scores:
            refresh_scores(args, run)
        elif args.revalidate_scores:
            revalidate_scores(args, run)
        if manifest.exists():
            changed = manifest_changes(json.loads(manifest.read_text()), run)
            if changed:
                hint = ('Use --revalidate_scores for known checker-only changes, or --refresh_scores to restart scoring'
                        if set(changed) <= {'controller_sha256'} else 'Restore the original settings or use a new OUTPUT_DIR')
                raise ValueError('Run mismatch: ' + ', '.join(changed) + '. ' + hint)
        else:
            if any(p.name != '.generation.lock' for p in work.iterdir()):
                raise ValueError('Nonempty output without run.json; use a new OUTPUT_DIR')
            atomic_json(manifest, run)
        for directory in ('input', 'partial', 'prefix_receipts', 'dimensions'):
            (work / directory).mkdir(exist_ok=True)
        with ThreadPoolExecutor(max_workers=args.prepare_workers) as pool:
            futures = [pool.submit(prepare_prefix, args, f) for f in run['files']]
            prefixes = [f.result() for f in tqdm(as_completed(futures), total=len(futures), desc='Bound video prefixes')]
        atomic_json(work / 'prefix_summary.json', sorted(prefixes, key=lambda p: p['name']))
        print(f'Trimmed {sum(p["trimmed"] for p in prefixes)} videos; no frames padded. '
              + ('All input files use playback-compatible H.264/yuv420p.' if args.input_encoding == 'h264_playable'
                 else 'Shorter videos are unchanged source symlinks.'))
        prepared = work / 'prepared.json'
        if prepared.exists():
            receipt = json.loads(prepared.read_text())
            actual = json.loads(json.dumps(clip_snapshot(work / 'input', run['files'])))
            if receipt['run_id'] != json_digest(run) or receipt['clips'] != actual:
                raise ValueError('Prepared clips changed; use a new OUTPUT_DIR')
        else:
            SPLIT.prepare_clips(args, run, prefixes)
            clips = clip_snapshot(work / 'input', run['files'])
            atomic_json(prepared, dict(run_id=json_digest(run), clips=clips))
        if args.prepare_only:
            print('Preparation complete; rerun without --prepare_only to score')
            return
        results = run_dimensions(args, run)
        aggregate(args, run, results)


if __name__ == '__main__':
    main()
