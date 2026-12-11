"""Run VBench-1 metrics with fixed first-five or static-filter sample selection.

Uses the official aggregation formula; fixed first-five skips static filtering
and must not be reported as the original content-filtered sampling protocol.
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tqdm import tqdm
from utils.vbench_generation import atomic_json, file_digest, json_digest, run_lock, video_filename

DIMENSIONS = (
    'dynamic_degree', 'subject_consistency', 'background_consistency',
    'motion_smoothness', 'aesthetic_quality', 'imaging_quality', 'object_class',
    'multiple_objects', 'human_action', 'color', 'spatial_relationship', 'scene',
    'appearance_style', 'temporal_style', 'overall_consistency', 'temporal_flickering',
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def generation_prompt_info(samples, expected=None):
    path = Path(samples).parent / '_metadata/manifest.json'
    info = dict(mode='unknown')
    if path.is_file():
        manifest = read_json(path)
        tasks = manifest.get('tasks', [])
        declared = manifest.get('prompts', {})
        if declared.get('mode') in ('raw', 'extended'):
            info = dict(declared)
        elif tasks and all('generation_prompt' not in t for t in tasks):
            info = dict(mode='raw')
        if info['mode'] == 'extended' and (not tasks or any(not t.get('generation_prompt') for t in tasks)):
            raise ValueError('Extended manifest is missing actual generation prompts')
        if info['mode'] == 'raw' and any(t.get('generation_prompt', t['prompt']) != t['prompt'] for t in tasks):
            raise ValueError('Raw manifest contains rewritten generation prompts')
    if expected is not None and info['mode'] != expected:
        raise ValueError(f"Expected generation prompt mode {expected}, found {info['mode']}; select the correct sample directory")
    return info


def inspect_samples(samples, full_info, flickering_selection='static_filter'):
    """Validate required numeric sample indices; never substitute missing 0..4."""
    if flickering_selection not in ('first_five', 'static_filter'):
        raise ValueError('Unknown flickering selection mode')
    samples = Path(samples).resolve(strict=True)
    if (samples / 'videos').is_dir():
        samples = samples / 'videos'
    labels = {}
    for item in read_json(full_info):
        labels.setdefault(item['prompt_en'], set()).update(item['dimension'])
    required = set()
    for prompt, dimensions in labels.items():
        if not set(DIMENSIONS).intersection(dimensions):
            continue
        count = 25 if flickering_selection == 'static_filter' and 'temporal_flickering' in dimensions else 5
        required.update(video_filename(prompt, i) for i in range(count))
    if not required or set(DIMENSIONS) - set().union(*labels.values()):
        raise ValueError('VBench metadata does not cover all 16 dimensions')
    actual = {p.name: p for p in samples.iterdir()}
    missing = sorted(required - actual.keys())
    if missing:
        policy = '25 flickering candidates' if flickering_selection == 'static_filter' else 'fixed sample indices 0..4'
        raise ValueError(f'Missing {len(missing)} benchmark samples (requires {policy}): {missing[:5]}')
    invalid = [name for name, path in actual.items() if not path.is_file() or path.suffix != '.mp4']
    if invalid:
        raise ValueError(f'videos_path must contain only MP4 files: {invalid[:5]}')
    snapshot = []
    for name in sorted(actual):
        stat = actual[name].stat()
        if stat.st_size == 0:
            raise ValueError(f'Empty video: {actual[name]}')
        snapshot.append((name, stat.st_size, stat.st_mtime_ns))
    generation = samples.parent / '_metadata' / 'manifest.json'
    if generation.exists() and read_json(generation).get('smoke_test'):
        raise ValueError('Smoke-test generation is not a complete benchmark')
    return samples, labels, dict(count=len(actual), files_digest=json_digest(snapshot),
                                generation_manifest=file_digest(generation) if generation.exists() else None)


def read_dimension_result(path, dimension):
    result = read_json(path)
    if not isinstance(result, dict) or set(result) != {dimension}:
        raise ValueError(f'Expected exactly dimension {dimension} in {path}')
    value = result[dimension]
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f'Invalid score/details pair: {path}')
    score = value[0]
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        raise ValueError(f'Non-finite or nonnumeric score: {path}')
    if not value[1]:
        raise ValueError(f'No evaluation details: {path}')
    return result


def filter_coverage(directory):
    info = read_json(Path(directory) / 'filtered_static_video.json')
    counts = {prompt: item['static_count'] for prompt, item in info.items()}
    return dict(prompts_total=len(counts), prompts_with_samples=sum(n > 0 for n in counts.values()),
                prompts_with_five=sum(n == 5 for n in counts.values()),
                accepted_videos=sum(counts.values()), target_videos=5 * len(counts),
                partial=any(n < 5 for n in counts.values()), per_prompt_counts=counts)


def select_first_five(directory, labels, samples):
    """Select numeric IDs 0..4, never lexicographic order or model-dependent motion."""
    directory, samples = Path(directory), Path(samples)
    selected = {prompt: [samples / video_filename(prompt, index) for index in range(5)]
                for prompt, dimensions in sorted(labels.items()) if 'temporal_flickering' in dimensions}
    for paths in selected.values():
        for path in paths:
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f'Missing or empty fixed first-five sample: {path}')
    destination = directory / 'filtered_videos'
    destination.mkdir()
    info = {}
    for prompt, paths in selected.items():
        for path in paths:
            shutil.copyfile(path, destination / path.name)
        # Retain the existing receipt format, but explicitly distinguish from static filtering.
        info[prompt] = dict(static_count=5, static_path=[str(path) for path in paths], selection='first_five')
    atomic_json(directory / 'filtered_static_video.json', info)


def validate_filter(directory, labels, samples, allow_partial=False, selection='static_filter'):
    directory, samples = Path(directory), Path(samples)
    info_path = directory / 'filtered_static_video.json'
    info = read_json(info_path)
    prompts = {p for p, dims in labels.items() if 'temporal_flickering' in dims}
    if set(info) != prompts:
        raise ValueError('Static-filter report does not cover exactly the flickering prompts')
    for prompt, value in info.items():
        count, paths = value.get('static_count'), value.get('static_path')
        if type(count) is not int or not 0 <= count <= 5 or not isinstance(paths, list) or len(paths) != count:
            raise ValueError(f'Invalid static-filter count/path list: {prompt}')
        if selection == 'first_five':
            expected = [samples / video_filename(prompt, index) for index in range(5)]
            if value.get('selection') != 'first_five' or [Path(p) for p in paths] != expected:
                raise ValueError(f'Fixed first-five selection must use exactly original indices 0..4: {prompt}')
        elif value.get('selection', 'static_filter') != 'static_filter':
            raise ValueError('Fixed first-five results cannot be reused as static-filter results')
    short = {p: value['static_count'] for p, value in info.items() if value['static_count'] < 5}
    if short and not allow_partial:
        raise ValueError(f'{len(short)} flickering prompts have fewer than 5 accepted static videos. '
                         f'See {info_path}; strict coverage check stopped scoring. '
                         'Use --allow_partial_flickering explicitly for a coverage-labelled partial result.')
    if not any(value['static_count'] for value in info.values()):
        raise ValueError('No accepted static videos; temporal_flickering and total score cannot be computed')
    artifacts = [info_path]
    expected = set()
    for prompt in sorted(prompts):
        sources = info[prompt]['static_path']
        if len(set(sources)) != len(sources):
            raise ValueError(f'Duplicate static candidates: {prompt}')
        for index, source in enumerate(sources):
            source = Path(source).resolve(strict=True)
            if source.parent != samples or source.name not in {video_filename(prompt, i) for i in range(25)}:
                raise ValueError(f'Unexpected static-filter source: {source}')
            target = directory / 'filtered_videos' / video_filename(prompt, index)
            if not target.is_file() or file_digest(source) != file_digest(target):
                raise ValueError(f'Missing or mismatched filtered video: {target}')
            artifacts.append(target)
            expected.add(target.name)
    if {p.name for p in (directory / 'filtered_videos').iterdir()} != expected:
        raise ValueError('Unexpected files in filtered video directory')
    return artifacts


def eval_command(repo, samples, output, dimension, gpus, preprocessing, local_weights):
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
               '--nnodes=1', f'--nproc_per_node={gpus}', str(repo / 'evaluate.py'),
               '--videos_path', str(samples), '--output_path', str(output),
               '--full_json_dir', str(repo / 'vbench/VBench_full_info.json'),
               '--mode', 'vbench_standard', '--imaging_quality_preprocessing_mode', preprocessing,
               '--dimension', dimension]
    if local_weights:
        command.extend(['--load_ckpt_from_local', 'True'])
    return command


def filter_command(args, samples, attempt, stage_dir):
    environment = os.environ.copy()
    filter_gpus = getattr(args, 'filter_gpus', 1)
    if filter_gpus > 1:
        command = [sys.executable, str(ROOT / 'scripts/filter_vbench_parallel.py'),
                   '--vbench_dir', str(args.vbench_dir), '--videos_path', str(samples),
                   '--result_path', str(attempt), '--cache_path', str(stage_dir / 'candidate_cache'),
                   '--model', str(args.raft_model), '--num_gpus', str(filter_gpus)]
        if getattr(args, 'allow_partial_flickering', False):
            command.append('--allow_partial_flickering')
    else:
        visible = environment.get('CUDA_VISIBLE_DEVICES')
        environment['CUDA_VISIBLE_DEVICES'] = visible.split(',')[0].strip() if visible else '0'
        command = [sys.executable, str(args.vbench_dir / 'static_filter.py'), '--videos_path', str(samples),
                   '--result_path', str(attempt), '--filter_scope', 'temporal_flickering',
                   '--model', str(args.raft_model)]
    return command, environment


def filter_progress(log_path):
    try:
        status = read_json(Path(log_path).parent / 'filter_progress.json')
        return (f"prompts={status['prompts_done']}/{status['prompts_total']} "
                f"tested={status['tested']} cached={status['cached']} skipped={status['skipped']}")
    except (OSError, ValueError, KeyError, TypeError):
        return None


def run_logged(command, cwd, log_path, progress=None, env=None):
    """Own a process group so Ctrl-C also stops torchrun's child workers."""
    tqdm.write(f'Command: {shlex.join(command)}\nLog: {log_path}')
    with Path(log_path).open('wb') as log:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while True:
                try:
                    code = process.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    if progress is not None:
                        detail = filter_progress(log_path)
                        if detail is not None:
                            progress.set_postfix_str(detail, refresh=False)
                        progress.refresh()
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    if code:
        with Path(log_path).open('rb') as log:
            log.seek(0, 2)
            log.seek(max(0, log.tell() - 6000))
            tail = log.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'Evaluation command exited with {code}. Log: {log_path}\n{tail}')


def cached_stage(work, name, signature):
    receipt = work / 'stages' / name / 'complete.json'
    try:
        value = read_json(receipt)
        if value['signature'] != signature or not value['artifacts']:
            return None
        for relative, digest in value['artifacts'].items():
            path = (work / relative).resolve()
            if work.resolve() not in path.parents or not path.is_file() or file_digest(path) != digest:
                return None
        return value
    except (OSError, ValueError, KeyError, TypeError):
        return None


def save_stage(work, name, signature, artifacts, output):
    receipt = dict(signature=signature, output=str(output.relative_to(work)),
                   artifacts={str(path.relative_to(work)): file_digest(path) for path in artifacts})
    atomic_json(work / 'stages' / name / 'complete.json', receipt)
    return receipt


def parse_scores(text):
    result = {}
    for name, raw in re.findall(r'^\|\s*(quality score|semantic score|total score)\s*\|\s*([^|]+)\|\s*$', text, re.M):
        key = name.replace(' ', '_')
        value = float(raw)
        if key in result or not math.isfinite(value):
            raise ValueError('Official summary contains duplicate or nonfinite scores')
        result[key] = value
    if set(result) != {'quality_score', 'semantic_score', 'total_score'}:
        raise ValueError('Could not find all three scores in official script output')
    return result


def aggregate(repo, work, model_name, results, progress, runner=run_logged, coverage=None):
    if set(results) != set(DIMENSIONS):
        raise ValueError('All 16 dimensions are required; refusing to fill missing dimensions with zero')
    merged = {}
    for dimension in DIMENSIONS:
        merged.update(read_dimension_result(results[dimension], dimension))
    if coverage is not None and len(merged['temporal_flickering'][1]) != coverage['accepted_videos']:
        raise ValueError('Flickering scorer did not evaluate every accepted static video; refusing an inaccurate coverage report')
    archive = work / 'evaluation_results.zip'
    temporary = archive.with_suffix('.tmp')
    try:
        with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as zipped:
            zipped.writestr('eval_results.json', json.dumps(merged, allow_nan=False))
        os.replace(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory(prefix='score-unpack-', dir=work) as directory:
        runner([sys.executable, str(repo / 'scripts/cal_final_score.py'), '--zip_file', str(archive),
                '--model_name', directory], repo, work / 'total_score.txt', progress)
    scores = parse_scores((work / 'total_score.txt').read_text(encoding='utf-8'))
    report = dict(model=model_name, benchmark='VBench-1', dimensions={d: merged[d][0] for d in DIMENSIONS},
                  scores=scores, scores_percent={k: v * 100 for k, v in scores.items()},
                  source_results={k: str(v) for k, v in results.items()})
    if coverage is not None:
        report['flickering_coverage'] = coverage
        report['evaluation_status'] = 'partial_flickering' if coverage['partial'] else 'full_coverage'
        if coverage['partial']:
            note = (f"PARTIAL FLICKERING COVERAGE: {coverage['accepted_videos']}/{coverage['target_videos']} videos, "
                    f"{coverage['prompts_with_samples']}/{coverage['prompts_total']} prompts represented. "
                    'Total uses only accepted static videos for flickering; do not compare as full-coverage results.')
            report['coverage_warning'] = note
            with (work / 'total_score.txt').open('a', encoding='utf-8') as stream:
                stream.write('\n' + note + '\n')
            tqdm.write(note)
    if (work / 'run.json').is_file():
        run = read_json(work / 'run.json')
        report['generation_prompts'] = run.get('generation_prompts', {'mode': 'unknown'})
        report['flickering_selection'] = run.get('flickering_selection', 'static_filter')
        if report['flickering_selection'] == 'first_five':
            report['evaluation_status'] = 'fixed_first_five'
            note = ('FIXED FIRST FIVE: temporal_flickering uses original sample indices 0..4 without static filtering. '
                    'Compare only with the same sampling protocol, not content-filtered VBench results.')
            report['protocol_warning'] = note
            with (work / 'total_score.txt').open('a', encoding='utf-8') as stream:
                stream.write('\n' + note + '\n')
            tqdm.write(note)
    atomic_json(work / 'scores.json', report)
    atomic_json(work / 'eval_results.json', merged)
    return scores


def evaluate(args, samples, labels, manifest, runner=run_logged):
    work, repo = args.output_path, args.vbench_dir
    allow_partial = getattr(args, 'allow_partial_flickering', False)
    prefiltered = getattr(args, 'filtered_dir', None)
    selection = getattr(args, 'flickering_selection', 'first_five')
    if selection not in ('first_five', 'static_filter'):
        raise ValueError('Unknown flickering selection mode')
    if selection == 'first_five' and prefiltered is not None:
        raise ValueError('--filtered_dir requires --flickering_selection static_filter; first_five selects original samples')
    selection_stage = 'first_five' if selection == 'first_five' else 'static_filter'
    allow_partial = allow_partial and selection == 'static_filter'
    manifest = dict(manifest, flickering_selection=selection)
    coverage = None
    manifest_path = work / 'run.json'
    if manifest_path.exists():
        if read_json(manifest_path) != manifest:
            raise ValueError('Samples, evaluation code or settings changed. Use a new OUTPUT_DIR; old scores are not reusable.')
    elif any(p.name != '.generation.lock' for p in work.iterdir()):
        raise ValueError('Evaluation output is nonempty but has no run.json; choose a new OUTPUT_DIR')
    else:
        atomic_json(manifest_path, manifest)
    run_id = json_digest(manifest)
    stages = ['dynamic_degree', selection_stage] + [d for d in DIMENSIONS if d != 'dynamic_degree']
    results, filtered, filter_digest = {}, None, None
    with tqdm(total=18, desc='VBench evaluation', unit='stage', dynamic_ncols=True) as progress:
        for name in stages:
            progress.set_postfix_str('', refresh=False)
            progress.set_description(f'VBench {name}')
            signature = json_digest(dict(run=run_id, stage=name,
                                         filter=filter_digest if name == 'temporal_flickering' else None,
                                         raft=file_digest(args.raft_model) if name == 'static_filter' and args.raft_model.is_file() else None))
            cached = cached_stage(work, name, signature)
            if cached is not None:
                output = work / cached['output']
                if name == selection_stage:
                    validate_filter(output, labels, samples, allow_partial=allow_partial, selection=selection)
                else:
                    read_dimension_result(output, name)
                tqdm.write(f'Resume: {name} already complete')
            else:
                stage_dir = work / 'stages' / name
                stage_dir.mkdir(parents=True, exist_ok=True)
                attempt = Path(tempfile.mkdtemp(prefix='attempt-', dir=stage_dir))
                if name == selection_stage:
                    if selection == 'first_five':
                        select_first_five(attempt, labels, samples)
                        tqdm.write('Flickering: fixed original indices 0,1,2,3,4; no content filtering')
                    elif prefiltered is not None:
                        source_dir = Path(prefiltered)
                        sources = validate_filter(source_dir, labels, samples, allow_partial=allow_partial)
                        for source in sources:
                            target = attempt / source.relative_to(source_dir)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(source, target)
                        tqdm.write(f'Reusing existing static filter: {source_dir}; no RAFT rerun')
                    else:
                        if not args.raft_model.is_file():
                            raise FileNotFoundError(f'RAFT weights missing: {args.raft_model}. Set RAFT_MODEL to raft-things.pth; '
                                                    'dynamic_degree normally downloads the default weights.')
                        command, environment = filter_command(args, samples, attempt, stage_dir)
                        runner(command, repo, attempt / 'process.log', progress, env=environment)
                    artifacts = validate_filter(attempt, labels, samples, allow_partial=allow_partial, selection=selection)
                    output = attempt
                else:
                    video_dir = filtered if name == 'temporal_flickering' else samples
                    runner(eval_command(repo, video_dir, attempt, name, args.num_gpus,
                                        args.preprocessing, args.local_weights), repo, attempt / 'process.log', progress)
                    files = list(attempt.glob('*_eval_results.json'))
                    if len(files) != 1:
                        raise ValueError(f'Expected exactly one result JSON in {attempt}; got {len(files)}')
                    output = files[0]
                    read_dimension_result(output, name)
                    artifacts = [output]
                cached = save_stage(work, name, signature, artifacts, output)
            if name == selection_stage:
                filtered = output / 'filtered_videos'
                filter_digest = json_digest(cached['artifacts'])
                coverage = filter_coverage(output)
                coverage['selection'] = selection
                atomic_json(work / 'flickering_coverage.json', coverage)
                tqdm.write(f"Flickering coverage: {coverage['accepted_videos']}/{coverage['target_videos']} videos; "
                           f"{coverage['prompts_with_samples']}/{coverage['prompts_total']} prompts")
            else:
                results[name] = output
            progress.update(1)
        progress.set_description('VBench official total')
        scores = aggregate(repo, work, args.model_name, results, progress, runner, coverage=coverage)
        progress.update(1)
    print('\n' + '\n'.join(f'{name}: {score:.6f} ({score * 100:.2f}%)' for name, score in scores.items()))
    print(f'Results: {work / "scores.json"}\nOfficial output: {work / "total_score.txt"}')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', required=True, help='Generation output root or its videos/ directory')
    parser.add_argument('--vbench_dir', default=str(ROOT.parent / 'VBench'))
    parser.add_argument('--output_path', required=True)
    parser.add_argument('--model_name')
    parser.add_argument('--expect_prompt_mode', choices=('raw', 'extended'), help='Check generation manifest; scoring always uses original VBench prompts')
    parser.add_argument('--num_gpus', type=int, default=4)
    parser.add_argument('--flickering_selection', choices=('first_five', 'static_filter'), default='first_five',
                        help='Default: fixed original indices 0..4, no content filtering; static_filter keeps the legacy protocol')
    parser.add_argument('--filter_gpus', type=int, default=1, help='static_filter only: 1 serial, >1 parallel; ignored by first_five')
    parser.add_argument('--raft_model', default=str(Path(os.getenv('VBENCH_CACHE_DIR', str(Path.home() / '.cache/vbench'))) / 'raft_model/models/raft-things.pth'))
    parser.add_argument('--preprocessing', choices=('longer', 'shorter', 'shorter_centercrop', 'None'), default='longer')
    parser.add_argument('--local_weights', action='store_true', help='Pass official local-weight option to evaluate.py')
    parser.add_argument('--allow_partial_flickering', action='store_true', help='Explicitly allow fewer than 5 accepted videos per prompt; total will be labelled partial coverage')
    parser.add_argument('--filtered_dir', type=Path, help='Reuse an existing attempt directory containing filtered_static_video.json and filtered_videos/')
    parser.add_argument('--dry_run', action='store_true', help='Read-only sample/config preflight; no CUDA or evaluation model imports')
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    args.vbench_dir = Path(args.vbench_dir).resolve(strict=True)
    args.output_path = Path(args.output_path).resolve()
    args.raft_model = Path(args.raft_model).expanduser().resolve()
    if args.num_gpus <= 0 or (args.flickering_selection == 'static_filter' and args.filter_gpus <= 0):
        raise ValueError('num_gpus and active filter_gpus must be positive')
    if args.flickering_selection == 'first_five':
        if args.filtered_dir is not None:
            raise ValueError('--filtered_dir requires --flickering_selection static_filter')
        if args.allow_partial_flickering:
            print('first_five ignores --allow_partial_flickering: all original indices 0..4 are required.')
        args.allow_partial_flickering = False
    repo = args.vbench_dir
    sources = ['evaluate.py', 'static_filter.py', 'scripts/cal_final_score.py', 'scripts/constant.py',
               'vbench/VBench_full_info.json', 'vbench/__init__.py', 'vbench/utils.py', 'vbench/distributed.py']
    sources += [f'vbench/{d}.py' for d in DIMENSIONS]
    code = {p: file_digest(repo / p) for p in sources}
    samples, labels, snapshot = inspect_samples(args.samples, repo / 'vbench/VBench_full_info.json', args.flickering_selection)
    generation_prompts = generation_prompt_info(samples, args.expect_prompt_mode)
    print("Generation prompt mode:", generation_prompts['mode'], "(scoring uses original VBench prompts)")
    args.model_name = args.model_name or samples.parent.name
    if samples == args.output_path or samples in args.output_path.parents:
        raise ValueError('Do not place evaluation outputs inside the MP4 directory')
    manifest = dict(schema=1, model=args.model_name, samples=str(samples), sample_snapshot=snapshot,
                    vbench_dir=str(repo), source_hashes=code, runner_hash=file_digest(Path(__file__)),
                    preprocessing=args.preprocessing, local_weights=args.local_weights, raft_model=str(args.raft_model),
                    python=sys.executable, python_version=sys.version)
    manifest['generation_prompts'] = generation_prompts
    manifest['allow_partial_flickering'] = args.allow_partial_flickering
    if args.filtered_dir is not None:
        args.filtered_dir = args.filtered_dir.resolve(strict=True)
        artifacts = validate_filter(args.filtered_dir, labels, samples, allow_partial=args.allow_partial_flickering)
        manifest['reused_filter'] = dict(path=str(args.filtered_dir),
                                       hashes={str(p.relative_to(args.filtered_dir)): file_digest(p) for p in artifacts})
        coverage = filter_coverage(args.filtered_dir)
        print(f"Reusing filter: {coverage['accepted_videos']}/{coverage['target_videos']} static videos; no RAFT rerun")
    elif args.flickering_selection == 'static_filter' and args.filter_gpus > 1:
        manifest['static_filter'] = dict(mode='parallel_prompt', implementation=file_digest(ROOT / 'scripts/filter_vbench_parallel.py'))
    manifest['flickering_selection'] = args.flickering_selection
    print(f'Samples: {samples}\nVideos: {snapshot["count"]}\nOutput: {args.output_path}')
    print(f'Plan: 16 dimensions ({args.num_gpus} GPUs per dimension), official total-score formula.')
    if args.flickering_selection == 'first_five':
        print('Selection: fixed original sample indices 0,1,2,3,4; no static filtering or filter GPU job.')
        print('Protocol differs from content-filtered VBench: compare all methods using this same selection.')
    else:
        print('Coverage policy: ' + ('allow partial flickering, label coverage in results' if args.allow_partial_flickering
                                    else 'strict: require 5 static videos per flickering prompt'))
    if args.dry_run:
        print(shlex.join(eval_command(repo, samples, args.output_path / 'stages/dynamic_degree',
                                      'dynamic_degree', args.num_gpus, args.preprocessing, args.local_weights)))
        if args.flickering_selection == 'static_filter' and args.filtered_dir is None:
            command, _ = filter_command(args, samples, args.output_path / 'stages/static_filter/attempt',
                                        args.output_path / 'stages/static_filter')
            print(shlex.join(command))
        print('DRY RUN: no files written, weights downloaded, or GPU jobs started.')
        return
    if int(os.getenv('WORLD_SIZE', '1')) > 1:
        raise ValueError('Run the wrapper with python/bash, not torchrun')
    import torch
    requested = max(args.num_gpus, args.filter_gpus) if args.flickering_selection == 'static_filter' else args.num_gpus
    if not torch.cuda.is_available() or requested > torch.cuda.device_count():
        raise RuntimeError(f'Requested {requested} GPUs but torch sees {torch.cuda.device_count()}')
    manifest['torch_version'] = torch.__version__
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ['PYTHONUNBUFFERED'] = '1'
    with run_lock(args.output_path):
        evaluate(args, samples, labels, manifest)


if __name__ == '__main__':
    main()
