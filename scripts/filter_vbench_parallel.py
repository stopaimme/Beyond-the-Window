"""Multi-GPU scheduling of the unchanged official VBench static-video filter."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import importlib.util
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import re
import shutil
import sys
import tempfile
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tqdm import tqdm
from utils.vbench_generation import atomic_json, file_digest, json_digest, run_lock, video_filename


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def prompt_tasks(samples, full_info):
    """Match the official lexicographic filename order (not numeric index order)."""
    samples = Path(samples).resolve(strict=True)
    prompts = sorted({item['prompt_en'] for item in read_json(full_info)
                      if 'temporal_flickering' in item['dimension']})
    groups = {prompt: [] for prompt in prompts}
    for path in sorted(samples.glob('*.mp4')):
        prompt = re.sub(r'-\d+$', '', path.stem)
        if prompt in groups:
            stat = path.stat()
            if stat.st_size <= 0:
                raise ValueError(f'Empty candidate: {path}')
            groups[prompt].append(dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns))
    if not groups or any(not candidates for candidates in groups.values()):
        raise ValueError('Missing temporal-flickering candidates')
    return [dict(prompt=p, candidates=groups[p]) for p in prompts]


def gpu_tokens(count, visible, requested):
    if requested <= 0 or requested > count:
        raise ValueError(f'Requested {requested} filter GPUs; only {count} visible')
    if visible is None:
        return [str(i) for i in range(requested)]
    tokens = [item.strip() for item in visible.split(',')]
    if len(tokens) < requested or any(not item or item == '-1' for item in tokens[:requested]):
        raise ValueError('CUDA_VISIBLE_DEVICES does not cover the requested filter GPUs')
    return tokens[:requested]


def ledger_path(cache, task):
    return Path(cache) / 'prompts' / (json_digest(task['prompt']) + '.json')


def cached_decisions(cache, task, signature):
    path = ledger_path(cache, task)
    if not path.exists():
        return []
    record = read_json(path)
    if record.get('signature') != signature or record.get('prompt') != task['prompt']:
        raise ValueError(f'Incompatible filter decision record: {path}')
    decisions = record.get('decisions')
    if not isinstance(decisions, list) or len(decisions) > len(task['candidates']):
        raise ValueError(f'Invalid filter decision record: {path}')
    accepted = 0
    for decision, candidate in zip(decisions, task['candidates']):
        if accepted == 5 or decision.get('candidate') != candidate or type(decision.get('static')) is not bool:
            raise ValueError(f'Filter cache is not a valid ordered prefix: {path}')
        if decision.get('sha256') != file_digest(candidate['path']):
            raise ValueError(f'Candidate changed since filtering: {candidate["path"]}')
        accepted += decision['static']
    return decisions


def process_prompt(task, cache, signature, infer, notify=lambda *args: None):
    """Checkpoint positive AND negative decisions after each completed video."""
    decisions = cached_decisions(cache, task, signature)
    accepted = [d['candidate']['path'] for d in decisions if d['static']]
    if decisions:
        notify('cached', len(decisions))
    path = ledger_path(cache, task)
    for candidate in task['candidates'][len(decisions):]:
        if len(accepted) == 5:
            break
        source = Path(candidate['path'])
        stat = source.stat()
        if (stat.st_size, stat.st_mtime_ns) != (candidate['size'], candidate['mtime_ns']):
            raise ValueError(f'Candidate changed during filtering: {source}')
        digest = file_digest(source)
        is_static = bool(infer(str(source)))
        decision = dict(candidate=candidate, sha256=digest, static=is_static)
        decisions.append(decision)
        atomic_json(path, dict(signature=signature, prompt=task['prompt'], decisions=decisions))
        if is_static:
            accepted.append(str(source))
        notify('tested', 1)
    notify('skipped', len(task['candidates']) - len(decisions))
    return dict(static_count=len(accepted), static_path=accepted)


def official_filter(repo, model):
    """Called only inside a spawned process with exactly one visible GPU."""
    import torch
    import cv2
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.cuda.set_device(0)
    sys.path.insert(0, str(repo))
    spec = importlib.util.spec_from_file_location('vbench_official_static_filter', Path(repo) / 'static_filter.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.DEVICE = 'cuda:0'
    options = argparse.Namespace(model=str(model), small=False, mixed_precision=False, alternate_corr=False)
    return module.StaticFilter(options, device='cuda:0')


def filter_worker(rank, token, task_queue, events, options):
    os.environ['CUDA_VISIBLE_DEVICES'] = token
    log_path = Path(options['output']) / f'worker-{rank}.log'
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                detector = None
                while True:
                    task = task_queue.get()
                    if task is None:
                        break
                    events.put(('active', rank, task['prompt']))
                    print(f"prompt={task['prompt']}; visible GPU={token}", flush=True)
                    def infer(path):
                        nonlocal detector
                        if detector is None:
                            detector = official_filter(options['repo'], options['model'])
                        return detector.infer(path)
                    def notify(kind, value):
                        events.put((kind, rank, value))
                    result = process_prompt(task, options['cache'], options['signature'], infer, notify)
                    events.put(('prompt_done', rank, (task['prompt'], result)))
            except BaseException:
                traceback.print_exc()
                raise
    except BaseException as exc:
        events.put(('error', rank, f'{type(exc).__name__}: {exc}; see {log_path}'))
        raise


def schedule(tasks, tokens, options, status_path, target=filter_worker):
    context = mp.get_context('spawn')
    task_queue, events = context.Queue(), context.Queue()
    workers, results = [], {}
    counts = dict(tested=0, cached=0, skipped=0)
    last_status = 0.0
    def update_status(force=False):
        nonlocal last_status
        if not force and time.monotonic() - last_status < 1:
            return
        atomic_json(status_path, dict(prompts_done=len(results), prompts_total=len(tasks),
                                     candidates_total=sum(len(t['candidates']) for t in tasks), **counts))
        last_status = time.monotonic()
    try:
        for task in tasks:
            task_queue.put(task)
        for _ in tokens:
            task_queue.put(None)
        update_status(force=True)
        with tqdm(total=len(tasks), desc='Static filter prompts', unit='prompt', dynamic_ncols=True) as progress:
            for rank, token in enumerate(tokens):
                process = context.Process(target=target, args=(rank, token, task_queue, events, options))
                process.start()
                workers.append(process)
            while True:
                try:
                    kind, rank, payload = events.get(timeout=1)
                except Empty:
                    failed = [p for p in workers if p.exitcode not in (None, 0)]
                    if failed:
                        raise RuntimeError(f'Static-filter worker exited with {failed[0].exitcode}; see worker logs')
                    if all(not p.is_alive() for p in workers):
                        break
                    continue
                if kind == 'error':
                    raise RuntimeError(f'Filter GPU {rank}: {payload}')
                if kind in counts:
                    counts[kind] += payload
                elif kind == 'prompt_done':
                    prompt, result = payload
                    if prompt in results:
                        raise RuntimeError(f'Duplicate prompt result: {prompt}')
                    results[prompt] = result
                    progress.update(1)
                elif kind == 'active':
                    tqdm.write(f'GPU {rank}: {payload}')
                update_status()
                progress.set_postfix(counts)
            update_status(force=True)
            if set(results) != {t['prompt'] for t in tasks}:
                raise RuntimeError('Static filter exited without results for every prompt')
    finally:
        for process in workers:
            if process.is_alive():
                process.terminate()
        for process in workers:
            process.join(timeout=10)
            if process.is_alive():
                process.kill()
                process.join()
        task_queue.cancel_join_thread()
        task_queue.close()
        events.close()
        events.join_thread()
    return {task['prompt']: results[task['prompt']] for task in tasks}


def write_results(output, results, allow_partial=False):
    output = Path(output)
    destination = output / 'filtered_videos'
    expected = {video_filename(prompt, i) for prompt, item in results.items() for i in range(item['static_count'])}
    destination.mkdir(exist_ok=True)
    if {p.name for p in destination.iterdir()} - expected:
        raise ValueError('Stale files in filtered_videos; use a new result_path')
    for prompt, item in results.items():
        for index, source in enumerate(item['static_path']):
            target = destination / video_filename(prompt, index)
            with tempfile_video(output) as temporary:
                shutil.copyfile(source, temporary)
                os.replace(temporary, target)
    atomic_json(output / 'filtered_static_video.json', results)
    short = {p: item['static_count'] for p, item in results.items() if item['static_count'] < 5}
    if short and not allow_partial:
        raise ValueError(f'{len(short)} prompts have fewer than 5 static videos. '
                         f'See {output / "filtered_static_video.json"}; strict coverage check stopped scoring.')
    if not any(item['static_count'] for item in results.values()):
        raise ValueError('No accepted static videos; cannot compute temporal_flickering')
    if short:
        print(f'WARNING: partial flickering coverage: {len(short)} prompts have fewer than 5 samples.')


@contextmanager
def tempfile_video(output):
    fd, name = tempfile.mkstemp(prefix='filtered-', suffix='.tmp', dir=output)
    os.close(fd)
    path = Path(name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--vbench_dir', required=True)
    parser.add_argument('--videos_path', required=True)
    parser.add_argument('--result_path', required=True)
    parser.add_argument('--cache_path', required=True, help='Persistent per-candidate decisions across attempts')
    parser.add_argument('--model', required=True)
    parser.add_argument('--num_gpus', type=int, default=4)
    parser.add_argument('--allow_partial_flickering', action='store_true')
    parser.add_argument('--dry_run', action='store_true')
    args = parser.parse_args(argv)
    repo = Path(args.vbench_dir).resolve(strict=True)
    output, cache = Path(args.result_path).resolve(), Path(args.cache_path).resolve()
    tasks = prompt_tasks(args.videos_path, repo / 'vbench/VBench_full_info.json')
    if args.num_gpus <= 0:
        raise ValueError('num_gpus must be positive')
    print(f'Static filter: {len(tasks)} prompts, at most {sum(len(t["candidates"]) for t in tasks)} candidates; '
          f'{args.num_gpus} GPUs, official order/FP32/20 iterations/full frames unchanged.')
    if args.dry_run:
        return
    import torch
    tokens = gpu_tokens(torch.cuda.device_count(), os.environ.get('CUDA_VISIBLE_DEVICES'), args.num_gpus)
    model = Path(args.model).resolve(strict=True)
    sources = [repo / 'static_filter.py', repo / 'vbench/utils.py']
    sources += sorted((repo / 'vbench/third_party/RAFT/core').rglob('*.py'))
    manifest = dict(schema=1, tasks=tasks, model_sha256=file_digest(model),
                    source_hashes={str(p.relative_to(repo)): file_digest(p) for p in sources},
                    implementation=file_digest(Path(__file__)), torch_version=str(torch.__version__),
                    cuda_version=torch.version.cuda, gpu_types=sorted({torch.cuda.get_device_name(i) for i in range(args.num_gpus)}))
    samples = Path(args.videos_path).resolve()
    if any(path == samples or samples in path.parents for path in (cache, output)):
        raise ValueError('Keep filter outputs outside the raw video directory')
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(cache):
        record = cache / 'run.json'
        if record.exists() and read_json(record) != manifest:
            raise ValueError('Filter cache inputs/code/runtime changed; use a new cache_path')
        if not record.exists():
            atomic_json(record, manifest)
        (cache / 'prompts').mkdir(exist_ok=True)
        options = dict(repo=str(repo), model=str(model), output=str(output), cache=str(cache), signature=json_digest(manifest))
        results = schedule(tasks, tokens, options, output / 'filter_progress.json')
        write_results(output, results, allow_partial=args.allow_partial_flickering)
    print(f'Static filtering complete: {sum(r["static_count"] for r in results.values())} accepted videos')


if __name__ == '__main__':
    main()
