"""Frame-exact VBench-Long splitting with bounded CPU/GPU workers and per-video receipts."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from fractions import Fraction
import json
import multiprocessing
import os
from pathlib import Path
from queue import Queue
import shutil
import signal
import subprocess
import sys
import tempfile

from tqdm import tqdm

from utils.vbench_generation import atomic_json, json_digest


ENCODINGS = {
    'official': 'decord_rgb_torchvision_default',
    'ffmpeg': 'libx264_ultrafast_crf0_yuv420p',
    'nvenc': 'h264_nvenc_p1_lossless_constqp0_yuv420p',
}


def intervals(frames, fps, seconds):
    """Match official full clips plus a backward-overlapping final clip."""
    size = int(Fraction(str(fps)) * Fraction(str(seconds)))
    if frames <= 0 or size <= 0:
        raise ValueError('Positive video length and clip duration required')
    if frames < size:
        return [(0, frames, 'full')]
    result = [(a, a + size, f'{i:03d}') for i, a in enumerate(range(0, frames - size + 1, size))]
    if frames % size:
        result.append((frames - size, frames, f'{len(result):03d}'))
    return result


def encoding_args(backend, size):
    if backend == 'ffmpeg':
        return ['-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '0', '-pix_fmt', 'yuv420p',
                '-bf', '0', '-g', str(size), '-keyint_min', str(size), '-sc_threshold', '0']
    if backend == 'nvenc':
        return ['-c:v', 'h264_nvenc', '-gpu', '0', '-preset', 'p1', '-tune', 'lossless',
                '-rc', 'constqp', '-qp', '0', '-pix_fmt', 'yuv420p', '-bf', '0', '-g', str(size), '-forced-idr', '1']
    raise ValueError(f'Unknown FFmpeg split backend: {backend}')


def nvenc_probe(token):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=token)
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-f', 'lavfi',
               '-i', 'color=c=black:s=64x64:r=16', '-frames:v', '2']
    command += encoding_args('nvenc', 32) + ['-f', 'null', '-']
    try:
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
        return result.returncode == 0, result.stderr[-1500:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)


def select_backend(requested, count):
    if requested in ('official', 'ffmpeg'):
        return requested, []
    visible = os.getenv('CUDA_VISIBLE_DEVICES')
    errors = []
    if visible is not None:
        tokens = [t.strip() for t in visible.split(',') if t.strip() and t.strip() != '-1'][:count]
    elif shutil.which('nvidia-smi'):
        try:
            result = subprocess.run(['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
                                    capture_output=True, text=True, timeout=15, check=True)
            tokens = result.stdout.split()[:count]
        except (OSError, subprocess.SubprocessError) as exc:
            tokens = []
            errors.append(f'GPU enumeration failed: {exc}')
    else:
        tokens = ['0']
    working = []
    for token in dict.fromkeys(tokens):
        ok, error = nvenc_probe(token)
        if ok:
            working.append(token)
        else:
            errors.append(f'GPU {token}: {error}')
    if working:
        print(f'Split backend: NVENC GPU encoding, devices={working}; CPU decoding/filtering', flush=True)
        return 'nvenc', working
    message = '\n'.join(errors) or 'No visible GPU'
    if requested == 'nvenc':
        raise RuntimeError(f'NVENC is unavailable; use --split_backend ffmpeg.\n{message}')
    print(f'NVENC unavailable; using parallel CPU FFmpeg splitting.\n{message}', flush=True)
    return 'ffmpeg', []


def commands(source, target, info, seconds, backend):
    spans = intervals(info['frames'], info['fps'], seconds)
    size = int(Fraction(info['fps']) * Fraction(str(seconds)))
    common = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', '-y', '-threads', '1',
              '-i', str(source), '-map', '0:v:0', '-an', '-sn', '-dn']
    encoding = encoding_args(backend, size) + ['-threads', '1', '-fps_mode', 'passthrough']
    if len(spans) == 1:
        return [common + ['-frames:v', str(info['frames'])] + encoding + [str(target / '000.mp4')]], spans
    full_count = info['frames'] // size
    cuts = ','.join(str(i * size) for i in range(1, full_count))
    main = common + ['-frames:v', str(full_count * size), '-force_key_frames', f'expr:gte(n,n_forced*{size})'] + encoding
    if full_count > 1:
        main += ['-f', 'segment', '-segment_frames', cuts, '-reset_timestamps', '1', '-segment_start_number', '0',
                 str(target / '%03d.mp4')]
    else:
        main += [str(target / '000.mp4')]
    result = [main]
    if info['frames'] % size:
        start, end, _ = spans[-1]
        tail = common + ['-vf', f'trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS', '-frames:v', str(size)]
        result.append(tail + encoding + [str(target / f'{full_count:03d}.mp4')])
    return result, spans


def video_info(path):
    raw = subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames',
                                   '-show_entries', 'stream=width,height,avg_frame_rate,nb_read_frames', '-of', 'json', str(path)])
    stream = json.loads(raw)['streams'][0]
    return dict(width=int(stream['width']), height=int(stream['height']),
                fps=str(Fraction(stream['avg_frame_rate'])), frames=int(stream['nb_read_frames']))


def snapshot(directory):
    result = []
    for path in sorted(directory.iterdir()):
        if path.is_symlink() or not path.is_file() or path.suffix != '.mp4' or path.stat().st_size == 0:
            raise ValueError(f'Unexpected split artifact: {path}')
        stat = path.stat()
        result.append(dict(name=path.name, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
    return result


def managed_path(root, path):
    root, path = Path(root).absolute(), Path(path).absolute()
    relative = path.relative_to(root)
    if '..' in relative.parts:
        raise ValueError('Managed output path escapes its root')
    current = root
    for part in ('', *relative.parts):
        current = current / part
        if current.is_symlink():
            raise ValueError(f'Refusing symlinked managed output path: {current}')
    return path


def cached_video(output, prefix, seconds, backend):
    signature = json_digest(dict(prefix=prefix, seconds=str(Fraction(str(seconds))), encoding=ENCODINGS[backend], splitter_version=1))
    directory = managed_path(output, output / 'input/split_clip' / Path(prefix['name']).stem)
    receipt = managed_path(output, output / 'split_receipts' / (json_digest(prefix['name']) + '.json'))
    if directory.is_dir() and any(p.is_symlink() for p in directory.iterdir()):
        raise ValueError(f'Refusing symlinked split artifact: {directory}')
    try:
        if receipt.is_file() and directory.is_dir():
            record = json.loads(receipt.read_text())
            if record.get('signature') == signature and record.get('artifacts') == snapshot(directory):
                spans = intervals(prefix['evaluated']['frames'], prefix['evaluated']['fps'], seconds)
                expected = {f'{Path(prefix["name"]).stem}_{suffix}.mp4' for _, _, suffix in spans}
                if {p['name'] for p in record['artifacts']} == expected:
                    return True, signature
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return False, signature


def publish_clips(output, prefix, seconds, backend, temporary):
    info = prefix['evaluated']
    stem = Path(prefix['name']).stem
    spans = intervals(info['frames'], info['fps'], seconds)
    expected = {f'{stem}_{suffix}.mp4' for _, _, suffix in spans}
    if {p.name for p in temporary.iterdir()} != expected:
        raise RuntimeError(f'Unexpected clip count/names: {stem}')
    for start, end, suffix in spans:
        path = temporary / f'{stem}_{suffix}.mp4'
        if video_info(path) != dict(info, frames=end - start):
            raise RuntimeError(f'Clip frame count/FPS/geometry mismatch: {path}')
    destination = managed_path(output, output / 'input/split_clip' / stem)
    managed_path(output, temporary)
    if destination.exists():
        shutil.rmtree(destination)
    os.replace(temporary, destination)
    _, signature = cached_video(output, prefix, seconds, backend)
    atomic_json(output / 'split_receipts' / (json_digest(prefix['name']) + '.json'),
                dict(signature=signature, spans=spans, artifacts=snapshot(destination)))


def official_split_job(job):
    repo, output, prefix, seconds = job
    sys.path.insert(0, str(repo))
    import torch
    from vbench2_beta_long.utils import split_video_into_clips
    torch.set_num_threads(1)
    source = output / 'input' / prefix['name']
    log_path = output / 'split_logs' / (json_digest(prefix['name']) + '.log')
    with tempfile.TemporaryDirectory(prefix='split-', dir=output / 'partial') as temp, \
            log_path.open('w') as log, redirect_stdout(log), redirect_stderr(log):
        folder = split_video_into_clips(str(source), temp, int(seconds))
        publish_clips(output, prefix, seconds, 'official', Path(folder))


def prepare_clips(args, run, prefixes):
    import yaml
    output, backend = args.output_path, run['split_backend']
    length_file = args.vbench_dir / 'vbench2_beta_long/configs/clip_length_mix.yaml'
    lengths = yaml.safe_load(length_file.read_text())
    by_name = {p['name']: p for p in prefixes}
    for folder in ('input/split_clip', 'split_receipts', 'split_logs', 'partial'):
        managed_path(output, output / folder).mkdir(parents=True, exist_ok=True)
    jobs = []
    for entry in run['files']:
        duration = max(lengths[d] for d in entry['dimensions'])
        if duration <= 0 or int(duration) != duration:
            raise ValueError('Official clip lengths must be positive integer seconds')
        prefix = by_name[entry['name']]
        done, _ = cached_video(output, prefix, duration, backend)
        if not done:
            jobs.append((prefix, duration))
    print(f'Splitting backend={backend}, workers={args.split_workers}; cached={len(run["files"]) - len(jobs)}, pending={len(jobs)}', flush=True)
    if not jobs:
        return
    if backend == 'official':
        pool = multiprocessing.get_context('spawn').Pool(processes=args.split_workers)
        try:
            requests = [(args.vbench_dir, output, p, d) for p, d in jobs]
            for _ in tqdm(pool.imap_unordered(official_split_job, requests, chunksize=1),
                          total=len(requests), desc='Split videos (official CPU)'):
                pass
            pool.close()
        except BaseException:
            pool.terminate()
            raise
        finally:
            pool.join()
        return
    devices = Queue()
    tokens = getattr(args, 'split_gpu_tokens', [])
    for token in tokens:
        devices.put(token)
    workers = min(args.split_workers, len(tokens)) if backend == 'nvenc' else args.split_workers
    if workers < 1:
        raise ValueError('NVENC splitting requires a probed GPU')
    import threading
    stop = threading.Event()

    def execute(command, env, log):
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while process.poll() is None:
                if stop.wait(.1):
                    raise RuntimeError('Split cancelled after another job failed')
            if process.returncode:
                raise RuntimeError(f'FFmpeg exited {process.returncode}; see {log.name}')
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()

    def split_one(prefix, seconds):
        if stop.is_set():
            return
        token = devices.get() if backend == 'nvenc' else None
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=token) if token is not None else dict(os.environ, CUDA_VISIBLE_DEVICES='')
        try:
            log_path = output / 'split_logs' / (json_digest(prefix['name']) + '.log')
            with tempfile.TemporaryDirectory(prefix='split-', dir=output / 'partial') as temp, log_path.open('w') as log:
                directory = Path(temp)
                command_list, spans = commands(output / 'input' / prefix['name'], directory, prefix['evaluated'], seconds, backend)
                for command in command_list:
                    if stop.is_set():
                        return
                    execute(command, env, log)
                for i, (_, _, suffix) in enumerate(spans):
                    (directory / f'{i:03d}.mp4').rename(directory / f'{Path(prefix["name"]).stem}_{suffix}.mp4')
                publish_clips(output, prefix, seconds, backend, directory)
        except BaseException:
            stop.set()
            raise
        finally:
            if token is not None:
                devices.put(token)

    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = [pool.submit(split_one, p, d) for p, d in jobs]
        for future in tqdm(as_completed(futures), total=len(futures), desc=f'Split videos ({backend})'):
            future.result()
    except BaseException:
        stop.set()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
