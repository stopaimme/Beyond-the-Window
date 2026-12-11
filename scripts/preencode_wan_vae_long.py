"""Long video -> Wan2.1 mean latents, capped at 45 seconds by default, with bounded GPU memory."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import importlib.util
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import select
import shutil
import subprocess
import tempfile
import time
import traceback

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
VAE_SOURCE = ROOT / 'wan/modules/vae.py'
EXTENSIONS = {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--vae-checkpoint', type=Path, default=ROOT / 'wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth')
    parser.add_argument('--num-gpus', type=int, default=8)
    parser.add_argument('--max-seconds', type=float, default=45.0, help='Encode at most the first N seconds; shorter videos stay shorter; 0 disables the duration cap')
    parser.add_argument('--max-frames', type=int, default=0, help='Optional additional cap AFTER resampling; 0 disables the frame-count cap')
    parser.add_argument('--fps', type=float, default=16.0, help='Temporal resampling FPS; 0 keeps every original frame')
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--width', type=int, default=832)
    parser.add_argument('--tail', choices=('pad', 'trim'), default='pad', help='Align to 4k+1; pad repeats at most 3 final frames')
    parser.add_argument('--dtype', choices=('float32', 'bfloat16', 'float16'), default='float32', help='Encoder compute precision')
    parser.add_argument('--save-dtype', choices=('float32', 'bfloat16', 'float16'), default='float32')
    parser.add_argument('--decode-threads', type=int, default=2)
    parser.add_argument('--decode-timeout', type=float, default=180, help='Inactivity timeout waiting for decoder bytes, not full-video time')
    parser.add_argument('--max-videos', type=int, help='Limit the deterministic directory scan for a smoke run')
    parser.add_argument('--verify-existing', action='store_true', help='Hash latent outputs before skipping; default uses size+mtime')
    parser.add_argument('--dry-run', action='store_true', help='Scan and probe only, without models, GPUs or output writes')
    return parser.parse_args(argv)


def digest_file(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def identity(path):
    stat = Path(path).stat()
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def output_lock(root):
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.preencode.lock').open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another pre-encoder owns {root}') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def output_relative(relative):
    relative = Path(relative)
    if relative.parent == Path('.'):
        shard = 'shard-root'
    elif len(relative.parent.parts) == 1:
        shard = 'shard-' + relative.parent.name
    else:
        shard = 'shard-' + hashlib.sha256(relative.parent.as_posix().encode()).hexdigest()[:16]
    sample = relative.stem if relative.suffix.lower() == '.mp4' else relative.name
    return Path(shard) / sample / (sample + '.latent.pt')


def prepare(args):
    args.input_dir = args.input_dir.expanduser().resolve(strict=True)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.vae_checkpoint = args.vae_checkpoint.expanduser().resolve(strict=True)
    if not args.input_dir.is_dir() or not args.vae_checkpoint.is_file() or not args.vae_checkpoint.stat().st_size:
        raise ValueError('Require an input directory and a nonempty VAE checkpoint')
    if args.input_dir == args.output_dir or args.input_dir in args.output_dir.parents or args.output_dir in args.input_dir.parents:
        raise ValueError('Input/output must be separate non-nested directories')
    if min(args.height, args.width, args.num_gpus, args.decode_threads) <= 0 or args.height % 8 or args.width % 8:
        raise ValueError('Require positive GPU/thread counts and dimensions divisible by 8')
    if args.max_frames < 0 or not math.isfinite(args.fps) or args.fps < 0:
        raise ValueError('max-frames and FPS must be nonnegative; 0 means unlimited/original')
    if not math.isfinite(args.max_seconds) or args.max_seconds < 0:
        raise ValueError('max-seconds must be finite and nonnegative; 0 disables the duration cap')
    if not math.isfinite(args.decode_timeout) or args.decode_timeout <= 0:
        raise ValueError('decode-timeout must be finite and positive')
    if args.max_videos is not None and args.max_videos <= 0:
        raise ValueError('max-videos must be positive')
    versions = {}
    for binary in ('ffmpeg', 'ffprobe'):
        if shutil.which(binary) is None:
            raise RuntimeError(f'{binary} is required on PATH')
        versions[binary] = subprocess.run([binary, '-version'], capture_output=True, text=True,
                                           check=True, timeout=10).stdout.splitlines()[0]
    files = []
    def scan_error(error):
        raise error
    for directory, directories, names in tqdm(os.walk(args.input_dir, onerror=scan_error), desc='Scan directories', unit='dir'):
        directories.sort()
        for name in sorted(names):
            if Path(name).suffix.lower() in EXTENSIONS:
                path = Path(directory) / name
                if path.is_file():
                    files.append(path.relative_to(args.input_dir))
                    if args.max_videos is not None and len(files) >= args.max_videos:
                        break
        if args.max_videos is not None and len(files) >= args.max_videos:
            break
    if not files:
        raise ValueError('No supported videos found')
    tasks, targets = [], set()
    for relative in tqdm(files, desc='Plan videos', unit='video'):
        target = output_relative(relative).as_posix()
        if target in targets:
            raise ValueError(f'Output name collision: {relative}; rename one of the sources')
        targets.add(target)
        tasks.append(dict(source=relative.as_posix(), latent=target, source_identity=identity(args.input_dir / relative)))
    settings = dict(schema=1, input_dir=str(args.input_dir), vae_checkpoint=str(args.vae_checkpoint),
        vae_identity=identity(args.vae_checkpoint), vae_source_sha256=digest_file(VAE_SOURCE),
        encoder_script_sha256=digest_file(Path(__file__)), max_frames=args.max_frames, max_seconds=args.max_seconds,
        fps=args.fps, height=args.height, width=args.width, tail=args.tail,
        dtype=args.dtype, save_dtype=args.save_dtype, decoder_versions=versions,
        spatial='aspect_preserving_bicubic_scale_then_center_crop',
        temporal='full_video_cached_first1_then4', latent='wan21_normalized_posterior_mean_CTHW',
        pixels='RGB_float32_div127.5_minus1', scale_dtype='float32')
    protocol = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return tasks, settings, protocol


def prepare_output(args, settings):
    metadata = args.output_dir / '_metadata'
    metadata.mkdir(parents=True, exist_ok=True)
    path = metadata / 'preencode.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != settings:
            raise ValueError('Encoding settings changed; choose a different output-dir')
    elif any(args.output_dir.glob('shard-*')):
        raise ValueError('Existing latents have no matching preencode.json; use an empty output-dir')
    else:
        atomic_json(path, settings)


def completed(task, args, protocol):
    target = args.output_dir / task['latent']
    try:
        info = json.loads(target.with_suffix('.json').read_text(encoding='utf-8'))
        if info['protocol'] != protocol or info['task'] != task or info['latent_identity'] != identity(target):
            return False
        shape = info['shape']
        if len(shape) != 4 or shape[0] != 16 or shape[1] <= 0 or shape[2:] != [args.height // 8, args.width // 8]:
            return False
        if info['video']['encoded_frames'] != 4 * shape[1] - 3:
            return False
        return not args.verify_existing or digest_file(target) == info['sha256']
    except (OSError, ValueError, KeyError, TypeError):
        return False


def probe_video(path, timeout):
    result = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
        'stream=width,height,avg_frame_rate,duration:format=duration', '-of', 'json', str(path)],
        capture_output=True, text=True, timeout=timeout, check=True)
    data = json.loads(result.stdout)
    if not data.get('streams'):
        raise ValueError('No video stream')
    stream = data['streams'][0]
    return dict(width=stream.get('width'), height=stream.get('height'), source_fps=stream.get('avg_frame_rate'),
                duration=stream.get('duration', data.get('format', {}).get('duration')))


def read_bytes(stream, size, timeout):
    data = bytearray()
    deadline = time.monotonic() + timeout
    while len(data) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
            raise TimeoutError('FFmpeg stopped providing frames')
        block = os.read(stream.fileno(), size - len(data))
        if not block:
            break
        data.extend(block)
        deadline = time.monotonic() + timeout
    return data


def decode_chunks(path, args, info):
    """Yield first 1 then 4 RGB frames, retaining only a bounded pixel buffer."""
    import numpy as np
    import torch
    filters = []
    if args.max_seconds:
        filters.extend(['setpts=PTS-STARTPTS', f'trim=duration={args.max_seconds}'])
    if args.fps:
        filters.append(f'fps=fps={args.fps}:start_time=0:round=near')
    filters.extend([f'scale={args.width}:{args.height}:force_original_aspect_ratio=increase:flags=bicubic',
                    f'crop={args.width}:{args.height}', 'setsar=1'])
    command = ['ffmpeg', '-nostdin', '-v', 'error', '-xerror', '-threads', str(args.decode_threads),
        '-filter_threads', '1', '-i', str(path), '-map', '0:v:0', '-an', '-sn', '-dn',
        '-vf', ','.join(filters), '-fps_mode', 'passthrough']
    if args.max_seconds:
        command.extend(['-t', str(args.max_seconds)])
    if args.max_frames:
        command.extend(['-frames:v', str(args.max_frames)])
    command.extend(['-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'])
    frame_bytes = args.height * args.width * 3
    info.update(decoded_frames=0, encoded_frames=0, padded_frames=0, trimmed_frames=0)
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors, bufsize=0)
        try:
            first = True
            while True:
                wanted = 1 if first else 4
                raw = read_bytes(process.stdout, wanted * frame_bytes, args.decode_timeout)
                if len(raw) % frame_bytes:
                    raise ValueError('Incomplete RGB frame from FFmpeg')
                count = len(raw) // frame_bytes
                if not count:
                    break
                info['decoded_frames'] += count
                if count < wanted:
                    if args.tail == 'trim':
                        info['trimmed_frames'] = count
                        break
                    info['padded_frames'] = wanted - count
                    raw.extend(raw[-frame_bytes:] * (wanted - count))
                frames = np.frombuffer(raw, dtype=np.uint8).reshape(wanted, args.height, args.width, 3)
                pixels = torch.from_numpy(frames).permute(3, 0, 1, 2).float().div_(127.5).sub_(1).contiguous()
                info['encoded_frames'] += wanted
                yield pixels
                first = False
                if count < wanted:
                    break
            returncode = process.wait(timeout=args.decode_timeout)
            if returncode:
                errors.seek(0, os.SEEK_END)
                errors.seek(max(0, errors.tell() - 2000))
                raise RuntimeError(errors.read().decode('utf-8', errors='replace') or f'FFmpeg exit={returncode}')
            if not info['decoded_frames']:
                raise ValueError('Video decoded to zero frames')
        finally:
            if process.poll() is None:
                process.kill()
            process.wait()
            process.stdout.close()


def load_vae_module():
    spec = importlib.util.spec_from_file_location('preencode_standalone_wan_vae', VAE_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_vae(args, device):
    import torch
    vae = load_vae_module().WanVAE(vae_pth=str(args.vae_checkpoint), dtype=torch.float32, device='cpu')
    vae.model.encoder.to(device)
    vae.model.conv1.to(device)
    vae.scale = [scale.to(device) for scale in vae.scale]
    return vae


def encode_chunks(vae, chunks, args, device, on_progress=None):
    import torch
    parts = []
    dtype, save_dtype = getattr(torch, args.dtype), getattr(torch, args.save_dtype)
    try:
        with torch.inference_mode():
            for index, pixels in enumerate(chunks):
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32):
                    latent = vae.model.encode_chunk(pixels.unsqueeze(0).to(device), vae.scale, first_chunk=index == 0)[0]
                if tuple(latent.shape) != (16, 1, args.height // 8, args.width // 8) or not torch.isfinite(latent).all():
                    raise ValueError(f'Invalid VAE latent: {tuple(latent.shape)}')
                saved = latent.to(device='cpu', dtype=save_dtype).contiguous()
                if not torch.isfinite(saved).all():
                    raise ValueError('Latent overflow after save-dtype conversion')
                parts.append(saved)
                if on_progress is not None:
                    on_progress(pixels.shape[1])
        if not parts:
            raise ValueError('No frames to encode')
        return torch.cat(parts, dim=1).contiguous()
    finally:
        vae.model.clear_cache()
        if hasattr(chunks, 'close'):
            chunks.close()


def encode_one(vae, task, args, device, protocol, on_progress=None):
    import torch
    source, target = args.input_dir / task['source'], args.output_dir / task['latent']
    if identity(source) != task['source_identity']:
        raise RuntimeError('Source changed after planning; wait for download completion')
    info = probe_video(source, args.decode_timeout)
    latent = encode_chunks(vae, decode_chunks(source, args, info), args, device, on_progress)
    if identity(source) != task['source_identity']:
        raise RuntimeError('Source changed while encoding')
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + f'.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as stream:
            torch.save(latent, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    atomic_json(target.with_suffix('.json'), dict(task=task, protocol=protocol, video=info,
        shape=list(latent.shape), dtype=args.save_dtype, latent_identity=identity(target), sha256=digest_file(target)))
    return info


def worker(rank, tasks, args, protocol, events):
    log_path = args.output_dir / '_metadata' / f'worker-{rank}.log'
    try:
        with log_path.open('a', encoding='utf-8', buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                import torch
                torch.set_num_threads(args.decode_threads)
                torch.cuda.set_device(rank)
                device = torch.device('cuda', rank)
                if args.dtype == 'bfloat16' and not torch.cuda.is_bf16_supported():
                    raise ValueError('This GPU does not support bfloat16; use --dtype float32')
                vae = load_vae(args, device)
                events.put(('ready', rank))
                progress_frames, last_report = 0, time.monotonic()
                def report(count):
                    nonlocal progress_frames, last_report
                    progress_frames += count
                    if time.monotonic() - last_report >= 1:
                        events.put(('frames', rank, progress_frames))
                        progress_frames, last_report = 0, time.monotonic()
                errors_path = args.output_dir / '_metadata' / f'errors-{rank}.jsonl'
                with errors_path.open('a', encoding='utf-8', buffering=1) as errors:
                    for task in tasks:
                        try:
                            info = encode_one(vae, task, args, device, protocol, report)
                            status = 'encoded'
                            print(f'{task["source"]}: {info["encoded_frames"]} frames', flush=True)
                        except Exception as exc:
                            traceback.print_exc()
                            errors.write(json.dumps(dict(source=task['source'], error=f'{type(exc).__name__}: {exc}'), ensure_ascii=False) + '\n')
                            status = 'failed'
                            vae.model.clear_cache()
                            if isinstance(exc, torch.cuda.OutOfMemoryError):
                                torch.cuda.empty_cache()
                        events.put(('frames', rank, progress_frames))
                        progress_frames = 0
                        events.put(('done', rank, status))
                events.put(('finished', rank))
            except BaseException:
                traceback.print_exc()
                raise
    except BaseException as exc:
        events.put(('error', rank, f'{type(exc).__name__}: {exc}; see {log_path}'))
        raise


def run_workers(tasks, args, protocol, total, counts, target=worker):
    context = mp.get_context('spawn')
    events = context.Queue()
    processes, ready, finished = [], set(), set()
    frame_count = 0
    try:
        with tqdm(total=total, initial=counts['encoded'], desc='Long-video VAE', unit='video') as progress:
            for rank in range(min(args.num_gpus, len(tasks))):
                process = context.Process(target=target, args=(rank, tasks[rank::args.num_gpus], args, protocol, events))
                process.start()
                processes.append(process)
            while len(finished) < len(processes):
                try:
                    kind, rank, *payload = events.get(timeout=1)
                except Empty:
                    if any(p.exitcode not in (None, 0) for p in processes):
                        raise RuntimeError('A VAE worker exited unexpectedly; inspect worker logs')
                    if processes and all(p.exitcode is not None for p in processes):
                        raise RuntimeError('Workers exited without reporting completion')
                    progress.refresh()
                    continue
                if kind == 'error':
                    raise RuntimeError(payload[0])
                if kind == 'ready':
                    ready.add(rank)
                elif kind == 'frames':
                    frame_count += payload[0]
                elif kind == 'finished':
                    finished.add(rank)
                elif kind == 'done':
                    counts[payload[0]] += 1
                    progress.update(1)
                progress.set_postfix(ready=f'{len(ready)}/{len(processes)}', encoded=counts['encoded'],
                                     failed=counts['failed'], frames=frame_count)
            if progress.n != total:
                raise RuntimeError(f'Incomplete work: {progress.n}/{total}')
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
        for process in processes:
            process.join()
        events.close()
        events.join_thread()
    return counts


def main(argv=None):
    args = parse_args(argv)
    tasks, settings, protocol = prepare(args)
    print(f'{len(tasks)} videos; max_seconds={args.max_seconds:g} (0=no duration cap); '
          f'max_frames={args.max_frames} (0=no frame cap); '
          f'FPS={args.fps:g} (0=original); {args.width}x{args.height}; tail={args.tail}')
    print(f'Output: {args.output_dir}; [16,T_latent,{args.height // 8},{args.width // 8}], '
          f'compute={args.dtype}, save={args.save_dtype}; continuous first1+4 encoder cache')
    if args.dry_run:
        print('First source:', tasks[0]['source'], probe_video(args.input_dir / tasks[0]['source'], args.decode_timeout))
        print('First latent:', tasks[0]['latent'])
        print('DRY RUN: no VAE weights loaded, GPU work or output files')
        return
    if int(os.getenv('WORLD_SIZE', '1')) > 1:
        raise ValueError('Use python/bash, not torchrun; this entry starts its own GPU workers')
    import torch
    if not torch.cuda.is_available() or args.num_gpus > torch.cuda.device_count():
        raise RuntimeError(f'Requested {args.num_gpus} GPUs; visible={torch.cuda.device_count()}')
    settings.update(torch_version=str(torch.__version__), cuda_version=torch.version.cuda)
    protocol = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    counts = dict(encoded=0, failed=0)
    with output_lock(args.output_dir):
        prepare_output(args, settings)
        pending = []
        for task in tqdm(tasks, desc='Verify resume', unit='video'):
            if completed(task, args, protocol):
                counts['encoded'] += 1
            else:
                pending.append(task)
        print(f'Resume: encoded={counts["encoded"]}; pending={len(pending)}')
        if pending:
            run_workers(pending, args, protocol, len(tasks), counts)
        atomic_json(args.output_dir / '_metadata/summary.json', dict(total=len(tasks), **counts))
    print(f'Finished: {counts}. Text embeddings were NOT generated.')
    if counts['failed']:
        raise SystemExit('Some videos failed; inspect _metadata/errors-*.jsonl and rerun to retry.')


if __name__ == '__main__':
    main()
