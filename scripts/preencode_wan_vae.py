"""Multi-GPU Wan2.1 video pre-encoding with progress and resumable atomic outputs."""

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
import shutil
import subprocess
import select
import tempfile
import time
import traceback

from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
VAE_SOURCE = ROOT / "wan/modules/vae.py"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--vae-checkpoint", type=Path, default=ROOT / "wan_models/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth")
    parser.add_argument("--num-gpus", type=int, default=8)
    parser.add_argument("--max-frames", type=int, default=0, help="0 = encode the entire video; optional limit AFTER FPS resampling")
    parser.add_argument("--fps", type=float, default=16.0, help="Resample to this rate; 0 keeps every original frame")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--tail", choices=("pad", "trim"), default="pad", help="Align to 4k+1: repeat last frame (0-3 frames) or discard the incomplete tail")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="float32", help="Encoder compute precision")
    parser.add_argument("--save-dtype", choices=("float32", "bfloat16", "float16"), default="float32")
    parser.add_argument("--decode-threads", type=int, default=2)
    parser.add_argument("--decode-timeout", type=float, default=180.0, help="Timeout waiting for decoder bytes, NOT total video duration")
    parser.add_argument("--max-videos", type=int)
    parser.add_argument("--verify-existing", action="store_true", help="Hash existing latent files before skipping")
    parser.add_argument("--dry-run", action="store_true", help="Scan and probe only; no weights, GPUs or output writes")
    return parser.parse_args(argv)


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for data in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def identity(path):
    stat = Path(path).stat()
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def output_lock(root):
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".preencode.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another pre-encode process owns {root}") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def output_relative(relative):
    relative = Path(relative)
    parent = relative.parent
    if parent == Path("."):
        shard = "shard-root"
    elif len(parent.parts) == 1:
        shard = "shard-" + parent.name
    else:
        shard = "shard-" + hashlib.sha256(parent.as_posix().encode()).hexdigest()[:16]
    sample = relative.stem if relative.suffix.lower() == ".mp4" else relative.name
    return Path(shard) / sample / (sample + ".latent.pt")


def prepare(args):
    args.input_dir = args.input_dir.expanduser().resolve(strict=True)
    args.output_dir = args.output_dir.expanduser().resolve()
    args.vae_checkpoint = args.vae_checkpoint.expanduser().resolve(strict=True)
    if not args.input_dir.is_dir() or not args.vae_checkpoint.is_file() or not args.vae_checkpoint.stat().st_size:
        raise ValueError("Require an input directory and nonempty VAE checkpoint")
    if args.input_dir == args.output_dir or args.input_dir in args.output_dir.parents or args.output_dir in args.input_dir.parents:
        raise ValueError("Input/output directories must be separate, not nested")
    if args.max_frames < 0:
        raise ValueError("max-frames must be nonnegative; 0 encodes the entire video")
    if min(args.height, args.width, args.num_gpus, args.decode_threads) <= 0 or args.height % 8 or args.width % 8:
        raise ValueError("Require positive GPU/thread counts and dimensions divisible by 8")
    if not math.isfinite(args.fps) or args.fps < 0 or not math.isfinite(args.decode_timeout) or args.decode_timeout <= 0:
        raise ValueError("FPS must be finite and nonnegative; timeout must be finite and positive")
    if args.max_videos is not None and args.max_videos <= 0:
        raise ValueError("max-videos must be positive")
    for binary in ("ffmpeg", "ffprobe"):
        if shutil.which(binary) is None:
            raise RuntimeError(f"{binary} is required on PATH")
    files = []
    for directory, directories, names in tqdm(os.walk(args.input_dir), desc="Scan directories", unit="dir"):
        directories.sort()
        for name in sorted(names):
            if Path(name).suffix.lower() in VIDEO_EXTENSIONS:
                path = Path(directory) / name
                if path.is_file():
                    files.append(path.relative_to(args.input_dir))
                    if args.max_videos is not None and len(files) >= args.max_videos:
                        break
        if args.max_videos is not None and len(files) >= args.max_videos:
            break
    if not files:
        raise ValueError(f"No supported videos found in {args.input_dir}")
    tasks, outputs = [], set()
    for relative in tqdm(files, desc="Plan videos", unit="video"):
        target = output_relative(relative).as_posix()
        if target in outputs:
            raise ValueError(f"Output filename collision: {relative}; rename one of the source videos")
        outputs.add(target)
        tasks.append(dict(source=relative.as_posix(), latent=target, source_identity=identity(args.input_dir / relative)))
    settings = dict(schema=1, input_dir=str(args.input_dir), vae_checkpoint=str(args.vae_checkpoint),
                    vae_identity=identity(args.vae_checkpoint), vae_source_sha256=digest_file(VAE_SOURCE),
                    max_frames=args.max_frames, fps=args.fps, height=args.height, width=args.width, tail=args.tail,
                    dtype=args.dtype, save_dtype=args.save_dtype,
                    spatial="aspect_preserving_bicubic_scale_then_center_crop", temporal="ffmpeg_fps_round_near_start_zero",
                    pixels="RGB_float32_div_127.5_minus_1", latent="wan2.1_normalized_posterior_mean_CTHW",
                    temporal_encode="continuous_cached_first1_then4_no_segment_reset")
    protocol = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    return tasks, settings, protocol


def prepare_output(args, settings):
    metadata = args.output_dir / "_metadata"
    metadata.mkdir(exist_ok=True)
    config_path = metadata / "preencode.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Output directory has different encoding settings; choose a new output-dir")
    elif any(args.output_dir.glob("shard-*")):
        raise ValueError("Existing output has no matching preencode.json; choose a new output-dir")
    else:
        atomic_json(config_path, settings)


def completed_status(task, args, protocol):
    path = args.output_dir / task["latent"]
    try:
        info = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if info["task"] != task or info["protocol"] != protocol:
            return None
        if info["status"] != "encoded" or info["latent_identity"] != identity(path):
            return None
        frames = info["video"]["encoded_frames"]
        if frames < 1 or (frames - 1) % 4 or info["shape"] != [16, (frames - 1) // 4 + 1, args.height // 8, args.width // 8]:
            return None
        if args.verify_existing and info["sha256"] != digest_file(path):
            return None
        return "encoded"
    except (OSError, ValueError, KeyError, TypeError):
        return None


def probe_video(path, timeout):
    result = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,duration:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=timeout, check=True)
    data = json.loads(result.stdout)
    if not data.get("streams"):
        raise ValueError("No video stream")
    stream = data["streams"][0]
    duration = stream.get("duration", data.get("format", {}).get("duration"))
    try:
        duration = float(duration)
        if not math.isfinite(duration) or duration <= 0:
            duration = None
    except (ValueError, TypeError):
        duration = None
    return dict(width=stream.get("width"), height=stream.get("height"), source_fps=stream.get("avg_frame_rate"), duration=duration)


def decoder_command(path, args):
    filters = []
    if args.fps > 0:
        filters.append(f"fps=fps={args.fps}:start_time=0:round=near")
    filters.extend([f"scale={args.width}:{args.height}:force_original_aspect_ratio=increase:flags=bicubic",
                    f"crop={args.width}:{args.height}", "setsar=1"])
    command = ["ffmpeg", "-nostdin", "-v", "error", "-threads", str(args.decode_threads),
               "-filter_threads", "1", "-i", str(path), "-map", "0:v:0", "-an", "-sn", "-dn",
               "-vf", ",".join(filters), "-fps_mode", "passthrough"]
    if args.max_frames:
        command += ["-frames:v", str(args.max_frames)]
    return command + ["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]


@contextmanager
def decoded_frames(path, args):
    import numpy as np
    frame_bytes = args.height * args.width * 3
    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(decoder_command(path, args), stdout=subprocess.PIPE, stderr=errors, bufsize=0)
        def frames():
            while True:
                raw = bytearray()
                deadline = time.monotonic() + args.decode_timeout
                while len(raw) < frame_bytes:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([process.stdout], [], [], remaining)[0]:
                        raise TimeoutError("FFmpeg stalled while decoding a frame")
                    block = os.read(process.stdout.fileno(), min(frame_bytes - len(raw), 1024 * 1024))
                    if not block:
                        if raw:
                            raise ValueError("Incomplete decoded RGB frame")
                        code = process.wait(timeout=args.decode_timeout)
                        if code:
                            errors.seek(max(0, errors.seek(0, 2) - 2000))
                            raise RuntimeError(errors.read().decode("utf-8", errors="replace") or "FFmpeg decode failed")
                        return
                    raw.extend(block)
                    deadline = time.monotonic() + args.decode_timeout
                yield np.frombuffer(raw, dtype=np.uint8).reshape(args.height, args.width, 3)
        try:
            yield frames()
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def pixel_groups(frames, tail, stats):
    import numpy as np
    import torch
    stats.update(decoded_frames=0, encoded_frames=0, padded_frames=0, trimmed_frames=0)
    pending = []
    first = True
    def tensor(group):
        return torch.from_numpy(np.stack(group)).permute(3, 0, 1, 2).float().div_(127.5).sub_(1).contiguous()
    for frame in frames:
        stats["decoded_frames"] += 1
        pending.append(frame)
        if len(pending) == (1 if first else 4):
            stats["encoded_frames"] += len(pending)
            yield tensor(pending)
            pending = []
            first = False
    if first:
        raise ValueError("Video decoded to zero frames")
    if pending:
        if tail == "pad":
            stats["padded_frames"] = 4 - len(pending)
            pending.extend([pending[-1]] * stats["padded_frames"])
            stats["encoded_frames"] += 4
            yield tensor(pending)
        else:
            stats["trimmed_frames"] = len(pending)


def load_vae(args, device):
    import torch
    spec = importlib.util.spec_from_file_location("preencode_standalone_wan_vae", VAE_SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WanVAE(vae_pth=str(args.vae_checkpoint), dtype=torch.float32, device=device)


def encode_groups(vae, groups, args, device, on_group=None):
    import torch
    model = vae.model
    dtype = getattr(torch, args.dtype)
    outputs = []
    model.clear_cache()
    try:
        with torch.inference_mode():
            for index, pixels in enumerate(groups):
                expected = (3, 1 if index == 0 else 4, args.height, args.width)
                if tuple(pixels.shape) != expected:
                    raise ValueError(f"Expected pixel group {expected}, got {tuple(pixels.shape)}")
                model._enc_conv_idx = [0]
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype != torch.float32):
                    features = model.encoder(pixels.unsqueeze(0).to(device), feat_cache=model._enc_feat_map, feat_idx=model._enc_conv_idx)
                    mu, _ = model.conv1(features).chunk(2, dim=1)
                    mu = (mu - vae.scale[0].view(1, 16, 1, 1, 1)) * vae.scale[1].view(1, 16, 1, 1, 1)
                if tuple(mu.shape) != (1, 16, 1, args.height // 8, args.width // 8):
                    raise ValueError(f"Unexpected encoded group shape: {tuple(mu.shape)}")
                saved = mu[0].to(device="cpu", dtype=getattr(torch, args.save_dtype)).contiguous()
                if not torch.isfinite(saved).all():
                    raise ValueError("Nonfinite latent or save-dtype overflow")
                outputs.append(saved)
                if on_group is not None:
                    on_group(index + 1)
            if not outputs:
                raise ValueError("No encoded groups")
            return torch.cat(outputs, dim=1)
    finally:
        model.clear_cache()


def encode_one(vae, task, args, device, protocol, on_group=None):
    import torch
    source = args.input_dir / task["source"]
    target = args.output_dir / task["latent"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if identity(source) != task["source_identity"]:
        raise RuntimeError("Source video changed after planning; retry when download is complete")
    video_info = probe_video(source, args.decode_timeout)
    with decoded_frames(source, args) as frames:
        latent = encode_groups(vae, pixel_groups(frames, args.tail, video_info), args, device, on_group)
    if identity(source) != task["source_identity"]:
        raise RuntimeError("Source changed while encoding")
    if latent.shape[1] != 1 + (video_info["encoded_frames"] - 1) // 4:
        raise ValueError("Encoded frame/latent count mismatch")
    temporary = target.with_name(target.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            torch.save(latent, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    atomic_json(target.with_suffix(".json"), dict(task=task, protocol=protocol, status="encoded", video=video_info,
        shape=list(latent.shape), dtype=args.save_dtype, latent_identity=identity(target), sha256=digest_file(target)))
    return "encoded"


def worker(rank, tasks, args, protocol, events):
    log_path = args.output_dir / "_metadata" / f"worker-{rank}.log"
    try:
        with log_path.open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                import torch
                torch.set_num_threads(args.decode_threads)
                torch.cuda.set_device(rank)
                device = torch.device("cuda", rank)
                vae = load_vae(args, device)
                events.put(("ready", rank))
                error_path = args.output_dir / "_metadata" / f"errors-{rank}.jsonl"
                with error_path.open("a", encoding="utf-8", buffering=1) as errors:
                    for task in tasks:
                        events.put(("active", rank, task["source"]))
                        def report(groups):
                            if groups == 1 or groups % 16 == 0:
                                events.put(("frames", rank, 1 + 4 * (groups - 1)))
                        try:
                            status = encode_one(vae, task, args, device, protocol, report)
                        except Exception as exc:
                            traceback.print_exc()
                            errors.write(json.dumps(dict(source=task["source"], error=f"{type(exc).__name__}: {exc}"), ensure_ascii=False) + "\n")
                            status = "failed"
                            vae.model.clear_cache()
                            if isinstance(exc, torch.cuda.OutOfMemoryError):
                                torch.cuda.empty_cache()
                        events.put(("done", rank, status))
                events.put(("finished", rank))
            except BaseException:
                traceback.print_exc()
                raise
    except BaseException as exc:
        events.put(("error", rank, f"{type(exc).__name__}: {exc}; see {log_path}"))
        raise


def run_workers(tasks, args, protocol, total, counts, target=worker):
    context = mp.get_context("spawn")
    events = context.Queue()
    processes, ready, finished = [], set(), set()
    active_frames = {}
    try:
        with tqdm(total=total, initial=counts["encoded"], desc="VAE pre-encode", unit="video") as progress:
            for rank in range(min(args.num_gpus, len(tasks))):
                process = context.Process(target=target, args=(rank, tasks[rank::args.num_gpus], args, protocol, events))
                process.start()
                processes.append(process)
            while len(finished) < len(processes):
                try:
                    message = events.get(timeout=1)
                except Empty:
                    if any(p.exitcode not in (None, 0) for p in processes):
                        raise RuntimeError("A VAE worker exited unexpectedly; inspect _metadata/worker-*.log")
                    if processes and all(p.exitcode is not None for p in processes):
                        raise RuntimeError("Workers exited without reporting completion")
                    progress.refresh()
                    continue
                kind, rank, *payload = message
                if kind == "error":
                    raise RuntimeError(payload[0])
                if kind == "ready":
                    ready.add(rank)
                elif kind == "finished":
                    finished.add(rank)
                elif kind == "active":
                    active_frames[rank] = 0
                elif kind == "frames":
                    active_frames[rank] = payload[0]
                elif kind == "done":
                    active_frames.pop(rank, None)
                    counts[payload[0]] += 1
                    progress.update(1)
                progress.set_postfix(ready=f"{len(ready)}/{len(processes)}", encoded=counts["encoded"],
                                     failed=counts["failed"], active_frames=sum(active_frames.values()))
            if progress.n != total:
                raise RuntimeError(f"Incomplete work: {progress.n}/{total}")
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
    print(f"{len(tasks)} videos; max-frames={args.max_frames} (0=entire video); FPS={args.fps:g} (0=source); "
          f"{args.width}x{args.height}; tail={args.tail}")
    print(f"Normalized mean latent: [16,T,{args.height // 8},{args.width // 8}], "
          f"compute={args.dtype}, save={args.save_dtype}; output={args.output_dir}")
    if args.dry_run:
        print("First source:", tasks[0]["source"], probe_video(args.input_dir / tasks[0]["source"], args.decode_timeout))
        print("First latent:", tasks[0]["latent"])
        print("DRY RUN: no VAE weights loaded, GPU work or output files")
        return
    if int(os.getenv("WORLD_SIZE", "1")) > 1:
        raise ValueError("Use python/bash, not torchrun; this script launches its own GPU workers")
    import torch
    if not torch.cuda.is_available() or args.num_gpus > torch.cuda.device_count():
        raise RuntimeError(f"Requested {args.num_gpus} GPUs; visible={torch.cuda.device_count()}")
    counts = dict(encoded=0, failed=0)
    with output_lock(args.output_dir):
        prepare_output(args, settings)
        pending = []
        for task in tqdm(tasks, desc="Verify resume", unit="video"):
            status = completed_status(task, args, protocol)
            if status is None:
                pending.append(task)
            else:
                counts[status] += 1
        print("Resume:", counts, "pending=", len(pending))
        if pending:
            run_workers(pending, args, protocol, len(tasks), counts)
        atomic_json(args.output_dir / "_metadata/summary.json", dict(total=len(tasks), **counts))
    print(f"Finished: {counts}. Text embeddings were NOT generated.")
    if counts["failed"]:
        raise SystemExit("Some videos failed; see _metadata/errors-*.jsonl. Rerun the same command to retry them.")


if __name__ == "__main__":
    main()
