"""Frame-averaged OpenAI CLIP similarity for manifest-aligned interactive video segments.

This is an explicitly specified LongLive-style protocol, not a claim to reproduce
LongLive's undisclosed CLIP backbone, sampling and text handling exactly.
"""

import argparse
from contextlib import contextmanager
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('interactive_clip_bookkeeping', ROOT / 'utils/vbench_generation.py')
BOOK = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(BOOK)
PROTOCOL = 'interactive-openai-clip-frame-mean-v1'
MODEL_NAMES = ('ViT-B/32', 'ViT-B/16', 'ViT-L/14', 'ViT-L/14@336px', 'RN50', 'RN101')


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--samples', type=Path, required=True, help='Generation root or its videos directory')
    p.add_argument('--benchmark_path', type=Path, default=ROOT.parent / 'MemFlow/prompts/interactive_benchmark.jsonl')
    p.add_argument('--generation_manifest', type=Path)
    p.add_argument('--output_path', type=Path, required=True)
    p.add_argument('--clip_model', choices=MODEL_NAMES, default='ViT-B/32')
    p.add_argument('--clip_checkpoint', type=Path, help='Optional matching official OpenAI CLIP checkpoint')
    p.add_argument('--download_root', type=Path, default=Path.home() / '.cache/clip')
    p.add_argument('--num_gpus', type=int, default=4)
    p.add_argument('--samples_per_prompt', type=int, default=5)
    p.add_argument('--frames_per_segment', type=int, default=16)
    p.add_argument('--image_batch_size', type=int, default=32)
    p.add_argument('--decode_threads', type=int, default=1)
    p.add_argument('--text_policy', choices=('truncate', 'error'), default='truncate',
                   help='OpenAI CLIP has 77 tokens including BOS/EOS; every truncation is recorded')
    p.add_argument('--boundary_mode', choices=('effective', 'nominal_10s'), default='effective',
                   help='effective: decoded boundaries of actual latent switches; nominal_10s: wall-clock bins')
    p.add_argument('--dry_run', action='store_true', help='Read-only plan; no model download, decoding, or output writes')
    p.add_argument('--worker_rank', type=int, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if min(args.num_gpus, args.samples_per_prompt, args.frames_per_segment, args.image_batch_size, args.decode_threads) <= 0:
        p.error('Worker counts, sample counts and batch sizes must be positive')
    args.samples = args.samples.resolve(strict=True)
    if (args.samples / 'videos').is_dir():
        args.samples /= 'videos'
    args.benchmark_path = args.benchmark_path.resolve(strict=True)
    args.generation_manifest = (args.generation_manifest or args.samples.parent / '_metadata/manifest.json').resolve(strict=True)
    args.output_path = args.output_path.resolve()
    if args.output_path == args.samples.parent or args.output_path == args.samples or args.samples in args.output_path.parents:
        p.error('Use an independent evaluation output directory outside generation videos')
    if args.clip_checkpoint:
        args.clip_checkpoint = args.clip_checkpoint.resolve(strict=True)
    args.download_root = args.download_root.resolve()
    return args


def sample_frames(start, end, count):
    if not (0 <= start < end) or count <= 0:
        raise ValueError('Invalid half-open frame interval or sample count')
    count = min(count, end - start)
    return [start + ((2 * i + 1) * (end - start)) // (2 * count) for i in range(count)]


def boundaries(manifest, mode):
    latent_count = manifest['num_output_frames']
    pixels, fps = manifest['pixel_frames'], manifest['fps']
    block = manifest['model_config']['num_frame_per_block']
    requested, effective = manifest['switch_frame_indices'], manifest['effective_switch_frames']
    if (block != 3 or latent_count != 240 or pixels != 4 * latent_count - 3 or len(effective) != 5
            or effective != [((s + block - 1) // block) * block for s in requested]
            or effective != sorted(set(effective)) or effective[0] <= 0 or effective[-1] >= latent_count):
        raise ValueError('Expected six-prompt Wan benchmark with 240 latents and three-latent generation blocks')
    if not isinstance(fps, (int, float)) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid manifest FPS')
    cuts = [4 * i - 3 for i in effective] if mode == 'effective' else [int(10 * i * fps) for i in range(1, 6)]
    result = [0, *cuts, pixels]
    if result != sorted(set(result)):
        raise ValueError('Invalid nominal or effective segment boundaries')
    return result


def stat_identity(path):
    s = Path(path).stat()
    if s.st_size == 0:
        raise ValueError(f'Empty video: {path}')
    return dict(bytes=s.st_size, mtime_ns=s.st_mtime_ns)


def prepare_plan(args):
    gen = json.loads(args.generation_manifest.read_text())
    if gen.get('smoke_test'):
        raise ValueError('Smoke-test generation is not a complete benchmark')
    digest = BOOK.file_digest(args.benchmark_path)
    if gen.get('benchmark', {}).get('sha256') != digest:
        raise ValueError('Benchmark JSONL differs from the generation manifest')
    rows = [json.loads(line)['prompts'] for line in args.benchmark_path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not rows or any(not isinstance(r, list) or len(r) != 6 or any(not isinstance(t, str) or not t.strip() for t in r) for r in rows):
        raise ValueError('Expected nonempty JSONL with six prompts per row')
    rows = [[p.strip() for p in row] for row in rows]
    if gen.get('samples_per_prompt') != args.samples_per_prompt or gen['benchmark'].get('prompt_rows') != len(rows):
        raise ValueError('Sample count or prompt count differs from generation')
    tasks = gen.get('tasks', [])
    expected_pairs = {(r, s) for r in range(len(rows)) for s in range(args.samples_per_prompt)}
    pairs = [(t['prompt_index'], t['sample_index']) for t in tasks]
    if len(pairs) != len(set(pairs)) or set(pairs) != expected_pairs:
        raise ValueError('Incomplete/duplicate prompt-sample pairs in generation manifest')
    cuts = boundaries(gen, args.boundary_mode)
    plan = []
    for t in sorted(tasks, key=lambda t: (t['prompt_index'], t['sample_index'])):
        r, s = t['prompt_index'], t['sample_index']
        name = f'{r:03d}-{s}.mp4'
        if t['filename'] != name or t['prompts'] != rows[r]:
            raise ValueError(f'Filename or prompt mapping mismatch for ({r}, {s})')
        file = args.samples / name
        if not file.is_file():
            raise FileNotFoundError(f'Missing video: {file}')
        plan.append(dict(filename=name, prompt_index=r, sample_index=s, prompts=rows[r],
                         **stat_identity(file)))
    actual = {f.name for f in args.samples.glob('*.mp4')}
    if actual != {t['filename'] for t in plan}:
        raise ValueError('Video folder contains unexpected MP4 files')
    intervals = [dict(segment_index=i, start_frame=a, end_frame=b, start_seconds=a / gen['fps'],
                      end_seconds=b / gen['fps'], frame_indices=sample_frames(a, b, args.frames_per_segment))
                 for i, (a, b) in enumerate(zip(cuts, cuts[1:]))]
    return dict(protocol=PROTOCOL, method=gen.get('method'), samples=str(args.samples),
                generation_manifest=dict(path=str(args.generation_manifest), sha256=BOOK.file_digest(args.generation_manifest)),
                benchmark=dict(path=str(args.benchmark_path), sha256=digest, scripts=len(rows)), tasks=plan,
                samples_per_prompt=args.samples_per_prompt, boundary_mode=args.boundary_mode,
                latent_switches=gen['effective_switch_frames'], segments=intervals,
                fps=gen['fps'], frames=gen['pixel_frames'], width=gen['width'], height=gen['height'],
                clip_model=args.clip_model, frames_per_segment=args.frames_per_segment,
                image_batch_size=args.image_batch_size, text_policy=args.text_policy,
                score='100 * mean(cosine(normalized image embedding, normalized text embedding))',
                clamp_negative=False, learned_logit_scale=False,
                sampling='uniform integer bin centers in each half-open segment; no duplicate indices',
                aggregation='frames -> video/segment -> samples of each script -> scripts; six-position mean',
                precision='float32; TF32 disabled', controller_sha256=BOOK.file_digest(Path(__file__)),
                bookkeeping_sha256=BOOK.file_digest(ROOT / 'utils/vbench_generation.py'),
                caveat='LongLive-style CLIP evaluation on MemFlow prompts, not an exact reproduction of the undisclosed paper CLIP settings')


def tokenizer_info(prompts, tokenizer, context_length, policy):
    records = []
    for text in prompts:
        length = len(tokenizer.encode(text)) + 2
        truncated = length > context_length
        if truncated and policy == 'error':
            raise ValueError(f'Prompt exceeds CLIP limit: {length} > {context_length}; use --text_policy truncate explicitly')
        records.append(dict(prompt=text, original_tokens=length, context_length=context_length, truncated=truncated))
    return records


def load_clip(args):
    import clip
    if not callable(getattr(clip, 'load', None)) or not callable(getattr(clip, 'tokenize', None)):
        raise ImportError('Expected OpenAI CLIP, not another package named clip')
    target = str(args.clip_checkpoint) if args.clip_checkpoint else args.clip_model
    model, _ = clip.load(target, device='cpu', jit=False, download_root=str(args.download_root))
    checkpoint = args.clip_checkpoint
    if checkpoint is None:
        from clip.clip import _MODELS
        checkpoint = args.download_root / _MODELS[args.clip_model].rsplit('/', 1)[-1]
    return clip, model, checkpoint


def initialize_runtime(args, plan):
    from clip.simple_tokenizer import SimpleTokenizer, default_bpe
    clip, model, checkpoint = load_clip(args)
    prompt_list = list(dict.fromkeys(p for t in plan['tasks'] for p in t['prompts']))
    token_info = tokenizer_info(prompt_list, SimpleTokenizer(), int(model.context_length), args.text_policy)
    clip.tokenize(prompt_list, context_length=int(model.context_length), truncate=args.text_policy == 'truncate')
    import torch
    import torchvision
    import decord
    import PIL
    sources = sorted(Path(clip.__file__).parent.glob('*.py'))
    runtime = dict(checkpoint=dict(path=str(checkpoint), sha256=BOOK.file_digest(checkpoint)),
                   versions=dict(torch=torch.__version__, torchvision=torchvision.__version__, decord=decord.__version__, pillow=PIL.__version__),
                   clip_sources={p.name: BOOK.file_digest(p) for p in sources},
                   tokenizer_bpe_sha256=BOOK.file_digest(default_bpe()),
                   context_length=int(model.context_length), input_resolution=int(model.visual.input_resolution),
                   prompt_tokens=token_info)
    del model
    return dict(plan, runtime=runtime)


def normalized(features):
    import torch
    norms = features.float().norm(dim=-1, keepdim=True)
    if not torch.isfinite(features).all() or not torch.isfinite(norms).all() or torch.any(norms <= 0):
        raise ValueError('CLIP returned non-finite or zero embeddings')
    return features.float() / norms


def frame_similarity(image_features, text_feature):
    return (normalized(image_features) @ normalized(text_feature.reshape(1, -1)).T).flatten().clamp(-1, 1)


def check_video(reader, run):
    if len(reader) != run['frames'] or not math.isclose(float(reader.get_avg_fps()), run['fps'], abs_tol=1e-4, rel_tol=0):
        raise ValueError(f'Video length/FPS differs from generation manifest: {len(reader)} frames, {reader.get_avg_fps()} FPS')


def evaluate_video(path, task, run, model, preprocess, text_features, reader_factory):
    import torch
    from PIL import Image
    if stat_identity(path) != {k: task[k] for k in ('bytes', 'mtime_ns')}:
        raise ValueError(f'Source video changed: {path}')
    reader = reader_factory(str(path))
    check_video(reader, run)
    device = next(model.parameters()).device
    values = []
    for section, prompt in zip(run['segments'], task['prompts']):
        indices = section['frame_indices']
        scores = []
        for start in range(0, len(indices), run['image_batch_size']):
            batch = reader.get_batch(indices[start:start + run['image_batch_size']]).asnumpy()
            if tuple(batch.shape[1:]) != (run['height'], run['width'], 3):
                raise ValueError(f'Unexpected decoded geometry: {batch.shape}')
            images = torch.stack([preprocess(Image.fromarray(frame)) for frame in batch]).to(device=device, dtype=torch.float32)
            score = frame_similarity(model.encode_image(images), text_features[prompt])
            scores.extend(score.cpu().tolist())
        values.append(dict(segment_index=section['segment_index'], prompt=prompt,
                           start_frame=section['start_frame'], end_frame=section['end_frame'],
                           frame_indices=indices, frame_cosines=scores, mean_cosine=sum(scores) / len(scores),
                           clip_score=100 * sum(scores) / len(scores)))
    del reader
    if stat_identity(path) != {k: task[k] for k in ('bytes', 'mtime_ns')}:
        raise ValueError(f'Source changed during scoring: {path}')
    return dict(run_id=BOOK.json_digest(run), task=task, segments=values,
                mean_clip_score=sum(v['clip_score'] for v in values) / 6)


def validate_record(record, task, run):
    if record.get('run_id') != BOOK.json_digest(run) or record.get('task') != task or len(record.get('segments', [])) != 6:
        raise ValueError(f'Invalid/stale result for {task["filename"]}')
    means = []
    for i, (observed, expected) in enumerate(zip(record['segments'], run['segments'])):
        for key in ('segment_index', 'start_frame', 'end_frame', 'frame_indices'):
            if observed.get(key) != expected[key]:
                raise ValueError('Result frame sampling differs from protocol')
        scores = observed.get('frame_cosines', [])
        if (observed.get('prompt') != task['prompts'][i] or len(scores) != len(expected['frame_indices'])
                or any(not isinstance(s, (int, float)) or not math.isfinite(s) or not -1 <= s <= 1 for s in scores)):
            raise ValueError('Invalid CLIP frame scores or prompt mapping')
        mean = sum(scores) / len(scores)
        if (not math.isclose(observed.get('mean_cosine', float('nan')), mean, abs_tol=1e-6)
                or not math.isclose(observed.get('clip_score', float('nan')), 100 * mean, abs_tol=1e-5)):
            raise ValueError('Inconsistent frame-score mean')
        means.append(100 * mean)
    if not math.isclose(record.get('mean_clip_score', float('nan')), sum(means) / 6, abs_tol=1e-5):
        raise ValueError('Inconsistent segment-score mean')
    return record


def result_path(args, task):
    return args.output_path / 'per_video' / (Path(task['filename']).stem + '.json')


def pending_tasks(args, run):
    pending = []
    for t in run['tasks']:
        path = result_path(args, t)
        if path.is_file():
            validate_record(json.loads(path.read_text()), t, run)
        else:
            pending.append(t)
    return pending


def worker(args):
    import torch
    import clip
    import decord
    torch.set_num_threads(1)
    torch.cuda.set_device(0)
    torch.set_grad_enabled(False)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    run = json.loads((args.output_path / 'manifest.json').read_text())
    tasks = [t for i, t in enumerate(run['tasks']) if i % args.num_gpus == args.worker_rank and not result_path(args, t).is_file()]
    if not tasks:
        return
    checkpoint = run['runtime']['checkpoint']
    if BOOK.file_digest(checkpoint['path']) != checkpoint['sha256']:
        raise ValueError('CLIP checkpoint changed since preparation')
    model, preprocess = clip.load(checkpoint['path'], device='cuda:0', jit=False)
    model = model.float().eval()
    if int(model.context_length) != run['runtime']['context_length']:
        raise ValueError('Checkpoint context length changed')
    prompts = list(dict.fromkeys(p for t in tasks for p in t['prompts']))
    text_features = {}
    for start in range(0, len(prompts), 32):
        texts = prompts[start:start + 32]
        tokens = clip.tokenize(texts, context_length=int(model.context_length), truncate=run['text_policy'] == 'truncate').to('cuda:0')
        features = normalized(model.encode_text(tokens))
        text_features.update(zip(texts, features))
    factory = lambda path: decord.VideoReader(path, ctx=decord.cpu(0), num_threads=args.decode_threads)
    for task in tasks:
        record = evaluate_video(args.samples / task['filename'], task, run, model, preprocess, text_features, factory)
        validate_record(record, task, run)
        BOOK.atomic_json(result_path(args, task), record)
        print(f'Done {task["filename"]}: {record["mean_clip_score"]:.4f}', flush=True)


@contextmanager
def evaluation_lock(root):
    import fcntl
    root.mkdir(parents=True, exist_ok=True)
    def terminate(signum, frame):
        raise KeyboardInterrupt('CLIP evaluation terminated')
    with (root / '.generation.lock').open('a') as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another CLIP controller or surviving worker owns this output directory') from exc
        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            yield stream.fileno()
        finally:
            signal.signal(signal.SIGTERM, previous)


def launch_workers(args):
    visible = os.getenv('CUDA_VISIBLE_DEVICES')
    if visible is None:
        import torch
        tokens = [str(i) for i in range(torch.cuda.device_count())]
    else:
        tokens = [v.strip() for v in visible.split(',')]
    tokens = tokens[:args.num_gpus]
    if len(tokens) != args.num_gpus or len(set(tokens)) != len(tokens) or any(not t or t == '-1' for t in tokens):
        raise ValueError('Insufficient distinct CUDA_VISIBLE_DEVICES for num_gpus')
    active = []
    try:
        for rank, token in enumerate(tokens):
            log = (args.output_path / f'worker-{rank}.log').open('a', buffering=1)
            cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--samples', str(args.samples),
                   '--benchmark_path', str(args.benchmark_path), '--generation_manifest', str(args.generation_manifest),
                   '--output_path', str(args.output_path), '--num_gpus', str(args.num_gpus),
                   '--decode_threads', str(args.decode_threads), '--worker_rank', str(rank)]
            try:
                proc = subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=token, OMP_NUM_THREADS='1'),
                                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                        pass_fds=(args.lock_fd,))
            except BaseException:
                log.close()
                raise
            active.append((proc, log, rank))
            print(f'Worker {rank}: GPU={token}; log={args.output_path / f"worker-{rank}.log"}', flush=True)
        while active:
            for proc, log, rank in active[:]:
                code = proc.poll()
                if code is None:
                    continue
                log.close()
                if code:
                    raise RuntimeError(f'CLIP worker {rank} exited {code}; see worker-{rank}.log')
                active.remove((proc, log, rank))
            if active:
                time.sleep(1)
    finally:
        for proc, _, _ in active:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for proc, log, _ in active:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            log.close()


def aggregate(args, run):
    grouped = {}
    for task in run['tasks']:
        record = validate_record(json.loads(result_path(args, task).read_text()), task, run)
        grouped.setdefault(task['prompt_index'], []).append(record)
    scripts = []
    for index, records in sorted(grouped.items()):
        if {r['task']['sample_index'] for r in records} != set(range(run['samples_per_prompt'])):
            raise ValueError('Missing per-script samples')
        scores = [sum(r['segments'][i]['clip_score'] for r in records) / len(records) for i in range(6)]
        scripts.append(dict(prompt_index=index, prompts=records[0]['task']['prompts'],
                            segment_scores=scores, mean_clip_score=sum(scores) / 6))
    scores = [sum(s['segment_scores'][i] for s in scripts) / len(scripts) for i in range(6)]
    records = run['runtime']['prompt_tokens']
    trunc = {p['prompt'] for p in records if p['truncated']}
    report = dict(protocol=run['protocol'], method=run['method'], clip_model=run['clip_model'],
                   video_count=len(run['tasks']), script_count=len(scripts), samples_per_prompt=run['samples_per_prompt'],
                   overall_clip_score=sum(scores) / 6, boundary_mode=run['boundary_mode'],
                   segments=[dict(run['segments'][i], mean_clip_score=value) for i, value in enumerate(scores)],
                   text_policy=run['text_policy'], truncated_unique_prompts=len(trunc),
                   truncated_segment_evaluations=sum(p in trunc for t in run['tasks'] for p in t['prompts']),
                   score_definition=run['score'], caveat=run['caveat'], run_id=BOOK.json_digest(run))
    BOOK.atomic_json(args.output_path / 'per_script.json', scripts)
    BOOK.atomic_json(args.output_path / 'scores.json', report)
    print('CLIP by prompt position (1..6):', ', '.join(f'{s:.4f}' for s in scores))
    print(f'Overall CLIP: {report["overall_clip_score"]:.4f}; truncated unique prompts={len(trunc)}')
    return report


def main(argv=None):
    args = parse_args(argv)
    if args.worker_rank is not None:
        worker(args)
        return
    plan = prepare_plan(args)
    print(f'{len(plan["tasks"])} videos, {plan["benchmark"]["scripts"]} scripts x {args.samples_per_prompt} samples; 6 segments each')
    print('Pixel boundaries:', [s['start_frame'] for s in plan['segments']] + [plan['segments'][-1]['end_frame']])
    print(f'OpenAI {args.clip_model}; {args.frames_per_segment} frames/segment; text_policy={args.text_policy}; raw cosine x100, no CLIP logit scale')
    print(plan['caveat'])
    if args.dry_run:
        print('DRY RUN: no model/tokenizer import, weights read, videos decoded, or output writes. Token lengths checked at runtime.')
        return
    if int(os.getenv('WORLD_SIZE', '1')) > 1:
        raise ValueError('Use python, not torchrun; this entry starts independent workers')
    with evaluation_lock(args.output_path) as lock_fd:
        args.lock_fd = lock_fd
        manifest = args.output_path / 'manifest.json'
        if manifest.is_file():
            old = json.loads(manifest.read_text())
            if {k: v for k, v in old.items() if k != 'runtime'} != plan:
                raise ValueError('Input/CLIP protocol/code changed; use a new output_path')
        elif any(p.name != '.generation.lock' for p in args.output_path.iterdir()):
            raise ValueError('Nonempty output without manifest; use a new output_path')
        run = initialize_runtime(args, plan)
        if manifest.is_file() and json.loads(manifest.read_text()) != run:
            raise ValueError('CLIP checkpoint/tokenizer/runtime changed; use a new output_path')
        if not manifest.is_file():
            BOOK.atomic_json(manifest, run)
        output = args.output_path / 'per_video'
        if output.is_symlink():
            raise ValueError('Refusing symlinked result directory')
        output.mkdir(exist_ok=True)
        extra = {p.name for p in output.iterdir()} - {Path(t['filename']).stem + '.json' for t in run['tasks']}
        if extra:
            raise ValueError('Unexpected files in per_video results')
        truncated = sum(p['truncated'] for p in run['runtime']['prompt_tokens'])
        print(f'Text audit: {truncated}/{len(run["runtime"]["prompt_tokens"])} unique prompts truncated to CLIP context')
        pending = pending_tasks(args, run)
        print(f'Resume: {len(run["tasks"]) - len(pending)} complete; {len(pending)} pending', flush=True)
        if pending:
            launch_workers(args)
        aggregate(args, run)


if __name__ == '__main__':
    main()
