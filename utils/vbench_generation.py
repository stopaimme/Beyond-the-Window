"""VBench-1 prompt planning and atomic, reproducible generation bookkeeping."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random


DIMENSION_SUITES = {
    'subject_consistency': 'subject_consistency',
    'background_consistency': 'scene',
    'temporal_flickering': 'temporal_flickering',
    'motion_smoothness': 'subject_consistency',
    'dynamic_degree': 'subject_consistency',
    'aesthetic_quality': 'overall_consistency',
    'imaging_quality': 'overall_consistency',
    'object_class': 'object_class',
    'multiple_objects': 'multiple_objects',
    'human_action': 'human_action',
    'color': 'color',
    'spatial_relationship': 'spatial_relationship',
    'scene': 'scene',
    'temporal_style': 'temporal_style',
    'appearance_style': 'appearance_style',
    'overall_consistency': 'overall_consistency',
}


def json_digest(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def artifact_identity(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    if not path.is_file() or stat.st_size == 0:
        raise ValueError(f'Expected a nonempty checkpoint file: {path}')
    return dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def read_prompts(path):
    prompts = [line.strip() for line in Path(path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not prompts:
        raise ValueError(f'Empty prompt suite: {path}')
    return list(dict.fromkeys(prompts))


def attach_extended_prompts(tasks, original_path, extended_path, canonical_path):
    """Pair before deduplicating; preserve raw task identity for standard scoring."""
    original_path, extended_path = Path(original_path), Path(extended_path)
    raw = [line.strip() for line in original_path.read_text(encoding='utf-8-sig').splitlines()]
    extended = [line.strip() for line in extended_path.read_text(encoding='utf-8-sig').splitlines()]
    if not raw or len(raw) != len(extended) or any(not line for line in raw + extended):
        raise ValueError('Original/extended prompts require equal nonempty line counts; do not deduplicate before pairing')
    if set(raw) != set(read_prompts(canonical_path)):
        raise ValueError('Original mapping file and VBench canonical prompt suite disagree')
    mapping, conflicts = {}, set()
    for prompt, text in zip(raw, extended):
        if prompt in mapping and mapping[prompt] != text:
            conflicts.add(prompt)
        mapping.setdefault(prompt, text)
    if any(task['prompt'] not in mapping for task in tasks):
        raise ValueError('A generation task has no extended prompt mapping')
    metadata = dict(mode='extended', original_path=str(original_path.resolve()),
                    extended_path=str(extended_path.resolve()), original_sha256=file_digest(original_path),
                    extended_sha256=file_digest(extended_path), duplicate_policy='first_original_occurrence',
                    conflicting_duplicates=len(conflicts), unique_prompts=len(mapping))
    return [dict(task, generation_prompt=mapping[task['prompt']]) for task in tasks], metadata


def video_filename(prompt, sample_index):
    name = f'{prompt}-{sample_index}.mp4'
    if any(char in prompt for char in ('/', '\\', '\0', '\n', '\r')) or len(name.encode('utf-8')) > 255:
        raise ValueError(f'Prompt cannot be preserved as a VBench filename: {prompt!r}')
    return name


def plan_tasks(prompts_dir, seed=42, dimensions=None, max_videos=None, flickering_samples=25):
    """Keep canonical IDs/seeds stable when selecting dimensions or fewer samples."""
    if flickering_samples not in (5, 25):
        raise ValueError('flickering_samples must be 5 or 25')
    root = Path(prompts_dir)
    suites = {name: set(read_prompts(root / 'prompts_per_dimension' / f'{name}.txt'))
              for name in sorted(set(DIMENSION_SUITES.values()))}
    all_prompts = set(read_prompts(root / 'all_dimension.txt'))
    if all_prompts != set().union(*suites.values()):
        raise ValueError('all_dimension.txt and prompts_per_dimension disagree; use one consistent VBench prompt suite')
    selected = set(dimensions or DIMENSION_SUITES)
    if not selected or selected - DIMENSION_SUITES.keys():
        raise ValueError(f'Unknown VBench dimensions: {sorted(selected - DIMENSION_SUITES.keys())}')
    flicker = suites['temporal_flickering']
    canonical = [(prompt, index) for prompt in sorted(all_prompts)
                 for index in range(25 if prompt in flicker else 5)]
    seeds = random.Random(seed).sample(range(2 ** 32), len(canonical))
    tasks = []
    for task_id, ((prompt, index), sample_seed) in enumerate(zip(canonical, seeds)):
        labels = sorted(dim for dim in selected if prompt in suites[DIMENSION_SUITES[dim]])
        sample_count = flickering_samples if 'temporal_flickering' in labels else 5
        if not labels or index >= sample_count:
            continue
        tasks.append(dict(id=task_id, prompt=prompt, sample_index=index, seed=sample_seed,
                          filename=video_filename(prompt, index), dimensions=labels))
    if max_videos is not None:
        if max_videos <= 0:
            raise ValueError('max_videos must be positive (smoke-test only)')
        tasks = tasks[:max_videos]
    return tasks


def plan_prompt_file(path, seed=42, paired_memory=False):
    """Keep text-file line order and use short names for arbitrarily long prompts."""
    path = Path(path).resolve(strict=True)
    text = path.read_text(encoding='utf-8-sig')
    lines = [(line_number, line.strip()) for line_number, line in enumerate(text.splitlines(), 1) if line.strip()]
    if not lines:
        raise ValueError(f'Empty prompt file: {path}')
    if not 0 <= seed < 2 ** 32:
        raise ValueError('seed must be in [0, 2**32)')
    tasks = []
    for index, (line_number, prompt) in enumerate(lines):
        base = dict(prompt=prompt, prompt_line=line_number, sample_index=0,
                    seed=(seed + index) % 2 ** 32, dimensions=[])
        if paired_memory:
            for mode, zero in (('memory_on', False), ('memory_zero', True)):
                tasks.append(dict(base, id=len(tasks), pair_id=index, zero_memory_output=zero,
                                  filename=f'{line_number:04d}_{mode}.mp4'))
        else:
            tasks.append(dict(base, id=index, filename=f'{line_number:04d}.mp4'))
    metadata = dict(mode='custom_text', path=str(path),
                    text_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),
                    seed_protocol='base_plus_nonempty_line_index_mod_2pow32', prompt_count=len(lines))
    return tasks, metadata


def partition_tasks(tasks, workers, group_key=None):
    if workers <= 0:
        raise ValueError('workers must be positive')
    if group_key is not None:
        return [[task for task in tasks if task[group_key] % workers == rank] for rank in range(workers)]
    return [tasks[rank::workers] for rank in range(workers)]


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    try:
        with tmp.open('w', encoding='utf-8') as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def run_lock(root):
    """One controller per output directory; workers only write disjoint tasks."""
    import fcntl
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.generation.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'Another generation process owns {root}') from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def prepare_run(root, manifest):
    root = Path(root)
    metadata = root / '_metadata'
    videos = root / 'videos'
    manifest_path = metadata / 'manifest.json'
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding='utf-8'))
        if previous != manifest:
            raise ValueError('Output directory belongs to a different config/checkpoint/seed/task plan; use a new output_folder')
    elif videos.exists() and any(videos.iterdir()):
        raise ValueError('Existing videos have no matching manifest; use an empty output_folder')
    for directory in (metadata / 'done', metadata / 'partial', videos):
        directory.mkdir(parents=True, exist_ok=True)
    expected = {task['filename'] for task in manifest['tasks']}
    unexpected = {p.name for p in videos.iterdir()} - expected
    if unexpected:
        raise ValueError(f'Unexpected files in benchmark videos directory: {sorted(unexpected)[:3]}')
    if not manifest_path.exists():
        atomic_json(manifest_path, manifest)
    return json_digest(manifest)


def completed_task(root, task, run_id):
    root = Path(root)
    video = root / 'videos' / task['filename']
    record = root / '_metadata' / 'done' / f"{task['id']}.json"
    try:
        info = json.loads(record.read_text(encoding='utf-8'))
        return (info['run_id'] == run_id and info['task'] == task
                and info['bytes'] == video.stat().st_size and info['bytes'] > 0
                and info['sha256'] == file_digest(video))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def validate_video(path, expected_frames, fps, width=832, height=480):
    """Decode the completed file before marking success; no content-based filter."""
    import cv2
    capture = cv2.VideoCapture(str(path))
    count = 0
    try:
        if not capture.isOpened() or abs(capture.get(cv2.CAP_PROP_FPS) - fps) > 0.01:
            raise RuntimeError(f'Cannot decode video or unexpected FPS: {path}')
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise RuntimeError(f'Unexpected video resolution: {frame.shape[:2]}')
            count += 1
    finally:
        capture.release()
    if count != expected_frames:
        raise RuntimeError(f'Incomplete video: {path}, decoded {count}, expected {expected_frames}')
    return count


def publish_video(root, task, run_id, temporary_path, frames, fps, gate_statistics_sha256=None):
    root, temporary_path = Path(root), Path(temporary_path)
    size = temporary_path.stat().st_size
    if size == 0:
        raise RuntimeError('Refusing to publish an empty video')
    digest = file_digest(temporary_path)
    os.replace(temporary_path, root / 'videos' / task['filename'])
    record = dict(run_id=run_id, task=task, bytes=size, sha256=digest, frames=frames, fps=fps)
    if gate_statistics_sha256 is not None:
        record['gate_statistics_sha256'] = gate_statistics_sha256
    atomic_json(root / '_metadata' / 'done' / f"{task['id']}.json", record)
