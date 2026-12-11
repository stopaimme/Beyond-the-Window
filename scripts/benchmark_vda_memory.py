"""Benchmark the unchanged DirectMemoryLayer before trying opt-in inference optimizations.

This measures real memory operators on seeded synthetic Q/K/V/hidden tensors, not
end-to-end video generation. CUDA is required for timings; --dry_run is read-only.
The reference report is saved before any experimental torch.compile work starts.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('model/direct_memory.py', 'utils/training_memory.py')
DEFAULT_CONFIG = ROOT / 'configs/mixed_inference.yaml'


from utils.checkpoint_compat import normalize_memory_checkpoint

def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config_path', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--output_dir', type=Path, required=True, help='New directory for each measurement; never a generation directory')
    p.add_argument('--memory_checkpoint', type=Path, help='Optional full base generator memory or Stage-2 state_memory; read only when explicitly passed')
    p.add_argument('--layer_index', type=int, default=0)
    p.add_argument('--batch_size', type=int, default=1)
    p.add_argument('--width', type=int, default=832)
    p.add_argument('--height', type=int, default=480)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--iterations', type=int, default=50)
    p.add_argument('--repeats', type=int, default=5)
    p.add_argument('--input_dtype', choices=('bfloat16', 'float32'), default='bfloat16')
    p.add_argument('--kv_layout', choices=('cache_slice', 'contiguous'), default='cache_slice')
    p.add_argument('--profile', action='store_true', help='Save a CUDA/CPU operator trace and table for original read/write')
    p.add_argument('--experiment', choices=('none', 'compile_read'), default='none',
                   help='Optional phase 1: compile the same read+projection callable, only after saving the baseline')
    p.add_argument('--atol', type=float, default=1e-5)
    p.add_argument('--rtol', type=float, default=1e-4)
    p.add_argument('--dry_run', action='store_true')
    args = p.parse_args(argv)
    if min(args.batch_size, args.width, args.height, args.warmup, args.iterations, args.repeats) <= 0:
        p.error('Geometry, batch size, warmup, iterations and repeats must be positive')
    if args.width % 16 or args.height % 16:
        p.error('Wan VAE x8 and patch x2 require width/height divisible by 16')
    if not 0 <= args.seed < 2 ** 32 or min(args.atol, args.rtol) <= 0 or not all(math.isfinite(x) for x in (args.atol, args.rtol)):
        p.error('Invalid seed or error tolerances')
    args.config_path = args.config_path.resolve(strict=True)
    args.output_dir = args.output_dir.resolve()
    if args.memory_checkpoint:
        args.memory_checkpoint = args.memory_checkpoint.resolve(strict=True)
    return args


def plan(args):
    config = OmegaConf.to_container(OmegaConf.load(args.config_path), resolve=True)
    memory = config['memory_kwargs']
    expected = dict(state_type='vda', update_granularity='chunk', qk_feature_map='l2', value_activation='identity',
                    decay_mode='none', vda_write_mode='learned_layer_exp', vda_prior='learned_diag',
                    output_gate='vdn', param_dtype='float32')
    if any(memory.get(key) != value for key, value in expected.items()) or memory.get('vda_profile', 'adapter') != 'adapter':
        raise ValueError('This benchmark targets the current adapter VDA / learned-diag / FP32 configuration')
    if memory.get('output_projection') not in ('separate_zero', 'separate_random') or memory.get('query_readout', 'none') != 'none':
        raise ValueError('Require an independent memory output projection and no query-correction branch')
    if not 0 <= args.layer_index < memory['num_layers']:
        raise ValueError('layer_index outside configured memory depth')
    tokens_per_frame = (args.width // 16) * (args.height // 16)
    frames = config['num_frame_per_block']
    return dict(schema=1, benchmark='vda_memory_cuda_microbenchmark', device='cuda:0', config_path=str(args.config_path),
                config_sha256=file_digest(args.config_path), memory_config=memory, layer_index=args.layer_index,
                generation_block_frames=frames, tokens_per_frame=tokens_per_frame, tokens=frames * tokens_per_frame,
                batch_size=args.batch_size, input_dtype=args.input_dtype, kv_layout=args.kv_layout,
                local_cache_latent_frames=config['model_kwargs']['local_attn_size'] + config['model_kwargs']['sink_size'],
                model_layers=memory['num_layers'], seed=args.seed,
                warmup=args.warmup, iterations=args.iterations, repeats=args.repeats,
                parameter_source='explicit_checkpoint_layer' if args.memory_checkpoint else 'original_constructor_initialization',
                memory_checkpoint=str(args.memory_checkpoint) if args.memory_checkpoint else None,
                synthetic_inputs=True, source_hashes={p: file_digest(ROOT / p) for p in SOURCES},
                controller_sha256=file_digest(Path(__file__)),
                scope='One layer/head-batched memory module, fixed inputs/state. No backbone, VAE, local attention, context pass, cache-routing or video FPS measurement.',
                timing='CUDA events per batch plus synchronized wall time; each repeat divided by iteration count; warmup/compile/data allocation excluded')


def load_reference():
    sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location('vda_benchmark_original', ROOT / 'model/direct_memory.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DirectMemoryLayer


def checkpoint_layer(checkpoint, index, cls, memory_config):
    import torch
    raw = normalize_memory_checkpoint(torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True))
    if isinstance(raw, dict) and isinstance(raw.get('state_memory'), dict):
        bank, source = raw['state_memory'], 'state_memory (live Stage-2)'
    elif isinstance(raw, dict) and isinstance(raw.get('generator'), dict):
        bank = {}
        for key, value in raw['generator'].items():
            clean = key.replace('_fsdp_wrapped_module.', '')
            if 'state_memory.' in clean:
                bank[clean.split('state_memory.', 1)[1]] = value
        source = 'generator.state_memory (live full-base memory)'
    else:
        raise ValueError('Expected full generator or Stage-2 state_memory checkpoint; no EMA/fallback weight substitution')
    metadata = bank.get('_extra_state', {})
    required = dict(state_type='vda', heads=memory_config.num_heads, dim=memory_config.head_dim,
                    update_granularity='chunk', qk_feature_map='l2', value_activation='identity', decay_mode='none',
                    vda_write_mode='learned_layer_exp', vda_prior='learned_diag', output_gate='vdn', param_dtype='float32',
                    write_kappa=float(memory_config.write_kappa), exp_logit_clip=float(memory_config.exp_logit_clip),
                    output_projection=memory_config.output_projection)
    for key, value in required.items():
        if metadata.get(key) != value:
            raise ValueError(f'Checkpoint math configuration mismatch: {key}: {metadata.get(key)} != {value}')
    prefix = f'layers.{index}.'
    state = {key[len(prefix):]: value for key, value in bank.items() if key.startswith(prefix)}
    layer = cls(memory_config)
    layer.load_state_dict(state, strict=True)
    identity = dict(path=str(checkpoint), sha256=file_digest(checkpoint), state_key=source, layer_index=index)
    del raw, bank, state
    return layer, identity


def make_inputs(layer, settings, device):
    import torch
    b, m = settings['batch_size'], settings['tokens']
    h, d = layer.heads, layer.dim
    dtype = getattr(torch, settings['input_dtype'])
    generator = torch.Generator(device=device).manual_seed(settings['seed'])
    def rand(shape):
        return torch.randn(shape, dtype=dtype, device=device, generator=generator)
    if settings['kv_layout'] == 'cache_slice':
        capacity = max(m + settings['tokens_per_frame'], settings['local_cache_latent_frames'] * settings['tokens_per_frame'])
        k, v = rand((b, capacity, h, d))[:, -m:], rand((b, capacity, h, d))[:, -m:]
    else:
        k, v = rand((b, m, h, d)), rand((b, m, h, d))
    q, hidden = rand((b, m, h, d)), rand((b, m, h * d))
    state = layer.initial_state(b)
    with torch.no_grad():
        for _ in range(3):
            state = layer.update(state, k, v)
    return dict(q=q, k=k, v=v, hidden=hidden, state=state)


def build_cases(layer, inputs):
    import torch
    q, k, v, hidden, state = (inputs[name] for name in ('q', 'k', 'v', 'hidden', 'state'))
    with torch.no_grad():
        keys = layer._qk_features(layer._project(k, layer.k_map))
        values = layer._project(v, layer.v_map)
        features = torch.cat((k.float(), v.float()), dim=-1)
        raw = torch.einsum('bthd,hdr->bhtr', features, layer.lr_weight.float()) + layer.lr_bias.float()[None, :, None]
        gamma = layer._write_weights(raw, k.shape[1])
        prior = layer.prior_diagonal()
        weighted = keys * gamma
        gram = keys.transpose(-1, -2) @ weighted
        gram = .5 * (gram + gram.transpose(-1, -2))
        system = gram + torch.diag_embed(prior)
        rhs = prior.unsqueeze(-1) * state[0] + weighted.transpose(-1, -2) @ values
        chol = torch.linalg.cholesky(system)
        readout = layer.read(q, state, hidden)
        expected = layer.update(state, k, v)[0]
        torch.testing.assert_close(expected, torch.cholesky_solve(rhs, chol), atol=1e-6, rtol=1e-5)
    return {
        'write_total': lambda: layer.update(state, k, v),
        'read_total': lambda: layer.project_output(layer.read(q, state, hidden)),
        'read_without_output_projection': lambda: layer.read(q, state, hidden),
        'memory_output_projection': lambda: layer.project_output(readout),
        'vda_core_precomputed_features': lambda: layer.vda_step(state[0], keys, values, gamma, 1.0, prior),
        'cholesky_factor_only': lambda: torch.linalg.cholesky(system),
        'cholesky_solve_prefactored': lambda: torch.cholesky_solve(rhs, chol),
    }


def summarize(samples):
    ordered = sorted(samples)
    return dict(mean=statistics.mean(samples), median=statistics.median(samples), minimum=min(samples), maximum=max(samples),
                p90=ordered[math.ceil(.9 * len(ordered)) - 1], repeats=samples)


def measure(fn, args):
    import torch
    for _ in range(args.warmup):
        result = fn()
    del result
    torch.cuda.synchronize()
    baseline_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    event_times, wall_times = [], []
    for _ in range(args.repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        begin = time.perf_counter()
        start.record()
        for _ in range(args.iterations):
            result = fn()
        end.record()
        end.synchronize()
        wall_times.append(1000 * (time.perf_counter() - begin) / args.iterations)
        event_times.append(start.elapsed_time(end) / args.iterations)
        del result
    return dict(gpu_ms=summarize(event_times), wall_ms=summarize(wall_times),
                incremental_peak_allocated_mib=(torch.cuda.max_memory_allocated() - baseline_bytes) / 2**20)


def tensor_errors(actual, expected, args):
    import torch
    if actual.shape != expected.shape or actual.dtype != expected.dtype or not torch.isfinite(actual).all():
        raise ValueError('Candidate output has incompatible shape/dtype or nonfinite values')
    delta = (actual.float() - expected.float()).abs()
    result = dict(max_abs=float(delta.max()), relative_l2=float(delta.norm() / expected.float().norm().clamp_min(1e-12)))
    torch.testing.assert_close(actual, expected, atol=args.atol, rtol=args.rtol)
    return result


def compare_compiled_read(layer, inputs, args):
    import torch
    if not bool(layer.output_proj.weight.count_nonzero()):
        raise ValueError('Zero output projection masks read errors; use a trained nonzero projection for compiled-read validation')
    candidate_layer = copy.deepcopy(layer)
    candidate = torch.compile(lambda q, s, h: candidate_layer.project_output(candidate_layer.read(q, s, h)),
                              fullgraph=True, dynamic=False)
    q, hidden, state = inputs['q'], inputs['hidden'], inputs['state']
    before = [s.clone() for s in state]
    torch.cuda.synchronize()
    began = time.perf_counter()
    result = candidate(q, state, hidden)
    torch.cuda.synchronize()
    compile_seconds = time.perf_counter() - began
    errors = [tensor_errors(result, layer.project_output(layer.read(q, state, hidden)), args)]
    del result
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(args.seed + 1)
        for _ in range(4):
            probe_q, probe_h = torch.randn_like(q), torch.randn_like(hidden)
            state = layer.update(state, inputs['k'], inputs['v'])
            errors.append(tensor_errors(candidate(probe_q, state, probe_h), layer.project_output(layer.read(probe_q, state, probe_h)), args))
    for current, saved in zip(inputs['state'], before):
        torch.testing.assert_close(current, saved, rtol=0, atol=0)
    # Interleave repeated fresh reference and candidate timings after compilation.
    samples = {'reference': [], 'compile_read': []}
    for order in (('reference', 'compile_read'), ('compile_read', 'reference')):
        for name in order:
            fn = (lambda: layer.project_output(layer.read(q, inputs['state'], hidden))) if name == 'reference' else (lambda: candidate(q, inputs['state'], hidden))
            samples[name].append(measure(fn, args))
    reference = statistics.median([s['wall_ms']['median'] for s in samples['reference']])
    compiled = statistics.median([s['wall_ms']['median'] for s in samples['compile_read']])
    return dict(experiment='compile_read', status='measured_not_enabled_in_production', compile_and_first_call_seconds=compile_seconds,
                equivalence_checks=errors, rtol=args.rtol, atol=args.atol, timings=samples,
                reference_over_candidate_wall_speedup=reference / compiled,
                note='Only read+projection compiled; write, FP32 parameters and source implementation unchanged. Microbenchmark gain is not video-generation FPS.')


def profile_cases(cases, output):
    import torch
    from torch.profiler import profile, ProfilerActivity, record_function
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True, profile_memory=True) as prof:
        for _ in range(3):
            with record_function('memory_reference_write'):
                cases['write_total']()
            with record_function('memory_reference_read_and_projection'):
                cases['read_total']()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(output / 'reference_trace.json'))
    (output / 'reference_operators.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total', row_limit=50))


def main(argv=None):
    args = parse_args(argv)
    settings = plan(args)
    print(f'Original VDA layer {args.layer_index}: B={args.batch_size}, tokens={settings["tokens"]}, '
          f'heads={settings["memory_config"]["num_heads"]}, dim={settings["memory_config"]["head_dim"]}; '
          f'inputs={args.input_dtype}, state/parameters=FP32; {settings["parameter_source"]}', flush=True)
    print(settings['scope'], flush=True)
    if args.dry_run:
        print('DRY RUN: no torch/model imports, checkpoint reads, GPU work or output writes')
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable in this process. Run in your GPU inference container; no CPU timing is substituted for GPU speed.')
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError('Use a new output_dir for each timing run; existing reports are never overwritten')
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision('highest')
    cls = load_reference()
    config = OmegaConf.create(settings['memory_config'])
    if args.memory_checkpoint:
        layer, identity = checkpoint_layer(args.memory_checkpoint, args.layer_index, cls, config)
    else:
        layer, identity = cls(config), None
    layer = layer.float().eval().to('cuda:0')
    layer.requires_grad_(False)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for file in SOURCES:
        if file_digest(ROOT / file) != settings['source_hashes'][file]:
            raise RuntimeError(f'Reference changed before snapshot: {file}')
        target = args.output_dir / 'reference_source' / file
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / file).read_bytes())
        if file_digest(target) != settings['source_hashes'][file]:
            raise RuntimeError(f'Reference changed while creating snapshot: {file}')
    (args.output_dir / 'config.yaml').write_bytes(args.config_path.read_bytes())
    settings.update(torch_version=torch.__version__, cuda_build=torch.version.cuda,
                    gpu_name=torch.cuda.get_device_name(0), gpu_capability=list(torch.cuda.get_device_capability(0)),
                    python=sys.version, tf32=False, memory_checkpoint_identity=identity)
    try:
        usage = subprocess.run(['nvidia-smi', '--query-gpu=index,name,uuid,utilization.gpu,memory.used', '--format=csv'],
                               capture_output=True, text=True, timeout=10)
        settings['gpu_status_before_measurement'] = usage.stdout or usage.stderr
    except (OSError, subprocess.SubprocessError) as exc:
        settings['gpu_status_before_measurement'] = str(exc)
    with torch.no_grad():
        inputs = make_inputs(layer, settings, torch.device('cuda:0'))
        settings['input_shapes_strides'] = {k: dict(shape=list(v.shape), stride=list(v.stride())) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        cases = build_cases(layer, inputs)
        report = dict(settings=settings, reference={}, status='partial',
                      caveat='Precomputed sub-operator timings are isolated and must not be summed to estimate end-to-end latency.')
        for name, fn in cases.items():
            report['reference'][name] = measure(fn, args)
            value = report['reference'][name]
            print(f'{name}: GPU {value["gpu_ms"]["median"]:.4f} ms, wall {value["wall_ms"]["median"]:.4f} ms', flush=True)
            atomic_json(args.output_dir / 'baseline.json', report)
        for source, expected in settings['source_hashes'].items():
            if file_digest(ROOT / source) != expected:
                raise RuntimeError(f'Reference changed during baseline measurement: {source}')
        report['status'] = 'complete'
        atomic_json(args.output_dir / 'baseline.json', report)
        if args.profile:
            profile_cases(cases, args.output_dir)
        if args.experiment != 'none':
            try:
                experiment = compare_compiled_read(layer, inputs, args)
            except Exception as exc:
                atomic_json(args.output_dir / 'experiment.json', dict(status='failed', experiment=args.experiment,
                            error=f'{type(exc).__name__}: {exc}', production_modified=False))
                raise
            atomic_json(args.output_dir / 'experiment.json', experiment)
            print('Optional compiled read comparison:', experiment['reference_over_candidate_wall_speedup'], flush=True)
    for file, expected in settings['source_hashes'].items():
        if file_digest(ROOT / file) != expected:
            raise RuntimeError(f'Reference source changed during measurement: {file}')
    print(f'Original implementation untouched. GPU microbenchmark saved to {args.output_dir / "baseline.json"}', flush=True)


if __name__ == '__main__':
    main()
