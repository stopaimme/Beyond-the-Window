"""All-token VDA write-gate statistics; bounded memory, no sampling of extrema."""

import math
from pathlib import Path
import json

import numpy as np
import torch

from utils.vbench_generation import atomic_json, file_digest, json_digest


SCHEMA = 1
METRICS = ('z', 'effective_z', 'gate', 'gamma', 'd_gamma_d_z')
LOGIT_EDGES = np.linspace(-20, 20, 81)
POSITIVE_EDGES = np.concatenate(([0.0], np.logspace(-12, 8, 81)))
PROBABILITY_EDGES = np.linspace(0, 1, 101)


def distribution(values, edges):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    counts = np.bincount(np.searchsorted(edges, finite, side='right'), minlength=len(edges) + 1)
    return dict(count=int(values.size), finite_count=int(finite.size), nonfinite_count=int(values.size - finite.size),
                min=float(finite.min()) if finite.size else None, max=float(finite.max()) if finite.size else None,
                mean=float(finite.mean()) if finite.size else 0.0,
                m2=float(((finite - finite.mean()) ** 2).sum()) if finite.size else 0.0,
                histogram=counts.tolist())


def merge_distribution(target, source):
    n, m = target['finite_count'], source['finite_count']
    if m:
        delta = source['mean'] - target['mean']
        target['m2'] += source['m2'] + delta * delta * n * m / (n + m)
        target['mean'] += delta * m / (n + m)
        target['min'] = source['min'] if not n else min(target['min'], source['min'])
        target['max'] = source['max'] if not n else max(target['max'], source['max'])
    for key in ('count', 'finite_count', 'nonfinite_count'):
        target[key] += source[key]
    target['histogram'] = [a + b for a, b in zip(target['histogram'], source['histogram'])]


def summarize_distribution(stats, edges):
    result = dict(stats)
    n = stats['finite_count']
    result['std'] = math.sqrt(max(0.0, stats['m2'] / n)) if n else None
    result['cv'] = result['std'] / abs(stats['mean']) if n and stats['mean'] else None
    bounds = [None, *map(float, edges), None]
    cumulative = np.cumsum(stats['histogram'])
    result['percentile_intervals'] = {}
    for name, q in (('p01', .01), ('p05', .05), ('p50', .5), ('p95', .95), ('p99', .99)):
        index = int(np.searchsorted(cumulative, max(1, math.ceil(q * n)))) if n else 0
        result['percentile_intervals'][name] = bounds[index:index + 2] if n else None
    return result


def merge_group(target, source):
    for key in ('count', 'updates', 'gamma_cv_update_sum', 'gamma_cv_update_count', 'near_constant_updates'):
        target[key] += source[key]
    for key, value in source['conditions'].items():
        target['conditions'][key] = target['conditions'].get(key, 0) + value
    for metric in METRICS:
        merge_distribution(target['metrics'][metric], source['metrics'][metric])


def summarize_group(group, edges):
    return {**group, 'condition_fractions': {k: v / group['count'] for k, v in group['conditions'].items()},
            'mean_within_update_gamma_cv': (group['gamma_cv_update_sum'] / group['gamma_cv_update_count']
                                            if group['gamma_cv_update_count'] else None),
            'near_constant_update_fraction': group['near_constant_updates'] / group['updates'],
            'metrics': {k: summarize_distribution(v, edges[k]) for k, v in group['metrics'].items()}}


class VDAGateStatistics:
    """One record per actual fresh clean commit, layer, head and token.

    Extrema/moments/fractions use every token. Quantiles are fixed-histogram
    intervals (null endpoints denote overflow), not exact or sampled quantiles.
    No tensors, random generators or model parameters are retained or changed.
    """

    def __init__(self):
        self.groups = {}
        self.edges = None
        self.mode = None

    @torch.no_grad()
    def record(self, layer_index, layer, raw, gamma, token_start):
        mode = layer.vda_write_mode
        if layer.state_type != 'vda' or mode not in ('sigmoid', 'scaled_exp', 'learned_layer_exp'):
            raise ValueError('Gate statistics support VDA sigmoid/scaled_exp/learned_layer_exp only')
        if raw.ndim != 4 or raw.shape != gamma.shape or raw.shape[-1] != 1:
            raise ValueError('Expected write logits and gamma with shape [batch, head, token, 1]')
        if self.mode is not None and self.mode != mode:
            raise ValueError('Cannot mix gate modes in one collector')
        self.mode = mode
        raw, gamma = raw.detach().float(), gamma.detach().float()
        if mode == 'sigmoid':
            effective = raw
            gate = raw.sigmoid()
            derivative = layer.beta_max * gate * (1 - gate)
        else:
            effective = raw.clamp(-layer.exp_logit_clip, layer.exp_logit_clip)
            gate = effective.exp()
            derivative = gamma * (raw.abs() <= layer.exp_logit_clip)
        arrays = torch.stack((raw, effective, gate, gamma, derivative)).cpu().numpy()
        self.edges = {name: (LOGIT_EDGES if name in ('z', 'effective_z') else
                            PROBABILITY_EDGES if mode == 'sigmoid' and name == 'gate' else POSITIVE_EDGES)
                      for name in METRICS}
        for head in range(raw.shape[1]):
            values = {name: arrays[i, :, head, :, 0].reshape(-1) for i, name in enumerate(METRICS)}
            z, g, weights = values['z'], values['gate'], values['gamma']
            conditions = {'abs_z_ge_5': int((np.abs(z) >= 5).sum()), 'abs_z_ge_10': int((np.abs(z) >= 10).sum())}
            if mode == 'sigmoid':
                conditions.update(sigmoid_le_001=int((g <= .01).sum()), sigmoid_ge_099=int((g >= .99).sum()),
                                  sigmoid_le_0001=int((g <= .001).sum()), sigmoid_ge_0999=int((g >= .999).sum()),
                                  gate_exact_zero=int((g == 0).sum()), gate_exact_one=int((g == 1).sum()))
            else:
                conditions.update(clipped_low=int((z < -layer.exp_logit_clip).sum()),
                                  clipped_high=int((z > layer.exp_logit_clip).sum()))
            stats = {name: distribution(value, self.edges[name]) for name, value in values.items()}
            finite = stats['gamma']['finite_count'] == weights.size
            cv = math.sqrt(stats['gamma']['m2'] / weights.size) / abs(stats['gamma']['mean']) if finite and stats['gamma']['mean'] else None
            constant = finite and (stats['gamma']['max'] == stats['gamma']['min'] or (cv is not None and cv <= .01))
            group = dict(count=int(z.size), updates=1, conditions=conditions, metrics=stats,
                         gamma_cv_update_sum=cv or 0.0, gamma_cv_update_count=int(cv is not None),
                         near_constant_updates=int(constant))
            key = f'layer_{layer_index:02d}/head_{head:02d}'
            if key not in self.groups:
                indices = np.unique(np.concatenate((np.linspace(0, z.size - 1, min(8, z.size), dtype=int),
                                                    [int(np.argmin(z)), int(np.argmax(z))])))
                tokens = raw.shape[2]
                group['examples_first_update'] = [dict(batch=int(i // tokens), token=int(token_start + i % tokens),
                    **{name: float(value[i]) if np.isfinite(value[i]) else None for name, value in values.items()}) for i in indices]
                self.groups[key] = group
            else:
                merge_group(self.groups[key], group)

    def finish(self):
        if not self.groups:
            raise RuntimeError('No write gates recorded; ensure direct VDA memory commits actually ran')
        edges = {name: values.tolist() for name, values in self.edges.items()}
        groups = {key: summarize_group(value, edges) for key, value in self.groups.items()}
        return dict(schema=SCHEMA, gate_mode=self.mode, scope='all fresh clean-memory commit tokens, all layers/heads',
                    quantiles='histogram intervals; null lower/upper endpoint means underflow/overflow',
                    near_constant_definition='within one update and head: gamma CV <= 0.01, or exactly constant',
                    histogram_edges=edges, groups=groups)


def statistics_path(root, task):
    return Path(root) / '_metadata' / 'gate_statistics' / f"{task['id']}.json"


def publish_statistics(root, task, run_id, collector):
    path = statistics_path(root, task)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(run_id=run_id, task=task, **collector.finish())
    atomic_json(path, payload)
    return file_digest(path)


def completed_statistics(root, task, run_id):
    try:
        path = statistics_path(root, task)
        record = json.loads((Path(root) / '_metadata' / 'done' / f"{task['id']}.json").read_text())
        if record.get('gate_statistics_sha256') != file_digest(path):
            return False
        payload = json.loads(path.read_text())
        return payload['run_id'] == run_id and payload['task'] == task and payload['schema'] == SCHEMA and bool(payload['groups'])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def aggregate_statistics(root, manifest):
    """Merge token-weighted distributions, not averages of prompt percentiles."""
    run_id = json_digest(manifest)
    merged, template, count = {}, None, 0
    for task in manifest['tasks']:
        if not completed_statistics(root, task, run_id):
            raise RuntimeError(f"Missing or corrupt gate statistics for task {task['id']}")
        payload = json.loads(statistics_path(root, task).read_text())
        if template is None:
            template = {k: payload[k] for k in ('schema', 'gate_mode', 'scope', 'quantiles', 'near_constant_definition', 'histogram_edges')}
        if payload['histogram_edges'] != template['histogram_edges'] or payload['gate_mode'] != template['gate_mode']:
            raise ValueError('Incompatible gate statistics')
        for key, group in payload['groups'].items():
            group.pop('examples_first_update', None)
            for aggregate_key in (key, key.split('/')[0], 'all'):
                if aggregate_key not in merged:
                    merged[aggregate_key] = json.loads(json.dumps(group))
                else:
                    merge_group(merged[aggregate_key], group)
        count += 1
    summary = dict(**template, run_id=run_id, prompts=count,
                   use_ema=manifest['use_ema'], checkpoints=manifest['checkpoints'],
                   groups={key: summarize_group(group, template['histogram_edges']) for key, group in merged.items()})
    atomic_json(Path(root) / '_metadata' / 'gate_summary.json', summary)
    return summary


def compare_runs(roots, output):
    manifests = [json.loads((Path(root) / '_metadata/manifest.json').read_text()) for root in roots]
    reference = manifests[0]
    for manifest in manifests[1:]:
        for key in ('tasks', 'num_output_frames', 'pixel_frames', 'width', 'height', 'fps', 'base_seed', 'prompts'):
            if manifest.get(key) != reference.get(key):
                raise ValueError(f'Cannot compare unpaired runs: {key} differs')
    runs = []
    for root, manifest in zip(roots, manifests):
        summary = aggregate_statistics(root, manifest)
        group = summary['groups']['all']
        compact = {key: value for key, value in group.items() if key != 'metrics'}
        compact['metrics'] = {key: {k: v for k, v in value.items() if k not in ('histogram', 'm2')}
                              for key, value in group['metrics'].items()}
        runs.append(dict(root=str(Path(root).resolve()), use_ema=manifest['use_ema'],
                         checkpoints=manifest['checkpoints'], gate_mode=summary['gate_mode'],
                         prompts=summary['prompts'], overall=compact))
        print(f"{root}: mode={summary['gate_mode']}, prompts={summary['prompts']}, use_ema={manifest['use_ema']}")
        for name in ('z', 'effective_z', 'gate', 'gamma', 'd_gamma_d_z'):
            metric = group['metrics'][name]
            print(f"  {name}: min={metric['min']}, max={metric['max']}, mean={metric['mean']}, std={metric['std']}")
        print('  Saturation/clipping fractions:', group['condition_fractions'])
        print('  Mean within-update gamma CV:', group['mean_within_update_gamma_cv'])
        print('  Near-constant update fraction:', group['near_constant_update_fraction'])
    warnings = [
        'Observed distributions cannot isolate causal effects: checkpoints also differ in features, decay, gate inputs and output normalization/gates.',
        'Exp is clamped before exponentiation: out-of-range logits have zero clamp derivative.',
        'Negative sigmoid saturation does not imply small relative variation; inspect within-head/update CV as well as saturation fractions.',
        'Percentiles are histogram intervals; extrema, moments and event fractions use all recorded tokens.',
    ]
    if len({manifest['use_ema'] for manifest in manifests}) > 1:
        warnings.append('EMA settings differ between runs; use EMA_MODE=live or EMA_MODE=ema for a matched sensitivity comparison.')
    for warning in warnings:
        print('NOTE:', warning)
    result = dict(schema=SCHEMA, runs=runs, warnings=warnings)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(output, result)
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Rebuild VDA gate summaries and compare paired generation runs (CPU only).')
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    compare_runs(args.runs, args.output)


if __name__ == '__main__':
    main()
