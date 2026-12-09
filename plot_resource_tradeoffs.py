#!/usr/bin/env python3
"""Plot exploratory accuracy, approximate FLOPs and allocated buffer-tensor bytes.

Input groups must share configuration apart from method and derived buffer_size,
recorded task/split metadata, environment, and seed set. This makes differences
visible; it does not establish equal full budgets or a causal comparison.
"""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from audit_runs import audit, expand_paths


def summarize(paths, allowed_differences=()):
    allowed = {'method', 'buffer_size'} | set(allowed_differences)
    report = audit(paths, min_seeds=5)
    groups = report['groups']
    if report['errors'] or not groups or any(g['issues'] for g in groups):
        raise ValueError('invalid runs, duplicate seeds, or fewer than five seeds')
    names = [g['configuration']['method'] for g in groups]
    if len(set(names)) != len(names):
        raise ValueError('multiple configurations for a method')
    def shared_config(group):
        return {k: v for k, v in group['configuration'].items() if k not in allowed}
    first = groups[0]
    seeds = [r['seed'] for r in first['runs']]
    if not isinstance(first['environment'], dict):
        raise ValueError('missing recorded environment')
    for group in groups:
        if (shared_config(group) != shared_config(first) or group['environment'] != first['environment']
                or group['device'] != first['device'] or [r['seed'] for r in group['runs']] != seeds):
            raise ValueError('configurations, environments, or seed sets are incompatible')
    baseline = None
    summaries = []
    for group in sorted(groups, key=lambda g: g['configuration']['method']):
        resources = []
        for entry in group['runs']:
            with open(entry['path'], encoding='utf-8') as f:
                run = json.load(f)
            metadata = (run.get('task_definition'), run.get('split_manifest'), run.get('evaluation_split'))
            if (not isinstance(metadata[0], dict) or not isinstance(metadata[1], list)
                    or not metadata[1] or metadata[2] != 'validation'):
                raise ValueError(f"{entry['path']}: missing task/split validation metadata")
            if baseline is None:
                baseline = metadata
            elif metadata != baseline:
                raise ValueError(f"{entry['path']}: task or split metadata differs")
            vals = []
            for key in ('total_flops', 'buffer_allocated_tensor_bytes', 'buffer_capacity'):
                value = run.get(key)
                if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                    raise ValueError(f"{entry['path']}: missing or invalid {key}")
                vals.append(value)
            resources.append(vals)
        acc = group['acc_summary']
        summaries.append({'method': group['configuration']['method'], 'seeds': seeds,
                          'acc_mean': acc['mean'], 'acc_sample_sd': acc['sample_sd'],
                          'acc_bootstrap_95_ci': acc['bootstrap_percentile_95_ci'],
                          'flops_mean': statistics.mean(x[0] for x in resources),
                          'allocated_bytes_mean': statistics.mean(x[1] for x in resources),
                          'capacity_mean': statistics.mean(x[2] for x in resources),
                          'runs': [dict(entry, total_flops=row[0], allocated_bytes=row[1], buffer_capacity=row[2])
                                   for entry, row in zip(group['runs'], resources)]})
    return {'dataset': first['configuration']['dataset'], 'split': 'validation',
            'n_tasks': baseline[0].get('n_tasks'), 'groups': summaries,
            'notes': ['Exploratory validation results, not a matched full-resource or causal comparison.',
                      'FLOPs are approximate; evaluation and several operations are excluded.',
                      'Allocated buffer tensor bytes exclude model, optimizer and other process memory.',
                      'Joint, if included, has access to all selected training data.',
                      'Bootstrap intervals are descriptive and not corrected for multiple comparisons.']}


def plot(summary, output, title):
    groups = summary['groups']
    fig, (ax, mem) = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={'width_ratios': [1.5, 1]})
    palette = plt.get_cmap('tab10')
    for i, group in enumerate(groups):
        color = palette(i % 10)
        x, y = group['flops_mean'] / 1e12, group['acc_mean']
        ci = group['acc_bootstrap_95_ci']
        ax.errorbar(x, y, yerr=[[y-ci[0]], [ci[1]-y]], fmt='o', capsize=4, color=color, label=group['method'])
        for run in group['runs']:
            ax.scatter(run['total_flops']/1e12, run['acc'], marker='.', alpha=.35, color=color)
        mem.barh(i, group['allocated_bytes_mean'] / 1e6, color=color, alpha=.75)
    ax.set_xlabel('Approximate FLOPs (10¹²; mean over runs)')
    ax.set_ylabel('Final validation ACC (fraction)')
    ax.set_ylim(bottom=0)
    ax.grid(alpha=.25)
    ax.legend(fontsize=8, loc='best')
    mem.set_yticks(range(len(groups)), [g['method'] for g in groups], fontsize=8)
    mem.invert_yaxis()
    mem.set_xlabel('Allocated replay-buffer tensor bytes (MB, decimal)')
    mem.grid(axis='x', alpha=.25)
    fig.suptitle(title)
    fig.text(.5, .015, f"{summary['dataset']} · {summary['n_tasks']} tasks · validation · "
             f"n={len(groups[0]['seeds'])} per method · dots: runs · markers: means · "
             'bars: descriptive 95% bootstrap CI\n'
             'Approximate compute excludes evaluation; buffer bytes exclude model/optimizer; '
             'data access and encoder plasticity may differ.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0, .11, 1, .95))
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+')
    parser.add_argument('--output', required=True)
    parser.add_argument('--summary', help='optional machine-readable summary')
    parser.add_argument('--title', default='Exploratory resource trade-offs')
    parser.add_argument('--allow-difference', action='append', default=[],
                        help='explicit additional configuration difference (repeatable)')
    args = parser.parse_args(argv)
    try:
        summary = summarize(expand_paths(args.inputs), args.allow_difference)
        summary['allowed_configuration_differences'] = sorted({'method', 'buffer_size'} | set(args.allow_difference))
        plot(summary, args.output, args.title)
        if args.summary:
            Path(args.summary).write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
