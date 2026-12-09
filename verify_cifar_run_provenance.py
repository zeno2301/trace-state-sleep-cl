#!/usr/bin/env python3
"""Check recorded CIFAR task, split and code provenance across run JSONs.

This compares recorded metadata, not the actual pixels or truth of the manifest.
Unlike an inventory, it fails on missing metadata or inconsistent records. Use it
only on a single intended task set and split; it does not validate scientific
comparability of method-specific training, resources or model selection.
"""
import argparse
import hashlib
import json
import re
import sys

from audit_runs import expand_paths


def verify(paths):
    runs = []
    for path in paths:
        with open(path, encoding='utf-8') as f:
            r = json.load(f)
        if not isinstance(r, dict) or not all(k in r for k in ('cfg', 'metrics')):
            raise ValueError(f'{path}: not a run JSON')
        cfg, task, split, env = (r.get(k) for k in ('cfg', 'task_definition', 'split_manifest', 'environment'))
        if not isinstance(cfg, dict) or cfg.get('dataset') != 'split_cifar100':
            raise ValueError(f'{path}: expected split_cifar100')
        if not isinstance(task, dict) or task.get('data_source') != 'third-party-cifar100-png-export':
            raise ValueError(f'{path}: missing PNG export provenance')
        sha = task.get('data_manifest_sha256')
        if not isinstance(sha, str) or not re.fullmatch(r'[0-9a-f]{64}', sha):
            raise ValueError(f'{path}: missing/invalid manifest digest')
        if r.get('evaluation_split') != 'validation' or cfg.get('eval_split') != 'validation':
            raise ValueError(f'{path}: expected validation evaluation')
        if not isinstance(split, list) or len(split) != task.get('n_tasks') or not split:
            raise ValueError(f'{path}: incomplete split manifest')
        for item in split:
            if not isinstance(item, dict) or item.get('split_method') != 'group-decoded-rgb-sha256':
                raise ValueError(f'{path}: missing grouped split information')
            for key in ('train_local_indices_sha256', 'validation_local_indices_sha256'):
                if not isinstance(item.get(key), str) or not re.fullmatch(r'[0-9a-f]{64}', item[key]):
                    raise ValueError(f'{path}: missing/invalid {key}')
            for key in ('train_count', 'validation_count'):
                if isinstance(item.get(key), bool) or not isinstance(item.get(key), int) or item[key] <= 0:
                    raise ValueError(f'{path}: invalid {key}')
        if not isinstance(env, dict) or not isinstance(env.get('source_sha256'), dict) or not env['source_sha256']:
            raise ValueError(f'{path}: missing source digests')
        if any(not isinstance(v, str) or not re.fullmatch(r'[0-9a-f]{64}', v) for v in env['source_sha256'].values()):
            raise ValueError(f'{path}: invalid source digest')
        runs.append((path, r))
    if not runs:
        raise ValueError('no run files')
    ref_path, ref = runs[0]
    for path, run in runs[1:]:
        for key in ('task_definition', 'split_manifest', 'environment'):
            if run.get(key) != ref.get(key):
                raise ValueError(f'{path}: {key} differs from {ref_path}')
    def digest(obj):
        return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return {'n_runs': len(runs), 'paths': [str(p) for p, _ in runs],
            'task_definition_sha256': digest(ref['task_definition']),
            'split_manifest_sha256': digest(ref['split_manifest']),
            'environment_sha256': digest(ref['environment']),
            'data_manifest_sha256': ref['task_definition']['data_manifest_sha256'],
            'notes': ['Recorded metadata only: image pixels were not rehashed by this check.',
                      'The train PNG export has not been authenticated against the official train archive.',
                      'Identical split hashes do not rule out near-duplicates or earlier test-set selection.',
                      'Matching metadata does not establish equal resources or scientific validity.']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', help='run files, directories, or quoted globs')
    parser.add_argument('--output', help='write JSON report instead of stdout')
    args = parser.parse_args(argv)
    try:
        result = verify(expand_paths(args.inputs))
    except (ValueError, OSError, TypeError, KeyError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2) + '\n'
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            f.write(text)
    else:
        print(text, end='')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
