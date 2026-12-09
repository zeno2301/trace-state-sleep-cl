import json
import tempfile
import unittest
from pathlib import Path
from plot_resource_tradeoffs import summarize


class ResourcePlotTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def write_group(self, method, mutate=None):
        paths = []
        for seed in range(5):
            run = {'cfg': {'dataset': 'split_cifar100', 'method': method, 'seed': seed,
                           'buffer_size': 10 if method == 'er' else 20, 'epochs': 1},
                   'metrics': {'acc': .1 + seed * .01}, 'device': 'cpu',
                   'environment': {'version': 'x'}, 'task_definition': {'n_tasks': 4},
                   'split_manifest': [{'id': 'fixed'}], 'evaluation_split': 'validation',
                   'total_flops': 1000, 'buffer_allocated_tensor_bytes': 800,
                   'buffer_capacity': 10 if method == 'er' else 20}
            if mutate:
                mutate(run, seed)
            path = self.root / f'{method}-{seed}.json'
            path.write_text(json.dumps(run), encoding='utf-8')
            paths.append(path)
        return paths

    def test_summarize_resources(self):
        result = summarize(self.write_group('er') + self.write_group('adaptive'))
        self.assertEqual(len(result['groups']), 2)
        self.assertEqual(result['groups'][0]['seeds'], list(range(5)))
        self.assertAlmostEqual(result['groups'][0]['acc_mean'], .12)
        self.assertEqual(result['groups'][0]['allocated_bytes_mean'], 800)

    def test_rejects_different_epochs(self):
        er = self.write_group('er')
        other = self.write_group('adaptive', lambda r, _: r['cfg'].update(epochs=3))
        with self.assertRaisesRegex(ValueError, 'incompatible'):
            summarize(er + other)

    def test_allows_only_explicit_additional_differences(self):
        paths = self.write_group('er') + self.write_group('adaptive', lambda r, _: r['cfg'].update(epochs=3))
        result = summarize(paths, allowed_differences=['epochs'])
        self.assertEqual(len(result['groups']), 2)

    def test_rejects_different_split_or_missing_resource(self):
        er = self.write_group('er')
        other = self.write_group('adaptive', lambda r, _: r['split_manifest'].append({'id': 'different'}))
        with self.assertRaisesRegex(ValueError, 'split metadata differs'):
            summarize(er + other)
        other = self.write_group('adaptive', lambda r, _: r.pop('total_flops'))
        with self.assertRaisesRegex(ValueError, 'total_flops'):
            summarize(er + other)


if __name__ == '__main__':
    unittest.main()
