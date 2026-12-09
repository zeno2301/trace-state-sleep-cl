import copy
import json
import tempfile
import unittest
from pathlib import Path
from verify_cifar_run_provenance import verify


class CifarProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.run = {'cfg': {'dataset': 'split_cifar100', 'eval_split': 'validation'},
                    'metrics': {'acc': 0.5}, 'evaluation_split': 'validation',
                    'task_definition': {'data_source': 'third-party-cifar100-png-export',
                                        'data_manifest_sha256': 'a' * 64, 'n_tasks': 1},
                    'split_manifest': [{'split_method': 'group-decoded-rgb-sha256',
                                        'train_count': 2, 'validation_count': 1,
                                        'train_local_indices_sha256': 'b' * 64,
                                        'validation_local_indices_sha256': 'c' * 64}],
                    'environment': {'source_sha256': {'train.py': 'd' * 64}}}

    def write(self, name, run):
        path = self.root / name
        path.write_text(json.dumps(run), encoding='utf-8')
        return path

    def test_agree(self):
        paths = [self.write('a.json', self.run), self.write('b.json', copy.deepcopy(self.run))]
        self.assertEqual(verify(paths)['n_runs'], 2)

    def test_split_mismatch_rejected(self):
        other = copy.deepcopy(self.run)
        other['split_manifest'][0]['validation_local_indices_sha256'] = 'e' * 64
        with self.assertRaisesRegex(ValueError, 'split_manifest differs'):
            verify([self.write('a.json', self.run), self.write('b.json', other)])

    def test_missing_and_bad_digests_rejected(self):
        other = copy.deepcopy(self.run)
        other['environment']['source_sha256']['train.py'] = 'not-a-sha'
        with self.assertRaisesRegex(ValueError, 'invalid source digest'):
            verify([self.write('a.json', other)])
        del other['task_definition']['data_manifest_sha256']
        with self.assertRaisesRegex(ValueError, 'manifest digest'):
            verify([self.write('b.json', other)])


if __name__ == '__main__':
    unittest.main()
