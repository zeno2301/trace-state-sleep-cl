import collections
import hashlib
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from verify_cifar100_export import reference_multisets, require_matching_multisets


class ReferenceVerificationTests(unittest.TestCase):
    def test_rejects_bad_checksum_before_deserialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train'
            path.write_bytes(b'untrusted')
            with patch('verify_cifar100_export.pickle.loads') as load:
                with self.assertRaisesRegex(ValueError, 'expected MD5'):
                    reference_multisets(path, '0' * 32, 1)
                load.assert_not_called()

    def test_pixel_multiset_and_label_validation(self):
        data = np.arange(3072, dtype=np.uint8).reshape(1, 3072)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'train'
            raw = pickle.dumps({'data': data, 'fine_labels': [4]})
            path.write_bytes(raw)
            counters = reference_multisets(path, hashlib.md5(raw).hexdigest(), 1)
            pixels = data.reshape(1, 3, 32, 32).transpose(0, 2, 3, 1)[0]
            self.assertEqual(counters[4][hashlib.sha256(pixels.tobytes()).digest()], 1)
            bad = pickle.dumps({'data': data, 'fine_labels': [100]})
            path.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, 'invalid fine labels'):
                reference_multisets(path, hashlib.md5(bad).hexdigest(), 1)

    def test_rejects_train_mismatch_even_if_test_matches(self):
        ref = [collections.Counter({b'a': 1}), collections.Counter({b'b': 2})]
        require_matching_multisets(ref, list(ref), ['a', 'b'], 'test')
        with self.assertRaisesRegex(ValueError, 'train pixels or labels differ'):
            require_matching_multisets(ref, [ref[0], collections.Counter({b'b': 1})], ['a', 'b'], 'train')


if __name__ == '__main__':
    unittest.main()
