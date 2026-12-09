"""Three-way training split: train / eval-val / controller-val.

The controller-val set is what GGC's generalization gate sees; it must be
disjoint from both training and the reported eval set, stratified by class,
deterministic, and — when controller_fraction is zero — must reproduce the
legacy two-way split exactly.
"""
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import Dataset, Subset

from src.data import (split_train_validation,
                      split_train_validation_controller)


class FakeTask(Dataset):
    """Flat (x, y) dataset with `per_class` examples for classes 0..n_classes-1."""

    def __init__(self, n_classes=10, per_class=60):
        self.n_classes = n_classes
        self.per_class = per_class
        self.x = torch.randn(n_classes * per_class, 16)
        self.y = torch.arange(n_classes).repeat_interleave(per_class)

    @property
    def targets(self):
        return self.y.numpy()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def _indices(task):
    return np.sort(np.asarray(task.indices, dtype=np.int64))


class SplitTrainValidationControllerTest(unittest.TestCase):
    def setUp(self):
        self.base = FakeTask(n_classes=10, per_class=60)
        self.tasks = [
            Subset(self.base, list(range(0, 300))),    # classes 0-4
            Subset(self.base, list(range(300, 600))),  # classes 5-9
        ]

    def test_three_way_disjoint_and_covering(self):
        tr, val, ctrl, manifest = split_train_validation_controller(
            self.tasks, 0.2, 0.1, seed=2026)
        for t in range(2):
            tr_i, va_i, ct_i = map(_indices, (tr[t], val[t], ctrl[t]))
            union = np.unique(np.concatenate([tr_i, va_i, ct_i]))
            self.assertTrue((union == np.arange(self.tasks[t].indices.__len__())).all(),
                            "the three sets must cover the task without gaps")
            self.assertTrue(len(np.intersect1d(tr_i, va_i)) == 0)
            self.assertTrue(len(np.intersect1d(tr_i, ct_i)) == 0)
            self.assertTrue(len(np.intersect1d(va_i, ct_i)) == 0)

    def test_three_way_stratified(self):
        tr, val, ctrl, manifest = split_train_validation_controller(
            self.tasks, 0.2, 0.1, seed=2026)
        for t in range(2):
            for split in (tr[t], val[t], ctrl[t]):
                labels = np.asarray([self.base.y[i].item()
                                     for i in split.indices])
                # every class present in every split
                self.assertEqual(len(np.unique(labels)), 5)

    def test_two_way_compatibility(self):
        """controller_fraction=0 must reproduce split_train_validation."""
        tr1, val1, m1 = split_train_validation(self.tasks, 0.2, seed=2026)
        tr2, val2, ctrl2, m2 = split_train_validation_controller(
            self.tasks, 0.2, 0.0, seed=2026)
        self.assertIsNone(ctrl2)
        for t in range(2):
            self.assertEqual(_indices(tr1[t]).tolist(), _indices(tr2[t]).tolist())
            self.assertEqual(_indices(val1[t]).tolist(), _indices(val2[t]).tolist())
        self.assertEqual(m1, m2)

    def test_controller_only_carve_out(self):
        tr, val, ctrl, manifest = split_train_validation_controller(
            self.tasks, 0.0, 0.1, seed=2026)
        self.assertIsNone(val)
        for t in range(2):
            tr_i, ct_i = _indices(tr[t]), _indices(ctrl[t])
            self.assertEqual(len(np.intersect1d(tr_i, ct_i)), 0)
            union = np.unique(np.concatenate([tr_i, ct_i]))
            self.assertEqual(len(union), self.tasks[t].indices.__len__())

    def test_deterministic(self):
        a = split_train_validation_controller(self.tasks, 0.2, 0.1, seed=7)
        b = split_train_validation_controller(self.tasks, 0.2, 0.1, seed=7)
        self.assertEqual(a[3], b[3])
        c = split_train_validation_controller(self.tasks, 0.2, 0.1, seed=8)
        self.assertNotEqual(a[3], c[3])

    def test_requires_at_least_three_per_class(self):
        small = FakeTask(n_classes=2, per_class=2)
        tasks = [Subset(small, list(range(4)))]
        with self.assertRaises(ValueError):
            split_train_validation_controller(tasks, 0.2, 0.2, seed=0)

    def test_invalid_fractions(self):
        with self.assertRaises(ValueError):
            split_train_validation_controller(self.tasks, 0.0, 0.0, seed=0)
        with self.assertRaises(ValueError):
            split_train_validation_controller(self.tasks, 1.0, 0.0, seed=0)
        with self.assertRaises(ValueError):
            split_train_validation_controller(self.tasks, 0.0, 1.5, seed=0)


if __name__ == "__main__":
    unittest.main()
