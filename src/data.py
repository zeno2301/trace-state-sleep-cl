"""Task splits for continual learning benchmarks.

Supported datasets:
  - split_mnist      : 5 tasks x 2 classes   (Task-IL / Class-IL ready)
  - permuted_mnist   : 10 tasks, full MNIST with fixed pixel permutation (Domain-IL)
  - split_cifar10    : 5 tasks x 2 classes
  - split_cifar100   : 20 tasks x 5 classes  (main benchmark for H1)
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets
import torchvision.transforms as T

ROOT = "data"

MNIST_TASK_CLASSES = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
CIFAR10_TASK_CLASSES = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
CIFAR100_TASK_CLASSES = [list(range(5 * i, 5 * i + 5)) for i in range(20)]


def _flat_mnist(train: bool):
    tf = T.Compose([T.ToTensor(), T.Lambda(lambda x: x.reshape(-1))])
    return datasets.MNIST(ROOT, train=train, download=True, transform=tf)


def _cifar(name: str, train: bool):
    if name == "cifar100":
        mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
        cls = datasets.CIFAR100
    else:
        mean, std = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
        cls = datasets.CIFAR10
    tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    return cls(ROOT, train=train, download=True, transform=tf)


def _targets(ds) -> np.ndarray:
    t = ds.targets
    return t.numpy() if torch.is_tensor(t) else np.asarray(t)


def _split_by_classes(ds, groups):
    tg = _targets(ds)
    return [Subset(ds, np.where(np.isin(tg, g))[0].tolist()) for g in groups]


class PermutedMNIST(Dataset):
    """Domain-IL: every task is full MNIST seen through a fixed pixel permutation."""

    def __init__(self, base, perm):
        self.base = base
        self.perm = torch.as_tensor(perm)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, i):
        x, y = self.base[i]
        return x[self.perm], y


def get_tasks(name: str, seed: int = 0):
    """Returns (train_tasks, test_tasks, info). Every task dataset yields (x, y)."""
    if name == "split_mnist":
        info = dict(kind="flat", in_dim=784, n_classes=10, n_tasks=5)
        return (
            _split_by_classes(_flat_mnist(True), MNIST_TASK_CLASSES),
            _split_by_classes(_flat_mnist(False), MNIST_TASK_CLASSES),
            info,
        )

    if name == "permuted_mnist":
        info = dict(kind="flat", in_dim=784, n_classes=10, n_tasks=10)
        rng = np.random.default_rng(seed)
        tr, te = _flat_mnist(True), _flat_mnist(False)
        perms = [rng.permutation(784) for _ in range(10)]
        return (
            [PermutedMNIST(tr, p) for p in perms],
            [PermutedMNIST(te, p) for p in perms],
            info,
        )

    if name in ("split_cifar10", "split_cifar100"):
        key = "cifar10" if name == "split_cifar10" else "cifar100"
        groups = CIFAR10_TASK_CLASSES if key == "cifar10" else CIFAR100_TASK_CLASSES
        info = dict(
            kind="image",
            in_dim=3 * 32 * 32,
            n_classes=10 if key == "cifar10" else 100,
            n_tasks=len(groups),
        )
        return (
            _split_by_classes(_cifar(key, True), groups),
            _split_by_classes(_cifar(key, False), groups),
            info,
        )

    raise ValueError(f"unknown dataset: {name}")
