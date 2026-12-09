"""Task splits for continual learning benchmarks.

Supported datasets:
  - split_mnist      : 5 tasks x 2 classes   (Task-IL / Class-IL ready)
  - permuted_mnist   : 10 tasks, full MNIST with fixed pixel permutation (Domain-IL)
  - split_cifar10    : 5 tasks x 2 classes
  - split_cifar100   : 20 tasks x 5 classes  (main benchmark for H1)
"""
from __future__ import annotations

import collections
import hashlib
import os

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


def _task_targets(ds):
    """Return labels in the local index space of a task, including wrappers."""
    if isinstance(ds, Subset):
        return _task_targets(ds.dataset)[np.asarray(ds.indices, dtype=np.int64)]
    if isinstance(ds, PermutedMNIST):
        return _task_targets(ds.base)
    return _targets(ds)


def _split_imagefolder_by_pixels(tasks, fraction, seed):
    """Keep byte-identical decoded RGB images together, including across classes.

    This does not detect near duplicates. Greedy per-class quotas can differ
    slightly from the requested fraction when duplicate groups cross classes.
    """
    base = tasks[0].dataset
    groups = collections.defaultdict(list)
    totals = collections.Counter()
    for task_index, task in enumerate(tasks):
        if not isinstance(task, Subset) or task.dataset is not base:
            raise ValueError("image tasks must share one ImageFolder")
        for local_index, base_index in enumerate(task.indices):
            path, label = base.samples[base_index]
            with base.loader(path) as image:
                pixels = image.convert("RGB").tobytes()
            digest = hashlib.sha256(pixels).digest()
            groups[digest].append((task_index, local_index, label))
            totals[label] += 1
    quotas = {label: max(1, min(total - 1, int(round(total * fraction))))
              for label, total in totals.items() if total >= 2}
    if len(quotas) != len(totals):
        raise ValueError("each class needs at least two examples")
    selected = collections.Counter()
    train, val = [[] for _ in tasks], [[] for _ in tasks]
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    for position in rng.permutation(len(keys)):
        members = groups[keys[int(position)]]
        per_label = collections.Counter(m[2] for m in members)
        use_val = all(selected[label] + n <= quotas[label] for label, n in per_label.items())
        if use_val:
            selected.update(per_label)
        for task_index, local_index, _ in members:
            (val if use_val else train)[task_index].append(local_index)
    if any(selected[label] == 0 for label in totals):
        raise ValueError("duplicate grouping leaves a class without validation data")
    return train, val


def split_train_validation(tasks, fraction: float, seed: int):
    """Stratify each task's official training data without accessing test data.

    Hashes refer to local indices in the original task, before this split. For
    permuted MNIST the same class/index split is reused across permutations.
    """
    if not 0 < fraction < 1:
        raise ValueError("validation fraction must be strictly between 0 and 1")
    train, val, manifest = [], [], []
    grouped = bool(tasks and isinstance(tasks[0], Subset) and
                   isinstance(tasks[0].dataset, datasets.ImageFolder))
    grouped_indices = _split_imagefolder_by_pixels(tasks, fraction, seed) if grouped else None
    for task_number, task in enumerate(tasks):
        if grouped:
            tr_indices = grouped_indices[0][task_number]
            val_indices = grouped_indices[1][task_number]
        else:
            targets = _task_targets(task)
            rng = np.random.default_rng(seed)
            tr_indices, val_indices = [], []
            for label in np.unique(targets):
                indices = np.flatnonzero(targets == label)
                if len(indices) < 2:
                    raise ValueError(f"class {label} needs at least two training examples")
                indices = rng.permutation(indices)
                count = max(1, min(len(indices) - 1, int(round(len(indices) * fraction))))
                val_indices.extend(indices[:count].tolist())
                tr_indices.extend(indices[count:].tolist())
        tr_indices.sort()
        val_indices.sort()
        train.append(Subset(task, tr_indices))
        val.append(Subset(task, val_indices))
        def digest(indices):
            return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
        manifest.append(dict(train_count=len(tr_indices), validation_count=len(val_indices),
                             split_method="group-decoded-rgb-sha256" if grouped else "stratified-by-class",
                             train_local_indices_sha256=digest(tr_indices),
                             validation_local_indices_sha256=digest(val_indices)))
    return train, val, manifest


def select_tasks(train_tasks, test_tasks, info, indices):
    """Select an ordered task sequence without mixing train and test examples."""
    if indices is None:
        return train_tasks, test_tasks, info
    if not indices or any(not isinstance(i, int) or i < 0 or i >= len(train_tasks) for i in indices):
        raise ValueError("task indices must be nonempty and within the original sequence")
    if len(set(indices)) != len(indices) or len(train_tasks) != len(test_tasks):
        raise ValueError("task indices must be unique and train/test task counts must match")
    selected_info = dict(info, n_tasks=len(indices), original_task_indices=list(indices))
    return ([train_tasks[i] for i in indices], [test_tasks[i] for i in indices], selected_info)


def get_tasks(name: str, seed: int = 0, cifar100_png_root: str | None = None):
    """Returns (train_tasks, test_tasks, info). Every task dataset yields (x, y)."""
    if cifar100_png_root is not None and name != "split_cifar100":
        raise ValueError("CIFAR-100 PNG export can only be used with split_cifar100")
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
        if cifar100_png_root is not None:
            tf = T.Compose([T.ToTensor(), T.Normalize((0.5071, 0.4867, 0.4408),
                                                       (0.2675, 0.2565, 0.2761))])
            train = datasets.ImageFolder(os.path.join(cifar100_png_root, "train"), transform=tf)
            test = datasets.ImageFolder(os.path.join(cifar100_png_root, "test"), transform=tf)
            if len(train.classes) != 100 or train.classes != test.classes:
                raise ValueError("CIFAR-100 PNG export must contain matching 100-class train/test directories")
            if any(train.targets.count(i) != 500 or test.targets.count(i) != 100 for i in range(100)):
                raise ValueError("CIFAR-100 PNG export must contain 500 train and 100 test images per class")
            info["data_source"] = "third-party-cifar100-png-export"
            info["class_names"] = train.classes
        else:
            train, test = _cifar(key, True), _cifar(key, False)
            info["data_source"] = "torchvision-official"
        return (_split_by_classes(train, groups), _split_by_classes(test, groups), info)

    raise ValueError(f"unknown dataset: {name}")
