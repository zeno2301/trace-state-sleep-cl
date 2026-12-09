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
# Independent additional benchmark protocol: CIFAR-100 fine classes are
# nested in 10 coarse superclasses (classes 10*i .. 10*i+9); one task per
# superclass = 10 tasks x 10 classes (fewer, larger tasks, different
# difficulty and forgetting profile than the 20x5 protocol).
CIFAR100_COARSE_TASK_CLASSES = [list(range(10 * i, 10 * i + 10)) for i in range(10)]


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


def _group_imagefolder_by_pixels(tasks):
    """Decode every training image once and group byte-identical RGB pixels.

    Returns (groups: digest -> [(task_index, local_index, label)], totals per
    label). Does not detect near duplicates.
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
    return groups, totals


def _split_imagefolder_by_pixels(tasks, fraction, seed):
    """Keep byte-identical decoded RGB images together, including across classes.

    This does not detect near duplicates. Greedy per-class quotas can differ
    slightly from the requested fraction when duplicate groups cross classes.
    """
    groups, totals = _group_imagefolder_by_pixels(tasks)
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


def _split_imagefolder_by_pixels_three_way(tasks, fraction, controller_fraction, seed):
    """train / eval-validation / controller-validation with one decode pass.

    Identical decoded RGB images stay together in whichever set the group
    falls into. Per-class quotas: eval first (fraction of total), then
    controller (controller_fraction of the remainder).
    """
    groups, totals = _group_imagefolder_by_pixels(tasks)
    q_eval, q_ctrl = {}, {}
    for label, total in totals.items():
        if total < 3:
            raise ValueError("each class needs at least three examples")
        e = max(1, min(total - 2, int(round(total * fraction))))
        c = max(1, min(total - e - 1, int(round((total - e) * controller_fraction))))
        q_eval[label], q_ctrl[label] = e, c
    taken_eval, taken_ctrl = collections.Counter(), collections.Counter()
    train, val, ctrl = [[] for _ in tasks], [[] for _ in tasks], [[] for _ in tasks]
    keys = sorted(groups)
    rng = np.random.default_rng(seed)
    for position in rng.permutation(len(keys)):
        members = groups[keys[int(position)]]
        per_label = collections.Counter(m[2] for m in members)
        fits_eval = all(taken_eval[label] + n <= q_eval[label]
                        for label, n in per_label.items())
        fits_ctrl = all(taken_ctrl[label] + n <= q_ctrl[label]
                        for label, n in per_label.items())
        if fits_eval:
            taken_eval.update(per_label)
            targets = val
        elif fits_ctrl:
            taken_ctrl.update(per_label)
            targets = ctrl
        else:
            targets = train
        for task_index, local_index, _ in members:
            targets[task_index].append(local_index)
    if any(taken_eval[label] == 0 for label in totals):
        raise ValueError("grouping leaves a class without eval validation data")
    if any(taken_ctrl[label] == 0 for label in totals):
        raise ValueError("grouping leaves a class without controller validation data")
    return train, val, ctrl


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


def split_train_validation_controller(train_tasks, fraction, controller_fraction, seed):
    """Stratified carve-out(s) of the official training data.

    Produces (train_tasks, eval_val_tasks, controller_val_tasks, manifest).
    - `fraction`        : share of each task's training data reserved for
                          reported (eval) validation accuracy.
    - `controller_fraction`: share reserved for the MEMORY CONTROLLER's
                          private validation set (utility estimation,
                          rollback checks). Disjoint from the eval set and
                          from training data; derived only from training
                          examples, so no test data ever reaches the
                          controller.
    At most one fraction may be zero (never both). When controller_fraction
    is zero the result is identical to split_train_validation (same seed
    semantics and manifest digests), keeping old runs comparable.
    """
    if not (0 <= fraction < 1 and 0 <= controller_fraction < 1):
        raise ValueError("split fractions must lie in [0, 1)")
    if fraction == 0.0 and controller_fraction == 0.0:
        raise ValueError("at least one fraction must be positive")
    if controller_fraction == 0.0:
        train, val, manifest = split_train_validation(train_tasks, fraction, seed)
        return train, val, None, manifest
    if fraction == 0.0:
        # controller-only carve-out: split train/ctrl at `controller_fraction`
        # with the SAME stratified seed semantics as the two-way split
        train, ctrl, manifest = split_train_validation(train_tasks, controller_fraction, seed)
        for m in manifest:
            m["split_method"] = m["split_method"] + "+controller-only"
            m["note"] = ("the 'validation' entries hold the controller set; "
                         "eval validation was not carved out")
        return train, None, ctrl, manifest

    grouped = bool(train_tasks and isinstance(train_tasks[0], Subset)
                   and isinstance(train_tasks[0].dataset, datasets.ImageFolder))
    train, val, ctrl, manifest = [], [], [], []
    grouped_indices = None
    if grouped:
        grouped_indices = _split_imagefolder_by_pixels_three_way(
            train_tasks, fraction, controller_fraction, seed)
    for task_number, task in enumerate(train_tasks):
        if grouped:
            tr_indices = grouped_indices[0][task_number]
            val_indices = grouped_indices[1][task_number]
            ctrl_indices = grouped_indices[2][task_number]
        else:
            targets = _task_targets(task)
            tr_indices, val_indices, ctrl_indices = [], [], []
            for label in np.unique(targets):
                indices = np.flatnonzero(targets == label)
                if len(indices) < 3:
                    raise ValueError(f"class {label} needs at least three training examples")
                rng = np.random.default_rng(seed)
                order = rng.permutation(indices)
                n_eval = max(1, min(len(indices) - 2, int(round(len(indices) * fraction))))
                n_ctrl = max(1, min(len(indices) - n_eval - 1,
                                    int(round((len(indices) - n_eval) * controller_fraction))))
                val_indices.extend(order[:n_eval].tolist())
                ctrl_indices.extend(order[n_eval:n_eval + n_ctrl].tolist())
                tr_indices.extend(order[n_eval + n_ctrl:].tolist())
        tr_indices.sort()
        val_indices.sort()
        ctrl_indices.sort()
        train.append(Subset(task, tr_indices))
        val.append(Subset(task, val_indices))
        ctrl.append(Subset(task, ctrl_indices))
        def digest(indices):
            return hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()
        manifest.append(dict(
            train_count=len(tr_indices),
            validation_count=len(val_indices),
            controller_val_count=len(ctrl_indices),
            split_method="group-decoded-rgb-sha256+3way" if grouped else "stratified-by-class+3way",
            train_local_indices_sha256=digest(tr_indices),
            validation_local_indices_sha256=digest(val_indices),
            controller_val_local_indices_sha256=digest(ctrl_indices)))
    return train, val, ctrl, manifest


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
    if cifar100_png_root is not None and name not in ("split_cifar100", "split_cifar100_coarse"):
        raise ValueError("CIFAR-100 PNG export can only be used with split_cifar100(_coarse)")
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

    if name in ("split_cifar10", "split_cifar100", "split_cifar100_coarse"):
        if name == "split_cifar10":
            key, groups = "cifar10", CIFAR10_TASK_CLASSES
        elif name == "split_cifar100":
            key, groups = "cifar100", CIFAR100_TASK_CLASSES
        else:
            key, groups = "cifar100", CIFAR100_COARSE_TASK_CLASSES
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
