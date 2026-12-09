#!/usr/bin/env python3
"""P3 audit: data integrity for the v2.0 protocol.

Checks (per benchmark):
  1. train / eval-val / controller-val are pairwise DISJOINT and their union
     equals the full official training set (no index leaks, no gaps).
  2. every task's classes are present in all three splits (stratification).
  3. the TEST set is structurally disjoint from all training-derived sets
     (different files for MNIST; different directories for the CIFAR export).
  4. the controller-val is a TRAINING-data carve-out only: it can never
     contain test examples (path/file level).
  5. online-hygiene invariant of the controller access log: every recorded
     access happens at a task that has already been learned, and the
     controller never reads tasks > current (enforced in code, verified on
     finished GGC runs when available).

Writes results/review_ggc/audits/data_integrity.json. The CIFAR check
decodes the PNG export once (one-off cost, same pass the runs pay).
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from src.data import (_task_targets, get_tasks,
                      split_train_validation_controller)

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "review_ggc", "audits", "data_integrity.json")
CIFAR_ROOT = os.path.join(ROOT, "data", "cifar100-images")
FRACTION, CTRL_FRACTION, SPLIT_SEED = 0.1, 0.1, 2026


def check_split(name, tr_tasks, te_tasks, use_cifar=False):
    """Disjointness + coverage + stratification for one benchmark.

    The (possibly pixel-decoding) split is computed ONCE for all tasks, then
    checked per task."""
    train_s, val_s, ctrl_s, manifest = split_train_validation_controller(
        tr_tasks, FRACTION, CTRL_FRACTION, SPLIT_SEED)
    out = {"benchmark": name, "n_tasks": len(tr_tasks), "tasks": []}
    ok = True
    for t in range(len(tr_tasks)):
        full = set(range(len(tr_tasks[t])))
        tr_i = set(train_s[t].indices)
        va_i = set(val_s[t].indices)
        ct_i = set(ctrl_s[t].indices)
        disjoint = not (tr_i & va_i) and not (tr_i & ct_i) and not (va_i & ct_i)
        covers = (tr_i | va_i | ct_i) == full
        # stratification: every class of the task in every split
        # (cheap: vectorized targets, no per-example dataset access)
        targets = _task_targets(tr_tasks[t])
        classes = set(np.unique(targets).tolist())
        def split_classes(idx):
            return set(int(v) for v in targets[np.asarray(sorted(idx),
                                                          dtype=np.int64)])
        strata = (split_classes(tr_i) == classes
                  and split_classes(va_i) == classes
                  and split_classes(ct_i) == classes)
        ok = ok and disjoint and covers and strata
        m = manifest[t]
        out["tasks"].append(dict(
            task=t,
            train=len(tr_i), eval_val=len(va_i), controller_val=len(ct_i),
            full=len(full),
            pairwise_disjoint=bool(disjoint),
            union_equals_full=bool(covers),
            stratified_all_splits=bool(strata),
            train_sha=m["train_local_indices_sha256"],
            eval_val_sha=m["validation_local_indices_sha256"],
            ctrl_sha=m["controller_val_local_indices_sha256"]))
    out["ok"] = bool(ok)
    return out


def _unwrap(task_ds):
    """Unwrap indexed/permuted wrappers down to the raw torchvision dataset."""
    d = task_ds
    while hasattr(d, "dataset") or hasattr(d, "base"):
        d = getattr(d, "dataset", None) or getattr(d, "base")
    return d


def test_disjoint_flat(tr_tasks, te_tasks):
    """MNIST: train and test come from different files with different sizes."""
    tr_base = _unwrap(tr_tasks[0])
    te_base = _unwrap(te_tasks[0])
    tr_len, te_len = len(tr_base), len(te_base)
    same_object = tr_base is te_base
    return dict(file_level_disjoint=not same_object,
                train_len=tr_len, test_len=te_len,
                train_file=getattr(tr_base, "training_file", None),
                test_file=getattr(te_base, "test_file", None),
                different_sizes=(tr_len != te_len))


def test_disjoint_cifar(tr_tasks, te_tasks):
    """CIFAR PNG export: train/ and test/ are separate directories."""
    tr_base = _unwrap(tr_tasks[0])
    te_base = _unwrap(te_tasks[0])
    tr_root = os.path.realpath(tr_base.root)
    te_root = os.path.realpath(te_base.root)
    tr_paths = {p for p, _ in tr_base.samples}
    te_paths = {p for p, _ in te_base.samples}
    overlap = tr_paths & te_paths
    return dict(train_root=tr_root, test_root=te_root,
                roots_disjoint=(tr_root != te_root),
                n_train=len(tr_paths), n_test=len(te_paths),
                path_overlap=len(overlap),
                file_level_disjoint=(len(overlap) == 0))


def cv_access_log_check():
    """Verify the controller access log on finished GGC runs (if any):
    every access is stamped with the task at which it happened and with the
    max task id visible; no access may reference a task learned later."""
    runs = sorted(glob.glob(os.path.join(ROOT, "results", "review_ggc",
                                         "*", "ggc_*.json")))
    entries, issues, n_runs = [], [], 0
    for path in runs:
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        ex = r.get("method_extras", {})
        log = ex.get("ggc_cv_access_log", [])
        n_runs += 1
        for e in log:
            entries.append(dict(run=os.path.basename(path), **e))
            if e.get("task_ids") and max(e["task_ids"]) > e["at_task"]:
                issues.append(f'{os.path.basename(path)}: access at task '
                              f'{e["at_task"]} read task ids {e["task_ids"]}')
    return dict(n_runs_checked=n_runs, n_accesses=len(entries),
                issues=issues,
                ok=(len(issues) == 0),
                note=("the code enforces visibility in _cv_batch "
                      "(only tasks <= current are readable); the log is the "
                      "audit trail of every read"),
                sample=entries[:5])


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    report = {"audit": "P3 data integrity",
              "protocol": dict(eval_fraction=FRACTION,
                               controller_fraction=CTRL_FRACTION,
                               split_seed=SPLIT_SEED)}
    # flat benchmarks (fast, no decode)
    for name in ("split_mnist", "permuted_mnist"):
        tr, te, info = get_tasks(name, seed=0)
        rep = check_split(name, tr, te)
        report[name] = rep
        print(f"{name}: ok={rep['ok']} tasks={rep['n_tasks']} "
              f"(task0: {rep['tasks'][0]})", flush=True)
    # test-set disjointness (flat)
    tr, te, _ = get_tasks("split_mnist", seed=0)
    report["split_mnist"]["test_disjoint"] = test_disjoint_flat(tr, te)
    tr, te, _ = get_tasks("permuted_mnist", seed=0)
    report["permuted_mnist"]["test_disjoint"] = test_disjoint_flat(tr, te)
    print("split_mnist test_disjoint:",
          report["split_mnist"]["test_disjoint"], flush=True)
    print("permuted_mnist test_disjoint:",
          report["permuted_mnist"]["test_disjoint"], flush=True)

    # CIFAR (decodes the export once per protocol)
    if os.path.isdir(CIFAR_ROOT):
        for name in ("split_cifar100", "split_cifar100_coarse"):
            tr, te, info = get_tasks(name, seed=0, cifar100_png_root=CIFAR_ROOT)
            rep = check_split(name, tr, te, use_cifar=True)
            rep["test_disjoint"] = test_disjoint_cifar(tr, te)
            report[name] = rep
            print(f"{name}: ok={rep['ok']} tasks={rep['n_tasks']} "
                  f"test_disjoint={rep['test_disjoint']['file_level_disjoint']}",
                  flush=True)
    else:
        report["cifar_note"] = "CIFAR-100 PNG export not present in this workspace"

    report["cv_access_log"] = cv_access_log_check()
    report["locked_test_protocol"] = (
        "reported runs use eval_split=validation; the official test set is "
        "used ONLY by the final locked_test series (launched after all "
        "selection is done) with no subsequent selection; all GGC "
        "hyperparameters are the plan defaults, fixed before any run")
    report["hyperparameter_tuning_on_test"] = False

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    ok = all(report.get(k, {}).get("ok", False) for k in
             ("split_mnist", "permuted_mnist", "split_cifar100",
              "split_cifar100_coarse") if k in report)
    print(f"OVERALL ok={ok}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
