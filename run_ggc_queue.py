#!/usr/bin/env python3
"""GGC v2.0 experiment queue driver.

Runs the pre-registered series (GGC_V2_RESEARCH_PLAN_RU.md) as independent
train.py invocations, idempotent (existing JSON -> skip) and claim-based so
two workers can share one queue without duplicating runs.

Usage:
    python run_ggc_queue.py --worker 0 [--only pilot main_mnist]
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(ROOT, ".venv", "bin", "python")
OUT_ROOT = os.path.join(ROOT, "results", "review_ggc")
CIFAR_ROOT = "data/cifar100-images"
CIFAR_MANIFEST = "docs/cifar100_export_verification.json"

# (tag, dataset, method, extra_args, seeds, task_indices)
SERIES = {
    # fast pilot: full method set on Split-MNIST, 3 seeds
    "pilot": [
        ("", "split_mnist", "adaptive", [], [0, 1, 2], None),
        ("", "split_mnist", "ggc", [], [0, 1, 2], None),
        ("", "split_mnist", "uniform_sleep", [], [0, 1, 2], None),
        ("", "split_mnist", "bts", [], [0, 1, 2], None),
    ],
    # A+B main on Split-MNIST (seeds 3-9; 0-2 come from the pilot)
    "main_mnist": [
        (tag, "split_mnist", m, args, [3, 4, 5, 6, 7, 8, 9], None)
        for (tag, ds, m, args, _, ti) in [
            ("", "split_mnist", "adaptive", [], [], None),
            ("", "split_mnist", "ggc", [], [], None),
            ("", "split_mnist", "uniform_sleep", [], [], None),
            ("", "split_mnist", "bts", [], [], None),
        ]
    ],
    # A+B main on Permuted-MNIST (10 tasks)
    "main_permuted": [
        ("", "permuted_mnist", m, args, list(range(10)), None)
        for m, args in [("adaptive", []), ("ggc", []),
                        ("uniform_sleep", []), ("bts", [])]
    ],
    # A+B main on Split-CIFAR-100 (4 tasks 0-3, previous-protocol subset)
    "main_cifar4": [
        ("", "split_cifar100", m,
         ["--cifar100-png-root", CIFAR_ROOT, "--cifar100-png-manifest", CIFAR_MANIFEST,
          "--task-indices", "0", "1", "2", "3"],
         list(range(10)), None)
        for m in ["adaptive", "ggc", "uniform_sleep", "bts"]
    ],
    # D: independent additional benchmark (10 tasks x 10 coarse classes)
    "main_cifar_coarse": [
        ("", "split_cifar100_coarse", m,
         ["--cifar100-png-root", CIFAR_ROOT, "--cifar100-png-manifest", CIFAR_MANIFEST],
         list(range(10)), None)
        for m in ["adaptive", "ggc", "uniform_sleep", "bts"]
    ],
    # C: ablations on Split-MNIST
    "ablation_mnist": [
        (tag, "split_mnist", "ggc", args, list(range(10)), None)
        for tag, args in [
            ("ab_cosine", ["--gue-mode", "cosine"]),
            ("ab_nolam", ["--ggc-lambda-old", "0"]),
            ("ab_nogate", ["--ggc-use-utility", "0"]),
            ("ab_nocompress", ["--ggc-evict-max", "0"]),
            ("ab_norollback", ["--ggc-rollback-tau", "-1"]),
            ("ab_nodiag", ["--ggc-weight-novelty", "0", "--ggc-weight-coverage", "0",
                           "--ggc-weight-uncertainty", "0"]),
        ]
    ],
    # C: ablations on Split-CIFAR-100 (5 seeds, documented reduction)
    "ablation_cifar4": [
        (tag, "split_cifar100", "ggc",
         ["--cifar100-png-root", CIFAR_ROOT, "--cifar100-png-manifest", CIFAR_MANIFEST,
          "--task-indices", "0", "1", "2", "3"] + args,
         [0, 1, 2, 3, 4], None)
        for tag, args in [
            ("ab_cosine", ["--gue-mode", "cosine"]),
            ("ab_nolam", ["--ggc-lambda-old", "0"]),
            ("ab_nogate", ["--ggc-use-utility", "0"]),
            ("ab_nocompress", ["--ggc-evict-max", "0"]),
            ("ab_norollback", ["--ggc-rollback-tau", "-1"]),
            ("ab_nodiag", ["--ggc-weight-novelty", "0", "--ggc-weight-coverage", "0",
                           "--ggc-weight-uncertainty", "0"]),
        ]
    ],
    # F: equal-total-FLOPs control (GGC sleep budget reduced by the GUE share)
    "eqflops_mnist": [
        ("eq", "split_mnist", "adaptive", [], list(range(5)), None),
        ("eq", "split_mnist", "ggc", ["--sleep-steps", "320"], list(range(5)), None),
    ],
    # E: prospective transfer — longer sequences, no re-tuning of the gate
    "prospective_cifar4": [
        ("pros_s1s2", "split_cifar100", m,
         ["--cifar100-png-root", CIFAR_ROOT, "--cifar100-png-manifest", CIFAR_MANIFEST,
          "--task-indices", "0", "1", "2", "3", "4", "5", "6", "7"],
         [0, 1, 2], None)
        for m in ["adaptive", "ggc"]
    ],
    "prospective_cifar4_alt": [
        ("pros_alt", "split_cifar100", m,
         ["--cifar100-png-root", CIFAR_ROOT, "--cifar100-png-manifest", CIFAR_MANIFEST,
          "--task-indices", "8", "9", "10", "11", "12", "13", "14", "15"],
         [0, 1, 2], None)
        for m in ["adaptive", "ggc"]
    ],
    "prospective_coarse": [
        ("pros_s1s2", "split_cifar100_coarse", m,
         ["--cifar100-png-root", CIFAR_ROOT, "--cifar100-png-manifest", CIFAR_MANIFEST,
          "--task-indices", "0", "1", "2", "3", "4", "5", "6", "7"],
         [0, 1, 2], None)
        for m in ["adaptive", "ggc"]
    ],
}

# shared flags for every v2.0 main-series run (pre-registered protocol)
BASE_FLAGS = [
    "--epochs", "2", "--batch-size", "100", "--hidden", "256",
    "--buffer-size", "500", "--sleep-steps", "400", "--sleep-lr", "0.005",
    "--sleep-batch", "128", "--sleep-mode", "full",
    "--validation-fraction", "0.1", "--controller-val-fraction", "0.1",
    "--eval-split", "validation", "--split-seed", "2026",
]
DATASET_FLAGS = {
    "split_mnist": ["--lr", "0.01"],
    "permuted_mnist": ["--lr", "0.003"],
    "split_cifar100": ["--lr", "0.01", "--batch-size", "128", "--wake-replay",
                       "--wake-replay-batch", "50"],
    "split_cifar100_coarse": ["--lr", "0.01", "--batch-size", "128", "--wake-replay",
                              "--wake-replay-batch", "50"],
}


def job_name(series: str, tag: str, dataset: str, method: str, seed: int) -> str:
    t = f"_{tag}" if tag else ""
    return f"{method}_{dataset}_seed{seed}{t}"


def out_path(series: str, name: str) -> str:
    return os.path.join(OUT_ROOT, series, name + ".json")


def expand(jobs, only=None):
    for series, entries in SERIES.items():
        if only and series not in only:
            continue
        for tag, dataset, method, extra, seeds, _ti in entries:
            for seed in seeds:
                yield series, tag, dataset, method, extra, seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--timeout", type=int, default=3600)
    args = ap.parse_args()

    os.makedirs(OUT_ROOT, exist_ok=True)
    claims_dir = os.path.join(OUT_ROOT, ".claims")
    os.makedirs(claims_dir, exist_ok=True)

    t0 = time.time()
    done = skipped = failed = 0
    for series, tag, dataset, method, extra, seed in expand(SERIES, args.only):
        name = job_name(series, tag, dataset, method, seed)
        path = out_path(series, name)
        if os.path.exists(path):
            skipped += 1
            continue
        claim = os.path.join(claims_dir, f"{series}__{name}.claim")
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
        except FileExistsError:
            skipped += 1  # another worker owns it
            continue
        try:
            cmd = [PY, "train.py", "--method", method, "--dataset", dataset,
                   "--seed", str(seed), "--out-dir", os.path.join(OUT_ROOT, series)]
            cmd += BASE_FLAGS
            # dataset-specific overrides come AFTER the base flags
            cmd += DATASET_FLAGS[dataset]
            cmd += extra
            t1 = time.time()
            r = subprocess.run(cmd, cwd=ROOT,
                               env={**os.environ, "OMP_NUM_THREADS": "1",
                                    "MKL_NUM_THREADS": "1"},
                               capture_output=True, text=True, timeout=args.timeout)
            dt = time.time() - t1
            ok = r.returncode == 0 and os.path.exists(path)
            if ok:
                done += 1
                print(f"[w{args.worker}] OK  {series}/{name} {dt:.0f}s", flush=True)
            else:
                failed += 1
                tail = (r.stdout or "")[-500:] + (r.stderr or "")[-500:]
                print(f"[w{args.worker}] FAIL {series}/{name} rc={r.returncode}\n{tail}",
                      flush=True)
        except subprocess.TimeoutExpired:
            failed += 1
            print(f"[w{args.worker}] TIMEOUT {series}/{name}", flush=True)
        finally:
            try:
                os.remove(claim)
            except OSError:
                pass
    print(f"[w{args.worker}] queue finished in {time.time() - t0:.0f}s: "
          f"done={done} skipped={skipped} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
