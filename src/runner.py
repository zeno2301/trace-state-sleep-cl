"""Experiment runner: wake -> sleep -> evaluate loop with JSON logging."""
from __future__ import annotations

import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import get_tasks
from .instrumentation import FlopCounter, Timer, cuda_peak_mb, peak_rss_mb
from .methods import make_method
from .metrics import summarize
from .models import build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # reproducibility: single-threaded deterministic reductions (multi-threaded
    # BLAS reduction order otherwise causes run-to-run drift that amplifies
    # over sequential tasks into huge seed variance)
    torch.set_num_threads(1)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except TypeError:
        torch.use_deterministic_algorithms(True)


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for batch in loader:
        x, y = batch[0].to(device), batch[1].to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)


def run_experiment(cfg) -> dict:
    set_seed(cfg.seed)
    device = "cpu" if getattr(cfg, "cpu", False) or not torch.cuda.is_available() else "cuda"

    tr_tasks, te_tasks, info = get_tasks(cfg.dataset, cfg.seed)
    T = len(tr_tasks)
    model = build_model(info, cfg.hidden).to(device)
    method = make_method(cfg, model, device)
    counter = FlopCounter(model)

    te_loaders = [
        DataLoader(d, batch_size=512, shuffle=False, num_workers=0) for d in te_tasks
    ]
    A = np.zeros((T, T))
    phases = []

    for t in range(T):
        tr_loader = DataLoader(
            tr_tasks[t], batch_size=cfg.batch_size, shuffle=True, num_workers=0
        )
        method.before_task(t, tr_loader)

        with counter, Timer() as tw:
            method.wake(tr_loader)
        wake_stats = dict(flops=counter.flops, wall_s=tw.wall_s)

        sleep_stats = None
        if method.has_sleep:
            with counter, Timer() as ts:
                method.sleep()
            sleep_stats = dict(flops=counter.flops, wall_s=ts.wall_s)

        accs = [evaluate(model, te_loaders[j], device) for j in range(t + 1)]
        A[t, : t + 1] = accs
        phases.append(dict(task=t, wake=wake_stats, sleep=sleep_stats))

        acc_str = " ".join(f"a{j}={a:.3f}" for j, a in enumerate(accs))
        sleep_f = f" sleep_flops={sleep_stats['flops']:.2e}" if sleep_stats else ""
        print(
            f"[{cfg.method}|{cfg.dataset}|seed{cfg.seed}] task {t}: "
            f"{acc_str} avg={np.mean(accs):.3f}{sleep_f}",
            flush=True,
        )

    metrics = summarize(A)
    result = dict(
        cfg={k: v for k, v in vars(cfg).items()},
        acc_matrix=[[round(v, 4) for v in row] for row in A.tolist()],
        metrics=metrics,
        phases=phases,
        buffer_bytes=method.buffer_bytes(),
        model_params=sum(p.numel() for p in model.parameters()),
        total_flops=sum(
            p["wake"]["flops"] + (p["sleep"]["flops"] if p["sleep"] else 0)
            for p in phases
        ),
        peak_rss_mb=peak_rss_mb(),
        peak_cuda_mb=cuda_peak_mb(),
        device=device,
        method_extras=method.extras(),
    )

    os.makedirs(cfg.out_dir, exist_ok=True)
    tag = f"_{cfg.tag}" if getattr(cfg, "tag", "") else ""
    path = os.path.join(
        cfg.out_dir, f"{cfg.method}_{cfg.dataset}_seed{cfg.seed}{tag}.json"
    )
    with open(path, "w") as f:
        json.dump(result, f, indent=2)

    print(
        f"-> {path} | ACC={metrics['acc']:.4f} BWT={metrics['bwt']:.4f} "
        f"F={metrics['forgetting']:.4f} buffer={result['buffer_bytes'] / 1e6:.3f} MB "
        f"total_flops={result['total_flops']:.3e}",
        flush=True,
    )
    return result
