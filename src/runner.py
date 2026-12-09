"""Experiment runner: wake -> sleep -> evaluate loop with JSON logging."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import random
import subprocess
import sys

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from .budget import plan_buffer
from .data import get_tasks, select_tasks, split_train_validation_controller
from .instrumentation import FlopCounter, Timer, cuda_peak_mb, peak_rss_mb
from .methods import make_method
from .metrics import summarize
from .models import build_model


def set_seed(seed: int, strict: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # reproducibility: single-threaded deterministic reductions (multi-threaded
    # BLAS reduction order otherwise causes run-to-run drift that amplifies
    # over sequential tasks into huge seed variance)
    torch.set_num_threads(1)
    try:
        torch.use_deterministic_algorithms(True, warn_only=not strict)
    except TypeError:
        torch.use_deterministic_algorithms(True)


def environment_info(device: str) -> dict:
    """Capture execution context without implying cross-platform determinism."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    def git(*args):
        try:
            return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL,
                                           text=True, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            return None
    status = git("status", "--porcelain", "--untracked-files=no")
    import torchvision
    source_paths = ["train.py"] + sorted(
        "src/" + name for name in os.listdir(os.path.join(root, "src")) if name.endswith(".py"))
    source_sha256 = {}
    for path in source_paths:
        with open(os.path.join(root, path), "rb") as f:
            source_sha256[path] = hashlib.sha256(f.read()).hexdigest()
    return dict(python=sys.version, platform=platform.platform(), processor=platform.processor(),
                torch=torch.__version__, torchvision=torchvision.__version__, numpy=np.__version__,
                cuda_runtime=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                device=device, gpu=torch.cuda.get_device_name(0) if device == "cuda" else None,
                torch_threads=torch.get_num_threads(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                deterministic_warn_only=(torch.is_deterministic_algorithms_warn_only_enabled()
                                         if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled") else None),
                git_commit=git("rev-parse", "HEAD"),
                git_tracked_dirty=(bool(status) if status is not None else None),
                source_sha256=source_sha256)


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
    # Capacity planning must not change the caller's reusable config.
    cfg = copy.copy(cfg)
    set_seed(cfg.seed, strict=getattr(cfg, "strict_determinism", False))
    device = "cpu" if getattr(cfg, "cpu", False) or not torch.cuda.is_available() else "cuda"

    png_root = getattr(cfg, "cifar100_png_root", None)
    tr_tasks, te_tasks, info = (get_tasks(cfg.dataset, cfg.seed, cifar100_png_root=png_root)
                                if png_root is not None else get_tasks(cfg.dataset, cfg.seed))
    manifest_path = getattr(cfg, "cifar100_png_manifest", None)
    if manifest_path:
        if not png_root:
            raise ValueError("a CIFAR-100 export manifest requires an image root")
        with open(manifest_path, "rb") as f:
            manifest_raw = f.read()
        manifest = json.loads(manifest_raw)
        if os.path.abspath(manifest["source"]) != os.path.abspath(png_root):
            raise ValueError("manifest source does not match the image root")
        info["data_manifest_sha256"] = hashlib.sha256(manifest_raw).hexdigest()
        info["data_pixel_manifest_sha256"] = manifest["pixel_manifest_sha256"]
        info["data_manifest_note"] = "recorded manifest; export pixels were not revalidated in this run"
    tr_tasks, te_tasks, info = select_tasks(tr_tasks, te_tasks, info,
                                            getattr(cfg, "task_indices", None))
    fraction = getattr(cfg, "validation_fraction", 0.0)
    ctrl_fraction = getattr(cfg, "controller_val_fraction", 0.0)
    eval_split = getattr(cfg, "eval_split", "test")
    if not 0 <= fraction < 1 or eval_split not in ("test", "validation"):
        raise ValueError("invalid validation fraction or evaluation split")
    if not 0 <= ctrl_fraction < 1:
        raise ValueError("controller validation fraction must be in [0, 1)")
    split_manifest = None
    val_tasks = None
    ctrl_tasks = None
    if fraction or ctrl_fraction:
        (tr_tasks, val_tasks, ctrl_tasks, split_manifest) = (
            split_train_validation_controller(
                tr_tasks, fraction, ctrl_fraction,
                getattr(cfg, "split_seed", 2026)))
    if eval_split == "validation":
        if val_tasks is None:
            raise ValueError("validation evaluation requires a positive validation fraction")
        te_tasks = val_tasks
    T = len(tr_tasks)
    model = build_model(info, cfg.hidden).to(device)
    budget_plan = None
    if getattr(cfg, "buffer_budget_bytes", None) is not None:
        budget_plan = plan_buffer(cfg, model, info, device)
        cfg.requested_buffer_size = cfg.buffer_size
        cfg.buffer_size = budget_plan["capacity"]
    method = make_method(cfg, model, device)
    if ctrl_tasks is not None and hasattr(method, "set_controller_val"):
        method.set_controller_val(
            ctrl_tasks, device, int(getattr(cfg, "controller_val_cap", 512)))
    counter = FlopCounter(model)

    te_loaders = [
        DataLoader(d, batch_size=512, shuffle=False, num_workers=0) for d in te_tasks
    ]
    is_joint = cfg.method == "joint"
    A = np.zeros((1 if is_joint else T, T))
    phases = []

    for t in range(1 if is_joint else T):
        train_data = ConcatDataset(tr_tasks) if is_joint else tr_tasks[t]
        tr_loader = DataLoader(
            train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=0
        )
        with counter, Timer() as tp:
            method.before_task(t, tr_loader)
        prepare_stats = dict(flops=counter.flops, wall_s=tp.wall_s)

        with counter, Timer() as tw:
            method.wake(tr_loader)
        wake_stats = dict(flops=counter.flops, wall_s=tw.wall_s,
                          epochs=method.wake_epochs)

        sleep_stats = None
        if method.has_sleep:
            extra_before = getattr(method, "total_extra_flops", 0)
            with counter, Timer() as ts:
                method.sleep()
            gue = getattr(method, "total_extra_flops", 0) - extra_before
            sleep_stats = dict(flops=counter.flops, wall_s=ts.wall_s)
            if gue:
                # GUE (virtual updates) run on a model COPY and are invisible
                # to the main counter; attach them so total FLOPs stay honest.
                sleep_stats["flops"] += gue
                sleep_stats["gue_flops"] = gue

        seen = T if is_joint else t + 1
        accs = [evaluate(model, te_loaders[j], device) for j in range(seen)]
        A[t, :seen] = accs
        phases.append(dict(task=t, prepare=prepare_stats, wake=wake_stats, sleep=sleep_stats))

        acc_str = " ".join(f"a{j}={a:.3f}" for j, a in enumerate(accs))
        sleep_f = f" sleep_flops={sleep_stats['flops']:.2e}" if sleep_stats else ""
        print(
            f"[{cfg.method}|{cfg.dataset}|seed{cfg.seed}] task {t}: "
            f"{acc_str} avg={np.mean(accs):.3f}{sleep_f}",
            flush=True,
        )

    metrics = (dict(acc=float(A[0].mean()), bwt=None, forgetting=None, plasticity=None)
               if is_joint else summarize(A))
    actual_buffer_bytes = method.allocated_buffer_tensor_bytes()
    if budget_plan is not None and actual_buffer_bytes > budget_plan["budget_bytes"]:
        raise RuntimeError("allocated buffer tensors exceed the planned byte budget")
    result = dict(
        cfg={k: v for k, v in vars(cfg).items()},
        acc_matrix=A.tolist(),
        metrics=metrics,
        evaluation_split=eval_split,
        task_definition=info,
        split_manifest=split_manifest,
        controller_val_fraction=ctrl_fraction,
        controller_val_cap=int(getattr(cfg, "controller_val_cap", 512)),
        environment=environment_info(device),
        phases=phases,
        buffer_bytes=method.buffer_bytes(),
        buffer_allocated_tensor_bytes=actual_buffer_bytes,
        buffer_budget_plan=budget_plan,
        buffer_count=getattr(getattr(method, "buffer", None), "n", 0),
        buffer_capacity=getattr(getattr(method, "buffer", None), "capacity", 0),
        model_params=sum(p.numel() for p in model.parameters()),
        final_trainable_params=sum(p.numel() for p in model.parameters() if p.requires_grad),
        total_flops=sum(
            p["prepare"]["flops"] + p["wake"]["flops"] + (p["sleep"]["flops"] if p["sleep"] else 0)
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
        f"-> {path} | ACC={metrics['acc']:.4f} "
        f"BWT={metrics['bwt'] if metrics['bwt'] is not None else 'n/a'} "
        f"F={metrics['forgetting'] if metrics['forgetting'] is not None else 'n/a'} "
        f"buffer={result['buffer_bytes'] / 1e6:.3f} MB "
        f"total_flops={result['total_flops']:.3e}",
        flush=True,
    )
    return result
