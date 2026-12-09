"""Capacity planning for allocated replay-buffer tensor bytes.

This is not a total RAM/GPU-memory budget: model, optimizer, temporary tensors,
Python objects and allocator overhead are excluded. The formulas mirror the
current RawBuffer and int8 LatentBuffer layouts and reserve dark targets.
"""
from __future__ import annotations

import torch


def plan_buffer(cfg, model, info, device):
    """Return a maximally filled capacity and its estimated allocated bytes."""
    budget = int(cfg.buffer_budget_bytes)
    if budget <= 0:
        raise ValueError("buffer byte budget must be positive")
    method = cfg.method
    classes = int(info["n_classes"])
    if method in ("er", "derpp", "derpp_joint"):
        fixed = 0
        per_item = int(info["in_dim"]) * 2 + 8
        if method in ("derpp", "derpp_joint"):
            per_item += classes * 2
        kind = "raw-float16"
    elif method in ("uniform_sleep", "bts", "adaptive", "ggc"):
        shape = (1, int(info["in_dim"])) if info["kind"] == "flat" else (1, 3, 32, 32)
        # Models in this repository contain no stateful encoder layers. No
        # random values are drawn and the current train/eval state is restored.
        training = model.training
        model.eval()
        try:
            with torch.no_grad():
                encoded = model.encode(torch.zeros(shape, device=device))
        finally:
            model.train(training)
        if encoded.ndim != 2 or encoded.shape[0] != 1:
            raise ValueError("budget planner requires a two-dimensional latent")
        dim = int(encoded.shape[1])
        fixed = dim * 4  # per-channel float32 quantization scales
        per_item = dim + 8 + 8 + 4  # int8 latent, label, task, loss reference
        if getattr(cfg, "sleep_dark", 0.0) > 0 or getattr(cfg, "wake_dark", 0.0) > 0:
            per_item += classes * 2  # float16 stored logits
        kind = "latent-int8"
    else:
        raise ValueError("byte-budget planning supports ER, DER++ and sleep methods only")
    capacity = (budget - fixed) // per_item
    if capacity < 1:
        raise ValueError(f"buffer budget must be at least {fixed + per_item} bytes for {kind}")
    return dict(budget_bytes=budget, kind=kind, fixed_tensor_bytes=fixed,
                bytes_per_item=per_item, capacity=capacity,
                reserved_tensor_bytes=fixed + capacity * per_item,
                excluded="model, optimizer, temporary tensors, allocator/Python/RNG overhead")
