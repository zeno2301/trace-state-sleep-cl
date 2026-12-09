"""FLOPs / wall-time / memory instrumentation.

Conventions:
  - MACs counted for nn.Linear and nn.Conv2d forward passes while the counter is active.
  - Estimated FLOPs = 6 * MACs (1x forward + ~2x backward, 2 flops per MAC).
    This approximation also counts forward-only and frozen-layer operations at
    the training multiplier. It is not a precise profiler.
  - Peak RSS from /proc/self/status (VmHWM); CUDA peak via torch.cuda when available.
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn


class FlopCounter:
    def __init__(self, model: nn.Module):
        self.macs = 0
        self.active = False
        self._handles = []
        for m in model.modules():
            if isinstance(m, nn.Linear):
                self._handles.append(m.register_forward_hook(self._on_linear))
            elif isinstance(m, nn.Conv2d):
                self._handles.append(m.register_forward_hook(self._on_conv))

    def _on_linear(self, module, inputs, output):
        if not self.active:
            return
        x = inputs[0]
        # MACs = B * in * out = x.numel() * out_features
        self.macs += int(x.numel()) * module.out_features

    def _on_conv(self, module, inputs, output):
        if not self.active:
            return
        k = (module.in_channels // module.groups) * module.kernel_size[0] * module.kernel_size[1]
        self.macs += int(output.numel()) * k

    def __enter__(self):
        self.macs = 0
        self.active = True
        return self

    def __exit__(self, *exc):
        self.active = False
        return False

    @property
    def flops(self) -> int:
        return 6 * self.macs


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.wall_s = round(time.perf_counter() - self.t0, 3)
        return False


def peak_rss_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmHWM"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return 0.0


def cuda_peak_mb() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 1e6, 1)
    return 0.0
