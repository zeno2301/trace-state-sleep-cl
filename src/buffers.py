"""Memory buffers.

LatentBuffer  — the "hippocampal index" of sleep methods: int8-compressed latents
                (Compressed Cue Sleep, brief idea #2) + labels. Reservoir sampling.
RawBuffer     — Experience Replay buffer: raw inputs stored as float16.
"""
from __future__ import annotations

import numpy as np
import torch


class LatentBuffer:
    def __init__(self, capacity: int, dim: int, quantize: str = "int8", seed: int = 0):
        assert quantize in ("int8", "none")
        self.capacity = capacity
        self.dim = dim
        self.quantize = quantize
        self.rng = np.random.default_rng(seed)

        if quantize == "int8":
            self.zq = torch.zeros(capacity, dim, dtype=torch.int8)
            self.maxabs = torch.ones(dim)
        else:
            self.zf = torch.zeros(capacity, dim, dtype=torch.float16)
            self.maxabs = None
        self.y = torch.zeros(capacity, dtype=torch.long)
        self.task = torch.zeros(capacity, dtype=torch.long)
        # reference loss after the last consolidation ('how healthy was this
        # memory after the previous sleep') — used by BTS damage scoring
        self.loss_ref = torch.zeros(capacity, dtype=torch.float32)
        # optional dark targets: model logits at insertion time (DER++-style),
        # stored only when --sleep-dark/--wake-dark > 0
        self.logits = None
        self.n = 0
        self.seen = 0

    # ------------------------------------------------------------------ encode
    def _encode(self, z: torch.Tensor) -> torch.Tensor:
        """Quantize a batch [b, dim]; rescale stored codes if per-channel max grew."""
        z = z.detach().cpu().float()
        if self.quantize != "int8":
            return z.to(torch.float16)
        batch_max = z.amax(dim=0)
        new_max = torch.maximum(self.maxabs, batch_max)
        changed = new_max != self.maxabs
        if changed.any() and self.n > 0:
            ratio = torch.where(
                changed,
                self.maxabs / new_max.clamp_min(1e-12),
                torch.ones_like(new_max),
            )
            self.zq[: self.n] = (
                self.zq[: self.n].float() * ratio
            ).round().clamp(-127, 127).to(torch.int8)
        self.maxabs = new_max
        scale = (new_max / 127.0).clamp_min(1e-12)
        return (z / scale).round().clamp(-127, 127).to(torch.int8)

    def decode(self, idx: torch.Tensor) -> torch.Tensor:
        if self.quantize == "int8":
            scale = (self.maxabs / 127.0).clamp_min(1e-12)
            return self.zq[idx].float() * scale
        return self.zf[idx].float()

    # ------------------------------------------------------------- compression
    def _swap_items(self, a: int, b: int) -> None:
        if self.quantize == "int8":
            self.zq[a], self.zq[b] = self.zq[b].clone(), self.zq[a].clone()
        else:
            self.zf[a], self.zf[b] = self.zf[b].clone(), self.zf[a].clone()
        self.y[a], self.y[b] = self.y[b].clone(), self.y[a].clone()
        self.task[a], self.task[b] = self.task[b].clone(), self.task[a].clone()
        self.loss_ref[a], self.loss_ref[b] = self.loss_ref[b].clone(), self.loss_ref[a].clone()
        if self.logits is not None:
            self.logits[a], self.logits[b] = self.logits[b].clone(), self.logits[a].clone()

    def remove(self, indices) -> int:
        """Evict items (swap-with-last). Order is not preserved: for a
        reservoir buffer item order carries no meaning, sampling reads
        positions < n. All parallel arrays (label, task, loss reference,
        dark logits) move with their item. Returns the number removed."""
        n0 = self.n
        removed = 0
        for i in sorted({int(i) for i in indices}, reverse=True):
            if i < 0 or i >= self.n:
                raise ValueError("remove index out of range")
            last = self.n - 1
            if i != last:
                self._swap_items(i, last)
            self.n -= 1
            removed += 1
        return removed

    # --------------------------------------------------------------------- add
    def add(self, z: torch.Tensor, y: torch.Tensor, task: int,
            logits: torch.Tensor | None = None) -> None:
        zq = self._encode(z)
        y = y.detach().cpu().long()
        if logits is not None:
            logits = logits.detach().cpu()
            if self.logits is None:
                self.logits = torch.zeros((self.capacity, logits.shape[-1]),
                                          dtype=torch.float16)
        for i in range(zq.shape[0]):
            self.seen += 1
            if self.n < self.capacity:
                j = self.n
                self.n += 1
            else:
                j = int(self.rng.integers(0, self.seen))
                if j >= self.capacity:
                    continue
            if self.quantize == "int8":
                self.zq[j] = zq[i]
            else:
                self.zf[j] = zq[i]
            self.y[j] = y[i]
            self.task[j] = task
            self.loss_ref[j] = 0.0  # fresh memory: no reference yet
            if logits is not None:
                self.logits[j] = logits[i].to(torch.float16)

    def set_loss_ref(self, loss: torch.Tensor) -> None:
        """Store post-sleep loss of every memory as the new health reference."""
        self.loss_ref[: self.n] = loss.detach().cpu().float()[: self.n]

    # ------------------------------------------------------------------ sample
    def sample(self, batch: int, probs: torch.Tensor | None = None,
               with_logits: bool = False):
        if self.n == 0:
            return None
        if probs is None:
            idx = torch.randint(0, self.n, (batch,))
        else:
            idx = torch.multinomial(probs[: self.n], batch, replacement=True)
        out = (idx, self.decode(idx), self.y[idx], self.task[idx])
        if with_logits:
            if self.logits is None:
                return None
            out = out + (self.logits[idx],)
        return out

    def nbytes(self) -> int:
        z = self.zq if self.quantize == "int8" else self.zf
        total = z[: self.n].nelement() * z.element_size()
        total += self.y[: self.n].nelement() * self.y.element_size()
        total += self.task[: self.n].nelement() * self.task.element_size()
        total += self.loss_ref[: self.n].nelement() * self.loss_ref.element_size()
        if self.maxabs is not None:
            total += self.maxabs.nelement() * self.maxabs.element_size()
        if self.logits is not None:
            total += self.logits[: self.n].nelement() * self.logits.element_size()
        return total


class RawBuffer:
    """Experience Replay storage: raw inputs as float16 + labels."""

    def __init__(self, capacity: int, shape: tuple, seed: int = 0):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.x = torch.zeros((capacity, *shape), dtype=torch.float16)
        self.y = torch.zeros(capacity, dtype=torch.long)
        self.logits = None  # optional (capacity, C) float16 — DER++ dark targets
        self.n = 0
        self.seen = 0

    def add(self, x: torch.Tensor, y: torch.Tensor,
            logits: torch.Tensor | None = None) -> None:
        x = x.detach().cpu().to(torch.float16)
        y = y.detach().cpu().long()
        if logits is not None:
            logits = logits.detach().cpu().to(torch.float16)
            if self.logits is None:
                self.logits = torch.zeros((self.capacity, logits.shape[-1]),
                                          dtype=torch.float16)
        for i in range(x.shape[0]):
            self.seen += 1
            if self.n < self.capacity:
                j = self.n
                self.n += 1
            else:
                j = int(self.rng.integers(0, self.seen))
                if j >= self.capacity:
                    continue
            self.x[j] = x[i]
            self.y[j] = y[i]
            if logits is not None:
                self.logits[j] = logits[i]

    def sample(self, batch: int):
        if self.n == 0:
            return None
        idx = torch.randint(0, self.n, (min(batch, self.n),))
        return self.x[idx], self.y[idx]

    def sample_with_logits(self, batch: int):
        if self.n == 0 or self.logits is None:
            return None
        idx = torch.randint(0, self.n, (min(batch, self.n),))
        return self.x[idx], self.y[idx], self.logits[idx]

    def nbytes(self) -> int:
        return (
            self.x[: self.n].nelement() * self.x.element_size()
            + self.y[: self.n].nelement() * self.y.element_size()
        )
