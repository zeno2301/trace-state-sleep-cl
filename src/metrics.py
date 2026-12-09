"""Standard CL metrics from the accuracy matrix A[t, j] = accuracy on task j after task t."""
from __future__ import annotations

import numpy as np


def final_accuracy(A: np.ndarray) -> float:
    return float(A[-1].mean())


def backward_transfer(A: np.ndarray) -> float:
    """BWT = mean_{j<T} (a_{T,j} - a_{j,j}); negative = forgetting."""
    T = A.shape[0]
    if T < 2:
        return 0.0
    return float(np.mean([A[T - 1, j] - A[j, j] for j in range(T - 1)]))


def forgetting(A: np.ndarray) -> float:
    """F = mean_{j<T} (max_t a_{t,j} - a_{T,j}); 0 = no forgetting."""
    T = A.shape[0]
    if T < 2:
        return 0.0
    return float(np.mean([A[:T, j].max() - A[T - 1, j] for j in range(T - 1)]))


def plasticity(A: np.ndarray) -> float:
    """Immediate accuracy on each task when first encountered (diagonal mean)."""
    return float(np.diag(A).mean())


def forward_transfer(A: np.ndarray) -> float:
    """FWT = mean accuracy on FUTURE tasks right after learning task i
    (mean of the strict upper triangle of A). Higher = better transfer."""
    T = A.shape[0]
    if T < 2:
        return 0.0
    vals = [float(A[i, j]) for i in range(T) for j in range(i + 1, T)]
    return float(np.mean(vals))


def summarize(A: np.ndarray) -> dict:
    return {
        "acc": final_accuracy(A),
        "bwt": backward_transfer(A),
        "forgetting": forgetting(A),
        "plasticity": plasticity(A),
        "forward_transfer": forward_transfer(A),
    }
