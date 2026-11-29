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


def summarize(A: np.ndarray) -> dict:
    return {
        "acc": round(final_accuracy(A), 4),
        "bwt": round(backward_transfer(A), 4),
        "forgetting": round(forgetting(A), 4),
        "plasticity": round(plasticity(A), 4),
    }
