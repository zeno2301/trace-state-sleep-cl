"""Models with an explicit two-part structure: encoder (below replay layer) + upper head.

API required by sleep methods:
    encode(x)  -> latent z          (buffer storage, waking encoding)
    pen(z)     -> penultimate h      (drift score component)
    upper(z)   -> logits             (sleep-phase consolidation target)
    forward(x) == upper(encode(x))
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

# Parameters trained during the sleep phase ("consolidated into the cortex").
# Per-model: MLP keeps the original replay layer (fc1 output); SimpleCNN replays
# at the CONV OUTPUT so fc1 can adapt during wake (plasticity) while stored
# latents stay valid (convs frozen) — Pellegrini's replay-layer tradeoff.
UPPER_PARAM_ROOTS = ("fc2", "fc3")


class MLP(nn.Module):
    upper_roots = ("fc2", "fc3")

    def __init__(self, in_dim: int = 784, hidden: int = 400, n_classes: int = 10):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, n_classes)

    def encode(self, x):
        return F.relu(self.fc1(x))

    def pen(self, z):
        return F.relu(self.fc2(z))

    def upper(self, z):
        return self.fc3(self.pen(z))

    def forward(self, x):
        return self.upper(self.encode(x))


class SimpleCNN(nn.Module):
    # Replay layer = conv output (4096-d): fc1/fc2/fc3 are all "upper" and may
    # adapt during wake; stored latents stay valid as long as convs are frozen.
    upper_roots = ("fc1", "fc2", "fc3")

    def __init__(self, hidden: int = 512, n_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)  # 32x32 -> 8x8 after two pools
        self.fc1 = nn.Linear(64 * 8 * 8, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, n_classes)

    def encode(self, x):
        h = self.pool(F.relu(self.conv1(x)))
        h = self.pool(F.relu(self.conv2(h)))
        return h.flatten(1)  # post-ReLU conv features (non-negative -> int8-friendly)

    def pen(self, z):
        return F.relu(self.fc1(z))

    def upper(self, z):
        return self.fc3(F.relu(self.fc2(self.pen(z))))

    def forward(self, x):
        return self.upper(self.encode(x))


def build_model(info: dict, hidden: int) -> nn.Module:
    if info["kind"] == "flat":
        return MLP(info["in_dim"], hidden, info["n_classes"])
    return SimpleCNN(hidden, info["n_classes"])


def freeze_below_replay(model: nn.Module) -> None:
    """Freeze everything below the replay layer (keeps stored latents valid)."""
    roots = getattr(model, "upper_roots", UPPER_PARAM_ROOTS)
    for name, p in model.named_parameters():
        p.requires_grad = name.split(".")[0] in roots
