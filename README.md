# Know When and How to Sleep: Trace-State Diagnostics for Adaptive Memory Consolidation in Continual Learning

Reference implementation and full experiment artifacts for the paper:

> **Know When and How to Sleep: Trace-State Diagnostics for Adaptive Memory Consolidation in Continual Learning**
> Konstantin Zamuraev, Ural Federal University (2026)

The paper studies how the measurable state of the memory trace left by *wake* learning
governs the choice of the *sleep* (offline consolidation) policy, introduces cheap
trace diagnostics (`sat10`, `loss_mean`, a pre-wake linear probe), a transparent
rule-based controller (v1.5), and constraint-matched comparisons against replay
baselines (latent-only storage, frozen encoder).

## Repository layout

| Path | What it is |
|---|---|
| `train.py` | CLI entry point for every experiment |
| `src/` | `data.py` (splits), `models.py`, `buffers.py`, `methods.py` (wake/sleep), `runner.py`, `metrics.py`, `instrumentation.py` (FLOPs/bytes audit) |
| `make_figures.py` | Regenerates all paper figures from `results/` (asserts the documented numbers) |
| `make_table.py` | Aggregates `results/*.json` into a markdown comparison table |
| `results/` | Complete run outputs: metrics + controller audit trails (`method_extras.decisions[]`) + per-run configs |
| `figures/` | The generated paper figures |

## Setup

```bash
pip install -r requirements.txt   # torch >= 2.0, torchvision, numpy, matplotlib
```

Runs are CPU-only. MNIST / CIFAR-100 download automatically into `data/` (git-ignored).

## Reproducing key results

All paper numbers are means over seeds 0–4 (`--seed 0` … `--seed 4`), 2 epochs,
harsh wake (`--lr 0.01`). Every JSON in `results/` records its exact configuration —
treat it as the authoritative recipe for that run.

```bash
# --- Split-MNIST, harsh wake: baselines ---
python3 train.py --dataset split_mnist --epochs 2 --lr 0.01 --method finetune --seed 0
python3 train.py --dataset split_mnist --epochs 2 --lr 0.01 --method derpp    --seed 0

# --- Uniform vs targeted (BTS) sleep ---
python3 train.py --dataset split_mnist --epochs 2 --lr 0.01 \
    --method uniform_sleep --sleep-steps 400 --seed 0
python3 train.py --dataset split_mnist --epochs 2 --lr 0.01 \
    --method bts --sleep-steps 400 --seed 0

# --- Wake-replay protocol (saturated regime) ---
python3 train.py --dataset split_mnist --epochs 2 --lr 0.01 --wake-replay \
    --method uniform_sleep --sleep-steps 400 --seed 0

# --- Controller (adaptive v1.5): matches the best fixed policy bitwise ---
python3 train.py --dataset split_mnist --epochs 2 --lr 0.01 \
    --method adaptive --score-lambda 0.5 --score-tau 3.0 --score-mu 0.5 \
    --score-mode both --sleep-steps 400 --seed 0

# --- Split-CIFAR-100 + sleep-KL (dark-target cure; headline 0.1021 ± 0.0049) ---
python3 train.py --dataset split_cifar100 --epochs 2 --lr 0.01 --wake-replay \
    --method adaptive --score-lambda 0.5 --score-tau 3.0 --score-mu 0.5 \
    --score-mode both --sleep-dark 0.5 --dark-loss kl \
    --sleep-steps 400 --seed 0
```

Useful flags: `--buffer-size`, `--sleep-steps {400,1600}`, `--sleep-mode {full,sample}`,
`--dark-loss {mse,kl}`, `--wake-replay`, `--freeze-encoder` (mechanism test),
`--ewc-lambda` (grid `1e-2 … 1e5`), `--tag` (results filename suffix),
`--out-dir` (default `results/`).

## Figures

```bash
python3 make_figures.py
```

Each figure is checked against the documented paper numbers (asserts); a mismatch
fails the script. Outputs go to `figures/`.

## Determinism & audit trail

* The pre-wake probe uses a **local** RNG (seed `20261127`) so it never perturbs the
  global stream; the sleep phase is full-batch (`--sleep-mode full`).
* Every result JSON stores the controller's decision audit in
  `method_extras.decisions[]` (`sat10`, `loss_mean`, `sleep_policy`, `encoder`,
  `probe_loss`, `fresh_loss` per task).
* FLOPs are counted by `src/instrumentation.py` with an identical counter for every
  method, so cross-method comparisons are consistent.

## Citation

If you use this code, please cite the paper (see the `thebibliography` in the
LaTeX source on arXiv).
