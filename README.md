# Know When and How to Sleep: Trace-State Diagnostics for Adaptive Memory Consolidation in Continual Learning

Reference implementation and full experiment artifacts for the paper:

> **Know When and How to Sleep: Trace-State Diagnostics for Adaptive Memory Consolidation in Continual Learning**
> Konstantin Zamuraev, Ural Federal University (2026)

The paper studies how the measurable state of the memory trace left by *wake* learning
may inform the choice of *sleep* (offline consolidation) policy. It introduces
trace diagnostics (`sat10`, `loss_mean`, a pre-wake temporary upper-network probe) and a rule-based
controller (v1.5). Comparisons with replay baselines differ in storage and encoder
constraints; resource equivalence and the strength of conclusions require audit.

## Repository layout

| Path | What it is |
|---|---|
| `train.py` | CLI entry point for every experiment |
| `src/` | `data.py` (splits), `models.py`, `buffers.py`, `methods.py` (wake/sleep), `runner.py`, `metrics.py`, `instrumentation.py` (FLOPs/bytes audit) |
| `make_figures.py` | Regenerates all paper figures from `results/` (asserts the documented numbers) |
| `make_table.py` | Aggregates `results/*.json` into a markdown comparison table |
| `results/` | Complete run outputs: metrics + controller audit trails (`method_extras.decisions[]`) + per-run configs |
| `figures/` | The generated paper figures |

## Review action plan

See [REVIEW_ACTION_PLAN_RU.md](REVIEW_ACTION_PLAN_RU.md) for the prioritized
review-response specification, evidence audit, and acceptance criteria. See also
[VALIDATION_PILOT_RU.md](VALIDATION_PILOT_RU.md) and
[BYTE_BUDGET_PILOT_RU.md](BYTE_BUDGET_PILOT_RU.md) for small Split-MNIST
validation pilots, [TRANSFER_PILOT_RU.md](TRANSFER_PILOT_RU.md) for an
exploratory transfer to new permutations, and [THRESHOLD_PILOT_RU.md](THRESHOLD_PILOT_RU.md)
for a limited threshold sensitivity grid, [CIFAR100_PILOT_RU.md](CIFAR100_PILOT_RU.md)
and [CIFAR100_BUDGET_PILOT_RU.md](CIFAR100_BUDGET_PILOT_RU.md) for four-task
CIFAR-100 pilots, and [CIFAR100_FULL_PROGRESS_RU.md](CIFAR100_FULL_PROGRESS_RU.md)
for the in-progress full 20-task series, and
[CIFAR100_EPOCHS_PROGRESS_RU.md](CIFAR100_EPOCHS_PROGRESS_RU.md) for the
in-progress one-versus-three-epoch pilot. These do not complete the proposed
confirmatory experiments or the manuscript revisions.

## Setup

```bash
pip install -r requirements.txt   # torch >= 2.0, torchvision, numpy, matplotlib
```

The runner uses CUDA when available unless `--cpu` is specified. MNIST / CIFAR-100
download automatically into `data/` (git-ignored) when the upstream hosts are
reachable. For the user-provided manuscript see `docs/manuscript_original.pdf`,
`docs/review_mapping.md`, and the conservative replacement draft
`docs/manuscript_revision.md`.

## Reproducing key results

The examples below use 2 epochs, harsh wake (`--lr 0.01`) and one seed. Some
reported results use seeds 0–4, but seed counts and configurations must be audited
per result rather than assumed. Each run JSON records its CLI configuration; older
artifacts do not necessarily record the code revision or complete environment, so
configuration alone is not proof that runs are directly comparable.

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

# --- Controller (adaptive v1.5): compare empirically with fixed policies ---
python3 train.py --dataset split_mnist --epochs 2 --lr 0.01 \
    --method adaptive --score-lambda 0.5 --score-tau 3.0 --score-mu 0.5 \
    --score-mode both --sleep-steps 400 --seed 0

# --- Split-CIFAR-100 + sleep-KL (dark-target cure; headline 0.1021 ± 0.0049) ---
python3 train.py --dataset split_cifar100 --epochs 2 --lr 0.01 --wake-replay \
    --method adaptive --score-lambda 0.5 --score-tau 3.0 --score-mu 0.5 \
    --score-mode both --sleep-dark 0.5 --dark-loss kl \
    --sleep-steps 400 --seed 0
```

Useful flags: `--buffer-size`, `--sleep-steps`, `--sleep-mode {full,sample}`,
`--dark-loss {mse,kl}`, `--wake-replay`, `--freeze-encoder` (mechanism test),
`--adaptive-theta`, `--adaptive-floor`, `--buffer-budget-bytes`, `--task-indices`,
`--ewc-lambda`, `--tag`, and `--out-dir`.
The adaptive thresholds are empirical; their defaults 0.65 and 0.05 are distinct
from the BTS sampling floors `--score-eps` and `--score-beta`.

### Validation and held-out test

The legacy default (`--validation-fraction 0 --eval-split test`) trains on the
entire official training set and evaluates the official test set after each task.
For new work, use an explicit stratified split of official train for model
selection, e.g.:

```bash
python3 train.py --dataset split_mnist --method er --seed 0 --cpu \
  --validation-fraction 0.2 --split-seed 2026 --eval-split validation \
  --strict-determinism --out-dir results/my_validation
```

Run all candidate configurations and seeds on validation only; fix the protocol
before using `--eval-split test` with the same validation fraction and split seed.
The latter still trains on the train subset, not the validation subset. The JSON
records counts and SHA-256 hashes of local task indices; they are reproducible
from the dataset, `--split-seed`, fraction and code. For permuted MNIST the same
base-image split is used across permutations. Test inputs are not evaluated in a
validation run. A test set used historically for selection is not a fresh
confirmatory test; new independent tasks/data are needed for that claim.

For a third-party CIFAR-100 export, an optional `--cifar100-png-root` accepts
`train/<class>/*.png` and `test/<class>/*.png` folders. See
`docs/cifar100_export_verification.json` and the CIFAR pilot for verification and
limitations; the training export is not authenticated against the official
archive. `verify_cifar100_export.py` checks the official-test checksum before
loading it and compares per-class decoded pixel multisets. With ImageFolder
inputs, validation splitting groups identical decoded images across classes and
selected tasks to avoid exact-pixel overlap; it does not detect near duplicates.
A previously generated manifest can be recorded with `--cifar100-png-manifest`,
but runs do not revalidate the images automatically.

Use `--task-indices 0 1 2` and a separate run with `--task-indices 3 4`, for
example, to define ordered, non-overlapping task sequences for an exploratory
transfer protocol. Fix policy and hyperparameters using only the first sequence
before running the second. Each run trains on its selected tasks; this does not
measure zero-shot classification. In permuted MNIST, different tasks still reuse
base images, so disjoint permutation tasks are not independent datasets. Seed
controls permutations; record and prespecify task and seed selection.

### Execution order and resource accounting

`--method joint` trains on the union of all selected task training sets in one
stage, and evaluates all selected tasks at the end. It has access to more data
than continual methods; BWT and forgetting are not defined for this single-stage
reference. `--method derpp` retains the historical two-step, same-replay-batch
variant; `--method derpp_joint` uses a combined fresh/replay objective and two
independent replay draws, closer to the DER++ paper, but still uses this project's
precision, optimizer and protocol. Do not treat the old variant as a faithful
reproduction of published DER++.

For each task: (1) optionally probe new-task training examples before wake;
(2) train wake, optionally interleaving replay; (3) compute trace diagnostics and
choose a sleep policy; (4) consolidate if the method has sleep; (5) evaluate on
seen tasks in the selected split. Logits may be saved at insertion and later used
for the configured dark loss; dark loss is not active in every run. Encoder freeze
starts after the first task for the relevant configurations.

New JSON files record per-epoch `fresh_ce` and `fresh_accuracy` in
`phases[].wake.epochs`. These are online, pre-update fresh-batch training metrics,
not held-out accuracy; replay loss is not included.

`buffer_bytes` is the legacy occupied-tensor count, not a complete memory budget.
New runs also report `buffer_allocated_tensor_bytes`, the allocated tensor storage
(including spare capacity, metadata tensors, and logits), buffer capacity/count,
and final trainable parameter count. Allocated bytes exclude Python/RNG/allocator
and model/optimizer overhead. Raw and latent capacity is a count of examples,
not an equal byte budget. With `--buffer-budget-bytes N`, ER, DER++ and sleep
methods choose the maximum capacity whose allocated buffer tensors fit under N;
the result records the requested and effective capacities and the formula in
`buffer_budget_plan`. The ceiling reserves space for logits when configured.
This does not cap the full process memory and does not match compute, examples or
hyperparameter-search budgets. An impossibly small N fails instead of silently
exceeding the ceiling. `--freeze-encoder` applies to ER and DER++ after task 0;
old ER results from before this fix must not be described as frozen merely because
the flag was present. New runs count Linear/Conv MACs in preparation (including
the pre-wake probe), wake and sleep; older results excluded preparation. The
approximation excludes evaluation and many operations, and applies a backward
multiplier even to forward-only and frozen-layer operations.

## Figures

```bash
python3 make_figures.py
```

The legacy figure script checks some values against documented numbers, but
several plotted numbers are hard-coded and not all seed counts or configurations
have been audited. Existing figures should therefore be treated as exploratory,
not as verified statistical comparisons. Outputs go to `figures/`.

## Audit run artifacts

```bash
# Quote globs so that the tool expands them; select only relevant run files.
python3 audit_runs.py 'results/uniform_sleep_split_cifar100_seed*_slklv.json' --output audit.json
# Return a nonzero status on duplicate seeds or fewer than five unique seeds.
python3 audit_runs.py 'results/uniform_sleep_split_cifar100_seed*_slklv.json' --strict
python3 -m unittest discover -s tests
```

The manifest records every included path, seed and complete recorded configuration,
grouped by exact configuration, actual device and recorded environment (except
seed, tag and output directory). It reports sample SD and a descriptive 95% percentile bootstrap CI
for at least five independent runs; duplicate seeds are flagged and not aggregated.
An identical recorded configuration cannot establish identical code versions or
hardware. Historical ACC values may already be rounded. This inventory does not
select the best fixed policy, perform paired tests, or establish non-inferiority.
For a preselected comparison with identical seeds and explicitly acknowledged
configuration differences, use for example:

```bash
python3 compare_runs.py --a 'results/my_validation/er_split_mnist_seed*.json' \
  --b 'results/my_validation/derpp_split_mnist_seed*.json' --allow-difference method
```

This reports paired differences, a descriptive bootstrap CI (n ≥ 5) and an exact
two-sided sign-flip test under label exchangeability. It refuses unmatched seeds,
duplicate seeds, unacknowledged configuration differences or different recorded
environments. It does not adjust for multiple comparisons. For a declared family,
`python3 compare_family.py results/review_byte_budget_family.json` runs the
comparisons and adds Holm-adjusted p-values; see the script docstring for its
JSON schema. Families require at least five matched seeds per comparison by default
(`--min-pairs` can lower this for explicitly exploratory use). Intervals remain
unadjusted. A nonsignificant test does not establish
equivalence; historical artifacts need a provenance audit.

## Determinism & audit trail

* The pre-wake probe uses a **local** RNG (seed `20261127`) so it never perturbs the
  global stream; the sleep phase is full-batch (`--sleep-mode full`).
* Every result JSON stores the controller's decision audit in
  `method_extras.decisions[]` (`sat10`, `loss_mean`, `sleep_policy`, `encoder`,
  `probe_loss`, `fresh_loss` per task).
* New results record framework versions, git revision/dirty status and hashes of
  `train.py` and `src/*.py`; these hashes do not cover external data or dependencies.
  `requirements-pilot-lock.txt` records the pilot's Linux/Python 3.11 packages,
  not a guarantee for other systems.
* The runner requests deterministic Torch algorithms with `warn_only=True` by default
  (or raises on nondeterminism with `--strict-determinism`) and uses one Torch thread.
  This does not guarantee bitwise identity,
  especially across devices, hardware, or framework versions.
* `src/instrumentation.py` estimates FLOPs from Linear/Conv forward MACs in the
  measured phases using 6 FLOPs per MAC. It is not a complete measurement of all operations;
  identical counting conventions alone do not establish equal compute budgets.

## Citation

If you use this code, please cite the paper (see the `thebibliography` in the
LaTeX source on arXiv).

### Working manuscript PDF

`docs/manuscript_revision.md` is the editable, exploratory replacement draft;
`docs/manuscript_revision_draft.pdf` is a rendered snapshot, **not a final or
submission-ready article**. The original PDF is preserved separately at
`docs/manuscript_original.pdf`. To rebuild the snapshot after editing the text
or figures, install the optional renderer dependencies and DejaVu Sans fonts
(the renderer expects `/usr/share/fonts/truetype/dejavu`), then run:

```bash
python -m pip install -r requirements-manuscript.txt
python render_manuscript_pdf.py
```

The renderer deliberately supports only the Markdown constructs used in this
draft and rejects unsupported structures instead of silently dropping them.
It appends selected pilot figures with captions; check the source, references,
figures, layout and all current experiment statuses before submission. Running
experiments does not automatically refresh the PDF.

### Exploratory CIFAR-100 resource control

[CIFAR100_COMPUTE_CONTROL_RU.md](CIFAR100_COMPUTE_CONTROL_RU.md) documents five
additional four-task DER++ combined runs with replay batch 75. Their approximate
FLOP count is within 0.04% of the existing adaptive pilot, **not a matched complete
resource budget or an independent confirmation**. Training rules, replay capacity
and other memory differ; the validation split was reused and the PNG training
export remains unauthenticated. The report includes per-seed results, audit,
provenance, two Holm-adjusted comparisons and reproduction commands.
`plot_resource_tradeoffs.py` renders ACC, approximate FLOPs and allocated buffer
tensor bytes directly from audited JSON, rejecting incompatible groups unless
configuration differences are explicitly allowed. See also
[CIFAR100_BUDGET_PILOT_RU.md](CIFAR100_BUDGET_PILOT_RU.md) and
[CIFAR100_FULL_PROGRESS_RU.md](CIFAR100_FULL_PROGRESS_RU.md) for resource figures.
