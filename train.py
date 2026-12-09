#!/usr/bin/env python3
"""CLI entry point for the BTS (Budgeted Targeted Sleep) experiments."""
from __future__ import annotations

import argparse

from src.runner import run_experiment


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Biomimetic sleep consolidation for CL")

    # experiment
    p.add_argument("--method", default="bts",
                   choices=["finetune", "joint", "er", "ewc", "derpp", "derpp_joint", "uniform_sleep", "bts", "adaptive", "ggc"])
    p.add_argument("--ewc-lambda", type=float, default=1000.0)
    p.add_argument("--der-alpha", type=float, default=0.5)
    p.add_argument("--der-beta", type=float, default=0.5)
    p.add_argument("--dataset", default="split_mnist",
                   choices=["split_mnist", "permuted_mnist",
                            "split_cifar10", "split_cifar100", "split_cifar100_coarse"])
    p.add_argument("--cifar100-png-root", default=None,
                   help="optional third-party CIFAR-100 image export with train/test class directories")
    p.add_argument("--cifar100-png-manifest", default=None,
                   help="optional verifier JSON; recorded but not revalidated on each run")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-dir", default="results")
    p.add_argument("--validation-fraction", type=float, default=0.0,
                   help="stratified fraction of official training data held out for validation; 0 preserves the legacy protocol")
    p.add_argument("--split-seed", type=int, default=2026,
                   help="fixed seed for the train/validation split, independent of run seed")
    p.add_argument("--task-indices", type=int, nargs="+", default=None,
                   help="ordered zero-based original task indices to train/evaluate (e.g. prospective tasks)")
    p.add_argument("--eval-split", choices=["validation", "test"], default="test",
                   help="evaluate on validation during model selection; test only after selection")
    p.add_argument("--strict-determinism", action="store_true",
                   help="raise rather than warn on unsupported nondeterministic Torch operations")

    # waking phase
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=100)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--encoder-lr-scale", type=float, default=0.0,
                   help="0 = freeze encoder below replay layer (default); "
                        ">0 = slow it instead (latent-aging tradeoff)")
    p.add_argument("--wake-replay", action="store_true",
                   help="interleave latent-replay steps during wake (Pellegrini-style); "
                        "needed on hard benchmarks (split_cifar100)")
    p.add_argument("--wake-replay-batch", type=int, default=50)
    p.add_argument("--sleep-dark", type=float, default=0.0,
                   help="dark-target weight in the sleep loss: CE + a*MSE(logits, stored)")
    p.add_argument("--wake-dark", type=float, default=0.0,
                   help="dark-target weight in the wake-replay step (DER++ on latents): "
                        "(1-a)*CE + a*dark-loss")
    p.add_argument("--dark-loss", default="mse", choices=["mse", "kl"],
                   help="dark-target loss: raw-logit MSE (DER++ as published) or "
                        "scale-normalized KL between predictive distributions")
    p.add_argument("--freeze-encoder", action="store_true",
                   help="DER++/ER variant: freeze below replay layer (mechanism test)")

    # buffers
    p.add_argument("--buffer-size", type=int, default=500,
                   help="raw samples for ER / latents for sleep methods; overridden by --buffer-budget-bytes")
    p.add_argument("--buffer-budget-bytes", type=int, default=None,
                   help="maximum allocated replay-buffer tensor bytes; chooses capacity by method")
    p.add_argument("--replay-batch", type=int, default=50,
                   help="ER: replayed samples per fresh step")

    # sleep phase
    p.add_argument("--sleep-steps", type=int, default=1600,
                   help="gradient steps in the sleep phase (the FLOPs budget)")
    p.add_argument("--sleep-lr", type=float, default=0.005)
    p.add_argument("--sleep-batch", type=int, default=128)
    p.add_argument("--sleep-mode", default="full", choices=["full", "sample"],
                   help="full = weighted full-batch gradient steps over the "
                        "whole buffer (stable); sample = minibatch sampling")

    # BTS scoring
    p.add_argument("--score-lambda", type=float, default=0.5,
                   help="weight of prediction-entropy term")
    p.add_argument("--score-mu", type=float, default=0.0,
                   help="weight of representational-drift term")
    p.add_argument("--score-tau", type=float, default=1.0,
                   help="temperature of the sleep sampling softmax")
    p.add_argument("--score-eps", type=float, default=0.1,
                   help="floor: 1-eps of the budget is targeted, eps is uniform "
                        "('spontaneous background replay')")
    p.add_argument("--score-scope", default="task",
                   choices=["task", "uniform", "global"],
                   help="task = hierarchical: budget across tasks by damage "
                        "with uniform floor, targeted within task (default); "
                        "uniform = strict equal share per task; global = pure "
                        "risk-targeting over the whole buffer")
    p.add_argument("--score-beta", type=float, default=0.3,
                   help="task-level uniform floor (0=pure task targeting, "
                        "1=strict interleaving)")
    p.add_argument("--score-task-tau", type=float, default=1.0,
                   help="temperature of the task-level share softmax")
    p.add_argument("--score-mode", default="both", choices=["loss", "damage", "both"],
                   help="health term: loss = current error; damage = error "
                        "increase since last sleep; both = sum of z-scores")

    # Adaptive controller thresholds (distinct from BTS sampling floors)
    p.add_argument("--adaptive-theta", type=float, default=0.65)
    p.add_argument("--adaptive-floor", type=float, default=0.05)

    # GGC (Generalization-Gated Memory Consolidation) controller
    p.add_argument("--controller-val-fraction", type=float, default=0.0,
                   help="share of each task's TRAINING data reserved for the "
                        "memory controller's private validation set (utility "
                        "estimation + rollback); disjoint from the eval set. "
                        "0 = controller runs without a validation set (plain sleep)")
    p.add_argument("--controller-val-cap", type=int, default=512,
                   help="max controller-validation samples kept per task")
    p.add_argument("--ggc-use-utility", type=int, default=1,
                   help="1 = gate consolidation by estimated generalization "
                        "utility; 0 = diagnostic collection only (uniform "
                        "maintenance + event control + compression)")
    p.add_argument("--gue-mode", default="virtual", choices=["virtual", "cosine"],
                   help="virtual = virtual-update utility on a model copy; "
                        "cosine = cos(grad replay, grad val) surrogate (cheaper)")
    p.add_argument("--ggc-cand-groups", type=int, default=5,
                   help="candidate consolidation groups (informational; the "
                        "implementation builds 5: damage/novelty/coverage/score/random)")
    p.add_argument("--ggc-group-size", type=int, default=50,
                   help="items per candidate consolidation group")
    p.add_argument("--ggc-virtual-steps", type=int, default=16,
                   help="gradient steps of the virtual update in the GUE")
    p.add_argument("--ggc-lambda-old", type=float, default=1.0,
                   help="weight of the old-task degradation penalty in the gate")
    p.add_argument("--ggc-gate-tau", type=float, default=0.5,
                   help="temperature of the gate-score softmax over groups")
    p.add_argument("--ggc-bg-floor", type=float, default=0.1,
                   help="uniform background share of the replay budget")
    p.add_argument("--ggc-rollback-tau", type=float, default=0.02,
                   help="max allowed old-task controller-val accuracy drop "
                        "before the pre-sleep checkpoint is restored; -1 disables")
    p.add_argument("--ggc-event-tau", type=float, default=0.05,
                   help="event-driven trigger: mean old-trace damage threshold")
    p.add_argument("--ggc-event-sat", type=float, default=0.02,
                   help="event-driven trigger: old-trace sat10 threshold")
    p.add_argument("--ggc-weight-novelty", type=float, default=0.5,
                   help="weight of the novelty term in the composite score")
    p.add_argument("--ggc-weight-coverage", type=float, default=0.5,
                   help="weight of the coverage term in the composite score")
    p.add_argument("--ggc-weight-uncertainty", type=float, default=0.5,
                   help="weight of the entropy term in the composite score")
    p.add_argument("--ggc-redundancy", type=float, default=0.98,
                   help="redundancy threshold (1-coverage) for eviction")
    p.add_argument("--ggc-evict-max", type=int, default=16,
                   help="max evictions per sleep episode (0 disables compression)")
    p.add_argument("--ggc-evict-loss", type=float, default=1.0,
                   help="a trace must have loss below this to be evictable")
    p.add_argument("--ggc-min-per-class", type=int, default=2,
                   help="never evict a class below this many stored traces")
    p.add_argument("--ggc-no-fallback", action="store_true",
                   help="if the gate rejects every group, PRESERVE all "
                        "(no uniform fallback replay)")
    p.add_argument("--ggc-fresh-floor", type=int, default=1,
                   help="1 (v2.0.1 default): guarantee the current task's "
                        "traces keep at least a 1/K share of the replay "
                        "budget; 0 disables the floor")

    # misc
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--tag", default="",
                   help="extra suffix for the results filename (e.g. scope name)")
    args = p.parse_args()
    if args.cifar100_png_manifest is not None and args.cifar100_png_root is None:
        p.error("--cifar100-png-manifest requires --cifar100-png-root")
    if args.buffer_size < 1:
        p.error("--buffer-size must be positive")
    if args.buffer_budget_bytes is not None and args.buffer_budget_bytes < 1:
        p.error("--buffer-budget-bytes must be positive")
    if args.buffer_budget_bytes is not None and args.method not in ("er", "derpp", "derpp_joint", "uniform_sleep", "bts", "adaptive", "ggc"):
        p.error("--buffer-budget-bytes requires a replay-buffer method")
    if not 0 <= args.validation_fraction < 1:
        p.error("--validation-fraction must be in [0, 1)")
    if not 0 <= args.controller_val_fraction < 1:
        p.error("--controller-val-fraction must be in [0, 1)")
    if args.eval_split == "validation" and args.validation_fraction == 0:
        p.error("--eval-split validation requires a positive --validation-fraction")
    if not 0 <= args.adaptive_floor < args.adaptive_theta <= 1:
        p.error("adaptive thresholds must satisfy 0 <= floor < theta <= 1")
    return args


if __name__ == "__main__":
    cfg = parse_args()
    run_experiment(cfg)
