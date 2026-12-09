#!/usr/bin/env python3
"""P2 audit: Generalization Utility Estimator (GUE) validity.

Builds a REAL Split-MNIST model at a genuine decision point (after task-1
wake, encoder frozen), then for >=100 candidate replay groups:
  - virtual utility  (the GUE's prediction: u, c, gate, and cosine surrogate)
  - ACTUAL update    (deepcopy of the decision checkpoint, real replay steps)
  - measured benefit (controller-val loss/accuracy deltas after the real update)
and reports Pearson/Spearman correlation + prediction error between the
virtual prediction and the measured outcome, plus stability of the virtual
gates under a controller-validation subset swap.

Deterministic (fixed seeds, full-batch, local RNG). Writes a JSON report.
This is an audit of the MECHANISM, not a main-series result.
"""
from __future__ import annotations

import copy
import json
import os
import statistics

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import SGD
from torch.utils.data import DataLoader
from types import SimpleNamespace

from src.data import get_tasks, split_train_validation_controller
from src.methods import make_method
from src.models import build_model
from src.runner import set_seed

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "review_ggc", "audits", "gue_validation.json")

N_GROUPS_RANDOM = 40
N_GROUPS_DIAG = 20      # per diagnostic (damage / novelty / coverage)
GROUP_SIZE = 50
VIRTUAL_STEPS = 16
REAL_STEPS = 200
SEED = 0


def make_cfg():
    return SimpleNamespace(
        method="ggc", dataset="split_mnist", seed=SEED, hidden=256,
        buffer_size=500, epochs=2, batch_size=100, lr=0.01,
        sleep_steps=400, sleep_lr=0.005, sleep_batch=128, sleep_mode="full",
        sleep_dark=0.0, wake_dark=0.0, dark_loss="mse",
        encoder_lr_scale=0.0, freeze_encoder=False,
        wake_replay=False, wake_replay_batch=0,
        score_lambda=0.5, score_mu=0.0, score_tau=1.0, score_eps=0.1,
        score_scope="task", score_beta=0.3, score_task_tau=1.0,
        score_mode="both",
        controller_val_fraction=0.1, controller_val_cap=512,
        ggc_use_utility=1, gue_mode="virtual",
        ggc_group_size=GROUP_SIZE, ggc_virtual_steps=VIRTUAL_STEPS,
        ggc_lambda_old=1.0, ggc_gate_tau=0.5, ggc_bg_floor=0.1,
        ggc_rollback_tau=0.02, ggc_event_tau=0.05, ggc_event_sat=0.02,
        ggc_weight_novelty=0.5, ggc_weight_coverage=0.5,
        ggc_weight_uncertainty=0.5,
        ggc_redundancy=0.98, ggc_evict_max=16, ggc_evict_loss=1.0,
        ggc_min_per_class=2, ggc_no_fallback=False, ggc_fresh_floor=1,
    )


def build_decision_point():
    set_seed(SEED, strict=True)
    tr, te, info = get_tasks("split_mnist", seed=SEED)
    tr, val, ctrl, manifest = split_train_validation_controller(
        tr, 0.1, 0.1, 2026)
    model = build_model(info, 256)
    method = make_method(make_cfg(), model, "cpu")
    method.set_controller_val(ctrl, "cpu", cap=512)
    for t in (0, 1):
        loader = DataLoader(tr[t], batch_size=100, shuffle=True, num_workers=0)
        method.before_task(t, loader)
        method.wake(loader)
    # decision point: after task-1 wake (encoder frozen), buffer has tasks 0&1
    return method


def build_groups(method, n_random=N_GROUPS_RANDOM, n_diag=N_GROUPS_DIAG):
    buf = method.buffer
    n = buf.n
    diag = method._diagnostics()
    B = GROUP_SIZE
    groups = []
    # random groups (distinct seeds)
    for s in range(n_random):
        g = torch.Generator().manual_seed(1000 + s)
        idx = torch.randperm(n, generator=g)[:B]
        groups.append(dict(name=f"random_{s}", idx=idx,
                           classes={int(v) for v in diag["y"][idx]}))
    # diagnostic groups: random subsets of the top-(2B) high-value items
    for key, label in (("loss", "damage"), ("novelty", "novelty"),
                       ("coverage", "coverage")):
        top = torch.topk(diag[key], 2 * B).indices
        for s in range(n_diag):
            g = torch.Generator().manual_seed(2000 + ord(label[0]) + s)
            pick = torch.randperm(2 * B, generator=g)[:B]
            idx = top[pick]
            groups.append(dict(name=f"{label}_{s}", idx=idx,
                               classes={int(v) for v in diag["y"][idx]}))
    return groups


def real_update(method, group):
    """Apply a REAL replay update to a deepcopy of the decision checkpoint and
    return the updated model."""
    m = copy.deepcopy(method.model)
    m.train()
    z = method.buffer.decode(group["idx"])
    y = method.buffer.y[group["idx"]]
    opt = SGD([p for p in m.parameters() if p.requires_grad],
              lr=method.cfg.sleep_lr, momentum=0.9)
    for _ in range(REAL_STEPS):
        opt.zero_grad()
        F.cross_entropy(m.upper(z), y).backward()
        opt.step()
    m.eval()
    return m


def measured_outcome(method, group, updated):
    """Measure the controller-val benefit/harm of the real update."""
    seen = method._seen_labels()
    other = seen - group["classes"]
    with torch.no_grad():
        # benefit: loss on the group's classes before/after
        pass
    # recompute via _cv_loss (audit-logged) using the decision model (before)
    # and the updated model (after)
    before_c = method._cv_loss(method.model, group["classes"], kind="m_before_c")
    after_c = method._cv_loss(updated, group["classes"], kind="m_after_c")
    benefit = before_c - after_c
    if other:
        before_o = method._cv_loss(method.model, other, kind="m_before_o")
        after_o = method._cv_loss(updated, other, kind="m_after_o")
        harm = max(0.0, after_o - before_o)
    else:
        harm = 0.0
    # accuracy on all seen classes
    before_acc = method._cv_accuracy(method.model,
                                     set(range(method.current_task + 1)),
                                     kind="m_before_acc")
    after_acc = method._cv_accuracy(updated,
                                    set(range(method.current_task + 1)),
                                    kind="m_after_acc")
    return dict(benefit=round(float(benefit), 5),
                harm=round(float(harm), 5),
                delta_acc=round(float(after_acc - before_acc), 5),
                acc_before=round(float(before_acc), 5),
                acc_after=round(float(after_acc), 5))


def pearson(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def spearman(a, b):
    def rank(v):
        order = np.argsort(v)
        ranks = np.empty(len(v), dtype=float)
        ranks[order] = np.arange(len(v))
        return ranks
    return pearson(rank(a), rank(b))


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    method = build_decision_point()
    groups = build_groups(method)
    lam = method.cfg.ggc_lambda_old

    v_g, v_u, v_c, cos_g, m_benefit, m_harm, m_gate = [], [], [], [], [], [], []
    details = []
    for i, grp in enumerate(groups):
        vg = method._virtual_gate([grp])[0]
        cg = method._cosine_gate([grp])[0]
        updated = real_update(method, grp)
        out = measured_outcome(method, grp, updated)
        v_g.append(vg["gate"]); v_u.append(vg["u"]); v_c.append(vg["c"])
        cos_g.append(cg["gate"])
        m_benefit.append(out["benefit"]); m_harm.append(out["harm"])
        m_gate.append(out["benefit"] - lam * out["harm"])
        details.append(dict(group=grp["name"],
                            virtual_gate=vg["gate"], virtual_u=vg["u"],
                            virtual_c=vg["c"], cosine_gate=cg["gate"],
                            **out))
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(groups)} groups done", flush=True)

    # --- stability under a controller-validation subset swap ---
    # draw a second CV subset (DIFFERENT split seed) and recompute gates
    tr, te, info = get_tasks("split_mnist", seed=SEED)
    tr2, val2, ctrl2, _ = split_train_validation_controller(tr, 0.1, 0.1, 999999)
    method2 = copy.deepcopy(method)
    method2.set_controller_val(ctrl2, "cpu", cap=512, seed=999999)
    v_g_swap = [method2._virtual_gate([g])[0]["gate"] for g in groups]

    report = {
        "audit": "P2 GUE validity",
        "protocol": dict(dataset="split_mnist", decision_point="after task-1 wake",
                         buffer_n=int(method.buffer.n), n_groups=len(groups),
                         group_size=GROUP_SIZE, virtual_steps=VIRTUAL_STEPS,
                         real_steps=REAL_STEPS, sleep_lr=method.cfg.sleep_lr,
                         lambda_old=lam),
        "correlations": {
            "virtual_gate_vs_measured_gate": dict(
                pearson=pearson(v_g, m_gate), spearman=spearman(v_g, m_gate)),
            "virtual_u_vs_measured_benefit": dict(
                pearson=pearson(v_u, m_benefit), spearman=spearman(v_u, m_benefit)),
            "virtual_c_vs_measured_harm": dict(
                pearson=pearson(v_c, m_harm), spearman=spearman(v_c, m_harm)),
            "cosine_gate_vs_measured_gate": dict(
                pearson=pearson(cos_g, m_gate), spearman=spearman(cos_g, m_gate)),
        },
        "prediction_error": {
            "virtual_gate_mae": float(np.mean(np.abs(np.asarray(v_g) - np.asarray(m_gate)))),
            "virtual_gate_rmse": float(np.sqrt(np.mean((np.asarray(v_g) - np.asarray(m_gate)) ** 2))),
            "virtual_u_mae": float(np.mean(np.abs(np.asarray(v_u) - np.asarray(m_benefit)))),
            "cosine_gate_mae": float(np.mean(np.abs(np.asarray(cos_g) - np.asarray(m_gate)))),
        },
        "acceptance_agreement": {
            # does the virtual gate's accept/reject match the measured gate's?
            "virtual_accept_frac": float(np.mean(np.asarray(v_g) > 0)),
            "measured_accept_frac": float(np.mean(np.asarray(m_gate) > 0)),
            "agreement": float(np.mean(np.sign(np.asarray(v_g)) == np.sign(np.asarray(m_gate)))),
        },
        "stability_under_cv_swap": {
            "spearman_gate": spearman(v_g, v_g_swap),
            "pearson_gate": pearson(v_g, v_g_swap),
            "sign_flip_frac": float(np.mean(np.sign(np.asarray(v_g)) !=
                                           np.sign(np.asarray(v_g_swap)))),
        },
        "n_groups": len(groups),
        "details": details,
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    # console summary
    c = report["correlations"]
    print("== P2 GUE validity ==")
    for k, v in c.items():
        print(f"  {k}: pearson={v['pearson']:.3f} spearman={v['spearman']:.3f}")
    pe = report["prediction_error"]
    for k, v in pe.items():
        print(f"  {k}={v:.4f}")
    aa = report["acceptance_agreement"]
    print(f"  accept agreement={aa['agreement']:.3f} "
          f"(virtual {aa['virtual_accept_frac']:.2f} vs measured {aa['measured_accept_frac']:.2f})")
    st = report["stability_under_cv_swap"]
    print(f"  stability(spearman)={st['spearman_gate']:.3f} "
          f"sign_flip={st['sign_flip_frac']:.3f}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
