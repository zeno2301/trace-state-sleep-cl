#!/usr/bin/env python3
"""Incremental analysis for the GGC v2.0 series (results/review_ggc).

Produces, per benchmark:
  - per-method summary (ACC, BWT, forgetting, FWT, plasticity, buffer bytes,
    total FLOPs incl. GUE, GUE share, rollbacks, evictions, gate operations);
  - prospective-transfer S2-window statistics for the `pros_*` runs;
  - machine-readable JSON for reporting.
No statistical claims here; use compare_runs.py / compare_family.py for the
formal paired tests once the series is complete.
"""
from __future__ import annotations

import json
import math
import os
import statistics
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "results", "review_ggc")

BENCHMARKS = {
    "split_mnist": ["pilot", "main_mnist", "eqflops_mnist"],
    "permuted_mnist": ["main_permuted"],
    "split_cifar100_4t": ["main_cifar4", "ablation_cifar4"],
    "split_cifar100_coarse_10t": ["main_cifar_coarse", "prospective_coarse"],
}
MAIN_METHODS = ("uniform_sleep", "bts", "adaptive", "ggc")


def load_runs():
    runs = []
    for series in sorted(os.listdir(OUT)):
        sdir = os.path.join(OUT, series)
        if not os.path.isdir(sdir):
            continue
        for fn in sorted(os.listdir(sdir)):
            if not fn.endswith(".json"):
                continue
            try:
                with open(os.path.join(sdir, fn), encoding="utf-8") as f:
                    r = json.load(f)
                if "cfg" not in r:
                    continue
                r["_series"] = series
                r["_path"] = os.path.join(series, fn)
                runs.append(r)
            except (OSError, json.JSONDecodeError):
                continue
    return runs


def mean_sd(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    if not values:
        return None, None
    m = statistics.fmean(values)
    s = statistics.stdev(values) if len(values) > 1 else 0.0
    return m, s


def summarize_method(runs):
    m = {}
    for key in ("acc", "bwt", "forgetting", "plasticity", "forward_transfer"):
        vals = [r["metrics"].get(key) for r in runs]
        m[key + "_mean"], m[key + "_sd"] = mean_sd(vals)
    m["n_seeds"] = len({r["cfg"]["seed"] for r in runs})
    m["buffer_bytes_mean"], _ = mean_sd([r.get("buffer_bytes") for r in runs])
    m["total_flops_mean"], _ = mean_sd([r.get("total_flops") for r in runs])
    if runs[0].get("method_extras", {}).get("ggc_episodes") is not None:
        ex = [r["method_extras"] for r in runs]
        m["ggc_episodes_mean"], _ = mean_sd([e.get("ggc_episodes") for e in ex])
        m["ggc_rollbacks_total"] = sum(e.get("ggc_rollbacks", 0) for e in ex)
        m["ggc_evicted_total"] = sum(e.get("ggc_evicted", 0) for e in ex)
        m["ggc_gue_flops_mean"], _ = mean_sd([e.get("ggc_gue_flops", 0) for e in ex])
        ops = defaultdict(int)
        for e in ex:
            for rec in e.get("ggc_log", []):
                ops[rec.get("operation", "?")] += 1
        m["ggc_operations"] = dict(ops)
        gates = [g for e in ex for rec in e.get("ggc_log", [])
                 for g in rec.get("gates", [])]
        if gates:
            m["ggc_gate_positive_frac"] = (
                sum(1 for g in gates if g.get("gate", 0) > 0) / len(gates))
            m["ggc_gate_mean"] = statistics.fmean(g.get("gate", 0.0) for g in gates)
        sleep_flops = [r["phases"][p]["sleep"]["flops"]
                       for r in runs for p in range(len(r["phases"]))
                       if r["phases"][p]["sleep"]]
        m["sleep_flops_mean"], _ = mean_sd(sleep_flops)
    return m


def prospective_s2(runs, s2_tasks):
    """Accuracy inside the S2 window: mean of A[t, j] for t, j in S2 window,
    plus the final row restricted to S2, and window BWT (forgetting within)."""
    rows, final = [], []
    for r in runs:
        A = r["acc_matrix"]
        T = len(A)
        # S2 window = the last len(s2_tasks) rows (runs are S1+S2 sequences)
        start = T - len(s2_tasks)
        if start < 1:
            continue
        window = [A[t][j] for t in range(start, T) for j in range(start, T)]
        rows.append(sum(window) / len(window))
        final.append(sum(A[T - 1][j] for j in range(start, T)) / len(s2_tasks))
    r_mean, r_sd = mean_sd(rows)
    f_mean, f_sd = mean_sd(final)
    return {"n": len(rows), "window_acc_mean": r_mean, "window_acc_sd": r_sd,
            "final_s2_acc_mean": f_mean, "final_s2_acc_sd": f_sd}


def main():
    runs = load_runs()
    report = {"generated_by": "analyze_ggc_v2.py", "benchmarks": {}, "prospective": {}}
    for bench, series in BENCHMARKS.items():
        bench_runs = [r for r in runs if r["_series"] in series]
        per_method = {}
        for method in sorted({r["cfg"]["method"] for r in bench_runs}):
            sub = [r for r in bench_runs if r["cfg"]["method"] == method]
            # only main-protocol runs (no ablation tags) for the headline table
            sub_main = [r for r in sub if not str(r["cfg"].get("tag", "")).startswith(("ab_", "pros_", "eq"))]
            for label, group in (("all", sub), ("main", sub_main)):
                if not group:
                    continue
                key = f"{method}" if label == "all" else f"{method}_main"
                per_method[key] = summarize_method(group)
        report["benchmarks"][bench] = per_method
    # prospective: S2 windows (4 tasks each)
    for series, s2 in (("prospective_cifar4", 4), ("prospective_cifar4_alt", 4),
                       ("prospective_coarse", 4)):
        sub = [r for r in runs if r["_series"] == series]
        if not sub:
            continue
        out = {}
        for method in sorted({r["cfg"]["method"] for r in sub}):
            out[method] = prospective_s2([r for r in sub
                                          if r["cfg"]["method"] == method], s2)
        report["prospective"][series] = out
    out_path = os.path.join(ROOT, "results", "review_ggc_summary.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    # console table
    for bench, per in report["benchmarks"].items():
        print(f"\n== {bench} ==")
        print(f"{'method':<28}{'n':>3}{'ACC':>12}{'BWT':>12}{'F':>10}{'FWT':>10}"
              f"{'bufMB':>9}{'FLOPs':>12}")
        for name, s in per.items():
            if "acc_mean" not in s or s["acc_mean"] is None:
                continue
            print(f"{name:<28}{s['n_seeds']:>3}"
                  f"{s['acc_mean']:>9.4f}±{s['acc_sd'] or 0:<3.3f}"
                  f"{(s.get('bwt_mean') or float('nan')):>9.4f}"
                  f"{(s.get('forgetting_mean') or float('nan')):>9.4f}"
                  f"{(s.get('forward_transfer_mean') or float('nan')):>9.4f}"
                  f"{((s.get('buffer_bytes_mean') or 0) / 1e6):>9.3f}"
                  f"{(s.get('total_flops_mean') or 0):>12.2e}")
            if s.get("ggc_operations"):
                print(f"{'  ggc ops':<28} {s['ggc_operations']} "
                      f"rollbacks={s.get('ggc_rollbacks_total')} "
                      f"evicted={s.get('ggc_evicted_total')} "
                      f"gue_flops={s.get('ggc_gue_flops_mean', 0):.2e}")
    for series, out in report["prospective"].items():
        print(f"\n== prospective {series} ==")
        for method, s in out.items():
            print(f"  {method:<12} n={s['n']} window_acc={s['window_acc_mean']} "
                  f"final_s2={s['final_s2_acc_mean']}")
    print(f"\n-> {out_path}")


if __name__ == "__main__":
    main()
