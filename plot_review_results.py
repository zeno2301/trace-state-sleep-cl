#!/usr/bin/env python3
"""Plot per-seed ACC and descriptive bootstrap intervals from audited run JSONs."""
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from audit_runs import audit, expand_paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="run files, directories or quoted globs")
    parser.add_argument("--output", required=True)
    parser.add_argument("--title", default="Exploratory ACC on validation")
    args = parser.parse_args(argv)
    try:
        report = audit(expand_paths(args.inputs), min_seeds=5)
        groups = report["groups"]
        if report["errors"] or not groups or any(g["issues"] for g in groups):
            raise ValueError("invalid, duplicate, or fewer than five seeds in a group")
        methods = [g["configuration"]["method"] for g in groups]
        if len(set(methods)) != len(methods):
            raise ValueError("multiple configuration groups share a method name; choose explicit inputs")
        datasets = {g["configuration"]["dataset"] for g in groups}
        splits = {g["configuration"].get("eval_split", "unknown") for g in groups}
        seed_sets = {tuple(r["seed"] for r in g["runs"]) for g in groups}
        if len(datasets) != 1 or len(splits) != 1 or len(seed_sets) != 1:
            raise ValueError("groups must use the same dataset, recorded split, and seed set")
        groups.sort(key=lambda g: g["configuration"]["method"])
        fig, ax = plt.subplots(figsize=(9, 5))
        for i, group in enumerate(groups):
            values = group["runs"]
            summary = group["acc_summary"]
            ci = summary["bootstrap_percentile_95_ci"]
            ax.vlines(i, ci[0], ci[1], color="#1c5280", linewidth=2)
            ax.hlines(ci, i - .07, i + .07, color="#1c5280", linewidth=2)
            ax.scatter([i], [summary["mean"]], marker="D", color="#1c5280", zorder=4)
            n = len(values)
            offsets = [(.30 * j / (n - 1) - .15) if n > 1 else 0 for j in range(n)]
            ax.scatter([i + x for x in offsets], [r["acc"] for r in values],
                       facecolors="none", edgecolors="#b83232", zorder=3)
        ax.set_xticks(range(len(groups)), [g["configuration"]["method"] for g in groups], rotation=15)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Final ACC (fraction; 0–1)")
        ax.set_title(args.title)
        ax.grid(axis="y", alpha=.25)
        fig.text(.5, .02, f"{next(iter(datasets))} · split: {next(iter(splits))} · "
                 f"n={len(next(iter(seed_sets)))} seeds per method · circles: runs; "
                 "diamonds: means; bars: 95% percentile bootstrap CI", ha="center", fontsize=8)
        fig.tight_layout(rect=(0, .07, 1, 1))
        fig.savefig(args.output, dpi=150)
        plt.close(fig)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
