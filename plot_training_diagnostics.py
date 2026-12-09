#!/usr/bin/env python3
"""Plot fresh-batch training curves and task-wise validation ACC from run JSONs."""
import argparse
import json
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from audit_runs import audit, expand_paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--method", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(expand_paths(args.inputs), min_seeds=5)
        matching = [g for g in report["groups"] if g["configuration"]["method"] == args.method]
        if report["errors"] or len(matching) != 1 or matching[0]["issues"]:
            raise ValueError("select one valid method/configuration group with at least five unique seeds")
        group = matching[0]
        if group["configuration"].get("eval_split") != "validation" or args.method == "joint":
            raise ValueError("requires sequential runs evaluated on validation, not joint")
        records = []
        for run in group["runs"]:
            with open(run["path"], encoding="utf-8") as f:
                records.append(json.load(f))
        n_tasks = len(records[0]["phases"])
        if not n_tasks or any(len(r["phases"]) != n_tasks for r in records):
            raise ValueError("inconsistent task counts")
        epoch_counts = [len(p["wake"].get("epochs", [])) for p in records[0]["phases"]]
        if any(count < 1 for count in epoch_counts) or any(
            [len(p["wake"].get("epochs", [])) for p in record["phases"]] != epoch_counts
            for record in records
        ):
            raise ValueError("every run must have the same nonzero number of logged epochs per task")
        ce, train_acc, val_acc, boundaries = [], [], [], []
        for t, count in enumerate(epoch_counts):
            for epoch in range(count):
                ce.append([r["phases"][t]["wake"]["epochs"][epoch]["fresh_ce"] for r in records])
                train_acc.append([r["phases"][t]["wake"]["epochs"][epoch]["fresh_accuracy"] for r in records])
            boundaries.append(len(ce))
            val_acc.append([statistics.mean(r["acc_matrix"][t][:t+1]) for r in records])
        xs = list(range(1, len(ce) + 1))
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        def line(ax, x_values, data, label):
            ax.errorbar(x_values, [statistics.mean(x) for x in data],
                        yerr=[statistics.stdev(x) for x in data], marker="o", capsize=3, label=label)
        line(axes[0], xs, ce, "Fresh-batch training CE")
        line(axes[1], xs, train_acc, "Fresh-batch training accuracy")
        line(axes[1], boundaries, val_acc, "Validation ACC after each task")
        axes[0].set_ylabel("Cross-entropy (nats)")
        axes[1].set_ylabel("Accuracy (fraction)")
        axes[1].set_ylim(0, 1)
        for ax in axes:
            ax.set_xlabel("Wake epoch (dotted lines mark task boundaries)")
            ax.set_xticks(boundaries, [str(x) for x in boundaries])
            for boundary in boundaries[:-1]:
                ax.axvline(boundary + 0.5, color="gray", linestyle=":", linewidth=0.8)
            ax.grid(alpha=.25)
            ax.legend(fontsize=8)
        fig.suptitle(f"{group['configuration']['dataset']} · {args.method} · n={len(records)} · mean ± sample SD")
        fig.tight_layout()
        fig.savefig(args.output, dpi=150)
        plt.close(fig)
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
