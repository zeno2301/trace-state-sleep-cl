#!/usr/bin/env python3
"""Plot online joint-training metrics and final held-out ACC across independent seeds."""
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
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(expand_paths(args.inputs), min_seeds=5)
        groups = [g for g in report["groups"] if g["configuration"]["method"] == "joint"]
        if report["errors"] or len(groups) != 1 or groups[0]["issues"]:
            raise ValueError("select one valid joint configuration with at least five seeds")
        group = groups[0]
        if group["configuration"].get("eval_split") != "validation":
            raise ValueError("requires validation evaluation")
        records = []
        for item in group["runs"]:
            with open(item["path"], encoding="utf-8") as f:
                records.append(json.load(f))
        if any(len(r["phases"]) != 1 for r in records):
            raise ValueError("expected one joint training phase")
        n_epochs = len(records[0]["phases"][0]["wake"].get("epochs", []))
        if n_epochs < 1 or any(len(r["phases"][0]["wake"].get("epochs", [])) != n_epochs for r in records):
            raise ValueError("inconsistent or missing epoch histories")
        ce = [[r["phases"][0]["wake"]["epochs"][i]["fresh_ce"] for r in records] for i in range(n_epochs)]
        acc = [[r["phases"][0]["wake"]["epochs"][i]["fresh_accuracy"] for r in records] for i in range(n_epochs)]
        final = [r["metrics"]["acc"] for r in records]
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 4))
        x = list(range(1, n_epochs + 1))
        for ax, vals, label in ((axes[0], ce, "Online train CE"), (axes[1], acc, "Online train accuracy")):
            ax.errorbar(x, [statistics.mean(v) for v in vals], yerr=[statistics.stdev(v) for v in vals],
                        marker="o", capsize=3, label=label)
            ax.set_xticks(x)
            ax.set_xlabel("Joint training epoch")
            ax.grid(alpha=.25)
        axes[1].errorbar([n_epochs], [statistics.mean(final)], yerr=[statistics.stdev(final)],
                         marker="D", capsize=3, label="Final validation ACC")
        axes[0].set_ylabel("Cross-entropy (nats)")
        axes[1].set_ylabel("Accuracy (fraction)")
        axes[1].set_ylim(0, 1)
        for ax in axes:
            ax.legend(fontsize=8)
        fig.suptitle(f"{group['configuration']['dataset']} · joint · n={len(records)} · mean ± sample SD")
        fig.tight_layout()
        fig.savefig(args.output, dpi=150)
        plt.close(fig)
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
