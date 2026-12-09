#!/usr/bin/env python3
"""Plot validation ACC and targeted decision rates across a complete threshold grid."""
import argparse
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_runs import audit, expand_paths


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="run files, directories or quoted globs")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        report = audit(expand_paths(args.inputs), min_seeds=5)
        groups = report["groups"]
        if report["errors"] or not groups or any(g["issues"] for g in groups):
            raise ValueError("invalid runs, duplicated seeds or fewer than five seeds")
        cells, base, reference_seeds, reference_environment = {}, None, None, None
        for group in groups:
            cfg = group["configuration"]
            if cfg.get("method") != "adaptive" or cfg.get("eval_split") != "validation":
                raise ValueError("all runs must be adaptive on validation")
            theta, floor = cfg["adaptive_theta"], cfg["adaptive_floor"]
            rest = {k: v for k, v in cfg.items() if k not in ("adaptive_theta", "adaptive_floor")}
            seeds = tuple(x["seed"] for x in group["runs"])
            if base is None:
                base, reference_seeds, reference_environment = rest, seeds, group["environment"]
            if rest != base or seeds != reference_seeds or group["environment"] != reference_environment:
                raise ValueError("all cells must share the same non-threshold config, seed set and environment")
            if (theta, floor) in cells:
                raise ValueError("duplicate threshold cell")
            choices = []
            for r in group["runs"]:
                with open(r["path"], encoding="utf-8") as f:
                    decisions = json.load(f).get("method_extras", {}).get("decisions", [])
                if not decisions or any(d.get("sleep_policy") not in ("uniform", "targeted") for d in decisions):
                    raise ValueError(f"missing or invalid policy decisions: {r['path']}")
                choices.extend(d["sleep_policy"] == "targeted" for d in decisions)
            cells[theta, floor] = (group["acc_summary"]["mean"],
                                    group["acc_summary"]["sample_sd"],
                                    sum(choices) / len(choices))
        thetas = sorted({k[0] for k in cells})
        floors = sorted({k[1] for k in cells})
        if len(cells) != len(thetas) * len(floors):
            raise ValueError("threshold grid is incomplete")
        means = np.array([[cells[t, f][0] for t in thetas] for f in floors])
        rates = np.array([[cells[t, f][2] for t in thetas] for f in floors])
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
        for ax, data, title in zip(axes, [means, rates], ["Final ACC, mean ± SD", "Targeted decision fraction"]):
            im = ax.imshow(data, vmin=0, vmax=1, cmap="Blues", origin="lower", aspect="auto")
            fig.colorbar(im, ax=ax, fraction=.046, pad=.04)
            ax.set_xticks(range(len(thetas)), [str(t) for t in thetas])
            ax.set_yticks(range(len(floors)), [str(f) for f in floors])
            ax.set_xlabel("adaptive θ")
            ax.set_ylabel("adaptive floor")
            ax.set_title(title)
            for i, floor in enumerate(floors):
                for j, theta in enumerate(thetas):
                    mean, sd, rate = cells[theta, floor]
                    label = f"{mean:.3f}\n± {sd:.3f}" if ax is axes[0] else f"{rate:.2f}"
                    ax.text(j, i, label, ha="center", va="center", color="white" if data[i, j] > .5 else "black")
        fig.suptitle(f"Exploratory {base['dataset']} validation; n={len(reference_seeds)} seeds per cell")
        fig.tight_layout()
        fig.savefig(args.output, dpi=150)
        plt.close(fig)
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
