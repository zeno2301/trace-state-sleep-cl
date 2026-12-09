#!/usr/bin/env python3
"""Aggregate results/*.json into a markdown comparison table."""
from __future__ import annotations

import glob
import json
import os
import sys


def main() -> None:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "*.json"))):
        with open(path) as f:
            r = json.load(f)
        if "metrics" not in r:
            continue  # skip _summary.json etc.
        m = r["metrics"]
        wall = sum(
            p.get("prepare", {}).get("wall_s", 0.0) + p["wake"]["wall_s"] + (p["sleep"]["wall_s"] if p["sleep"] else 0.0)
            for p in r["phases"]
        )
        tag = r["cfg"].get("tag", "")
        rows.append(
            (
                r["cfg"]["dataset"],
                r["cfg"]["method"] + (f"+{tag}" if tag else ""),
                r["cfg"]["seed"],
                m["acc"],
                m["bwt"],
                m["forgetting"],
                m["plasticity"],
                r["buffer_bytes"] / 1e6,
                r["total_flops"],
                wall,
            )
        )

    if not rows:
        print(f"no results in {out_dir}/")
        return

    rows.sort(key=lambda x: (x[0], x[1], x[2]))
    print("| dataset | method | seed | ACC | BWT | Forget | Plastic | buf MB "
          "| total FLOPs | wall s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    def fmt(value, signed=False):
        return "n/a" if value is None else (f"{value:+.4f}" if signed else f"{value:.4f}")

    for ds, me, sd, acc, bwt, fg, pl, mb, fl, wt in rows:
        print(f"| {ds} | {me} | {sd} | {acc:.4f} | {fmt(bwt, True)} | {fmt(fg)} "
              f"| {fmt(pl)} | {mb:.3f} | {fl:.3e} | {wt:.1f} |")


if __name__ == "__main__":
    main()
