#!/usr/bin/env python3
"""Audit run JSONs by exact recorded configuration and independent seed.

This is an inventory, not proof that historical files used the same code version.
Input paths may be files, directories, or quoted glob patterns. Summary JSONs
without cfg and metrics are ignored; malformed run files cause a nonzero exit.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys

# These fields describe the output location/name or the independent replicate.
IGNORED_CONFIG_FIELDS = frozenset({"seed", "tag", "out_dir"})


def expand_paths(inputs):
    paths = set()
    for pattern in inputs:
        matches = glob.glob(pattern)
        if not matches:
            raise ValueError(f"input not found: {pattern}")
        for match in matches:
            path = Path(match)
            if path.is_dir():
                paths.update(path.glob("*.json"))
            elif path.is_file():
                paths.add(path)
    return sorted(paths)


def bootstrap_ci(values, resamples=10000):
    """Percentile bootstrap over runs, deterministic for a given input order."""
    rng = random.Random(20261208)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n
                   for _ in range(resamples))
    return [means[int(0.025 * (resamples - 1))],
            means[int(0.975 * (resamples - 1))]]


def audit(paths, min_seeds=5):
    groups = {}
    skipped = []
    errors = []
    for path in paths:
        try:
            with open(path, encoding="utf-8") as f:
                run = json.load(f)
            if not isinstance(run, dict):
                raise ValueError("expected a JSON object")
            if "cfg" not in run and "metrics" not in run:
                skipped.append(str(path))
                continue
            cfg, metrics = run["cfg"], run["metrics"]
            if not isinstance(cfg, dict) or not isinstance(metrics, dict):
                raise ValueError("cfg and metrics must be objects")
            seed = cfg["seed"]
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError("seed must be an integer")
            for key in ("dataset", "method"):
                if not isinstance(cfg[key], str) or not cfg[key]:
                    raise ValueError(f"{key} must be a nonempty string")
            acc = metrics["acc"]
            if isinstance(acc, bool) or not isinstance(acc, (int, float)) or not math.isfinite(acc) or not 0 <= acc <= 1:
                raise ValueError("ACC must be a finite number in [0, 1]")
            config = {k: v for k, v in cfg.items() if k not in IGNORED_CONFIG_FIELDS}
            # Device is part of the actual execution conditions even if the CLI
            # config was identical. Missing metadata is not silently filled in.
            identity = {"cfg": config, "device": run.get("device"),
                        "environment": run.get("environment")}
            key = json.dumps(identity, sort_keys=True, separators=(",", ":"), allow_nan=False)
            group = groups.setdefault(key, {"configuration": config, "device": run.get("device"),
                                             "environment": run.get("environment"), "runs": []})
            group["runs"].append({"path": str(path), "seed": seed, "acc": acc,
                                  "tag": cfg.get("tag"), "out_dir": cfg.get("out_dir")})
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append({"path": str(path), "error": str(exc)})

    output = []
    for key, group in sorted(groups.items()):
        group["id"] = hashlib.sha256(key.encode()).hexdigest()[:12]
        runs = sorted(group["runs"], key=lambda r: (r["seed"], r["path"]))
        group["runs"] = runs
        seeds = [r["seed"] for r in runs]
        group["duplicate_seeds"] = sorted(s for s in set(seeds) if seeds.count(s) > 1)
        group["n_unique_seeds"] = len(set(seeds))
        group["issues"] = []
        if group["duplicate_seeds"]:
            group["issues"].append("duplicate seeds; resolve duplicates before aggregation")
        if len(set(seeds)) < min_seeds:
            group["issues"].append(f"fewer than {min_seeds} unique seeds")
        # Never silently pick a duplicate or count it as an independent run.
        group["acc_summary"] = None
        if not group["duplicate_seeds"]:
            values = [r["acc"] for r in runs]
            group["acc_summary"] = {
                "n": len(values), "mean": statistics.mean(values),
                "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
                "bootstrap_percentile_95_ci": bootstrap_ci(values) if len(values) >= 5 else None,
            }
        output.append(group)
    return {"schema_version": 1, "min_seeds": min_seeds,
            "excluded_cfg_fields": sorted(IGNORED_CONFIG_FIELDS),
            "notes": ["Exact recorded config and device equality does not establish identical code or environment.",
                      "Missing config fields remain distinct from explicitly recorded defaults.",
                      "ACC values are as recorded and may be rounded; CI is a descriptive percentile bootstrap over runs, not a paired comparison or non-inferiority test.",
                      "Tags are retained in the manifest but excluded from grouping; duplicates must be resolved manually."],
            "groups": output, "skipped_non_run_files": skipped, "errors": errors}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", help="files, directories, or quoted glob patterns")
    parser.add_argument("--min-seeds", type=int, default=5)
    parser.add_argument("--output", help="write manifest JSON here instead of stdout")
    parser.add_argument("--strict", action="store_true", help="fail if any group has duplicates or too few seeds")
    args = parser.parse_args(argv)
    if args.min_seeds < 1:
        parser.error("--min-seeds must be positive")
    try:
        paths = expand_paths(args.inputs)
    except ValueError as exc:
        parser.error(str(exc))
    report = audit(paths, args.min_seeds)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 1 if (report["errors"] or not report["groups"] or
                 (args.strict and any(g["issues"] for g in report["groups"]))) else 0


if __name__ == "__main__":
    raise SystemExit(main())
