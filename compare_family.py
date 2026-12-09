#!/usr/bin/env python3
"""Run a declared family of paired comparisons and apply Holm correction.

The JSON input is an object with `comparisons`, a nonempty array of objects:
  {"name": "...", "a": ["quoted-glob-or-file", ...],
   "b": ["quoted-glob-or-file", ...], "allow_difference": ["method", ...]}
Declare the family and endpoints before looking at confirmatory results. This
script cannot establish that model selection avoided the test set.
"""
import argparse
import json
import sys

from compare_runs import compare, get_group


def holm(p_values):
    """Holm step-down adjusted p-values in the original hypothesis order."""
    if any(not isinstance(p, (int, float)) or not 0 <= p <= 1 for p in p_values):
        raise ValueError("p-values must be numbers in [0, 1]")
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(order)
    maximum = 0.0
    for rank, i in enumerate(order):
        maximum = max(maximum, (len(order) - rank) * p_values[i])
        adjusted[i] = min(1.0, maximum)
    return adjusted


def run_family(spec, min_pairs=5):
    if not isinstance(min_pairs, int) or isinstance(min_pairs, bool) or not 2 <= min_pairs <= 20:
        raise ValueError("minimum pairs must be an integer from 2 to 20")
    if not isinstance(spec, dict) or not isinstance(spec.get("comparisons"), list) or not spec["comparisons"]:
        raise ValueError("input must contain a nonempty comparisons array")
    rows = []
    names = set()
    for item in spec["comparisons"]:
        if not isinstance(item, dict):
            raise ValueError("each comparison must be an object")
        name, a, b = item.get("name"), item.get("a"), item.get("b")
        allowed = item.get("allow_difference", [])
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("comparison names must be nonempty and unique")
        if not all(isinstance(x, list) and all(isinstance(v, str) and v for v in x)
                   for x in (a, b, allowed)) or not a or not b:
            raise ValueError("a, b and allow_difference must be arrays of strings; a and b cannot be empty")
        names.add(name)
        result = compare(get_group(a), get_group(b), allowed)
        if result["n"] < min_pairs:
            raise ValueError(f"{name}: {result['n']} paired seeds; at least {min_pairs} required")
        rows.append({"name": name, **result})
    adjusted = holm([r["two_sided_exact_sign_flip_p"] for r in rows])
    for row, p in zip(rows, adjusted):
        row["holm_adjusted_p"] = p
    return {"family_size": len(rows), "adjustment": "Holm step-down",
            "comparisons": rows,
            "notes": ["Family must be declared before confirmatory analysis; correction does not repair selection bias or invalid assumptions.",
                      "Each result is a paired two-sided sign-flip test, assuming exchangeability; bootstrap intervals are not multiplicity-adjusted."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", help="comparison family JSON")
    parser.add_argument("--output", help="output JSON; stdout by default")
    parser.add_argument("--min-pairs", type=int, default=5,
                        help="minimum matched seeds per comparison (default: 5; 2–20)")
    args = parser.parse_args(argv)
    try:
        with open(args.spec, encoding="utf-8") as f:
            report = run_family(json.load(f), min_pairs=args.min_pairs)
        text = json.dumps(report, indent=2, allow_nan=False) + "\n"
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(text)
        else:
            print(text, end="")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
