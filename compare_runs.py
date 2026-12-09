#!/usr/bin/env python3
"""Compare two preselected, exactly paired run groups (ACC, A minus B).

Use quoted globs and explicitly allow each differing config field. This tool does
not select the best method or correct for multiple comparisons. Verify provenance
and pre-register comparisons before interpreting exploratory results as evidence.
"""
import argparse
import itertools
import json
import statistics
import sys

from audit_runs import audit, bootstrap_ci, expand_paths


def get_group(patterns):
    report = audit(expand_paths(patterns))
    if report["errors"] or len(report["groups"]) != 1:
        raise ValueError("each side must contain exactly one valid configuration group")
    group = report["groups"][0]
    if group["duplicate_seeds"]:
        raise ValueError("duplicate seed within a group")
    return group


def compare(a, b, allowed):
    ca, cb = a["configuration"], b["configuration"]
    missing = object()
    diff = {key: {"a": ca.get(key, "<missing>"), "b": cb.get(key, "<missing>")}
            for key in sorted(ca.keys() | cb.keys())
            if ca.get(key, missing) != cb.get(key, missing)}
    if set(diff) != set(allowed):
        raise ValueError(f"config differences {sorted(diff)} must exactly match allowed fields {sorted(allowed)}")
    if a["device"] != b["device"] or a["environment"] != b["environment"]:
        raise ValueError("recorded device or environment differs")
    ra, rb = {r["seed"]: r for r in a["runs"]}, {r["seed"]: r for r in b["runs"]}
    if set(ra) != set(rb):
        raise ValueError(f"seed sets differ: A={sorted(ra)}, B={sorted(rb)}")
    seeds = sorted(ra)
    if not 2 <= len(seeds) <= 20:
        raise ValueError("exact sign-flip test requires 2 to 20 paired seeds")
    diffs = [ra[s]["acc"] - rb[s]["acc"] for s in seeds]
    observed = abs(sum(diffs))
    # Exact two-sided paired randomization test under exchangeability of labels.
    extreme = sum(abs(sum(x * sign for x, sign in zip(diffs, signs))) >= observed - 1e-12
                  for signs in itertools.product((-1, 1), repeat=len(diffs)))
    return {"n": len(seeds), "seeds": seeds, "configuration_differences": diff,
            "pairs": [{"seed": s, "a_path": ra[s]["path"], "b_path": rb[s]["path"],
                       "acc_a": ra[s]["acc"], "acc_b": rb[s]["acc"], "difference_a_minus_b": d}
                      for s, d in zip(seeds, diffs)],
            "mean_difference": statistics.mean(diffs),
            "sd_difference": statistics.stdev(diffs),
            "bootstrap_percentile_95_ci": bootstrap_ci(diffs) if len(diffs) >= 5 else None,
            "two_sided_exact_sign_flip_p": extreme / 2 ** len(diffs),
            "notes": ["Exploratory unless comparison and selection were prespecified.",
                      "Sign-flip test requires exchangeability under the null; same seed alone does not guarantee matching RNG trajectories.",
                      "CI is a percentile bootstrap over paired runs; small samples can have poor coverage.",
                      "No multiplicity adjustment; no claim of equivalence or non-inferiority follows from a nonsignificant p-value.",
                      "Recorded configuration and environment cannot establish historical code provenance; check manually."]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", nargs="+", required=True, help="paths or quoted globs for A")
    parser.add_argument("--b", nargs="+", required=True, help="paths or quoted globs for B")
    parser.add_argument("--allow-difference", action="append", default=[], metavar="CFG_FIELD",
                        help="explicitly acknowledge a differing configuration field; repeat as needed")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    try:
        result = compare(get_group(args.a), get_group(args.b), args.allow_difference)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text)
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
