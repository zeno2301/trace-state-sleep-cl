import json
import tempfile
import unittest
from pathlib import Path

from audit_runs import audit, bootstrap_ci, expand_paths, main


class AuditRunsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_run(self, name, seed, acc=0.5, **changes):
        cfg = {"dataset": "split_mnist", "method": "er", "seed": seed,
               "epochs": 2, "tag": name, "out_dir": "results"}
        cfg.update(changes)
        path = self.root / (name + ".json")
        path.write_text(json.dumps({"cfg": cfg, "metrics": {"acc": acc}, "device": "cpu"}))
        return path

    def test_summary_and_manifest(self):
        paths = [self.write_run(str(i), i, 0.1 * i) for i in range(5)]
        result = audit(paths)
        self.assertEqual(len(result["groups"]), 1)
        group = result["groups"][0]
        self.assertEqual([x["seed"] for x in group["runs"]], list(range(5)))
        self.assertAlmostEqual(group["acc_summary"]["mean"], 0.2)
        self.assertAlmostEqual(group["acc_summary"]["sample_sd"], 0.158113883, places=7)
        self.assertEqual(len(group["acc_summary"]["bootstrap_percentile_95_ci"]), 2)
        self.assertEqual(group["issues"], [])
        self.assertEqual(bootstrap_ci([0.1, 0.2, 0.3, 0.4, 0.5]),
                         bootstrap_ci([0.1, 0.2, 0.3, 0.4, 0.5]))

    def test_duplicate_seed_not_aggregated(self):
        paths = [self.write_run("a", 0), self.write_run("b", 0)]
        group = audit(paths)["groups"][0]
        self.assertEqual(group["duplicate_seeds"], [0])
        self.assertIsNone(group["acc_summary"])
        self.assertEqual(main([str(self.root), "--strict", "--output", str(self.root / "out.json")]), 1)

    def test_distinct_or_missing_settings_not_mixed(self):
        a = self.write_run("a", 0)
        b = self.write_run("b", 1, epochs=3)
        c = self.write_run("c", 2, new_flag=False)
        self.assertEqual(len(audit([a, b, c])["groups"]), 3)

    def test_one_seed_has_no_sd_or_ci(self):
        summary = audit([self.write_run("a", 0)])["groups"][0]["acc_summary"]
        self.assertIsNone(summary["sample_sd"])
        self.assertIsNone(summary["bootstrap_percentile_95_ci"])

    def test_invalid_and_summary_files(self):
        good = self.write_run("good", 0)
        bad = self.write_run("bad", 1, float("nan"))
        summary = self.root / "_summary.json"
        summary.write_text('{"cells": []}')
        report = audit([good, bad, summary])
        self.assertEqual(len(report["errors"]), 1)
        self.assertEqual(report["skipped_non_run_files"], [str(summary)])
        self.assertEqual(main([str(bad), "--output", str(self.root / "out.json")]), 1)

    def test_input_expansion_deduplicates_paths(self):
        path = self.write_run("x", 0)
        self.assertEqual(expand_paths([str(path), str(self.root / "*.json")]), [path])
        with self.assertRaises(ValueError):
            expand_paths([str(self.root / "absent*.json")])


if __name__ == "__main__":
    unittest.main()
