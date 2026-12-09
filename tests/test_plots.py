import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from plot_training_diagnostics import main as plot_training
from plot_threshold_sensitivity import main as plot_thresholds
from plot_joint_epochs import main as plot_joint


class PlotTest(unittest.TestCase):
    def write_run(self, root, seed, method="er"):
        path = root / f"{method}_{seed}.json"
        path.write_text(json.dumps({
            "cfg": {"dataset": "synthetic", "method": method, "seed": seed,
                    "eval_split": "validation"},
            "device": "cpu", "metrics": {"acc": 0.5},
            "acc_matrix": [[0.5, 0.0], [0.4, 0.6]],
            "phases": [{"wake": {"epochs": [{"fresh_ce": 1.0, "fresh_accuracy": 0.4}]}},
                       {"wake": {"epochs": [{"fresh_ce": 0.8, "fresh_accuracy": 0.6}]}}]
        }))
        return path

    def test_training_plot_requires_five_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in range(4):
                self.write_run(root, seed)
            output = root / "plot.png"
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(plot_training([str(root), "--method", "er", "--output", str(output)]), 1)
            self.write_run(root, 4)
            self.assertEqual(plot_training([str(root), "--method", "er", "--output", str(output)]), 0)
            self.assertTrue(output.exists())

    def test_joint_plot_uses_final_validation_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in range(5):
                path = self.write_run(root, seed, "joint")
                run = json.loads(path.read_text())
                run["phases"] = run["phases"][:1]
                run["phases"][0]["wake"]["epochs"].append({"fresh_ce": 0.5, "fresh_accuracy": 0.7})
                path.write_text(json.dumps(run))
            output = root / "joint.png"
            self.assertEqual(plot_joint([str(root), "--output", str(output)]), 0)
            self.assertTrue(output.exists())

    def test_training_plot_accepts_multiple_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in range(5):
                path = self.write_run(root, seed)
                run = json.loads(path.read_text())
                for phase in run["phases"]:
                    phase["wake"]["epochs"].append({"fresh_ce": 0.5, "fresh_accuracy": 0.7})
                path.write_text(json.dumps(run))
            output = root / "multi.png"
            self.assertEqual(plot_training([str(root), "--method", "er", "--output", str(output)]), 0)
            self.assertTrue(output.exists())

    def test_threshold_plot_rejects_missing_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seed in range(5):
                self.write_run(root, seed, "adaptive")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(plot_thresholds([str(root), "--output", str(root / "plot.png")]), 1)


if __name__ == "__main__":
    unittest.main()
