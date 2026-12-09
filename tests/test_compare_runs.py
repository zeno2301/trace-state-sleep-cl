import unittest

from compare_runs import compare


def group(method, values, **settings):
    return {"configuration": {"dataset": "synthetic", "method": method, **settings},
            "device": "cpu", "environment": None,
            "runs": [{"seed": seed, "acc": acc, "path": f"{method}_{seed}"}
                     for seed, acc in enumerate(values)]}


class CompareTest(unittest.TestCase):
    def test_exact_sign_flip_and_pairs(self):
        a, b = group("a", [0.6] * 5), group("b", [0.5] * 5)
        r = compare(a, b, ["method"])
        self.assertEqual(r["n"], 5)
        self.assertAlmostEqual(r["mean_difference"], 0.1)
        self.assertAlmostEqual(r["two_sided_exact_sign_flip_p"], 2 / 32)
        self.assertEqual(r["seeds"], list(range(5)))
        self.assertEqual(len(r["bootstrap_percentile_95_ci"]), 2)

    def test_explicit_configuration_differences(self):
        a = group("a", [0.5, 0.6], epochs=2)
        b = group("b", [0.5, 0.6], epochs=3)
        with self.assertRaises(ValueError):
            compare(a, b, ["method"])
        self.assertEqual(compare(a, b, ["method", "epochs"])["two_sided_exact_sign_flip_p"], 1)

    def test_unmatched_seed_or_device_rejected(self):
        a, b = group("a", [0.5, 0.6]), group("b", [0.5])
        with self.assertRaises(ValueError):
            compare(a, b, ["method"])
        b = group("b", [0.5, 0.6])
        b["device"] = "cuda"
        with self.assertRaises(ValueError):
            compare(a, b, ["method"])


if __name__ == "__main__":
    unittest.main()
