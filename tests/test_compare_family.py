import unittest
from unittest.mock import patch

from compare_family import holm, run_family


class CompareFamilyTest(unittest.TestCase):
    def test_holm_unsorted_and_ties(self):
        got = holm([0.04, 0.01, 0.03, 0.03])
        for x, y in zip(got, [0.09, 0.04, 0.09, 0.09]):
            self.assertAlmostEqual(x, y)
        self.assertEqual(holm([0.8, 1.0]), [1, 1])
        self.assertEqual(holm([]), [])
        for bad in ([-0.1], [1.1], [float("nan")]):
            with self.assertRaises(ValueError):
                holm(bad)

    def test_family_requires_five_pairs_by_default(self):
        spec = {"comparisons": [{"name": "a-b", "a": ["a"], "b": ["b"]}]}
        with patch("compare_family.get_group", return_value={}), \
             patch("compare_family.compare", return_value={"n": 3, "two_sided_exact_sign_flip_p": 0.5}):
            with self.assertRaises(ValueError):
                run_family(spec)
            self.assertEqual(run_family(spec, min_pairs=3)["family_size"], 1)
        with self.assertRaises(ValueError):
            run_family(spec, min_pairs=1)

    def test_rejects_invalid_families(self):
        for spec in ({}, {"comparisons": []}, {"comparisons": [None]},
                     {"comparisons": [{"name": "a", "a": "glob", "b": []}]}):
            with self.assertRaises(ValueError):
                run_family(spec)


if __name__ == "__main__":
    unittest.main()
