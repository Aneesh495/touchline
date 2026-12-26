"""Missing frozen predictions retain their planned match weight."""
import itertools
import unittest
from fractions import Fraction

from touchline.experiments.selection_confirmation import match_brier_completion_bounds


class MatchBrierCompletionTests(unittest.TestCase):
    def test_endpoint_completions_and_equal_match_weight(self):
        y = [0, 1, 1, 0]
        groups = ["a", "a", "a", "b"]
        a = [0.0, None, 0.5, None]
        b = [1.0, 1.0, 0.5, 0.0]
        results = []
        for x, z in itertools.product((0,1), repeat=2):
            results.append((Fraction(-1+(1-x)**2, 3)+z*z)/2)
        r = match_brier_completion_bounds(y, groups, a, b)
        self.assertEqual(Fraction(r["lower_exact"]), min(results))
        self.assertEqual(Fraction(r["upper_exact"]), max(results))
        self.assertEqual(r["strict_direction"], 0)
        self.assertEqual(r["missing_predictions"], 2)

    def test_complete_one_sided_and_all_missing_controls(self):
        r = match_brier_completion_bounds([0,1], ["a","b"], [0,1], [1,0])
        self.assertEqual((r["lower_exact"],r["upper_exact"],r["strict_direction"]),("-1","-1",-1))
        r = match_brier_completion_bounds([0], ["a"], [0.5], [None])
        self.assertEqual((r["lower_exact"],r["upper_exact"]),("-3/4","1/4"))
        r = match_brier_completion_bounds([0], ["a"], [None], [None])
        self.assertEqual((r["lower_exact"],r["upper_exact"]),("-1","1"))
        for a in ([float("nan")], [1.1], [], ["0.5"]):
            with self.assertRaises(ValueError):
                match_brier_completion_bounds([0], ["a"], a, [None])
