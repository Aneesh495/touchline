"""Synthetic frozen probabilities: selection and confirmation must stay separate."""
import unittest

from touchline.experiments.selection_confirmation import frozen_match_selection_audit


class SelectionConfirmationTests(unittest.TestCase):
    def test_equal_match_score_and_no_confirmation_reselection(self):
        validation = ([1, 1, 1, 1], ["a", "a", "a", "b"])
        confirmation = ([1, 1], ["c", "d"])
        candidates = {"row_winner": ([1, 1, 1, 0], [1, 1]),
                      "match_winner": ([0.4, 0.4, 0.4, 1], [0, 0])}
        r = frozen_match_selection_audit(candidates, validation, confirmation)
        self.assertEqual(r["selected"], "match_winner")
        self.assertAlmostEqual(r["validation_equal_match_brier"], 0.18)
        self.assertEqual(r["confirmation_equal_match_brier"], 1)

    def test_overlap_and_invalid_probabilities_are_rejected(self):
        valid = ([0, 1], [1, 2])
        hold = ([0, 1], [3, 4])
        c = {"z": ([0, 1], [1, 0]), "a": ([0, 1], [0, 1])}
        self.assertEqual(frozen_match_selection_audit(c, valid, hold)["selected"], "a")
        with self.assertRaises(ValueError):
            frozen_match_selection_audit(c, valid, ([0, 1], [2, 3]))
        with self.assertRaises(ValueError):
            frozen_match_selection_audit({"a": ([float("nan"), 1], [0, 1])}, valid, hold)
