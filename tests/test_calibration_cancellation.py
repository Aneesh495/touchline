"""Exact reference controls for fixed-grid cancellation accounting."""
import unittest

import numpy as np


class CalibrationCancellationTests(unittest.TestCase):
    def test_exact_mass_accounting_and_distinct_support(self):
        from touchline.models.strata import calibration_cancellation

        y = np.array([1]*7+[0]*3+[1]*3+[0]*7)
        p = np.full(20, .5)
        r = calibration_cancellation(y, p, ["a"]*10+["b"]*10, min_support=11)
        row = r.bins[5]
        self.assertEqual(row.count, 20)
        self.assertAlmostEqual(row.underprediction_mass, 2)
        self.assertAlmostEqual(row.overprediction_mass, 2)
        self.assertAlmostEqual(r.pooled_ece, 0)
        self.assertAlmostEqual(r.stratified_ece, .2)
        self.assertAlmostEqual(r.cancellation_gap, .2)
        self.assertEqual(r.limited_support_fraction, 1)
        control = calibration_cancellation(y, p, ["a"]*20)
        self.assertEqual(control.cancellation_gap, 0)

    def test_boundaries_conservation_and_invalid_rows(self):
        from touchline.models.strata import calibration_cancellation

        y = np.array([1, 0, 1, 0, 1])
        p = np.array([0., .25, .25, 1., 1.])
        r = calibration_cancellation(y, p, ["x", "x", "y", "y", "y"], bins=4, min_support=3)
        self.assertEqual(sum(row.count for row in r.bins), len(y))
        self.assertAlmostEqual(r.pooled_ece, .5)
        self.assertAlmostEqual(r.stratified_ece, .6)
        self.assertAlmostEqual(r.cancellation_gap, .1)
        self.assertAlmostEqual(r.limited_support_fraction, .4)
        for bad in ([0, 2, 0, 1, 0], [0, 0, 1], [0, 1, float("nan"), 0, 1]):
            with self.assertRaises(ValueError):
                calibration_cancellation(np.array(bad), p, ["x"]*5)
