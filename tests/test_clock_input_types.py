"""Malformed clock values must fail before they enter ordered event data."""

import unittest

from touchline.domain.clock import MatchClock, Period, PeriodKind


class ClockInputTypes(unittest.TestCase):
    def test_noninteger_seconds_rejected(self):
        for value in (True, 1.5, float("nan"), float("inf"), "1"):
            for field in ("second", "added"):
                with self.subTest(value=value, field=field), self.assertRaises(ValueError):
                    values = {"second": 0, "added": 0}
                    values[field] = value
                    MatchClock(PeriodKind.FIRST_HALF, **values)

    def test_noninteger_period_rejected(self):
        for value in (True, 1.5, float("nan"), "1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Period(PeriodKind.FIRST_HALF, value)

    def test_integer_clock_remains_valid(self):
        self.assertEqual(MatchClock(PeriodKind.FIRST_HALF, 60).display(), "1")
        self.assertEqual(Period(PeriodKind.FIRST_HALF, 1).number, 1)
