"""Malformed provider geometry must not become plausible pitch coordinates."""
import math
import unittest

from touchline.domain.geometry import AttackDirection, Pitch, Point


class GeometryBounds(unittest.TestCase):
    def test_nonfinite_extents_rejected(self):
        for value in (math.nan, math.inf, -math.inf, 0.0, -1.0):
            for length, width in ((value, 80), (120, value)):
                with self.subTest(length=length, width=width), self.assertRaises(ValueError):
                    Pitch(length, width)

    def test_nonfinite_positions_rejected_before_clamping(self):
        pitch = Pitch(120, 80)
        for value in (math.nan, math.inf, -math.inf):
            for x, y in ((value, 40), (60, value)):
                with self.subTest(x=x, y=y), self.assertRaises(ValueError):
                    pitch.to_canonical(x, y, AttackDirection.LEFT_TO_RIGHT)

    def test_finite_outside_positions_still_clamp(self):
        pitch = Pitch(120, 80)
        self.assertEqual(pitch.to_canonical(121, -1, AttackDirection.LEFT_TO_RIGHT), Point(1, 1))


if __name__ == "__main__":
    unittest.main()
