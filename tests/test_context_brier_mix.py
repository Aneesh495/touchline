import random
from fractions import Fraction

import pytest

from touchline.models.calibration import compare_context_brier_mix


def test_unbalanced_contexts_reverse_strict_brier_order():
    a = [0.1] * 10 + [0.8] * 90
    b = [0.2] * 90 + [0.9] * 10
    ca, cb = ["low"] * 10 + ["high"] * 90, ["low"] * 90 + ["high"] * 10
    r = compare_context_brier_mix([0] * 100, a, ca, [0] * 100, b, cb)
    assert r["unanimous_strict_direction"] == -1
    assert r["pooled_direction"] == 1
    assert r["composition_reversal"]
    assert r["equal_context_a"] == pytest.approx((0.01 + 0.64) / 2)
    assert r["equal_context_b"] == pytest.approx((0.04 + 0.81) / 2)
    balanced = compare_context_brier_mix([0] * 100, a, ca, [0] * 100,
                                        [0.2] * 10 + [0.9] * 90, ca)
    assert not balanced["composition_reversal"]
    with pytest.raises(ValueError, match="identical supported contexts"):
        compare_context_brier_mix([0], [0.1], ["low"], [0], [0.2], ["high"])


def test_exact_fraction_oracle_for_seeded_context_comparisons():
    rng = random.Random(2135)
    for _ in range(120):
        groups = [str(i) for i in range(rng.randrange(2, 5))]
        aa, bb, ca, cb, ea, eb = [], [], [], [], [], []
        for group in groups:
            x = rng.randrange(1, 9)
            y = rng.randrange(x + 1, 11)
            na, nb = rng.randrange(1, 20), rng.randrange(1, 20)
            aa.extend([x / 10] * na)
            bb.extend([y / 10] * nb)
            ca.extend([group] * na)
            cb.extend([group] * nb)
            ea.append(Fraction(x * x, 100))
            eb.append(Fraction(y * y, 100))
        r = compare_context_brier_mix([0] * len(aa), aa, ca, [0] * len(bb), bb, cb)
        pa = sum(ea[i] * ca.count(g) for i, g in enumerate(groups)) / len(ca)
        pb = sum(eb[i] * cb.count(g) for i, g in enumerate(groups)) / len(cb)
        assert r["pooled_a"] == pytest.approx(float(pa))
        assert r["pooled_b"] == pytest.approx(float(pb))
        assert r["equal_context_a"] == pytest.approx(float(sum(ea) / len(ea)))
        assert r["equal_context_b"] == pytest.approx(float(sum(eb) / len(eb)))
        assert r["composition_reversal"] == (pa > pb)
        assert r["unanimous_strict_direction"] == -1
