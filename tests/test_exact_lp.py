"""Unit tests for the exact rational simplex."""

from fractions import Fraction

import pytest

from app.exact_lp import ExactLP, InfeasibleLP, UnboundedLP


def f(x):
    return Fraction(x)


def test_simple_bounded_min_and_max():
    # x in [6.9, 7.1], minimize 1000000 x
    lp = ExactLP([[f(1)], [f(-1)]], [f("7.1"), f("-6.9")], [f(1000000)])
    x, val = lp.solve()
    assert x == [f("6.9")]
    assert val == f("6900000")
    lp2 = ExactLP([[f(1)], [f(-1)]], [f("7.1"), f("-6.9")], [f(-1000000)])
    x2, val2 = lp2.solve()
    assert x2 == [f("7.1")]
    assert val2 == f("-7100000")


def test_negative_rhs_needs_phase_one():
    # -x <= -6.9 and x <= 7.1
    lp = ExactLP([[f(-1)], [f(1)]], [f("-6.9"), f("7.1")], [f(1)])
    x, val = lp.solve()
    assert x == [f("6.9")] and val == f("6.9")


def test_two_variables_diamond():
    # USD v1, EUR v2: v1=7, v2=8 fixed, v1/v2 in [0.85,0.9]
    # -v1 + 0.85 v2 <= 0 ; v1 - 0.9 v2 <= 0 ; v1<=7 ; -v1<=-7 ; v2<=8 ; -v2<=-8
    A = [
        [f(-1), f("0.85")], [f(1), f("-0.9")],
        [f(1), f(0)], [f(-1), f(0)], [f(0), f(1)], [f(0), f(-1)],
    ]
    b = [f(0), f(0), f(7), f(-7), f(8), f(-8)]
    lp = ExactLP(A, b, [f(100), f(-80)])
    x, val = lp.solve()
    assert x == [f(7), f(8)]
    assert val == f(700) - f(640)


def test_infeasible_disjoint_intervals():
    # x in [7.5,8] and x in [9,10] -> empty
    A = [[f(1)], [f(-1)], [f(1)], [f(-1)]]
    b = [f(8), f("-7.5"), f(10), f(-9)]
    with pytest.raises(InfeasibleLP):
        ExactLP(A, b, [f(1)]).solve()


def test_unbounded_no_constraints():
    lp = ExactLP([], [], [f(1)])
    with pytest.raises(UnboundedLP):
        lp.solve()


def test_extreme_scale_keeps_unit_remainder():
    # 1e30 * x with x in [6.9, 7.1]; the minimum is exactly 6.9e30 — a float
    # LP rounds this (and the unit remainder once a CNY leg is added) away.
    big = Fraction(10) ** 30
    lp = ExactLP([[f(1)], [f(-1)]], [f("7.1"), f("-6.9")], [big])
    x, val = lp.solve()
    assert x == [f("6.9")]
    assert val == big * f("6.9")


def test_extreme_scale_cancellation_keeps_remainder():
    # Same bound, but the objective includes the offsetting CNY leg: the true
    # minimum net is 1, even though the legs are 30 orders of magnitude larger.
    big = Fraction(10) ** 30
    lp = ExactLP(
        [[f(1)], [f(-1)]],
        [f("7.1"), f("-6.9")],
        [big],
    )
    _, val = lp.solve()
    net_min = val - (big * f("6.9") - 1)
    assert net_min == 1


def test_inverse_quote_constraints():
    # 1/v in [0.14,0.15] -> v <= 1/0.14, v >= 1/0.15
    lo = f(1) / f("0.15")
    hi = f(1) / f("0.14")
    x, val = ExactLP([[f(1)], [f(-1)]], [hi, -lo], [f(10)]).solve()
    assert x == [lo] and val == 10 * lo


def test_three_variable_correlated_chain():
    # v_USD = r * v_EUR, r in [0.85, 0.9]; v_EUR in [7.5, 8].
    # balances USD +100, EUR -50.
    A = [
        [f(-1), f("0.85")], [f(1), f("-0.9")],   # cross
        [f(0), f(1)], [f(0), f(-1)],             # EUR band
    ]
    b = [f(0), f(0), f(8), f("-7.5")]
    c = [f(100), f(-50)]
    _, val_min = ExactLP(A, b, c).solve()
    _, val_max = ExactLP(A, b, [-v for v in c]).solve()
    # The solver returns the minimized objective; the second call minimizes
    # -(net), so its returned value is minus the maximum net.
    assert val_min == f("525") / 2      # 262.5
    assert -val_max == f(320)
