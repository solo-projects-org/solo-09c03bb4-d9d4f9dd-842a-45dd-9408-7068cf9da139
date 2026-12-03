"""Regression tests for the two reported closing-trial defects.

Defect 1 — large offsetting entries swallowing the fractional remainder:
the old float LP plus a tolerance-based corner check could report a
non-optimal endpoint (or round the remainder to zero at huge magnitudes).

Defect 2 — unanchored foreign-currency groups: a group connected only by
fixed-parity foreign quotes whose balances net to zero must be allowed
through, but contradictory quotes must still pause the trial.
"""

from fractions import Fraction
from decimal import Decimal

import pytest

from app.models import Balance, Quote
from app.solver import TrialBlocked, run_trial


def q(ticket, base, quote, lo, hi):
    return Quote("2026-06", ticket, base, quote, Decimal(lo), Decimal(hi))


def solve(quotes, balances):
    return run_trial(
        "2026-06",
        quotes,
        [Balance(c, Decimal(a)) for c, a in balances],
    ).as_dict()


# --------------------------------------------------------------------------- #
# Defect 1: remainder preservation and exact corner choice
# --------------------------------------------------------------------------- #


def test_min_max_pick_distinct_endpoints_not_tolerance_certified():
    # 1e6 USD over [6.9, 7.1]; the two corners differ by 200,000, well inside
    # the old 1e-7 relative tolerance band at this scale, which let the wrong
    # endpoint be certified as optimal.
    body = solve(
        [q("A", "USD", "CNY", "6.9", "7.1")],
        [("USD", "1000000"), ("CNY", "-6999999.99")],
    )
    usd_min = next(r for r in body["minimum"]["rates"] if r["currency"] == "USD")
    usd_max = next(r for r in body["maximum"]["rates"] if r["currency"] == "USD")
    assert usd_min["exact"] == "69/10"
    assert usd_max["exact"] == "71/10"
    assert Fraction(body["minimum"]["cny_net_exact"]) == Fraction("-9999999/100")
    assert Fraction(body["maximum"]["cny_net_exact"]) == Fraction("10000001/100")


def test_extreme_scale_unit_remainder_is_exact():
    # Legs of 1e30 with a unit remainder: a float LP cannot represent this.
    big = "1" + "0" * 30
    cny_leg = "-6899999999999999999999999999999"  # 6.9e30 - 1, exact literal
    body = solve(
        [q("A", "USD", "CNY", "6.9", "7.1")],
        [("USD", big), ("CNY", cny_leg)],
    )
    assert Fraction(body["minimum"]["cny_net_exact"]) == 1
    assert Fraction(body["maximum"]["cny_net_exact"]) == (
        Fraction("71" + "0" * 29) + Fraction(cny_leg)
    )
    for corner in ("minimum", "maximum"):
        total = sum(
            Fraction(r["amount"]) * Fraction(r["cny_per_unit"])
            for r in body[corner]["contributions"]
        )
        assert total == Fraction(body[corner]["cny_net_exact"])
        assert all(c["satisfied"] for c in body[corner]["quote_checks"])


def test_extreme_scale_sub_nano_remainder_is_exact():
    big = "1" + "0" * 30
    cny_leg = "-6899999999999999999999999999999.9999999999"
    body = solve(
        [q("A", "USD", "CNY", "6.9", "7.1")],
        [("USD", big), ("CNY", cny_leg)],
    )
    assert Fraction(body["minimum"]["cny_net_exact"]) == Fraction(1, 10 ** 10)


def test_remainder_is_order_independent():
    quotes = [q("A", "USD", "CNY", "7", "7")]
    orders = [
        [("USD", "1000000"), ("CNY", "-7000000.01")],
        [("CNY", "-7000000.01"), ("USD", "1000000")],
        [("USD", "500000"), ("USD", "500000"), ("CNY", "-7000000.01")],
    ]
    nets = {
        Fraction(solve(quotes, order)["minimum"]["cny_net_exact"])
        for order in orders
    }
    assert nets == {Fraction(-1, 100)}


def test_decimal_amounts_are_aggregated_without_float():
    # Duplicate lines whose decimal sum must not hit binary-float drift.
    body = solve(
        [q("A", "USD", "CNY", "7", "7")],
        [("USD", "0.1"), ("USD", "0.2"), ("CNY", "-2.1")],
    )
    assert Fraction(body["minimum"]["cny_net_exact"]) == 0


# --------------------------------------------------------------------------- #
# Defect 2: unanchored fixed-parity groups
# --------------------------------------------------------------------------- #


def test_fixed_parity_unanchored_group_net_zero_is_allowed():
    quotes = [q("X", "EUR", "GBP", "0.9", "0.9")]  # 1 EUR = 0.9 GBP, fixed
    body = solve(quotes, [("EUR", "100"), ("GBP", "-90")])
    assert body["minimum"]["cny_net"] == "0"
    assert body["maximum"]["cny_net"] == "0"
    group = body["groups"][0]
    assert group["anchored_to_cny"] is False
    # Relative values still let the quote be replayed and satisfied.
    for corner in ("minimum", "maximum"):
        assert all(c["satisfied"] for c in body[corner]["quote_checks"])


def test_fixed_parity_group_is_order_independent():
    quotes = [q("X", "EUR", "GBP", "0.9", "0.9")]
    orders = [
        [("EUR", "100"), ("GBP", "-90")],
        [("GBP", "-90"), ("EUR", "100")],
    ]
    for order in orders:
        body = solve(quotes, order)
        assert body["minimum"]["cny_net"] == "0"


def test_unanchored_group_nonzero_net_is_missing_chain():
    quotes = [q("X", "EUR", "GBP", "0.9", "0.9")]
    with pytest.raises(TrialBlocked) as info:
        solve(quotes, [("EUR", "100"), ("GBP", "-80")])
    assert [r.code for r in info.value.reasons] == ["missing_conversion_chain"]


def test_unanchored_net_zero_group_still_checks_contradictions():
    quotes = [
        q("X", "EUR", "GBP", "0.9", "0.9"),
        q("Y", "EUR", "GBP", "0.8", "0.8"),
    ]
    with pytest.raises(TrialBlocked) as info:
        solve(quotes, [("EUR", "100"), ("GBP", "-90")])
    assert [r.code for r in info.value.reasons] == ["contradictory_quotes"]
    assert info.value.reasons[0].tickets == ["X", "Y"]


def test_three_currency_fixed_parity_island_with_cycle():
    quotes = [
        q("E", "EUR", "GBP", "0.9", "0.9"),
        q("G", "GBP", "JPY", "160", "160"),
        q("J", "EUR", "JPY", "144", "144"),  # consistent: 0.9 * 160 = 144
    ]
    body = solve(quotes, [("EUR", "100"), ("GBP", "-90")])
    assert body["minimum"]["cny_net"] == "0"

    # Break the cycle: 145 contradicts 144, even though the balances net to zero.
    quotes[-1] = q("J", "EUR", "JPY", "145", "145")
    with pytest.raises(TrialBlocked) as info:
        solve(quotes, [("EUR", "100"), ("GBP", "-90")])
    assert [r.code for r in info.value.reasons] == ["contradictory_quotes"]


def test_unanchored_range_quote_consistent_with_fixed_parity_passes():
    quotes = [
        q("X", "EUR", "GBP", "0.9", "0.9"),
        q("Z", "EUR", "GBP", "0.85", "0.95"),  # 0.9 lies inside, consistent
    ]
    body = solve(quotes, [("EUR", "100"), ("GBP", "-90")])
    assert body["minimum"]["cny_net"] == "0"
    assert all(c["satisfied"] for c in body["minimum"]["quote_checks"])


def test_unanchored_range_quote_excluding_fixed_parity_blocks():
    quotes = [
        q("X", "EUR", "GBP", "0.9", "0.9"),
        q("Z", "EUR", "GBP", "0.95", "1.0"),  # excludes 0.9
    ]
    with pytest.raises(TrialBlocked) as info:
        solve(quotes, [("EUR", "100"), ("GBP", "-90")])
    assert [r.code for r in info.value.reasons] == ["contradictory_quotes"]
