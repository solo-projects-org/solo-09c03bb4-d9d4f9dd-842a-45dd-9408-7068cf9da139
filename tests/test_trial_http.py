"""End-to-end HTTP checks for the repaired /trials behaviour."""

from fractions import Fraction

from fastapi.testclient import TestClient

from app.main import create_app


def make_client(tmp_path):
    return TestClient(create_app(str(tmp_path / "e2e.db")))


def add(client, ticket, base, quote, lo, hi, month="2026-06"):
    r = client.post("/quotes", json={
        "month": month, "ticket_no": ticket, "base_ccy": base,
        "quote_ccy": quote, "rate_min": lo, "rate_max": hi})
    assert r.status_code == 201, r.text


def trial(client, balances, month="2026-06"):
    return client.post("/trials", json={
        "month": month,
        "balances": [{"currency": c, "amount": a} for c, a in balances]}).json()


def test_remainder_survives_and_replays_over_http(tmp_path):
    with make_client(tmp_path) as c:
        add(c, "A", "USD", "CNY", "6.9", "7.1")
        body = trial(c, [("USD", "1000000"), ("CNY", "-6999999.99")])
        assert body["minimum"]["cny_net_exact"] == "-9999999/100"
        assert body["maximum"]["cny_net_exact"] == "10000001/100"
        for corner in ("minimum", "maximum"):
            # Recompute the net from the original balances and returned rates.
            rates = {r["currency"]: Fraction(r["exact"]) for r in body[corner]["rates"]}
            total = sum(Fraction(a) * rates[cc] for cc, a in [
                ("USD", "1000000"), ("CNY", "-6999999.99")])
            assert total == Fraction(body[corner]["cny_net_exact"])
            assert all(chk["satisfied"] for chk in body[corner]["quote_checks"])


def test_fixed_parity_unanchored_group_over_http(tmp_path):
    with make_client(tmp_path) as c:
        add(c, "X", "EUR", "GBP", "0.9", "0.9")
        body = trial(c, [("EUR", "100"), ("GBP", "-90")])
        assert body["minimum"]["cny_net"] == "0"
        assert body["groups"][0]["anchored_to_cny"] is False
        assert all(chk["satisfied"] for chk in body["minimum"]["quote_checks"])

        # A non-zero residual in the same group must pause (no chain).
        blocked = client_post_trial(c, [("EUR", "100"), ("GBP", "-80")])
        assert blocked["error"]["reasons"][0]["code"] == "missing_conversion_chain"


def client_post_trial(c, balances):
    r = c.post("/trials", json={"month": "2026-06", "balances": [
        {"currency": x, "amount": a} for x, a in balances]})
    assert r.status_code == 409
    return r.json()


def test_correction_and_revert_change_then_restore_numbers(tmp_path):
    with make_client(tmp_path) as c:
        add(c, "A", "USD", "CNY", "6.9", "7.1")
        before = trial(c, [("USD", "1000")])
        assert before["minimum"]["cny_net"] == "6900"

        r = c.put("/quotes/2026-06/A", json={
            "base_ccy": "USD", "quote_ccy": "CNY",
            "rate_min": "7.0", "rate_max": "7.2"})
        assert r.status_code == 200, r.text
        after = trial(c, [("USD", "1000")])
        assert after["minimum"]["cny_net"] == "7000"
        assert after["maximum"]["cny_net"] == "7200"

        r = c.post("/quotes/2026-06/A/revert")
        assert r.status_code == 200
        restored = trial(c, [("USD", "1000")])
        assert restored["minimum"]["cny_net"] == "6900"


def test_each_trial_uses_one_committed_snapshot(tmp_path):
    with make_client(tmp_path) as c:
        add(c, "A", "USD", "CNY", "7", "7")
        body = trial(c, [("USD", "1"), ("CNY", "-7.0000000001")])
        assert Fraction(body["minimum"]["cny_net_exact"]) == Fraction(-1, 10 ** 10)
        assert body["quotes_read"] == 1
