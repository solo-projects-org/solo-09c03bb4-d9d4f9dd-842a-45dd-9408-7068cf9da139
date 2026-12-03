#!/usr/bin/env sh
# API demo against a running server (docker compose up).
#   BASE=http://127.0.0.1:8000 sh demo/requests.sh
set -eu
BASE="${BASE:-http://127.0.0.1:8000}"
MONTH="2026-06"

post_quote() { # ticket base quote min max
  curl -sS -X POST "$BASE/quotes" -H 'Content-Type: application/json' -d "{
    \"month\": \"$MONTH\", \"ticket_no\": \"$1\", \"base_ccy\": \"$2\",
    \"quote_ccy\": \"$3\", \"rate_min\": \"$4\", \"rate_max\": \"$5\"}"
  echo
}

echo "=== 1. health"
curl -sS "$BASE/health"; echo

echo "=== 2. create quotes (one ticket per quote, keyed by month + ticket_no)"
post_quote Q-USD-001 USD CNY 6.90 7.10
post_quote Q-EUR-001 EUR CNY 7.60 7.90
post_quote Q-GBP-001 USD GBP 0.75 0.80
post_quote Q-JPY-001 JPY CNY 0.047 0.049

echo "=== 3. list month"
curl -sS "$BASE/quotes?month=$MONTH"; echo

echo "=== 4. trial: min/max CNY net value, with replayable rates at both ends"
curl -sS -X POST "$BASE/trials" -H 'Content-Type: application/json' -d "{
  \"month\": \"$MONTH\",
  \"balances\": [
    {\"currency\": \"USD\", \"amount\": \"1000000\"},
    {\"currency\": \"EUR\", \"amount\": \"-400000\"},
    {\"currency\": \"GBP\", \"amount\": \"250000\"},
    {\"currency\": \"CNY\", \"amount\": \"-1200000\"}
  ]}"
echo

echo "=== 5. offsetting entries keep the fractional remainder (decimal, not float)"
# 1,000,000 USD at the 6.90 endpoint is exactly 6,900,000 CNY; against a CNY
# leg of 6,900,000.01 the net is a -0.01 remainder that must survive exactly.
curl -sS -X POST "$BASE/trials" -H 'Content-Type: application/json' -d "{
  \"month\": \"$MONTH\",
  \"balances\": [
    {\"currency\": \"USD\", \"amount\": \"1000000\"},
    {\"currency\": \"CNY\", \"amount\": \"-6900000.01\"}
  ]}"
echo

echo "=== 6. fixed-parity foreign group with zero net is allowed through"
# CHF and SGD are quoted only against each other (no CNY link anywhere).  With
# 1 CHF = 0.90 SGD fixed, +100 CHF / -90 SGD net to zero, so the trial returns
# a zero CNY contribution instead of a missing-chain block.
post_quote Q-CHFSGD-001 CHF SGD 0.90 0.90
curl -sS -X POST "$BASE/trials" -H 'Content-Type: application/json' -d "{
  \"month\": \"$MONTH\",
  \"balances\": [
    {\"currency\": \"CHF\", \"amount\": \"100\"},
    {\"currency\": \"SGD\", \"amount\": \"-90\"}
  ]}"
echo

echo "=== 7. the same group with a NON-zero net is paused (missing chain)"
curl -sS -X POST "$BASE/trials" -H 'Content-Type: application/json' -d "{
  \"month\": \"$MONTH\",
  \"balances\": [
    {\"currency\": \"CHF\", \"amount\": \"100\"},
    {\"currency\": \"SGD\", \"amount\": \"-80\"}
  ]}"
echo

echo "=== 8. correct one ticket (PUT by month + ticket_no), then trial again"
curl -sS -X PUT "$BASE/quotes/$MONTH/Q-USD-001" -H 'Content-Type: application/json' -d "{
  \"base_ccy\": \"USD\", \"quote_ccy\": \"CNY\", \"rate_min\": \"7.00\", \"rate_max\": \"7.20\"}"
echo
curl -sS -X POST "$BASE/trials" -H 'Content-Type: application/json' -d "{
  \"month\": \"$MONTH\",
  \"balances\": [{\"currency\": \"USD\", \"amount\": \"1000000\"}, {\"currency\": \"CNY\", \"amount\": \"-6900000.01\"}]}"
echo

echo "=== 9. revert that correction; the old rate is back in force"
curl -sS -X POST "$BASE/quotes/$MONTH/Q-USD-001/revert"; echo
curl -sS "$BASE/quotes/$MONTH/Q-USD-001/history"; echo

echo "=== 10. contradictory quotes in a zero-net group still pause the trial (409)"
post_quote Q-CHFSGD-002 CHF SGD 0.80 0.80
curl -sS -X POST "$BASE/trials" -H 'Content-Type: application/json' -d "{
  \"month\": \"$MONTH\",
  \"balances\": [{\"currency\": \"CHF\", \"amount\": \"100\"}, {\"currency\": \"SGD\", \"amount\": \"-90\"}]}"
echo
