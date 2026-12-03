"""FX grouping, consistency checks and min/max CNY net-value solve.

Model
-----
Every quote says: 1 unit of ``base_ccy`` can be exchanged for between
``rate_min`` and ``rate_max`` units of ``quote_ccy`` (a positive closed
interval).  Let ``v[c]`` be the CNY value of one unit of currency ``c`` with
``v[CNY] = 1``; a quote base->quote means ``v[base] / v[quote]`` lies in
``[rate_min, rate_max]`` -- two linear inequalities.  The CNY net value of the
trial's balances, ``sum(amount[c] * v[c])``, is linear too, so the minimum and
maximum are linear programs.

Two properties make an exact solve possible and necessary:

* every input is a finite decimal, hence an exact :class:`fractions.Fraction`;
* large offsetting entries can leave a remainder 30 orders of magnitude smaller
  than the legs, which a floating-point LP silently rounds to zero (or refuses
  to solve).  The whole LP is therefore solved with the exact rational simplex
  in :mod:`app.exact_lp` instead of SciPy floats.

Grouping
--------
Currencies are grouped by connected components of the quote graph after
removing CNY; a component carrying a CNY quote is *anchored* and its scale is
fixed.  Two components linked only through CNY stay independent groups.

A component without any CNY quote is normally unpriceable
(``missing_conversion_chain``).  The one exception is when its balances net to
zero *and* every currency involved is linked to the others solely through
fixed-parity foreign-to-foreign quotes (``rate_min == rate_max``): the group
then has no residual CNY exposure, so it contributes exactly zero and is
allowed through -- but its quotes are still checked for contradictions, and a
group whose net is not provably zero under those fixed parities is paused.

Replayable corner rate sets
---------------------------
At an exact LP optimum the tight quote endpoints form a spanning structure
rooted at CNY.  We read which endpoints are tight directly off the exact
vertex (no numeric tolerance), propagate them with Fractions and complete any
objective-free zero-balance currency from a neighbouring quote.  The returned
rates satisfy every quote and reproduce the exact optimal net value, so the
reported CNY amount can be recomputed from the returned rates alone.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from decimal import Decimal, localcontext
from fractions import Fraction
from typing import Iterable

from .exact_lp import ExactLP, InfeasibleLP, UnboundedLP
from .models import CNY, Balance, Quote

# How many endpoint completion policies to try when filling free currencies.
_COMPLETION_MODES = ("vertex", "lo", "hi", "mid")


class TrialBlocked(Exception):
    """Trial paused: at least one involved group cannot produce a value.

    ``solved`` lists the groups that *did* solve; they are informational only,
    because a paused trial returns no net value.
    """

    def __init__(self, reasons: list["BlockReason"], solved: list["GroupSolution"]):
        self.reasons = reasons
        self.solved = solved
        super().__init__("trial blocked")


@dataclass(frozen=True)
class BlockReason:
    code: str
    message: str
    group: str | None = None
    currencies: list[str] = field(default_factory=list)
    tickets: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "message": self.message,
            "group": self.group,
            "currencies": self.currencies,
            "tickets": self.tickets,
        }


@dataclass
class GroupSolution:
    group: str
    currencies: list[str]
    tickets: list[str]
    min_rates: dict[str, Fraction]
    max_rates: dict[str, Fraction]
    min_provenance: dict[str, dict]
    max_provenance: dict[str, dict]
    exact: bool
    anchored: bool = True
    # For unanchored zero-net groups: exact values relative to an arbitrary
    # root, used to replay quote checks where the CNY rate is unknown.
    relative_rates: dict[str, Fraction] = field(default_factory=dict)


@dataclass
class TrialResult:
    month: str
    quotes: list[Quote]
    groups: list[GroupSolution]
    balance_amounts: dict[str, Fraction]

    def _merged(self, which: str) -> tuple[dict[str, Fraction], dict[str, dict], dict[str, Fraction]]:
        rates: dict[str, Fraction] = {CNY: Fraction(1)}
        provenance: dict[str, dict] = {CNY: {"currency": CNY, "source": "base"}}
        relative: dict[str, Fraction] = {}
        for g in self.groups:
            rate_source = g.min_rates if which == "min" else g.max_rates
            prov_source = g.min_provenance if which == "min" else g.max_provenance
            for ccy in g.currencies:
                rates[ccy] = rate_source[ccy]
                provenance[ccy] = prov_source[ccy]
            relative.update(g.relative_rates)
        return rates, provenance, relative

    def as_dict(self) -> dict:
        min_rates, min_prov, min_rel = self._merged("min")
        max_rates, max_prov, max_rel = self._merged("max")
        return {
            "month": self.month,
            "groups": [
                {
                    "id": g.group,
                    "currencies": g.currencies,
                    "tickets": g.tickets,
                    "anchored_to_cny": g.anchored,
                }
                for g in self.groups
            ],
            "minimum": _corner_payload(self, min_rates, min_prov, min_rel),
            "maximum": _corner_payload(self, max_rates, max_prov, max_rel),
        }


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def _frac(value: Decimal | int | str) -> Fraction:
    return Fraction(value)


def fraction_decimal(value: Fraction) -> str:
    """Non-exponent decimal rendering of a rational.

    Every input is a finite decimal, so values arising from the trial always
    have a terminating decimal expansion; they are rendered in full, however
    many digits that takes (a fixed 40-digit context would round a 31-digit
    integer that also carries fractional digits).  A rational that genuinely
    repeats is rounded to 40 significant digits instead, and the response also
    carries ``numerator/denominator`` so exactness is never lost.
    """
    if value == 0:
        return "0"

    numerator, denominator = abs(value.numerator), value.denominator
    # A terminating decimal has a denominator whose only prime factors are
    # 2 and 5; its number of fractional digits is the larger exponent.
    twos = fives = 0
    rest = denominator
    while rest % 2 == 0:
        rest //= 2
        twos += 1
    while rest % 5 == 0:
        rest //= 5
        fives += 1

    with localcontext() as ctx:
        if rest == 1:
            integer_digits = len(str(numerator // denominator))
            ctx.prec = max(40, integer_digits + max(twos, fives) + 2)
        else:
            ctx.prec = 40
        d = Decimal(value.numerator) / Decimal(value.denominator)
    if d == 0:
        return "0"
    # Plain fixed-point formatting: do NOT call normalize() first, because for
    # a value like -6899...999 it rewrites the exponent and re-expanding with
    # "f" would silently change the trailing digits.
    return format(d, "f")


def fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _implied(quote: Quote, rates: dict[str, Fraction]) -> Fraction:
    return rates[quote.base_ccy] / rates[quote.quote_ccy]


def _quote_ok(quote: Quote, rates: dict[str, Fraction]) -> bool:
    ratio = _implied(quote, rates)
    return _frac(quote.rate_min) <= ratio <= _frac(quote.rate_max)


def _components(
    quotes: list[Quote], currencies: set[str]
) -> tuple[list[list[str]], set[str]]:
    """Connected components after removing CNY, plus CNY-anchored codes."""
    adjacency: dict[str, set[str]] = defaultdict(set)
    anchored: set[str] = set()
    for q in quotes:
        b, c = q.base_ccy, q.quote_ccy
        if b == CNY and c == CNY:
            continue
        if b == CNY:
            anchored.add(c)
        elif c == CNY:
            anchored.add(b)
        else:
            adjacency[b].add(c)
            adjacency[c].add(b)

    seen: set[str] = set()
    components: list[list[str]] = []
    for start in sorted(currencies - {CNY}):
        if start in seen:
            continue
        stack = [start]
        seen.add(start)
        comp: list[str] = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in sorted(adjacency.get(cur, ())):
                if nxt not in seen:
                    seen.add(nxt)
                    stack.append(nxt)
        components.append(sorted(comp))
    return components, anchored


def _group_id(currencies: Iterable[str]) -> str:
    return "+".join(sorted(currencies))


class _InfeasibleGroup(Exception):
    pass


# --------------------------------------------------------------------------- #
# Exact linear program for one anchored component
# --------------------------------------------------------------------------- #


def _lp_constraints_exact(
    index: dict[str, int], quotes: list[Quote]
) -> tuple[list[list[Fraction]], list[Fraction]]:
    """``A v <= b`` for ``v[base]/v[quote] in [lo, hi]`` with v[CNY] fixed at 1.

    CNY is not a variable; a quote touching CNY becomes a one-sided bound on
    the foreign currency instead.
    """
    n = len(index)
    A: list[list[Fraction]] = []
    b: list[Fraction] = []

    def add(coefficients: dict[int, Fraction], rhs: Fraction) -> None:
        row = [Fraction(0)] * n
        for j, coef in coefficients.items():
            row[j] = coef
        A.append(row)
        b.append(rhs)

    for q in quotes:
        lo, hi = _frac(q.rate_min), _frac(q.rate_max)
        if q.base_ccy == q.quote_ccy:
            # The implied ratio is always 1; a quote excluding 1 is impossible.
            if not (lo <= 1 <= hi):
                add({}, Fraction(-1))  # 0 <= -1: empty feasible region
            continue
        if q.base_ccy == CNY:
            j = index[q.quote_ccy]
            # 1/v[q] in [lo, hi] -> v[q] <= 1/lo and v[q] >= 1/hi.
            add({j: Fraction(1)}, 1 / lo)
            add({j: Fraction(-1)}, -(1 / hi))
        elif q.quote_ccy == CNY:
            j = index[q.base_ccy]
            # lo <= v[base] <= hi.
            add({j: Fraction(1)}, hi)
            add({j: Fraction(-1)}, -lo)
        else:
            ib, iq = index[q.base_ccy], index[q.quote_ccy]
            # v[base] >= lo*v[quote]  -> -v[base] + lo*v[quote] <= 0
            add({ib: Fraction(-1), iq: lo}, Fraction(0))
            # v[base] <= hi*v[quote]  ->  v[base] - hi*v[quote] <= 0
            add({ib: Fraction(1), iq: -hi}, Fraction(0))
    return A, b


def _solve_direction_exact(
    currencies: list[str],
    quotes: list[Quote],
    amounts: dict[str, Fraction],
    *,
    maximize: bool,
) -> tuple[dict[str, Fraction], Fraction]:
    """Solve one corner exactly; return (rates per currency, optimal net)."""
    index = {c: i for i, c in enumerate(currencies)}
    A, b = _lp_constraints_exact(index, quotes)
    sign = -1 if maximize else 1
    c = [sign * amounts.get(ccy, Fraction(0)) for ccy in currencies]
    try:
        x, value = ExactLP(A, b, c).solve()
    except InfeasibleLP as exc:
        raise _InfeasibleGroup(str(exc)) from exc
    except UnboundedLP as exc:
        # An anchored component is always bounded; an unbounded result means a
        # missing anchor was misclassified upstream.
        raise _InfeasibleGroup(f"unbounded group: {exc}") from exc
    rates = {ccy: x[index[ccy]] for ccy in currencies}
    net = -value if maximize else value
    return rates, net


# --------------------------------------------------------------------------- #
# Exact corner reconstruction (replayable rate sets)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Edge:
    """A quote endpoint used as an exact rate: 1 ``base`` = ``rate`` ``quote``."""

    base: str
    quote: str
    rate: Fraction
    ticket_no: str
    endpoint: str  # "rate_min" | "rate_max"


def _tight_edges(
    vertex: dict[str, Fraction], quotes: list[Quote]
) -> list[_Edge]:
    """Endpoints the exact vertex actually touches, tightest first.

    With an exact vertex there is no tolerance: an endpoint is tight only when
    the implied ratio equals it exactly.  Fixed-parity quotes touch both ends.
    """
    def value(ccy: str) -> Fraction:
        return Fraction(1) if ccy == CNY else vertex[ccy]

    edges: list[tuple[int, _Edge]] = []
    for order, q in enumerate(quotes):
        lo, hi = _frac(q.rate_min), _frac(q.rate_max)
        ratio = value(q.base_ccy) / value(q.quote_ccy)
        if ratio == lo:
            edges.append((order, _Edge(q.base_ccy, q.quote_ccy, lo, q.ticket_no, "rate_min")))
        if hi != lo and ratio == hi:
            edges.append((order, _Edge(q.base_ccy, q.quote_ccy, hi, q.ticket_no, "rate_max")))
    return [edge for _order, edge in edges]


def _propagate(
    rates: dict[str, Fraction],
    provenance: dict[str, dict],
    edges: Iterable[_Edge],
) -> None:
    """Spread rates across active endpoints, recording each derivation."""
    changed = True
    while changed:
        changed = False
        for e in edges:
            if e.base in rates and e.quote not in rates:
                rates[e.quote] = rates[e.base] / e.rate
                provenance[e.quote] = {
                    "currency": e.quote,
                    "source": "quote",
                    "ticket_no": e.ticket_no,
                    "endpoint": e.endpoint,
                    "derived_from": e.base,
                    "rate": fraction_text(e.rate),
                }
                changed = True
            elif e.quote in rates and e.base not in rates:
                rates[e.base] = rates[e.quote] * e.rate
                provenance[e.base] = {
                    "currency": e.base,
                    "source": "quote",
                    "ticket_no": e.ticket_no,
                    "endpoint": e.endpoint,
                    "derived_from": e.quote,
                    "rate": fraction_text(e.rate),
                }
                changed = True


def _completion_provenance(
    q: Quote, currency: str, endpoint: str, derived_from: str, rate: Fraction
) -> dict:
    return {
        "currency": currency,
        "source": "quote",
        "ticket_no": q.ticket_no,
        "endpoint": endpoint,
        "derived_from": derived_from,
        "rate": fraction_text(rate),
        "note": "currency has no balance; rate chosen to keep every quote valid",
    }


def _complete_from_quotes(
    rates: dict[str, Fraction],
    provenance: dict[str, dict],
    currencies: list[str],
    quotes: list[Quote],
    vertex: dict[str, Fraction] | None,
    mode: str,
) -> None:
    """Fill currencies the objective left free, walking outward from known ones.

    Such a currency has a zero balance (otherwise the objective would have
    pinned it), so its value cannot move the net amount; the returned set must
    still satisfy every quote.  Several endpoint policies are tried and the
    first one that verifies wins.
    """
    choices: dict[str, tuple[Fraction, str]] = {}
    for q in quotes:
        lo, hi = _frac(q.rate_min), _frac(q.rate_max)
        if mode == "lo":
            choice = (lo, "rate_min")
        elif mode == "hi":
            choice = (hi, "rate_max")
        elif mode == "mid":
            choice = ((lo + hi) / 2, "midpoint")
        else:  # "vertex": the endpoint the exact vertex sits on, else midpoint
            choice = ((lo + hi) / 2, "midpoint")
            if vertex is not None:
                def vvalue(ccy: str) -> Fraction:
                    return Fraction(1) if ccy == CNY else vertex[ccy]

                ratio = vvalue(q.base_ccy) / vvalue(q.quote_ccy)
                if ratio == lo:
                    choice = (lo, "rate_min")
                elif ratio == hi:
                    choice = (hi, "rate_max")
        choices[q.ticket_no] = choice

    unresolved = [c for c in currencies if c not in rates]
    while unresolved:
        progressed = False
        for q in sorted(quotes, key=lambda item: item.ticket_no):
            rate, endpoint = choices[q.ticket_no]
            b, c = q.base_ccy, q.quote_ccy
            if b in rates and c not in rates:
                rates[c] = rates[b] / rate
                provenance[c] = _completion_provenance(q, c, endpoint, b, rate)
                progressed = True
            elif c in rates and b not in rates:
                rates[b] = rates[c] * rate
                provenance[b] = _completion_provenance(q, b, endpoint, c, rate)
                progressed = True
        if not progressed:
            return
        unresolved = [c for c in unresolved if c not in rates]


def _corner_rates(
    vertex: dict[str, Fraction],
    currencies: list[str],
    quotes: list[Quote],
    amounts: dict[str, Fraction],
    target_value: Fraction,
) -> tuple[dict[str, Fraction], dict[str, dict]] | None:
    """Rebuild an exact, replayable rate set for one LP optimum.

    Propagates the tight endpoints, completes objective-free currencies, then
    verifies *exactly* (no tolerance) that every quote holds and that the
    rates reproduce the optimal net value.
    """
    edges = _tight_edges(vertex, quotes)
    for mode in _COMPLETION_MODES:
        rates: dict[str, Fraction] = {CNY: Fraction(1)}
        provenance: dict[str, dict] = {CNY: {"currency": CNY, "source": "base"}}
        _propagate(rates, provenance, edges)
        _complete_from_quotes(
            rates, provenance, currencies, quotes,
            vertex if mode == "vertex" else None, mode,
        )
        if any(c not in rates for c in currencies):
            continue
        if not all(_quote_ok(q, rates) for q in quotes):
            continue
        exact_value = sum(
            amounts.get(c, Fraction(0)) * rates[c] for c in currencies
        )
        if exact_value == target_value:
            for ccy in currencies:
                provenance[ccy]["currency"] = ccy
                provenance[ccy]["cny_per_unit"] = fraction_text(rates[ccy])
            return {c: rates[c] for c in currencies}, provenance
    return None


# --------------------------------------------------------------------------- #
# Group solving
# --------------------------------------------------------------------------- #


def _solve_anchored_group(
    component: list[str],
    quotes: list[Quote],
    amounts: dict[str, Fraction],
) -> GroupSolution:
    """Solve an anchored component: two exact LPs plus exact corner rates."""
    currencies = sorted(component)
    v_min, net_min = _solve_direction_exact(
        currencies, quotes, amounts, maximize=False
    )
    v_max, net_max = _solve_direction_exact(
        currencies, quotes, amounts, maximize=True
    )

    min_solution = _corner_rates(v_min, currencies, quotes, amounts, net_min)
    max_solution = _corner_rates(v_max, currencies, quotes, amounts, net_max)

    exact = min_solution is not None and max_solution is not None
    if min_solution is None:  # pragma: no cover - exact solve always verifies
        min_rates, min_prov = v_min, _vertex_provenance(v_min, currencies)
    else:
        min_rates, min_prov = min_solution
    if max_solution is None:  # pragma: no cover
        max_rates, max_prov = v_max, _vertex_provenance(v_max, currencies)
    else:
        max_rates, max_prov = max_solution

    return GroupSolution(
        group=_group_id(component),
        currencies=currencies,
        tickets=[q.ticket_no for q in quotes],
        min_rates=min_rates,
        max_rates=max_rates,
        min_provenance=min_prov,
        max_provenance=max_prov,
        exact=exact,
        anchored=True,
    )


def _vertex_provenance(
    rates: dict[str, Fraction], currencies: list[str]
) -> dict[str, dict]:
    out = {CNY: {"currency": CNY, "source": "base"}}
    for ccy in currencies:
        out[ccy] = {
            "currency": ccy,
            "source": "solver_vertex",
            "cny_per_unit": fraction_text(rates[ccy]),
        }
    return out


def _fixed_parity_edges(quotes: list[Quote]) -> list[_Edge]:
    """The fixed-parity (rate_min == rate_max) foreign-only quotes."""
    edges: list[_Edge] = []
    for q in quotes:
        if q.base_ccy == CNY or q.quote_ccy == CNY:
            continue
        if q.rate_min == q.rate_max:
            edges.append(
                _Edge(q.base_ccy, q.quote_ccy, _frac(q.rate_min),
                      q.ticket_no, "rate_min")
            )
    return edges


def _fixed_net_zero(
    component: list[str],
    fixed_quotes: list[Quote],
    amounts: dict[str, Fraction],
) -> tuple[bool, dict[str, Fraction]]:
    """Check whether the group's balances net to zero under fixed parities.

    The fixed quotes connect the whole component; pick an arbitrary root and
    assign each currency a unit value relative to it by exact propagation.
    The residual net is zero iff ``sum(amount[c] * rel[c]) == 0``.  A currency
    the fixed quotes do not reach makes the check fail.
    """
    if not component:
        return True, {}
    edges = _fixed_parity_edges(fixed_quotes)
    root = sorted(component)[0]
    relative: dict[str, Fraction] = {root: Fraction(1)}
    _propagate(relative, {}, edges)
    if any(c not in relative for c in component):
        return False, relative
    net = sum(amounts.get(c, Fraction(0)) * relative[c] for c in component)
    return net == 0, relative


def _unanchored_corner(
    component: list[str],
    quotes: list[Quote],
    relative: dict[str, Fraction],
) -> tuple[dict[str, Fraction], dict[str, dict]]:
    """Build the replayable rate set for a zero-net unanchored group.

    The group has no CNY scale, so every reported ``cny_per_unit`` is zero:
    the net contribution is exactly zero regardless of the (unknown) absolute
    scale.  The relative values are kept in the basis so the fixed parities
    can still be replayed, and every group quote is checked for consistency.
    """
    rates = {c: Fraction(0) for c in component}
    provenance: dict[str, dict] = {}
    for ccy in sorted(component):
        provenance[ccy] = {
            "currency": ccy,
            "source": "unanchored_fixed_parity",
            "relative_value": fraction_text(relative.get(ccy, Fraction(0))),
            "note": "no CNY quote in this group; balances net to zero under the "
            "fixed foreign-parity quotes, so the CNY contribution is exactly zero",
            "cny_per_unit": "0/1",
        }
    return rates, provenance


def _solve_unanchored_group(
    component: list[str],
    quotes: list[Quote],
    amounts: dict[str, Fraction],
) -> GroupSolution:
    """Handle a component with no CNY quote.

    It is allowed through only when the whole component is connected by
    fixed-parity foreign quotes and the balances net to zero under them.
    Range quotes in the group still have to admit the fixed parity (checked via
    the all-group feasibility test in :func:`run_trial`).
    """
    fixed = [
        q for q in quotes
        if q.base_ccy != CNY and q.quote_ccy != CNY and q.rate_min == q.rate_max
    ]
    net_zero, relative = _fixed_net_zero(component, fixed, amounts)
    if not net_zero:
        raise _MissingChain(component, quotes)

    min_rates, min_prov = _unanchored_corner(component, quotes, relative)
    max_rates, max_prov = _unanchored_corner(component, quotes, relative)
    return GroupSolution(
        group=_group_id(component),
        currencies=sorted(component),
        tickets=[q.ticket_no for q in quotes],
        min_rates=min_rates,
        max_rates=max_rates,
        min_provenance=min_prov,
        max_provenance=max_prov,
        exact=True,
        anchored=False,
        relative_rates=dict(relative),
    )


class _MissingChain(Exception):
    def __init__(self, component: list[str], quotes: list[Quote]):
        self.component = component
        self.quotes = quotes
        super().__init__("missing conversion chain")


def _unanchored_feasible(
    component: list[str], quotes: list[Quote]
) -> bool:
    """Does the group admit any common relative rate set at all?

    An unanchored group has a free overall scale; test feasibility on the
    relative rates by fixing one currency to 1 and solving the resulting exact
    LP.  This catches contradictory fixed parities and disjoint range quotes
    even when the balances net to zero.
    """
    currencies = sorted(component)
    anchor = currencies[0]
    others = [c for c in currencies if c != anchor]
    index = {c: i for i, c in enumerate(others)}
    # Fix the anchor to 1 with explicit equality bounds (-v <= -1, v <= 1);
    # quotes touching the anchor currency use its value of 1.
    rows: list[list[Fraction]] = []
    rhs: list[Fraction] = []
    n = len(others)

    def add_row(coefficients: dict[int, Fraction], value: Fraction) -> None:
        row = [Fraction(0)] * n
        for j, coef in coefficients.items():
            row[j] = coef
        rows.append(row)
        rhs.append(value)

    for q in quotes:
        lo, hi = _frac(q.rate_min), _frac(q.rate_max)
        if q.base_ccy == q.quote_ccy:
            if not (lo <= 1 <= hi):
                return False
            continue
        b_anchor = q.base_ccy == anchor
        q_anchor = q.quote_ccy == anchor
        if b_anchor or q_anchor:
            # 1 / v[other] or v[other] / 1; reduce to a bound on the other.
            other = q.quote_ccy if b_anchor else q.base_ccy
            j = index[other]
            if b_anchor:
                # 1/v[o] in [lo, hi] -> v[o] <= 1/lo, v[o] >= 1/hi
                add_row({j: Fraction(1)}, 1 / lo)
                add_row({j: Fraction(-1)}, -(1 / hi))
            else:
                # v[o]/1 in [lo, hi]
                add_row({j: Fraction(1)}, hi)
                add_row({j: Fraction(-1)}, -lo)
        else:
            ib, iq = index[q.base_ccy], index[q.quote_ccy]
            add_row({ib: Fraction(-1), iq: lo}, Fraction(0))
            add_row({ib: Fraction(1), iq: -hi}, Fraction(0))

    if not others:
        # Single currency: feasibility only depends on self quotes.
        return all(
            _frac(q.rate_min) <= 1 <= _frac(q.rate_max)
            for q in quotes if q.base_ccy == q.quote_ccy
        )
    try:
        ExactLP(rows, rhs, [Fraction(0)] * n).solve()
    except InfeasibleLP:
        return False
    except UnboundedLP:  # pragma: no cover - zero objective cannot be unbounded
        return False
    return True


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def run_trial(
    month: str, quotes: list[Quote], balances: list[Balance]
) -> TrialResult:
    """Group, validate and solve.  Raises :class:`TrialBlocked` when paused."""
    # Aggregate straight to Fractions: each input decimal is exact, and summing
    # them as rationals never rounds, however large the entries get.  A Decimal
    # sum would be capped at the 28-digit context and could swallow a remainder.
    amounts: dict[str, Fraction] = {}
    for b in balances:
        amounts[b.ccy] = amounts.get(b.ccy, Fraction(0)) + Fraction(b.amount)
    nonzero = {c: a for c, a in amounts.items() if a != 0}

    currencies = {q.base_ccy for q in quotes} | {q.quote_ccy for q in quotes}
    currencies |= set(nonzero)
    components, anchored = _components(quotes, currencies)

    reasons: list[BlockReason] = []
    solutions: list[GroupSolution] = []

    # A CNY->CNY ticket is vacuous unless it excludes 1 (CNY is worth 1 CNY).
    for q in quotes:
        if q.base_ccy == CNY and q.quote_ccy == CNY and not (
            q.rate_min <= 1 <= q.rate_max
        ):
            reasons.append(
                BlockReason(
                    code="contradictory_quotes",
                    message="a CNY/CNY quote must contain the rate 1 (CNY per CNY)",
                    group="CNY",
                    currencies=[CNY],
                    tickets=[q.ticket_no],
                )
            )

    for comp in components:
        involved = [c for c in comp if c in nonzero]
        if not involved:
            # No balance at stake here: this group's quotes cannot block.
            continue
        gid = _group_id(comp)
        group_quotes = sorted(
            (
                q
                for q in quotes
                if (q.base_ccy in comp or q.base_ccy == CNY)
                and (q.quote_ccy in comp or q.quote_ccy == CNY)
                and not (q.base_ccy == CNY and q.quote_ccy == CNY)
            ),
            key=lambda q: q.ticket_no,
        )
        group_amounts = {c: nonzero[c] for c in comp if c in nonzero}

        if not any(c in anchored for c in comp):
            # Unanchored group.  It can only be valued when fixed foreign
            # parities connect the whole component and the balances net to zero
            # under them; otherwise there is no conversion chain to CNY.
            try:
                solution = _solve_unanchored_group(comp, group_quotes, group_amounts)
            except _MissingChain:
                reasons.append(
                    BlockReason(
                        code="missing_conversion_chain",
                        message=(
                            "this balance group has no quote chain to CNY and its "
                            "balances do not net to zero under fixed foreign parities"
                        ),
                        group=gid,
                        currencies=sorted(involved),
                        tickets=[q.ticket_no for q in group_quotes],
                    )
                )
                continue
            # Even a zero-net group must reject contradictory quotes: a net of
            # zero does not make an empty feasible region consistent.
            if not _unanchored_feasible(comp, group_quotes):
                reasons.append(
                    BlockReason(
                        code="contradictory_quotes",
                        message=(
                            "the fixed-parity group admits no common rate set "
                            "(empty feasible region)"
                        ),
                        group=gid,
                        currencies=sorted(comp),
                        tickets=[q.ticket_no for q in group_quotes],
                    )
                )
                continue
            solutions.append(solution)
            continue

        try:
            solutions.append(
                _solve_anchored_group(comp, group_quotes, group_amounts)
            )
        except _InfeasibleGroup:
            reasons.append(
                BlockReason(
                    code="contradictory_quotes",
                    message=(
                        "the quotes in this group admit no common rate set "
                        "(empty feasible region)"
                    ),
                    group=gid,
                    currencies=sorted(comp),
                    tickets=[q.ticket_no for q in group_quotes],
                )
            )

    if reasons:
        reasons.sort(key=lambda r: (r.code, r.group or ""))
        raise TrialBlocked(reasons, solutions)

    return TrialResult(
        month=month,
        quotes=sorted(quotes, key=lambda q: q.ticket_no),
        groups=sorted(solutions, key=lambda g: g.group),
        balance_amounts={c: amounts[c] for c in nonzero},
    )


# --------------------------------------------------------------------------- #
# Response rendering
# --------------------------------------------------------------------------- #


def _corner_payload(
    result: TrialResult,
    rates: dict[str, Fraction],
    provenance: dict[str, dict],
    relative: dict[str, Fraction] | None = None,
) -> dict:
    ordered = [CNY] + sorted(c for c in rates if c != CNY)
    rate_rows = [
        {
            "currency": c,
            "cny_per_unit": fraction_decimal(rates[c]),
            "exact": fraction_text(rates[c]),
            "basis": provenance.get(c, {"source": "unknown"}),
        }
        for c in ordered
    ]

    contributions: list[dict] = []
    total = Fraction(0)
    for ccy in sorted(result.balance_amounts):
        amount = result.balance_amounts[ccy]
        rate = rates.get(ccy, Fraction(0))
        cny_amount = amount * rate
        total += cny_amount
        contributions.append(
            {
                "currency": ccy,
                "amount": fraction_decimal(amount),
                "cny_per_unit": fraction_decimal(rate),
                "cny_amount": fraction_decimal(cny_amount),
            }
        )

    return {
        "cny_net": fraction_decimal(total),
        "cny_net_exact": fraction_text(total),
        "rates": rate_rows,
        "contributions": contributions,
        "quote_checks": quote_checks(result.quotes, rates, relative or {}),
        "exact": all(g.exact for g in result.groups),
    }


def quote_checks(
    quotes: list[Quote],
    rates: dict[str, Fraction],
    relative: dict[str, Fraction] | None = None,
) -> list[dict]:
    """Replay every quote whose two currencies have a returned rate.

    Anchored groups are checked with the CNY rates.  Unanchored zero-net groups
    have no CNY scale (their rates are all zero), so their quotes are replayed
    with the exact relative values instead; the row carries the basis used.
    """
    relative = relative or {}
    rows = []
    for q in sorted(quotes, key=lambda x: x.ticket_no):
        if q.base_ccy not in rates or q.quote_ccy not in rates:
            continue
        if rates[q.quote_ccy] == 0 and q.quote_ccy in relative:
            basis = "relative"
            implied = relative[q.base_ccy] / relative[q.quote_ccy]
        else:
            basis = "cny"
            implied = _implied(q, rates)
        rows.append(
            {
                "ticket_no": q.ticket_no,
                "base_ccy": q.base_ccy,
                "quote_ccy": q.quote_ccy,
                "implied_rate": fraction_decimal(implied),
                "rate_min": fraction_decimal(_frac(q.rate_min)),
                "rate_max": fraction_decimal(_frac(q.rate_max)),
                "satisfied": _frac(q.rate_min) <= implied <= _frac(q.rate_max),
                "basis": basis,
            }
        )
    return rows
