"""Exact rational linear programming with the two-phase simplex method.

The closing trial must never let binary floating point decide whether a
fractional remainder survives: large offsetting entries can leave a net amount
of 1e-30 against legs of 1e30, which a float LP simply rounds to zero (or
refuses to solve once coefficients overflow HiGHS' tolerances).  Every input
of this service is a finite decimal, so every coefficient is an exact
``Fraction`` and the whole LP can be solved over the rationals.

Tableau convention
------------------
Constraint rows are equalities ``A_i x + s_i = b_i`` with slacks ``s_i >= 0``.
An objective row is the equation ``z + r.x = v``: its variable columns hold
reduced costs ``r`` and its right-hand side holds the current objective value
``v``.  For minimization a negative reduced cost is an improving direction, so
Bland's rule enters the smallest-index negative column; the optimum is reached
when no negative reduced cost remains.  Phase I uses an artificial variable on
every negative-rhs row and minimizes their sum; phase II re-prices the real
objective against the basis phase I produced.

The basis is tracked explicitly (which column is basic in each constraint row)
so re-pricing never mistakes a degenerate zero unit column for a basic one.
All arithmetic is exact; the only rounding anywhere in the trial happens when
a result is rendered to a decimal string.
"""

from __future__ import annotations

from fractions import Fraction


class InfeasibleLP(Exception):
    """The constraint polyhedron is empty."""


class UnboundedLP(Exception):
    """The objective can improve without limit."""


class ExactLP:
    r"""Solve ``minimize c·x`` subject to ``A x <= b`` and ``x >= 0`` exactly."""

    def __init__(
        self,
        A: list[list[Fraction]],
        b: list[Fraction],
        c: list[Fraction],
    ) -> None:
        self.m0 = len(b)
        self.n = len(c)
        if any(len(row) != self.n for row in A):
            raise ValueError("each constraint row must have one coefficient per variable")
        self.A = [[Fraction(v) for v in row] for row in A]
        self.b = [Fraction(v) for v in b]
        self.c = [Fraction(v) for v in c]
        # Column layout: n structural vars, m slacks, then one artificial per
        # negative-rhs row.
        self.art_col_of: list[int | None] = [None] * self.m0
        self.total_cols = self.n + self.m0
        for i in range(self.m0):
            if self.b[i] < 0:
                self.art_col_of[i] = self.total_cols
                self.total_cols += 1
        self.art_rows = [i for i, col in enumerate(self.art_col_of) if col is not None]
        # m = current number of constraint rows (redundant rows may be dropped).
        self.m = self.m0
        # basis[i] = column currently basic in constraint row i.
        self.basis: list[int] = []

    @property
    def p1(self) -> int:
        """Row index of the phase-I objective (always just past constraints)."""
        return self.m

    @property
    def p2(self) -> int:
        """Row index of the phase-II objective."""
        return self.m + 1

    # ------------------------------------------------------------------ #
    # Tableau construction
    # ------------------------------------------------------------------ #

    def _initial_tableau(self) -> list[list[Fraction]]:
        n, m = self.n, self.m0
        width = self.total_cols + 1  # + rhs
        t: list[list[Fraction]] = [
            [Fraction(0) for _ in range(width)] for _ in range(m + 2)
        ]
        self.basis = [n + i for i in range(m)]  # every row starts on its slack
        for i in range(m):
            for j in range(n):
                t[i][j] = self.A[i][j]
            t[i][n + i] = Fraction(1)
            if self.art_col_of[i] is not None:
                t[i][self.art_col_of[i]] = Fraction(1)
            t[i][-1] = self.b[i]

        # Normalize negative-rhs rows so the artificial variable starts as a
        # feasible basic variable.  The artificial column keeps its unit +1
        # (only the original coefficients and the rhs are negated), otherwise
        # the basis column would cease to be a unit vector.
        for i in self.art_rows:
            art = self.art_col_of[i]
            for j in range(width):
                if j == art:
                    continue
                t[i][j] = -t[i][j]
            self.basis[i] = art  # type: ignore[assignment]

        # Phase-I objective row z1 = sum of artificials, canonicalized against
        # the starting basis (artificial basics must show zero reduced cost).
        phase1_costs = [Fraction(0)] * self.total_cols
        for col in self.art_col_of:
            if col is not None:
                phase1_costs[col] = Fraction(1)
        self._canonical_objective(t, self.p1, phase1_costs)
        return t

    def _canonical_objective(
        self, t: list[list[Fraction]], obj_row: int, costs: list[Fraction]
    ) -> None:
        """Write ``z = costs.x`` as a row canonical for the current basis.

        Starts from ``z - costs.x = 0`` and adds ``costs[basic]`` times each
        basic constraint row, zeroing every basic column; the rhs becomes the
        objective value at the current basic solution.  ``costs`` is indexed by
        tableau column (structural + slack + artificial).
        """
        width = len(t[0])
        row = [Fraction(0) for _ in range(width)]
        for j in range(width - 1):
            row[j] = -costs[j]
        for i, basic_col in enumerate(self.basis):
            cost = costs[basic_col]
            if cost:
                for k in range(width):
                    row[k] += cost * t[i][k]
        t[obj_row] = row

    def _pivot(self, t: list[list[Fraction]], row: int, col: int) -> None:
        pivot = t[row][col]
        pivot_row = [v / pivot for v in t[row]]
        t[row] = pivot_row
        for i, trow in enumerate(t):
            if i == row:
                continue
            factor = trow[col]
            if not factor:
                continue
            # Touch only the nonzero pivot-row entries; every other cell is
            # unchanged and copying it would just rebuild identical Fractions.
            new_row = list(trow)
            for j, pivot_value in enumerate(pivot_row):
                if pivot_value:
                    new_row[j] = trow[j] - factor * pivot_value
            t[i] = new_row
        self.basis[row] = col

    def _simplex(self, t: list[list[Fraction]], obj_row: int) -> None:
        """Minimize the objective row in place, using Bland's rule.

        The objective row has the layout ``z + r.x = v``.  Increasing a
        non-basic variable by one unit changes ``z`` by ``-r_j`` (the row must
        stay balanced), so a *positive* reduced cost ``r_j`` is the improving
        direction for minimization; Bland enters the smallest such index.
        """
        width = len(t[0]) - 1
        while True:
            enter = next((j for j in range(width) if t[obj_row][j] > 0), None)
            if enter is None:
                return
            best_ratio = None
            leave = None
            for i in range(self.m):
                a = t[i][enter]
                if a <= 0:
                    continue
                ratio = t[i][-1] / a
                if best_ratio is None or ratio < best_ratio:
                    best_ratio = ratio
                    leave = i
            if leave is None:
                raise UnboundedLP("objective is unbounded on the feasible region")
            self._pivot(t, leave, enter)

    # ------------------------------------------------------------------ #
    # Phase I -> phase II transition
    # ------------------------------------------------------------------ #

    def _drive_out_artificials(self, t: list[list[Fraction]], art_set: set[int]) -> None:
        """Swap zero-valued artificial basics for non-artificial variables.

        Phase I can finish with an artificial still basic at value zero
        (degenerate basis).  Pivot its row on any non-artificial column with a
        nonzero coefficient; if the whole row is zero it is a redundant
        constraint and gets dropped by the caller.
        """
        width = len(t[0]) - 1
        for i in list(range(self.m)):
            if self.basis[i] not in art_set:
                continue
            pivot_col = next(
                (j for j in range(width) if j not in art_set and t[i][j] != 0),
                None,
            )
            if pivot_col is not None:
                self._pivot(t, i, pivot_col)

    # ------------------------------------------------------------------ #
    # Public solve
    # ------------------------------------------------------------------ #

    def solve(self) -> tuple[list[Fraction], Fraction]:
        """Return ``(x, optimal_value)`` for the minimization problem."""
        # With no constraints every variable is free on [0, +inf): a nonzero
        # objective coefficient makes the problem unbounded, otherwise x = 0.
        if self.m0 == 0:
            if any(c != 0 for c in self.c):
                raise UnboundedLP("objective is unbounded on the feasible region")
            return [Fraction(0)] * self.n, Fraction(0)

        t = self._initial_tableau()

        if self.art_rows:
            self._simplex(t, self.p1)
            if t[self.p1][-1] != 0:
                raise InfeasibleLP("phase I ended with a positive artificial sum")
            art_set = {c for c in self.art_col_of if c is not None}
            self._drive_out_artificials(t, art_set)
            # Rows still based on an artificial variable are all-zero rows.
            dead_rows = {i for i, col in enumerate(self.basis) if col in art_set}
            kept_rows = [i for i in range(len(t)) if i not in dead_rows]
            kept_cols = [j for j in range(len(t[0])) if j not in art_set]
            t = [[t[i][j] for j in kept_cols] for i in kept_rows]
            self.m -= len(dead_rows)
            col_map = {old: new for new, old in enumerate(kept_cols)}
            self.basis = [
                col_map[col]
                for i, col in enumerate(self.basis)
                if i not in dead_rows
            ]

        # Phase II: structural columns keep c_j, slack columns cost zero.
        costs = [Fraction(0)] * (len(t[0]) - 1)
        for j in range(self.n):
            costs[j] = self.c[j]
        self._canonical_objective(t, self.p2, costs)
        self._simplex(t, self.p2)

        x = [Fraction(0) for _ in range(self.n)]
        for i, col in enumerate(self.basis):
            if col < self.n:
                x[col] = t[i][-1]
        return x, t[self.p2][-1]


def exact_minimize(
    A: list[list[Fraction]],
    b: list[Fraction],
    c: list[Fraction],
) -> tuple[list[Fraction], Fraction]:
    return ExactLP(A, b, c).solve()
