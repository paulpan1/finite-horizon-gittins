"""Run the experiments for Tables 1-4 with python check_tables.py.

Select one table with --table 1, 2, 3, or 4.
Table 4 uses SciPy 1.17.0 and psutil on Linux or Windows.
"""
import argparse
import os
import platform
from decimal import Decimal
from fractions import Fraction
from itertools import permutations
from math import floor
from statistics import median
from time import perf_counter

from modified_algorithm import modified_gittins_index

PRIORS = ((1, 1), (2, 5))
DISCOUNTS = (Fraction("0.95"), Fraction("0.99"))
HORIZONS = (32, 128, 512)


def gittins_index(N, prior_alpha, prior_beta, c, *, audit=None):
    """Parameterized implementation of the Algorithm 1 loop in algorithm1.py."""
    prior_alpha, prior_beta, c = map(Fraction, (prior_alpha, prior_beta, c))
    if type(N) is not int or N < 1 or min(prior_alpha, prior_beta) <= 0 or not 0 < c < 1:
        raise ValueError("N must be a positive integer, the Beta parameters must be positive, and 0 < c < 1.")

    # A[f] is the minimum number of successes required to continue after f failures.
    # A[f] = N means Stop at every playable state in column f.
    A = [0] + [N] * (N - 1)

    def p_success(s, f):
        a = prior_alpha + s
        b = prior_beta + f
        return a / (a + b)

    # 2. Policy evaluation (Algorithm 1, step 2).
    rounds = 0
    while True:
        # After N plays, Stop is compulsory, so H = L = 0.
        H = {(s, N - s): 0 for s in range(N + 1)}
        # For f > 0, q(0, f) < g in every round (Section 4.4), so these states stay Stop.
        H.update({(0, f): 0 for f in range(1, N)})
        L = H.copy()
        q = {}

        # Step t = s + f is the number of completed plays (Section 2).
        for t in range(N - 1, -1, -1):
            for s in range(1 if t > 0 else 0, t + 1):
                f = t - s
                p = p_success(s, f)

                # Play once, then follow A. Eqs. (3.2) and (3.3) give H_plus, L_plus and q.
                H_plus = p + c * (p * H[s + 1, f] + (1 - p) * H[s, f + 1])
                L_plus = 1 + c * (p * L[s + 1, f] + (1 - p) * L[s, f + 1])
                if f > 0:  # The search compares q only at states with s > 0 and f > 0.
                    q[s, f] = H_plus / L_plus

                # Use the current action to obtain H and L from Eq. (3.4).
                if s >= A[f]:
                    H[s, f], L[s, f] = H_plus, L_plus
                else:
                    H[s, f], L[s, f] = 0, 0

        g = H[0, 0] / L[0, 0]  # Reward ratio at the initial state, Eq. (4.8).
        if audit is not None:
            q = audit.count_geometric(q)
        B = A.copy()  # Record proposals in B using the same policy A throughout the round.

        # 3. Additions from Stop to Continue (Section 4.4.1).
        # Column f = 0 starts entirely Continue. The initial action is fixed.
        # Theorem 1 rules out removals at other states in the column.
        for f in range(1, N):
            # Eq. (4.26) selects playable Stop states with s >= 1 and s >= B[f - 1].
            bottom = max(1, B[f - 1])
            top = min(A[f] - 1, N - f - 1)

            # Test the largest eligible s first, since q is nondecreasing in s (Theorem 1).
            if bottom <= top and q[top, f] > g:
                # At eligible states below top, q equals p_success(s, f) by Eq. (4.27).
                # Eq. (4.28) requires s > cutoff. Use top if no smaller eligible s qualifies.
                cutoff = g * (prior_beta + f) / (1 - g) - prior_alpha
                B[f] = min(top, max(bottom, floor(cutoff) + 1))

        # 4. Removals from Continue to Stop (Section 4.4.2).
        for f in range(N - 1, 0, -1):
            if B[f] < A[f]:
                continue  # An addition has already been proposed in this column.

            # Eq. (4.29) requires A[f] <= s < B[f + 1] and s + f < N.
            # Use B[N] = N when processing the last column.
            bottom = A[f]
            next_boundary = B[f + 1] if f + 1 < N else N
            top = min(next_boundary - 1, N - f - 1)

            if bottom > top or q[bottom, f] >= g:
                continue  # The interval is empty or no eligible state has q < g.

            # The state at bottom has q < g. Scan down from top to the largest s with q < g.
            s = top
            while s > bottom and q[s, f] >= g:
                s -= 1

            # By monotonicity, all states from bottom through s switch to Stop.
            # The updated B[f] bounds the next scan in column f - 1.
            first = s + 1
            B[f] = first if first + f < N else N

        # 5. Termination or update (Algorithm 1, step 5).
        # In an empty round, g = G_N (Section 4.5).
        if audit is not None:
            audit.verify_round(A, B, g)
        if B == A:
            break

        A = B
        rounds += 1
    return g, A, rounds


def bellman_value(a, b, c, N, rate):
    """Exact Bellman residual F(rate), using a common integer scale at each step."""
    # At step t + 1, the unit of stored values is 1/(rate.denominator * scale).
    # The factor (a + b + t) * c.denominator clears the denominators of the
    # transition probabilities and the discount factor.
    scale = 1
    values = [0] * (N + 1)
    for t in range(N - 1, -1, -1):
        total = a + b + t
        factor = c.denominator * scale
        immediate = (a * rate.denominator - total * rate.numerator) * factor
        increment = rate.denominator * factor
        for s in range(t + 1):
            future = (a + s) * values[s + 1] + (b + t - s) * values[s]
            play = immediate + c.numerator * future
            values[s] = max(0, play) if t else play
            immediate += increment
        scale = total * factor
    return Fraction(values[0], rate.denominator * scale)


def lower_endpoint(a, b, c, N):
    lo, hi = Fraction(a, a + b), Fraction(1)
    for _ in range(75):
        mid = (lo + hi) / 2
        value = bellman_value(a, b, c, N, mid)
        if value == 0:
            lo = mid
            break
        if value > 0:
            lo = mid
        else:
            hi = mid
    unit = Fraction(1, 10**22)
    left = (lo // unit) * unit
    if bellman_value(a, b, c, N, left + unit) > 0:
        left += unit
    return left


def decimal_value(x):
    return Decimal(x.numerator) / Decimal(x.denominator)


def table1():
    print("Table 1: prior | N | G_N | F(g_C) | lower endpoint", flush=True)
    c = Fraction("0.99")
    for N in HORIZONS:
        for a, b in PRIORS:
            g, _, _ = gittins_index(N, a, b, c)
            left = lower_endpoint(a, b, c, N)
            right = left + Fraction(1, 10**22)
            residual = bellman_value(a, b, c, N, g)
            if not (residual == 0 and bellman_value(a, b, c, N, left) > 0
                    and bellman_value(a, b, c, N, right) < 0):
                raise ArithmeticError(f"Bellman check failed: {(a, b, N)}")
            print(f"Beta({a},{b}) {N} {decimal_value(g):.15f} {residual} {decimal_value(left):.22f}", flush=True)


def table2():
    print("Table 2: c | prior | nonempty rounds for N = 32, 128, 512", flush=True)
    for c in DISCOUNTS:
        for a, b in PRIORS:
            counts = [gittins_index(N, a, b, c)[2] for N in HORIZONS]
            print(f"{float(c):.2f} Beta({a},{b})", *counts, flush=True)


class SearchAudit:
    """Compare two updates from the same policy and count their sign tests."""
    def __init__(self):
        self.geometric = 0
        self.individual = 0

    def count_geometric(self, q):
        self.q = q
        return self

    def __getitem__(self, state):
        # The geometric improvement code reads q once per explicit sign test.
        self.geometric += 1
        return self.q[state]

    def verify_round(self, A, geometric_update, g):
        B = A.copy()
        N = len(A)
        for f in range(1, N):
            for s in range(max(1, B[f - 1]), min(A[f], N - f)):
                self.individual += 1
                if self.q[s, f] > g:
                    B[f] = min(B[f], s)
        for f in range(N - 1, 0, -1):
            if B[f] < A[f]:
                continue
            right = B[f + 1] if f + 1 < N else N
            for s in range(A[f], min(right, N - f)):
                self.individual += 1
                if self.q[s, f] < g:
                    B[f] = s + 1 if s + 1 + f < N else N
        if B != geometric_update:
            raise ArithmeticError("The two searches proposed different thresholds.")


def table3():
    print("Table 3: c | prior | N | geometric | state by state | reduction (%)", flush=True)
    for c in DISCOUNTS:
        for a, b in PRIORS:
            for N in HORIZONS:
                audit = SearchAudit()
                gittins_index(N, a, b, c, audit=audit)
                reduction = 100 * (1 - audit.geometric / audit.individual)
                print(f"{float(c):.2f} Beta({a},{b}) {N} {audit.geometric} "
                      f"{audit.individual} {reduction:.1f}", flush=True)


def highs_index(N, a, b, c):
    """Solve the normalized flow LP in Eq. (4.6) by dual simplex."""
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix

    states = [(s, t - s) for t in range(N + 1) for s in range(t + 1)]
    row = {state: i for i, state in enumerate(states)}
    normalization = len(states)
    rows, cols, data = [], [], []
    objective = []

    def add_column(cost, entries):
        column = len(objective)
        objective.append(cost)
        for i, coefficient in entries:
            rows.append(i)
            cols.append(column)
            data.append(coefficient)

    # Sigma supplies flow at the initial state. All variables are nonnegative.
    add_column(0, [(row[0, 0], -1)])
    for s, f in states:
        i = row[s, f]
        terminal = s + f == N
        # Stop is available everywhere except at the initial state.
        if (s, f) != (0, 0):
            add_column(0, [(i, 1)])  # Stop consumes flow without sending any on.
        # Continue is available at every playable state.
        if not terminal:
            p = Fraction(a + s, a + b + s + f)
            # Continue sends discounted flow to both successors. Its weight
            # counts toward the unit total. linprog minimizes negative reward.
            add_column(-float(p), [
                (i, 1), (row[s + 1, f], -float(c * p)),
                (row[s, f + 1], -float(c * (1 - p))), (normalization, 1),
            ])

    matrix = coo_matrix((data, (rows, cols)),
                        shape=(len(states) + 1, len(objective))).tocsc()
    rhs = [0] * len(states) + [1]
    result = linprog(objective, A_eq=matrix, b_eq=rhs, bounds=(0, None),
                     method="highs-ds", options={"primal_feasibility_tolerance": 1e-10,
                                                 "dual_feasibility_tolerance": 1e-10})
    if not result.success:
        raise RuntimeError(f"HiGHS failed: {result.message}")
    return -result.fun


def table4():
    import psutil
    process = psutil.Process()
    cpu = min(process.cpu_affinity())
    process.cpu_affinity([cpu])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    import scipy
    print(f"Python {platform.python_version()}, SciPy {scipy.__version__}, logical CPU {cpu}")
    print("Table 4: c | prior | N | Algorithm 1 ms | Modified ms | HiGHS ms", flush=True)
    methods = (gittins_index, modified_gittins_index, highs_index)
    # Match the order of the nine timed rounds in the original benchmark.
    timed_orders = list(permutations(methods))
    timed_orders.extend((methods, methods[1:] + methods[:1], methods[2:] + methods[:2]))
    max_error = 0.0
    fallbacks = 0
    for c in DISCOUNTS:
        for N in (32, 128):
            for a, b in PRIORS:
                args = (N, a, b, c)
                times = {fn: [] for fn in methods}
                # Round -1 is the untimed warm-up for each method.
                for run, order in enumerate((methods, *timed_orders), start=-1):
                    results = {}
                    for fn in order:
                        start = perf_counter()
                        result = fn(*args)
                        elapsed = perf_counter() - start
                        results[fn] = result
                        if run >= 0:
                            times[fn].append(1000 * elapsed)
                    g = results[gittins_index][0]
                    exact_candidate, _, used_fallback = results[modified_gittins_index]
                    if exact_candidate != g:
                        raise ArithmeticError("Certified indices disagree.")
                    fallbacks += int(used_fallback)
                    error = abs(results[highs_index] - float(g))
                    if not error < 1e-10:
                        raise ArithmeticError(f"HiGHS disagrees with the exact index for {args}.")
                    max_error = max(max_error, error)
                print(f"{float(c):.2f} Beta({a},{b}) {N}",
                      *(f"{median(times[fn]):.2f}" for fn in methods), flush=True)
    print("Modified exact fallbacks (including warm-ups):", fallbacks)
    print(f"Maximum HiGHS absolute difference: {max_error:.4e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=int, choices=(1, 2, 3, 4))
    selected = parser.parse_args().table
    for number, experiment in enumerate((table1, table2, table3, table4), start=1):
        if selected in (None, number):
            experiment()
