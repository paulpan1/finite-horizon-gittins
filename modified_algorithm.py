"""Modified Algorithm 1 (Section 6.3): float search and exact Bellman certification."""
from fractions import Fraction
from math import floor


def _evaluate(prior_alpha, prior_beta, c, N, A, compute_q=True):
    """Evaluate the threshold policy in the arithmetic of the inputs."""
    def p_success(s, f):
        a = prior_alpha + s
        b = prior_beta + f
        return a / (a + b)

    # After N plays, Stop is compulsory, so H = L = 0.
    H = {(s, N - s): 0 for s in range(N + 1)}
    # The search leaves the pure-failure states at Stop (Section 4.4).
    H.update({(0, f): 0 for f in range(1, N)})
    L = H.copy()
    q = {}

    # Step t = s + f is the number of completed plays (Section 2).
    for t in range(N - 1, -1, -1):
        for s in range(1 if t > 0 else 0, t + 1):
            f = t - s
            # Exact reevaluation follows A, so Stop contributes no plays or reward.
            if not compute_q and s < A[f]:
                H[s, f] = L[s, f] = 0
                continue
            p = p_success(s, f)

            # Play once, then follow A. Eqs. (3.2) and (3.3) give H_plus, L_plus and q.
            H_plus = p + c * (p * H[s + 1, f] + (1 - p) * H[s, f + 1])
            L_plus = 1 + c * (p * L[s + 1, f] + (1 - p) * L[s, f + 1])
            if compute_q and f > 0:  # The search compares q only at states with s > 0 and f > 0.
                q[s, f] = H_plus / L_plus

            # Use the current action to obtain H and L from Eq. (3.4).
            if s >= A[f]:
                H[s, f], L[s, f] = H_plus, L_plus
            else:
                H[s, f], L[s, f] = 0, 0

    g = H[0, 0] / L[0, 0]  # Reward ratio at the initial state, Eq. (4.8).
    return g, q


def _search(prior_alpha, prior_beta, c, N, detect_cycles):
    A = [0] + [N] * (N - 1)
    seen = set()
    while True:
        if detect_cycles:
            policy = tuple(A)
            if policy in seen:
                return None
            seen.add(policy)
        g, q = _evaluate(prior_alpha, prior_beta, c, N, A)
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
        # In float arithmetic an empty round yields a candidate for certification.
        if B == A:
            return A

        A = B


def _bellman(a, b, c, N, rate):
    """Exact F(rate), with Continue compulsory at the initial state (Section 5)."""
    values = [Fraction(0)] * (N + 1)
    for t in range(N - 1, -1, -1):
        for s in range(t + 1):
            p = (a + s) / (a + b + t)
            play = p - rate + c * (p * values[s + 1] + (1 - p) * values[s])
            values[s] = play if t == 0 else max(0, play)
    return values[0]


def modified_gittins_index(N, prior_alpha, prior_beta, c):
    """Return (exact index, thresholds, used_exact_fallback).

    Supply rational parameters as integers, decimal strings, or Fractions.
    For example, use "0.95" for the exact discount 19/20.
    """
    a, b, c = map(Fraction, (prior_alpha, prior_beta, c))
    if type(N) is not int or N < 1 or min(a, b) <= 0 or not 0 < c < 1:
        raise ValueError("Require integer N >= 1, positive priors and 0 < c < 1.")

    try:
        candidate = _search(float(a), float(b), float(c), N, detect_cycles=True)
    except (OverflowError, ZeroDivisionError, ValueError):
        # Extreme inputs may exceed the numeric range of the float search.
        candidate = None
    if candidate is not None:
        g, _ = _evaluate(a, b, c, N, candidate, compute_q=False)
        if _bellman(a, b, c, N, g) == 0:
            return g, candidate, False

    A = _search(a, b, c, N, detect_cycles=False)
    g, _ = _evaluate(a, b, c, N, A, compute_q=False)
    if _bellman(a, b, c, N, g) != 0:
        raise ArithmeticError("The exact policy failed Bellman certification.")
    return g, A, True


if __name__ == "__main__":
    N = 100
    prior_alpha = Fraction("1")
    prior_beta = Fraction("1")
    c = Fraction("0.95")
    g, A, used_fallback = modified_gittins_index(N, prior_alpha, prior_beta, c)
    print("G_N =", float(g))
    print("M* =", float(g / (1 - c)))
    print("Final thresholds =", A)
    print("Exact Bellman residual = 0")
    print("Used exact fallback =", used_fallback)
