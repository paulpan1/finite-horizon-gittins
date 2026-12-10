from fractions import Fraction
from math import floor

# 1. Parameters and initial policy (Algorithm 1, step 1).
N = 100

# Fraction("0.95") represents 19/20 exactly, so comparisons with g are exact.
# On a tie (q == g), keep the current decision (Section 4.4).
prior_alpha = Fraction("1")
prior_beta = Fraction("1")
c = Fraction("0.95")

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
    if B == A:
        break

    A = B
    rounds += 1

print("G_N =", float(g))
print("M* =", float(g / (1 - c)))
print("Nonempty rounds =", rounds)
print("Final thresholds =", A)
