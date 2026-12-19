"""
Tier 1: Baseline Finite-Shell Dense Layer-by-Layer Transfer Matrix (Appendix A, Theorem A.3).

Time Complexity:
  O(N^3 * 4^{(N+2)^2 / 9} * poly(N)) = exp((2 ln 2 / 9) N^2 + O(N)).

Used as an exact symbolic baseline in Z[y] for small N (N <= 8) to cross-check
faster reduced-complexity algorithms.
"""

from __future__ import annotations
import math
from collections import defaultdict


def box_Q_layer_tm_3d(a: int, b: int, c: int, max_m: int) -> list[dict[int, int]]:
    """Compute Q_{abc}(t, y) mod t^{max_m+1} via dense layer-to-layer transfer matrix."""
    a, b, c = sorted((a, b, c))
    n_site = a * b
    n_masks = 1 << n_site

    inplane_shared = [0] * n_masks
    popcnt = [0] * n_masks
    for mask in range(n_masks):
        popcnt[mask] = mask.bit_count()
        sh = 0
        for x in range(a):
            for y in range(b):
                idx = x * b + y
                if (mask >> idx) & 1:
                    if x + 1 < a and ((mask >> ((x + 1) * b + y)) & 1):
                        sh += 1
                    if y + 1 < b and ((mask >> (x * b + y + 1)) & 1):
                        sh += 1
        inplane_shared[mask] = sh

    dp: dict[int, list[dict[int, int]]] = {
        0: [defaultdict(int) for _ in range(max_m + 1)]
    }
    dp[0][0][0] = 1

    for _ in range(c):
        new_dp: dict[int, list[dict[int, int]]] = {}
        for prev_mask, poly_list in dp.items():
            for mask in range(n_masks):
                ds = popcnt[mask]
                if ds > max_m:
                    continue
                if ds == 0:
                    target = new_dp.setdefault(mask, [defaultdict(int) for _ in range(max_m + 1)])
                    for tm in range(max_m + 1):
                        for yp, val in poly_list[tm].items():
                            if val:
                                target[tm][yp] += val
                else:
                    vert_shared = (prev_mask & mask).bit_count()
                    dy = 3 * ds - inplane_shared[mask] - vert_shared
                    target = new_dp.setdefault(mask, [defaultdict(int) for _ in range(max_m + 1)])
                    for tm in range(max_m + 1 - ds):
                        for yp, val in poly_list[tm].items():
                            if val:
                                target[tm + ds][yp + dy] += val
        dp = new_dp

    Q = [defaultdict(int) for _ in range(max_m + 1)]
    for poly_list in dp.values():
        for tm in range(max_m + 1):
            for yp, val in poly_list[tm].items():
                if val:
                    Q[tm][yp] += val
    return Q


def newton_Hm_symbolic(Q: list[dict[int, int]], max_m: int) -> list[dict[int, int]]:
    """Logarithmic recursion (Corollary A.1): H_m = m Q_m - sum_{j=1}^{m-1} Q_j H_{m-j}."""
    H: list[dict[int, int]] = [{} for _ in range(max_m + 1)]
    for m in range(1, max_m + 1):
        hm = defaultdict(int)
        for yp, val in Q[m].items():
            hm[yp] += m * val
        for j in range(1, m):
            for yp1, v1 in Q[j].items():
                if not v1:
                    continue
                for yp2, v2 in H[m - j].items():
                    if not v2:
                        continue
                    hm[yp1 + yp2] -= v1 * v2
        H[m] = {k: v for k, v in hm.items() if v != 0}
    return H


def divide_by_one_minus_y_pow(poly_dict: dict[int, int], n: int, max_deg: int) -> list[int]:
    """Exact polynomial division C_n(y) / (1 - y)^n in Z[y] (Theorem 4.4)."""
    max_in = max(poly_dict.keys(), default=0)
    arr = [poly_dict.get(k, 0) for k in range(max(max_in + 1, max_deg + n + 1))]
    for _ in range(n):
        new_arr = [0] * len(arr)
        acc = 0
        for k, val in enumerate(arr):
            acc += val
            new_arr[k] = acc
        if acc != 0:
            raise ValueError(f"Exact division by (1 - y)^{n} left non-zero remainder {acc}")
        arr = new_arr[:-1]
    return arr[: max_deg + 1]


def compute_pal_3d_tier1(N: int) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """
    Compute exact G_m(y) (1 <= m <= N) and Pal_n(y) (1 <= n <= N) using Tier 1 naive layer TM.
    Returns (G_coeffs, Pal_coeffs) as lists of integer coefficients in y^0, y^1, ...
    """
    G_dicts = [defaultdict(int) for _ in range(N + 1)]
    for a in range(1, N + 3):
        for b in range(a, N + 3):
            for c in range(b, N + 3):
                r = N + 2 - a - b - c
                if 0 <= r <= 5:
                    if a == b == c:
                        nu = 1
                    elif a == b or b == c:
                        nu = 3
                    else:
                        nu = 6
                    w = nu * ((-1) ** r) * math.comb(5, r)
                    Q = box_Q_layer_tm_3d(a, b, c, N)
                    H = newton_Hm_symbolic(Q, N)
                    for m in range(1, N + 1):
                        for yp, val in H[m].items():
                            G_dicts[m][yp] -= w * val

    G_out: dict[int, list[int]] = {}
    for m in range(1, N + 1):
        G_out[m] = [G_dicts[m].get(k, 0) for k in range(3 * m + 1)]

    Pal_out: dict[int, list[int]] = {}
    for n in range(1, N + 1):
        Cn = defaultdict(int)
        Cn[0] = math.comb(2 * n, n) // 2
        for m in range(1, n + 1):
            cb = math.comb(2 * n, n + m)
            for k, val in enumerate(G_out[m]):
                if val:
                    Cn[k] += cb * val
        Pal_out[n] = divide_by_one_minus_y_pow(Cn, n, 2 * n)

    return G_out, Pal_out
