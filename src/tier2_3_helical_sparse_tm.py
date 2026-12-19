"""
Tier 2 & Tier 3: High-Speed Reduced-Complexity Finite-Lattice Engines
  - Tier 2: Dense In-Place Helical Butterfly Single-Site Frontier TM + Multi-Prime Modular CRT
            Complexity: O(N^3 * 2^{(N+2)^2 / 9}) [square-root exponential speedup over Tier 1's 4^{ab}]
  - Tier 3: Sparse Bounded-Hamming-Weight In-Place Helical Butterfly TM + Multi-Prime Modular CRT
            Complexity: O(poly(N) * sum_{k=0}^N comb(N^2/9, k) (N - k + 1)) = exp(O(N log N))
            [Asymptotic exponent reduction from Theta(N^2) down to O(N log N)!]

Additional algorithmic optimizations:
  1. Single-pass c-shell sweeping: For each cross-section (a, b), a SINGLE sweep from z = 1..c_max
     simultaneously emits Q_{a,b,c} for all active shell heights c in [c_min, c_max].
  2. Zero-allocation in-place 2x2 butterfly updates with non-negative y-exponents (3 - c_in, 2 - c_in).
  3. Multi-prime 31-bit modular arithmetic + parallel evaluation across (prime, y_0) tasks via Numba
     @njit(parallel=True), completely eliminating O(N^2)-bit big-integer arithmetic (vs Paper Appendix B
     Kronecker substitution y = 2^{9N}) and polynomial convolution in y, while reducing per-thread
     memory by a factor of 3N/2 so the frontier table fits in CPU cache.
"""

from __future__ import annotations
import math
import numpy as np
from numba import njit, prange
from .tier1_naive_layer_tm import divide_by_one_minus_y_pow


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def select_31bit_primes(N: int) -> list[int]:
    """Select distinct primes < 2^31 whose product exceeds 2 * 108^N + 1024."""
    bound = 2 * (108 ** max(1, N)) + 1024
    primes: list[int] = []
    prod = 1
    cand = (1 << 31) - 1
    while prod <= bound:
        if _is_prime(cand):
            primes.append(cand)
            prod *= cand
        cand -= 2
    return primes


@njit(cache=True)
def _generate_sparse_masks_numba(M: int, max_k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Generate all M-bit masks with popcount <= max_k using Gosper's hack, sorted by (popcount, mask).
    Returns:
      masks: int64[num_masks]
      popcnts: int32[num_masks]
      offsets: int64[num_masks]  (start offset in 1D sparse DP array; length for mask is max_k - k + 1)
      k_starts: int64[max_k + 2] (slice [k_starts[k] : k_starts[k+1]] in masks has popcount == k)
      total_len: int64           (total scalar entries in sparse DP buffer)
    """
    lim_k = min(M, max_k)
    # Count total masks first
    total_masks = 0
    for k in range(lim_k + 1):
        # comb(M, k)
        c = 1
        for j in range(1, k + 1):
            c = (c * (M - k + j)) // j
        total_masks += c

    masks = np.empty(total_masks, dtype=np.int64)
    popcnts = np.empty(total_masks, dtype=np.int32)
    offsets = np.empty(total_masks, dtype=np.int64)
    k_starts = np.zeros(lim_k + 2, dtype=np.int64)

    pos = 0
    cur_off = 0
    # k = 0
    k_starts[0] = 0
    masks[0] = 0
    popcnts[0] = 0
    offsets[0] = 0
    pos = 1
    cur_off = max_k + 1
    k_starts[1] = 1

    limit_mask = np.int64(1) << M
    for k in range(1, lim_k + 1):
        seg_len = max_k - k + 1
        x = (np.int64(1) << k) - 1
        while x < limit_mask:
            masks[pos] = x
            popcnts[pos] = k
            offsets[pos] = cur_off
            pos += 1
            cur_off += seg_len
            c_bit = x & -x
            r_bit = x + c_bit
            x = (((r_bit ^ x) >> 2) // c_bit) | r_bit
        k_starts[k + 1] = pos

    return masks, popcnts, offsets, k_starts, cur_off


@njit(cache=True)
def _binary_search_mask(masks: np.ndarray, lo: int, hi: int, target: np.int64) -> int:
    while lo < hi:
        mid = (lo + hi) >> 1
        val = masks[mid]
        if val < target:
            lo = mid + 1
        elif val > target:
            hi = mid
        else:
            return mid
    return -1


@njit(cache=True)
def _newton_Hm_mod(Q: np.ndarray, N: int, p: np.int64, H_out: np.ndarray) -> None:
    """In-place O(N^2) modular Newton recursion H_m = m Q_m - sum_{j=1}^{m-1} Q_j H_{m-j} mod p."""
    for m in range(1, N + 1):
        acc = (np.int64(m) * Q[m]) % p
        for j in range(1, m):
            acc = (acc - (Q[j] * H_out[m - j]) % p) % p
        if acc < 0:
            acc += p
        H_out[m] = acc


@njit(parallel=True, cache=True)
def _eval_cross_section_sparse_batch(
    a: int,
    b: int,
    c_max: int,
    N: int,
    c_weights: np.ndarray,      # int64[c_max + 1]: shell weight omega_{a,b,c} (0 if inactive)
    tasks_p: np.ndarray,        # int64[n_tasks]
    tasks_y: np.ndarray,        # int64[n_tasks]
    G_contrib: np.ndarray,      # int64[n_tasks, N + 1] (accumulated contribution for this (a,b))
) -> None:
    """
    Sparse Bounded-Weight Helical Single-Site Frontier TM (Tier 3, exp(O(N log N))).
    Sweeps (a, b) up to height c_max in parallel over all (prime, y_0) tasks.
    """
    M = a * b
    masks, popcnts, offsets, k_starts, total_len = _generate_sparse_masks_numba(M, N)
    num_masks = len(masks)
    lim_k = min(M, N)

    # Fast O(1) lookup table if M <= 26 (<= 256 MB shared across all threads), else O(log) binary search
    use_lut = M <= 26
    lut_size = (1 << M) if use_lut else 1
    mask_to_off = np.full(lut_size, -1, dtype=np.int32)
    if use_lut:
        for idx in range(num_masks):
            mask_to_off[masks[idx]] = np.int32(offsets[idx])

    n_tasks = len(tasks_p)
    for t_id in prange(n_tasks):
        p = tasks_p[t_id]
        p32 = np.int32(p)
        y0 = tasks_y[t_id] % p
        # Precompute y0^0, y0^1, y0^2, y0^3 mod p
        ypow = np.empty(4, dtype=np.int64)
        ypow[0] = 1
        ypow[1] = y0
        ypow[2] = (y0 * y0) % p
        ypow[3] = (ypow[2] * y0) % p

        # int32 DP buffer halves memory footprint & RAM bandwidth (all residues < p < 2^31)
        dp = np.zeros(total_len, dtype=np.int32)
        dp[0] = np.int32(1)  # mask = 0, s = 0

        Q_cur = np.empty(N + 1, dtype=np.int64)
        H_cur = np.empty(N + 1, dtype=np.int64)
        local_G = np.zeros(N + 1, dtype=np.int64)

        for z in range(c_max):
            for x in range(a):
                has_x = x > 0
                for y in range(b):
                    has_y = y > 0
                    i = x * b + y
                    # Dynamic spin-count cap: after placing (z*M + i + 1) sites, total minus spins <= z*M + i + 1
                    cur_max_s = z * M + i + 1
                    if cur_max_s > N:
                        cur_max_s = N
                    max_k0 = cur_max_s - 1
                    if max_k0 > lim_k:
                        max_k0 = lim_k
                    step_active_end = k_starts[max_k0 + 1]

                    bit_i = np.int64(1) << i
                    bit_left = np.int64(1) << (i - b) if has_x else np.int64(0)
                    bit_back = np.int64(1) << (i - 1) if has_y else np.int64(0)

                    for idx in range(step_active_end):
                        m0 = masks[idx]
                        if (m0 & bit_i) != 0:
                            continue
                        k0 = popcnts[idx]
                        off0 = offsets[idx]
                        m1 = m0 | bit_i
                        if use_lut:
                            off1 = np.int64(mask_to_off[m1])
                        else:
                            idx1 = _binary_search_mask(masks, k_starts[k0 + 1], k_starts[k0 + 2], m1)
                            off1 = offsets[idx1]

                        c_in = (1 if (m0 & bit_left) != 0 else 0) + (1 if (m0 & bit_back) != 0 else 0)
                        w0 = ypow[3 - c_in]
                        w1 = ypow[2 - c_in]

                        max_u = cur_max_s - k0
                        for u in range(max_u, 1, -1):
                            a_u = np.int64(dp[off0 + u])
                            b_u = np.int64(dp[off1 + u - 1])
                            a_prev = np.int64(dp[off0 + u - 1])
                            b_prev = np.int64(dp[off1 + u - 2])

                            s_val = a_u + b_u
                            if s_val >= p:
                                s_val -= p
                            dp[off0 + u] = np.int32(s_val)
                            dp[off1 + u - 1] = np.int32((w0 * a_prev + w1 * b_prev) % p)

                        # u = 1 (s = k0 + 1, b_prev = 0)
                        a_1 = np.int64(dp[off0 + 1])
                        b_1 = np.int64(dp[off1])
                        s_val = a_1 + b_1
                        if s_val >= p:
                            s_val -= p
                        dp[off0 + 1] = np.int32(s_val)
                        dp[off1] = np.int32((w0 * np.int64(dp[off0])) % p)
                        # u = 0: dp[off0] unchanged because old B_{k0} == 0!

            c_cur = z + 1
            w_shell = c_weights[c_cur]
            if w_shell != 0:
                Q_cur[:] = 0
                max_s_layer = c_cur * M
                if max_s_layer > N:
                    max_s_layer = N
                max_k_layer = max_s_layer if max_s_layer < lim_k else lim_k
                sum_end = k_starts[max_k_layer + 1]
                for idx in range(sum_end):
                    k = popcnts[idx]
                    off = offsets[idx]
                    for u in range(max_s_layer - k + 1):
                        Q_cur[k + u] += np.int64(dp[off + u])
                for s_idx in range(N + 1):
                    Q_cur[s_idx] %= p

                _newton_Hm_mod(Q_cur, N, p, H_cur)
                # G_m = - sum omega_{abc} H_m[Q_{abc}]
                neg_w = (-w_shell) % p
                if neg_w < 0:
                    neg_w += p
                for m in range(1, N + 1):
                    local_G[m] = (local_G[m] + neg_w * H_cur[m]) % p

        for m in range(1, N + 1):
            G_contrib[t_id, m] = (G_contrib[t_id, m] + local_G[m]) % p


@njit(parallel=True, cache=True)
def _eval_cross_section_dense_batch(
    a: int,
    b: int,
    c_max: int,
    N: int,
    c_weights: np.ndarray,
    tasks_p: np.ndarray,
    tasks_y: np.ndarray,
    G_contrib: np.ndarray,
) -> None:
    """
    Dense Helical Single-Site Frontier TM (Tier 2, O(2^{ab} * N)).
    In-place 2x2 butterfly over full 2^{ab} x (N + 1) array.
    """
    M = a * b
    num_masks = 1 << M
    n_tasks = len(tasks_p)

    for t_id in prange(n_tasks):
        p = tasks_p[t_id]
        y0 = tasks_y[t_id] % p
        ypow = np.empty(4, dtype=np.int64)
        ypow[0] = 1
        ypow[1] = y0
        ypow[2] = (y0 * y0) % p
        ypow[3] = (ypow[2] * y0) % p

        dp = np.zeros((num_masks, N + 1), dtype=np.int64)
        dp[0, 0] = 1

        Q_cur = np.empty(N + 1, dtype=np.int64)
        H_cur = np.empty(N + 1, dtype=np.int64)
        local_G = np.zeros(N + 1, dtype=np.int64)

        for z in range(c_max):
            for x in range(a):
                has_x = x > 0
                for y in range(b):
                    has_y = y > 0
                    i = x * b + y
                    bit_i = 1 << i
                    bit_left = (1 << (i - b)) if has_x else 0
                    bit_back = (1 << (i - 1)) if has_y else 0

                    # Iterate over m0 with bit i == 0 using block stride 2 * bit_i
                    step = bit_i << 1
                    for base in range(0, num_masks, step):
                        for low in range(bit_i):
                            m0 = base | low
                            m1 = m0 | bit_i
                            c_in = (1 if (m0 & bit_left) != 0 else 0) + (1 if (m0 & bit_back) != 0 else 0)
                            w0 = ypow[3 - c_in]
                            w1 = ypow[2 - c_in]

                            for s in range(N, 0, -1):
                                a_s = dp[m0, s]
                                b_s = dp[m1, s]
                                s_val = a_s + b_s
                                if s_val >= p:
                                    s_val -= p
                                dp[m0, s] = s_val
                                dp[m1, s] = (w0 * dp[m0, s - 1] + w1 * dp[m1, s - 1]) % p

                            s0 = dp[m0, 0] + dp[m1, 0]
                            if s0 >= p:
                                s0 -= p
                            dp[m0, 0] = s0
                            dp[m1, 0] = 0

            c_cur = z + 1
            w_shell = c_weights[c_cur]
            if w_shell != 0:
                for s in range(N + 1):
                    acc = np.int64(0)
                    for m_idx in range(num_masks):
                        acc += dp[m_idx, s]
                    Q_cur[s] = acc % p

                _newton_Hm_mod(Q_cur, N, p, H_cur)
                neg_w = (-w_shell) % p
                if neg_w < 0:
                    neg_w += p
                for m in range(1, N + 1):
                    local_G[m] = (local_G[m] + neg_w * H_cur[m]) % p

        for m in range(1, N + 1):
            G_contrib[t_id, m] = (G_contrib[t_id, m] + local_G[m]) % p


def _interpolate_poly_mod_p(xs: list[int], ys: list[int], p: int) -> list[int]:
    """
    Exact Newton interpolation over F_p returning polynomial coefficients [c_0, c_1, ..., c_{deg}].
    Since G_m(0) = 0, we include (0, 0) as the first node.
    """
    n = len(xs)
    # Divided differences
    dd = [y % p for y in ys]
    for j in range(1, n):
        for i in range(n - 1, j - 1, -1):
            num = (dd[i] - dd[i - 1]) % p
            den = pow((xs[i] - xs[i - j]) % p, p - 2, p)
            dd[i] = (num * den) % p

    # Convert Newton basis to standard monomial basis
    coeffs = [0] * n
    coeffs[0] = dd[n - 1]
    for i in range(n - 2, -1, -1):
        xi = xs[i]
        # coeffs <- coeffs * (y - xi) + dd[i]
        for k in range(n - 1, 0, -1):
            coeffs[k] = (coeffs[k - 1] - xi * coeffs[k]) % p
        coeffs[0] = (dd[i] - xi * coeffs[0]) % p
    return coeffs


def _crt_signed(residues: list[int], primes: list[int]) -> int:
    """Chinese Remainder Theorem returning the unique signed integer in [-P/2, P/2)."""
    M_prod = 1
    for p in primes:
        M_prod *= p

    total = 0
    for r, p in zip(residues, primes):
        Mi = M_prod // p
        inv = pow(Mi % p, p - 2, p)
        total = (total + r * Mi * inv) % M_prod

    if total >= (M_prod + 1) // 2:
        total -= M_prod
    return total


def compute_pal_3d_helical(
    N: int,
    sparse: bool = True,
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """
    Compute exact G_1..G_N and Pal_1..Pal_N in Z[y] using:
      - sparse=True  -> Tier 3 Sparse Bounded-Weight Helical Frontier TM (exp(O(N log N)))
      - sparse=False -> Tier 2 Dense Helical Frontier TM (O(2^{N^2/9}))
    """
    if N < 1:
        return {}, {}

    primes = select_31bit_primes(N)
    n_y_pts = 3 * N  # G_m(0) = 0 gives the (3N+1)-th point for degree <= 3N
    y_nodes = list(range(1, n_y_pts + 1))

    tasks_p_list: list[int] = []
    tasks_y_list: list[int] = []
    for p in primes:
        for y0 in y_nodes:
            tasks_p_list.append(p)
            tasks_y_list.append(y0)

    tasks_p = np.array(tasks_p_list, dtype=np.int64)
    tasks_y = np.array(tasks_y_list, dtype=np.int64)
    G_eval = np.zeros((len(tasks_p), N + 1), dtype=np.int64)

    # Group finite-shell boxes by cross-section (a, b) with 1 <= a <= b and a + 2b <= N + 2
    for a in range(1, N + 3):
        for b in range(a, N + 3):
            c_max = N + 2 - a - b
            if c_max < b:
                break
            c_min = max(b, N - 3 - a - b)
            c_weights = np.zeros(c_max + 1, dtype=np.int64)
            for c in range(c_min, c_max + 1):
                r = N + 2 - a - b - c
                if 0 <= r <= 5:
                    if a == b == c:
                        nu = 1
                    elif a == b or b == c:
                        nu = 3
                    else:
                        nu = 6
                    c_weights[c] = nu * ((-1) ** r) * math.comb(5, r)

            if sparse:
                _eval_cross_section_sparse_batch(a, b, c_max, N, c_weights, tasks_p, tasks_y, G_eval)
            else:
                _eval_cross_section_dense_batch(a, b, c_max, N, c_weights, tasks_p, tasks_y, G_eval)

    # Reconstruct exact polynomials G_m(y) in Z[y] via F_p interpolation + CRT
    G_out: dict[int, list[int]] = {}
    for m in range(1, N + 1):
        deg_m = 3 * m
        xs_m = [0] + y_nodes[:deg_m]
        mod_polys: list[list[int]] = []
        for p_idx, p in enumerate(primes):
            base = p_idx * n_y_pts
            ys_m = [0] + [int(G_eval[base + j, m]) for j in range(deg_m)]
            poly_p = _interpolate_poly_mod_p(xs_m, ys_m, p)
            mod_polys.append(poly_p)

        coeffs_m = [
            _crt_signed([mod_polys[p_idx][k] for p_idx in range(len(primes))], primes)
            for k in range(deg_m + 1)
        ]
        G_out[m] = coeffs_m

    # Exact Moment Transform + Division by (1 - y)^n -> Pal_n(y) in Z[y]
    Pal_out: dict[int, list[int]] = {}
    for n in range(1, N + 1):
        Cn: dict[int, int] = {0: math.comb(2 * n, n) // 2}
        for m in range(1, n + 1):
            cb = math.comb(2 * n, n + m)
            for k, val in enumerate(G_out[m]):
                if val:
                    Cn[k] = Cn.get(k, 0) + cb * val
        Pal_out[n] = divide_by_one_minus_y_pow(Cn, n, 2 * n)

    return G_out, Pal_out
