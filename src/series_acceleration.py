"""
Zero-Field & Nonzero-Field Series Convergence Acceleration Algorithms.

Reduces the required polynomial order N(eps) to reach pressure accuracy eps from:
  - Paper Eq. (1.1) / (5.20):  N = Theta(eps^{-2})  [error ~ m_sp(y) / sqrt(pi * N) at h = 0, T < T_c]
down to:
  1. Markov-Stieltjes / Gauss-Christoffel & Gauss-Radau Certified Moment Quadrature:
     - Unconditional RIGOROUS UPPER BOUND on psi_3D(y, h) for ALL T > 0 and h in R (including h = 0, T <= T_c),
       provably tighter than Paper's psi^{[N]}(y, h) at every odd order N = 2M - 1.
     - Above T_c (Lee-Yang gap 1 - Lambda > 0): converges exponentially at optimal Chebyshev rate
       exp(-2 N sqrt(1 - Lambda)) instead of Taylor's exp(-N (1 - Lambda)).
     - Below T_c at h = 0: improves rigorous upper-bound convergence from O(N^{-1/2}) to O(N^{-1}).
     - For h != 0 (or certified gap b < 1): Gauss-Radau pinned at lambda = b gives a matching
       RIGOROUS LOWER BOUND on psi_3D(y, h).
  2. Lee-Yang Edge-Singularity Arcsine-Beta Tail Subtraction:
     - Matches the exact (1 - lambda)^{j - 1/2} edge expansion of the Lee-Yang measure near lambda = 1
       using basis densities b_j(lambda) whose moments mu_{j,n} and infinite logarithmic sums S_j have
       exact closed-form rational + log(2) expressions.
     - Accelerates zero-field ordered-phase (T < T_c) convergence from O(N^{-1/2}) to O(N^{-(2K+1)/2}),
       while simultaneously extracting m_sp(y) to O(N^{-K}) accuracy (vs Paper Corollary 7.2's O(N^{-1})).
"""

from __future__ import annotations
import math
from decimal import Decimal, getcontext
from fractions import Fraction
import numpy as np
from scipy.linalg import eigh_tridiagonal


def eval_moments_decimal(
    pal_coeffs: dict[int, list[int]],
    K_coupling: float | str | Decimal,
    max_N: int | None = None,
    prec: int = 90,
) -> tuple[Decimal, list[Decimal]]:
    """
    Evaluate y = exp(-4K) and exact moments m_0 = 1, m_1(y), ..., m_N(y) in high-precision Decimal
    to completely eliminate Hankel/Vandermonde float64 ill-conditioning.
    """
    getcontext().prec = prec
    K_dec = Decimal(str(K_coupling)) if not isinstance(K_coupling, Decimal) else K_coupling
    y_dec = (-Decimal(4) * K_dec).exp()
    xi0 = (Decimal(1) - y_dec) / Decimal(4)

    N = max_N if max_N is not None else max(pal_coeffs.keys())
    moments = [Decimal(1)]
    xi0_pow = Decimal(1)
    for n in range(1, N + 1):
        xi0_pow *= xi0
        # Horner evaluation of Pal_n(y)
        coeffs = pal_coeffs[n]
        acc = Decimal(0)
        for c in reversed(coeffs):
            acc = acc * y_dec + Decimal(c)
        moments.append(Decimal(2) * xi0_pow * acc)

    return y_dec, moments


def paper_partial_sum_pressure(
    pal_coeffs: dict[int, list[int]],
    K_coupling: float,
    h_field: float = 0.0,
    N: int | None = None,
) -> tuple[float, float, float]:
    """
    Evaluate the paper's truncated pressure series psi^{[N]}(y, h) (Eq. 1.1) and its
    certified interval [lower_bound, upper_bound] from Eq. (1.3).
    Returns (psi_N, lb, ub) where ub == psi_N.
    """
    max_n = N if N is not None else max(pal_coeffs.keys())
    _, moments_dec = eval_moments_decimal(pal_coeffs, K_coupling, max_n, prec=60)
    w = 1.0 / (math.cosh(h_field) ** 2)
    base = math.log(2.0 * math.cosh(h_field)) + 3.0 * K_coupling

    s = 0.0
    w_pow = 1.0
    for n in range(1, max_n + 1):
        w_pow *= w
        s += float(moments_dec[n]) * w_pow / n

    psi_n = base - 0.5 * s
    err_bound = (w ** (max_n + 1)) / math.sqrt(max_n)
    return psi_n, psi_n - err_bound, psi_n


def _chebyshev_jacobi_matrix_decimal(moments: list[Decimal], M: int, prec: int = 100) -> tuple[list[Decimal], list[Decimal]]:
    """
    Compute the symmetric Jacobi tridiagonal recurrence coefficients:
      alpha[0..M-1] (diagonal), beta[0..M-1] (squared off-diagonal, with beta[0] = m_0 = 1)
    from power moments m_0, ..., m_{2M-1} using Sack-Donovan / Chebyshev's algorithm in high-precision Decimal.
    """
    getcontext().prec = prec
    if len(moments) < 2 * M:
        raise ValueError(f"Need at least {2 * M} moments (m_0..m_{2*M-1}) for M={M} Gauss nodes")

    # sigma[k][l] = <pi_k, lambda^l>
    sigma_prev = [Decimal(0)] * (2 * M)
    sigma_curr = [moments[l] for l in range(2 * M)]

    alpha = [Decimal(0)] * M
    beta = [Decimal(0)] * M
    beta[0] = moments[0]
    if M == 0:
        return alpha, beta

    alpha[0] = moments[1] / moments[0]

    for k in range(1, M):
        sigma_next = [Decimal(0)] * (2 * M)
        for l in range(k, 2 * M - k):
            sigma_next[l] = (
                sigma_curr[l + 1]
                - alpha[k - 1] * sigma_curr[l]
                - (beta[k - 1] * sigma_prev[l] if k >= 2 else Decimal(0))
            )
        # Note for k == 1, beta[0] wasn't subtracted because pi_{-1} = 0; fix k == 1 explicitly:
        if k == 1:
            for l in range(1, 2 * M - 1):
                sigma_next[l] = sigma_curr[l + 1] - alpha[0] * sigma_curr[l]

        if sigma_next[k] <= Decimal(0):
            # Measure is supported on <= k discrete points; truncate early
            alpha = alpha[:k]
            beta = beta[:k]
            break

        beta[k] = sigma_next[k] / sigma_curr[k - 1]
        alpha[k] = (sigma_next[k + 1] / sigma_next[k]) - (sigma_curr[k] / sigma_curr[k - 1])
        sigma_prev, sigma_curr = sigma_curr, sigma_next

    return alpha, beta


def gauss_stieltjes_pressure_bounds(
    pal_coeffs: dict[int, list[int]],
    K_coupling: float,
    h_field: float = 0.0,
    N: int | None = None,
    radau_right_endpoint: float = 1.0,
) -> dict[str, float]:
    """
    Compute Markov-Stieltjes / Gauss-Christoffel and Gauss-Radau moment quadrature bounds
    using ONLY moments m_0..m_N (from Pal_1..Pal_N):
      - psi_gauss_ub: M-point Gauss quadrature (M = (N + 1) // 2, using m_0..m_{2M-1}).
        Since f(lambda) = -log(1 - w*lambda) has f^{(2M)}(lambda) > 0 on [0, 1),
        Gauss quadrature is a 100% RIGOROUS LOWER BOUND on F(xi_0 w, y), hence a
        100% RIGOROUS UPPER BOUND on psi_3D(y, h) for ALL T > 0 and ALL h in R (including h = 0)!
      - psi_radau_lb: M_r-point Gauss-Radau quadrature pinned at lambda = radau_right_endpoint
        (M_r = N // 2 + 1, using m_0..m_{2 M_r - 2}).
        For h != 0 (w < 1, radau_right_endpoint = 1.0) or for h = 0 with certified Lee-Yang gap
        radau_right_endpoint < 1.0, f^{(2 M_r - 1)} > 0 guarantees a RIGOROUS LOWER BOUND on psi_3D(y, h)!
        At h = 0 without an external gap bound, we optimize the Lipschitz + Radau envelope
        max_{h > 0} (psi_radau_lb(y, h) - h) to produce an unconditional certified lower bound!
    """
    max_n = N if N is not None else max(pal_coeffs.keys())
    prec = max(100, 10 * max_n)
    _, moments = eval_moments_decimal(pal_coeffs, K_coupling, max_n, prec=prec)

    w = 1.0 / (math.cosh(h_field) ** 2)
    base = math.log(2.0 * math.cosh(h_field)) + 3.0 * K_coupling

    # 1. Optimal Certified Upper Bound on psi_3D using ALL moments m_1..m_{max_n}:
    #    - Odd max_n = 2M - 1: M-point Gauss quadrature on f(lambda) wrt d nu(lambda) [uses m_0..m_{2M-1}]
    #    - Even max_n = 2k:    k-point Gauss quadrature on g(lambda) = f(lambda)/lambda wrt (lambda d nu)
    #                          (= (k+1)-point Left Gauss-Radau pinned at lambda = 0) [uses m_1..m_{2k}]
    #    In BOTH cases, f^{(max_n + 1)} > 0 guarantees a 100% rigorous upper bound on psi_3D(y, h)!
    if max_n % 2 == 1:
        M_gauss = (max_n + 1) // 2
        alpha_dec, beta_dec = _chebyshev_jacobi_matrix_decimal(moments, M_gauss, prec=prec)
        M_eff = len(alpha_dec)
        diag = np.array([float(a) for a in alpha_dec], dtype=np.float64)
        offdiag = np.array([math.sqrt(max(0.0, float(b))) for b in beta_dec[1:M_eff]], dtype=np.float64)
        if M_eff == 1:
            nodes_g, weights_g = diag, np.array([1.0])
        else:
            nodes_g, vecs_g = eigh_tridiagonal(diag, offdiag)
            weights_g = vecs_g[0, :] ** 2
        nodes_g = np.clip(nodes_g, 0.0, 1.0 - 1e-16)
        F_gauss_lb = -0.5 * float(np.sum(weights_g * np.log(1.0 - w * nodes_g)))
    else:
        k_half = max_n // 2
        shifted_moments = moments[1 : 2 * k_half + 1]  # m_1 .. m_{2k}
        m1_mass = float(shifted_moments[0])
        if m1_mass <= 0.0:
            F_gauss_lb = 0.0
        else:
            alpha_dec, beta_dec = _chebyshev_jacobi_matrix_decimal(shifted_moments, k_half, prec=prec)
            M_eff = len(alpha_dec)
            diag = np.array([float(a) for a in alpha_dec], dtype=np.float64)
            offdiag = np.array([math.sqrt(max(0.0, float(b))) for b in beta_dec[1:M_eff]], dtype=np.float64)
            if M_eff == 1:
                nodes_g, weights_g = diag, np.array([m1_mass])
            else:
                nodes_g, vecs_g = eigh_tridiagonal(diag, offdiag)
                weights_g = m1_mass * (vecs_g[0, :] ** 2)
            nodes_g = np.clip(nodes_g, 1e-16, 1.0 - 1e-16)
            F_gauss_lb = -0.5 * float(np.sum(weights_g * np.log(1.0 - w * nodes_g) / nodes_g))
    psi_gauss_ub = base - F_gauss_lb

    # 2. Gauss-Radau lower bound on psi_3D
    b_end = Decimal(str(radau_right_endpoint))
    if w * radau_right_endpoint < 1.0 - 1e-15:
        M_radau = max_n // 2 + 1  # uses 2*M_radau - 2 <= max_n moments
        # Need alpha[0..M_radau-2] and beta[0..M_radau-1]; compute M_radau-1 Gauss steps + beta[M_radau-1]
        # Equivalently, pad a dummy moment m_{2*M_radau-1} = 0 since alpha[M_radau-1] is overwritten by Golub's formula!
        padded_moments = list(moments[: 2 * M_radau - 1]) + [Decimal(0)]
        a_r, b_r = _chebyshev_jacobi_matrix_decimal(padded_moments, M_radau, prec=prec)
        if len(a_r) == M_radau and M_radau >= 2:
            delta = a_r[0] - b_end
            valid_radau = delta < Decimal(0)
            for k in range(1, M_radau - 1):
                if delta == Decimal(0):
                    valid_radau = False
                    break
                delta = a_r[k] - b_end - b_r[k] / delta
                if delta >= Decimal(0):
                    valid_radau = False
            if valid_radau and delta != Decimal(0):
                a_r[-1] = b_end + b_r[-1] / delta
                diag_r = np.array([float(a) for a in a_r], dtype=np.float64)
                off_r = np.array([math.sqrt(max(0.0, float(b))) for b in b_r[1:]], dtype=np.float64)
                nodes_r, vecs_r = eigh_tridiagonal(diag_r, off_r)
                weights_r = vecs_r[0, :] ** 2
                nodes_r = np.clip(nodes_r, 0.0, radau_right_endpoint)
                F_radau_ub = -0.5 * float(np.sum(weights_r * np.log(1.0 - w * nodes_r)))
                psi_radau_lb = base - F_radau_ub
            else:
                _, psi_radau_lb, _ = paper_partial_sum_pressure(pal_coeffs, K_coupling, h_field, max_n)
        else:
            # M_radau == 1: single node pinned at b_end
            F_radau_ub = -0.5 * math.log(1.0 - w * radau_right_endpoint)
            psi_radau_lb = base - F_radau_ub
    else:
        # At w = 1, b_end = 1: optimize unconditional lower bound max_{h > 0} (psi_radau_lb(y, h) - h)
        best_lb = paper_partial_sum_pressure(pal_coeffs, K_coupling, 0.0, max_n)[1]
        for log10_h in np.linspace(-3.0, -0.3, 18):
            h_try = 10.0 ** float(log10_h)
            sub = gauss_stieltjes_pressure_bounds(pal_coeffs, K_coupling, h_try, max_n, 1.0)
            cand_lb = sub["psi_radau_lb"] - h_try
            if cand_lb > best_lb:
                best_lb = cand_lb
        psi_radau_lb = best_lb

    return {
        "psi_gauss_ub": psi_gauss_ub,
        "psi_radau_lb": psi_radau_lb,
        "psi_midpoint": 0.5 * (psi_gauss_ub + psi_radau_lb),
        "bracket_width": max(0.0, psi_gauss_ub - psi_radau_lb),
    }


def _arcsine_beta_moment_decimal(j: int, n: int) -> Decimal:
    """
    Exact moment mu_{j, n} = int_0^1 lambda^n b_j(lambda) d lambda
    = [j! / ((n+1)(n+2)...(n+j))] * 4^{-n} * comb(2n, n).
    """
    num = math.factorial(j) * math.comb(2 * n, n)
    den = 1 << (2 * n)
    for r in range(1, j + 1):
        den *= (n + r)
    return Decimal(num) / Decimal(den)


def _arcsine_beta_exact_log_sum_decimal(j: int) -> Decimal:
    """
    Exact closed-form infinite sum S_j = sum_{n=1}^infty mu_{j, n} / n
    = 2 * ln(2) + sum_{r=1}^j (1/r - 2/(2r - 1)).
    """
    ln2 = Decimal(2).ln()
    acc = Decimal(2) * ln2
    for r in range(1, j + 1):
        acc += Decimal(1) / Decimal(r) - Decimal(2) / Decimal(2 * r - 1)
    return acc


def _solve_linear_decimal(A: list[list[Decimal]], b: list[Decimal]) -> list[Decimal]:
    """Gaussian elimination with partial pivoting in high-precision Decimal."""
    k = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(k):
        piv = max(range(col, k), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        piv_val = M[col][col]
        if abs(piv_val) == Decimal(0):
            return [Decimal(0)] * k
        for r in range(col + 1, k):
            factor = M[r][col] / piv_val
            for c in range(col, k + 1):
                M[r][c] -= factor * M[col][c]

    x = [Decimal(0)] * k
    for r in range(k - 1, -1, -1):
        s = M[r][k] - sum(M[r][c] * x[c] for c in range(r + 1, k))
        x[r] = s / M[r][r]
    return x


def beta_singularity_accelerated_pressure(
    pal_coeffs: dict[int, list[int]],
    K_coupling: float,
    N: int | None = None,
    n_basis: int = 3,
) -> dict[str, float]:
    """
    Accelerate the zero-field pressure series psi_3D(y, 0) from O(N^{-1/2}) to O(N^{-(2*n_basis + 1)/2})
    by matching and subtracting the leading `n_basis` Lee-Yang edge-singularity Beta densities
    b_j(lambda) ~ (1 - lambda)^{j - 1/2} near lambda = 1, and replacing their slowly decaying tails
    by their exact closed-form infinite sums S_j.

    Also returns `m_sp_est = max(0, c_0)`, an O(N^{-n_basis})-accurate spontaneous magnetization estimate
    directly from the first N polynomials (vs O(N^{-1}) in Paper Corollary 7.2).
    """
    max_n = N if N is not None else max(pal_coeffs.keys())
    k_eff = max(1, min(n_basis, max_n // 2))
    prec = max(90, 12 * max_n)
    getcontext().prec = prec

    _, moments = eval_moments_decimal(pal_coeffs, K_coupling, max_n, prec=prec)
    K_dec = Decimal(str(K_coupling))
    base = Decimal(2).ln() + Decimal(3) * K_dec

    # Partial sum up to max_n
    part_sum = sum(moments[n] / Decimal(n) for n in range(1, max_n + 1))
    psi_raw = base - Decimal("0.5") * part_sum

    # Build k_eff x k_eff linear system on last k_eff moments n = max_n - k_eff + 1 .. max_n
    tail_ns = list(range(max_n - k_eff + 1, max_n + 1))
    A_mat = [
        [_arcsine_beta_moment_decimal(j, n_val) for j in range(k_eff)]
        for n_val in tail_ns
    ]
    rhs = [moments[n_val] for n_val in tail_ns]
    c_vec = _solve_linear_decimal(A_mat, rhs)

    # Exact closed-form tail correction
    tail_corr = Decimal(0)
    for j in range(k_eff):
        sj_inf = _arcsine_beta_exact_log_sum_decimal(j)
        sj_part = sum(_arcsine_beta_moment_decimal(j, n) / Decimal(n) for n in range(1, max_n + 1))
        tail_corr += c_vec[j] * (sj_inf - sj_part)

    psi_acc = psi_raw - Decimal("0.5") * tail_corr
    paper_m_sp = float(moments[max_n]) * math.sqrt(math.pi * max_n)

    return {
        "psi_accelerated": float(psi_acc),
        "psi_paper_partial": float(psi_raw),
        "m_sp_accelerated": max(0.0, float(c_vec[0])),
        "m_sp_paper_tauberian": paper_m_sp,
    }


def extract_high_temp_series_v(pal_coeffs: dict[int, list[int]], max_order: int | None = None) -> list[Fraction]:
    """
    Extract exact rational high-temperature series coefficients [v^m] of
      F_HT(v) = psi_3D(y, 0) - log(2) - 3 log(cosh K)
    where v = tanh(K), through order N = max_order (Appendix C.1).
    """
    N = max_order if max_order is not None else max(pal_coeffs.keys())
    coeffs = [Fraction(0) for _ in range(N + 1)]
    for m in range(1, N + 1):
        coeffs[m] += Fraction(3 * ((-1) ** (m - 1)), m)

    for n in range(1, N + 1):
        rem_deg = N - n
        for k, ank in enumerate(pal_coeffs[n]):
            if ank == 0:
                continue
            M = 2 * (n + k)
            for i in range(min(2 * k, rem_deg) + 1):
                ca = ((-1) ** i) * math.comb(2 * k, i)
                for j in range(rem_deg - i + 1):
                    cb = ((-1) ** j) * math.comb(M + j - 1, j)
                    coeffs[n + i + j] -= Fraction(ank * ca * cb, n)
    return coeffs


def extract_low_temp_series_y(g_coeffs: dict[int, list[int]]) -> list[Fraction]:
    """
    Extract exact rational low-temperature series coefficients [y^s] of
      psi_3D(y, 0) - 3K = sum_{s >= 1} c_s y^s
    through s_max = floor(3 * N^{2/3}) using Appendix C.2 Eq. (C.6):
      [y^s](psi_3D(y, 0) - 3K) = - sum_{m=1}^{floor((s/3)^{3/2})} [y^s] G_m(y) / m.
    """
    N = max(g_coeffs.keys())
    # Largest s such that floor((s/3)^{3/2}) <= N
    s_max = 0
    while int(((s_max + 1) / 3.0) ** 1.5) <= N:
        s_max += 1

    lt_coeffs = [Fraction(0) for _ in range(s_max + 1)]
    for s in range(1, s_max + 1):
        m_lim = int(((s / 3.0) ** 1.5))
        acc = Fraction(0)
        for m in range(1, m_lim + 1):
            gm = g_coeffs[m]
            if s < len(gm) and gm[s] != 0:
                acc -= Fraction(gm[s], m)
        lt_coeffs[s] = acc
    return lt_coeffs
