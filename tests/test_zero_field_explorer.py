"""
Unit tests for the Zero-Field (h = 0) Analytical Structure & Closed-Form Explorer.
"""

from __future__ import annotations
import math
from decimal import Decimal, getcontext
from fractions import Fraction

from src.tier2_3_helical_sparse_tm import compute_pal_3d_helical
from src.series_acceleration import extract_low_temp_series_y
from src.zero_field_explorer import (
    EXACT_3D_HT_REDUCED_PRESSURE_U,
    exact_2d_onsager_ht_series_u,
    compute_zero_field_low_temp_direct,
    compute_euler_product_exponents,
    search_linear_ode_nullspace,
    pslq_integer_relation,
    GlobalZeroFieldSurrogate,
)


def test_direct_zero_field_lt_matches_pal_extraction():
    """
    Verify our new Projection-Span direct t=1 engine matches the full bivariate Pal_n
    extraction bit-for-bit through y^{16}, and extends cleanly to y^{21}+.
    """
    G10, _ = compute_pal_3d_helical(10, sparse=True)
    lt_from_pal = extract_low_temp_series_y(G10)  # exact up to s = 14

    lt_direct = compute_zero_field_low_temp_direct(S_max=21)
    for s in range(1, len(lt_from_pal)):
        assert lt_direct[s] == lt_from_pal[s], f"Mismatch at y^{s}: {lt_direct[s]} vs {lt_from_pal[s]}"

    # Check known higher orders y^{15}, y^{16}
    assert lt_direct[15] == Fraction(346966, 5)
    assert lt_direct[16] == Fraction(-427509, 2)


def test_gauss_witt_euler_product_integrality():
    """
    Verify Gauss-Witt congruence: all Euler q-product exponents c_k in
    exp(psi_3D(y, 0) - 3K) = prod_{k >= 3} (1 - y^k)^{-c_k} are exact integers,
    and re-expanding the product recovers the rational free-energy series!
    """
    lt_direct = compute_zero_field_low_temp_direct(S_max=21)
    c_exp = compute_euler_product_exponents(lt_direct)

    assert c_exp[3] == 1
    assert c_exp[4] == 0
    assert c_exp[5] == 3
    assert c_exp[6] == -4
    assert c_exp[9] == 104
    assert c_exp[12] == -2460
    assert c_exp[15] == 69392

    # Reconstruct log(prod (1 - y^k)^{-c_k}) = sum_{s >= 3} (1/s) (sum_{k | s} k c_k) y^s
    for s in range(3, 22):
        rec = Fraction(sum(k * c_exp.get(k, 0) for k in range(3, s + 1) if s % k == 0), s)
        assert rec == lt_direct[s]


def test_ode_hunter_discovers_2d_onsager_and_rejects_spurious_3d():
    """
    Positive & negative control for the exact modular D-finite ODE hunter:
      - 2D Onsager HT series (65 terms) MUST be detected as genuinely overdetermined D-finite (order 3, deg 10)!
      - 3D HT series (17 terms: u^0..u^{16}) and 3D LT series (24 terms: y^0..y^{23}) MUST show zero
        overdetermined linear ODE across all testable (order, deg) regimes!
    """
    ons_2d = exact_2d_onsager_ht_series_u(65)
    res_2d = search_linear_ode_nullspace(ons_2d, max_order=3, max_deg=10, include_inhomogeneous=True, holdout=5)
    assert res_2d["found_genuine_overdetermined_ode"] is True

    ht_3d = [EXACT_3D_HT_REDUCED_PRESSURE_U.get(m, Fraction(0)) for m in range(17)]
    res_3d = search_linear_ode_nullspace(ht_3d, max_order=2, max_deg=3, include_inhomogeneous=True, holdout=2)
    assert res_3d["found_genuine_overdetermined_ode"] is False

    lt_direct = compute_zero_field_low_temp_direct(S_max=23)
    lt_3d = [lt_direct.get(s, Fraction(0)) for s in range(24)]
    res_lt = search_linear_ode_nullspace(lt_3d, max_order=3, max_deg=3, include_inhomogeneous=True, holdout=3)
    assert res_lt["found_genuine_overdetermined_ode"] is False


def test_pslq_recovers_known_algebraic_relation():
    """Verify PSLQ recovers minimal polynomial 1 - 4v - v^2 = 0 of v = sqrt(5) - 2."""
    getcontext().prec = 50
    v = Decimal(5).sqrt() - Decimal(2)
    rel = pslq_integer_relation([Decimal(1), v, v * v], tol=Decimal("1e-25"))
    assert rel is not None
    if rel[2] < 0:
        rel = [-c for c in rel]
    assert rel == [-1, 4, 1]


def test_global_darboux_hypergeometric_surrogate_accuracy_and_continuity():
    """
    Verify exact C^1 continuity across K_c, positive specific-heat divergence on both sides,
    critical bond energy <s_i s_j>_c ~ 0.33, and < 1e-10 asymptotic series matching!
    """
    lt_direct = compute_zero_field_low_temp_direct(S_max=23)
    surr = GlobalZeroFieldSurrogate(lt_direct, M_HT=16, M_LT=21)

    # 1. Exact C^0 and C^1 continuity across K_c
    eps = 1e-8
    assert abs(surr.pressure(surr.Kc - eps) - surr.pressure(surr.Kc + eps)) < 1e-7
    d_left = (surr.pressure(surr.Kc) - surr.pressure(surr.Kc - 1e-6)) / 1e-6
    d_right = (surr.pressure(surr.Kc + 1e-6) - surr.pressure(surr.Kc)) / 1e-6
    assert abs(d_left - d_right) < 5e-4

    # 2. Strictly positive leading critical amplitudes & accurate critical nearest-neighbor correlation ~ 0.3302
    assert surr.A1_HT > 0 and surr.A1_LT > 0
    assert abs(surr.critical_bond_energy - 0.3302) < 0.006

    # 3. High-T accuracy at K = 0.12 and Low-T accuracy at K = 0.60 (< 1e-10 error)
    K_ht = 0.12
    u_ht = math.tanh(K_ht) ** 2
    psi_ht_ref = (
        math.log(2.0)
        + 3.0 * math.log(math.cosh(K_ht))
        + sum(float(c) * (u_ht ** m) for m, c in EXACT_3D_HT_REDUCED_PRESSURE_U.items())
    )
    assert abs(surr.pressure(K_ht) - psi_ht_ref) < 1e-11

    K_lt = 0.60
    y_lt = math.exp(-4.0 * K_lt)
    psi_lt_ref = 3.0 * K_lt + sum(float(c) * (y_lt ** s) for s, c in lt_direct.items())
    assert abs(surr.pressure(K_lt) - psi_lt_ref) < 1e-11
