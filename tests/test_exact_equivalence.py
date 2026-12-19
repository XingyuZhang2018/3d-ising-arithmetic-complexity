"""
Unit tests verifying exact algebraic equivalence across Tiers 0-4 and
rigorous bounds / convergence acceleration for the 3D Ising pressure series.
"""

from __future__ import annotations
import math
from fractions import Fraction
import numpy as np
import pytest

from src.tier0_galois_trace import kummer_trace_box_Q, cyclotomic_norm_Hm
from src.tier1_naive_layer_tm import (
    box_Q_layer_tm_3d,
    newton_Hm_symbolic,
    compute_pal_3d_tier1,
)
from src.tier2_3_helical_sparse_tm import compute_pal_3d_helical
from src.tier4_animal_cluster import (
    enumerate_oh_canonical_animals,
    compute_pal_3d_animals,
)
from src.series_acceleration import (
    paper_partial_sum_pressure,
    gauss_stieltjes_pressure_bounds,
    beta_singularity_accelerated_pressure,
    extract_high_temp_series_v,
    extract_low_temp_series_y,
)


def _eval_poly(coeffs: list[int] | dict[int, int], y: float) -> float:
    if isinstance(coeffs, dict):
        return sum(val * (y ** k) for k, val in coeffs.items())
    return sum(val * (y ** k) for k, val in enumerate(coeffs))


def test_tier0_kummer_trace_and_cyclotomic_norm_on_small_boxes():
    """Verify Paper's Kummer trace (Eq. 3.14) and cyclotomic norm (Eq. 3.23) against symbolic TM."""
    y_val = 0.65
    # Test on 1x2x2 box (V = 4, max degree = 2 -> minimum phase order q = 3; also test q = 4)
    q_kummer = kummer_trace_box_Q(1, 2, 2, y_val, q_phases=3)
    q_sym = box_Q_layer_tm_3d(1, 2, 2, max_m=4)
    q_expected = np.array([_eval_poly(q_sym[m], y_val) for m in range(5)])
    np.testing.assert_allclose(q_kummer, q_expected, rtol=1e-11, atol=1e-11)

    h_sym = newton_Hm_symbolic(q_sym, max_m=4)
    for m in range(1, 5):
        hm_cyc = cyclotomic_norm_Hm(q_kummer, m)
        hm_exp = _eval_poly(h_sym[m], y_val)
        assert abs(hm_cyc - hm_exp) < 1e-10


def test_all_four_tiers_exact_integer_equivalence():
    """Verify bit-for-bit exact integer equality of G_1..G_6 and Pal_1..Pal_6 across Tiers 1, 2, 3, 4."""
    N = 6
    G1, P1 = compute_pal_3d_tier1(N)
    G2, P2 = compute_pal_3d_helical(N, sparse=False)
    G3, P3 = compute_pal_3d_helical(N, sparse=True)
    G4, P4, _ = compute_pal_3d_animals(N)

    # Check paper's explicit Appendix A.3 polynomials (Eq. A.21)
    assert P3[1] == [1, 1, 1]
    assert P3[2] == [3, 6, 9, 8, 7]
    assert P3[3] == [10, 30, 60, 85, 105, 84, 64]

    for n in range(1, N + 1):
        assert G1[n] == G2[n] == G3[n] == G4[n], f"G_{n} mismatch!"
        assert P1[n] == P2[n] == P3[n] == P4[n], f"Pal_{n} mismatch!"
        # Check Pal_n(0) == 1/2 * comb(2n, n) (Appendix C.2)
        assert P3[n][0] == math.comb(2 * n, n) // 2


def test_oeis_3d_polycube_counts_and_oh_reduction():
    """Verify Redelmeier + O_h symmetry reproduces exact OEIS A001931 fixed 3D polycube counts."""
    animals = enumerate_oh_canonical_animals(6)
    fixed_counts = {k: 0 for k in range(1, 7)}
    orbit_counts = {k: 0 for k in range(1, 7)}
    for k, mult, _ in animals:
        fixed_counts[k] += mult
        orbit_counts[k] += 1

    # OEIS A001931: number of fixed n-celled polycubes in 3D
    assert [fixed_counts[k] for k in range(1, 7)] == [1, 3, 15, 86, 534, 3481]
    # O_h symmetry dramatically compresses evaluation count (e.g. 3481 -> 106 at k=6, ~33x; -> 48x asymptotically)
    assert orbit_counts[6] < 120


def test_high_and_low_temperature_series_consistency():
    """Verify extracted high-T (v = tanh K) and low-T (y = e^{-4K}) expansions through N = 10."""
    G3, P3 = compute_pal_3d_helical(10, sparse=True)

    ht = extract_high_temp_series_v(P3, 10)
    # Odd orders vanish at zero field; check classic simple-cubic high-T free energy terms:
    for odd in (1, 3, 5, 7, 9):
        assert ht[odd] == 0
    assert ht[2] == 0
    assert ht[4] == Fraction(3, 1)       # 3 elementary squares per site (Eq. C.4)
    assert ht[6] == Fraction(22, 1)      # 22 perimeter-6 polygons per site
    assert ht[8] == Fraction(375, 2)
    assert ht[10] == Fraction(1980, 1)

    lt = extract_low_temp_series_y(G3)
    # Check Appendix C.2 (PDF p. 75): psi_3D(y, 0) - 3K = y^3 + 3 y^5 - 7/2 y^6 + ...
    assert lt[1] == 0 and lt[2] == 0
    assert lt[3] == Fraction(1, 1)
    assert lt[4] == 0
    assert lt[5] == Fraction(3, 1)
    assert lt[6] == Fraction(-7, 2)


def test_gauss_bounds_and_beta_singularity_acceleration():
    """Verify rigorous Gauss-Stieltjes bracketing and ordered-phase Beta singularity acceleration."""
    G3, P3 = compute_pal_3d_helical(10, sparse=True)

    # 1. High-temperature zero-field test (K = 0.10 < K_c ~ 0.22165)
    K_ht = 0.10
    v_ht = math.tanh(K_ht)
    ht_coeffs = extract_high_temp_series_v(P3, 10)
    psi_ht_exact = (
        math.log(2.0)
        + 3.0 * math.log(math.cosh(K_ht))
        + sum(float(ht_coeffs[m]) * (v_ht ** m) for m in range(1, 11))
    )
    psi_pap, lb_pap, ub_pap = paper_partial_sum_pressure(P3, K_ht, 0.0, N=10)
    gs_ht = gauss_stieltjes_pressure_bounds(P3, K_ht, 0.0, N=10)

    # Rigorous upper-bound ordering: psi_exact <= psi_gauss_ub <= psi_paper_ub
    assert psi_ht_exact <= gs_ht["psi_gauss_ub"] + 1e-12
    assert gs_ht["psi_gauss_ub"] <= ub_pap + 1e-14
    # Gauss error is ~2 orders of magnitude smaller than paper's partial sum error even at N=10
    err_gauss = abs(gs_ht["psi_gauss_ub"] - psi_ht_exact)
    err_paper = abs(psi_pap - psi_ht_exact)
    assert err_gauss < 0.02 * err_paper

    # 2. Nonzero magnetic field rigorous two-sided bracket (K = 0.25, h = 0.25 and h = 0.50)
    gs_field = gauss_stieltjes_pressure_bounds(P3, 0.25, 0.25, N=10)
    _, lb_f_pap, ub_f_pap = paper_partial_sum_pressure(P3, 0.25, 0.25, N=10)
    assert lb_f_pap <= gs_field["psi_radau_lb"] <= gs_field["psi_gauss_ub"] <= ub_f_pap
    assert gs_field["bracket_width"] < 5e-3 * (ub_f_pap - lb_f_pap)

    gs_field2 = gauss_stieltjes_pressure_bounds(P3, 0.25, 0.50, N=10)
    _, lb_f2_pap, ub_f2_pap = paper_partial_sum_pressure(P3, 0.25, 0.50, N=10)
    assert lb_f2_pap <= gs_field2["psi_radau_lb"] <= gs_field2["psi_gauss_ub"] <= ub_f2_pap
    assert gs_field2["bracket_width"] < 2e-4 * (ub_f2_pap - lb_f2_pap)

    # 3. Deep ordered phase zero-field test (K = 1.2 > K_c, where low-T series is exact to < 1e-15!)
    K_lt = 1.2
    y_lt = math.exp(-4.0 * K_lt)
    lt_coeffs = extract_low_temp_series_y(G3)
    psi_lt_exact = 3.0 * K_lt + sum(float(lt_coeffs[s]) * (y_lt ** s) for s in range(1, len(lt_coeffs)))

    acc_res = beta_singularity_accelerated_pressure(P3, K_lt, N=10, n_basis=3)
    err_raw = abs(acc_res["psi_paper_partial"] - psi_lt_exact)
    err_acc = abs(acc_res["psi_accelerated"] - psi_lt_exact)

    # Paper's partial sum at N=10 has huge ~0.178 error, whereas Beta acceleration gets < 1e-7!
    assert err_raw > 0.15
    assert err_acc < 1e-7
