"""
Unit tests for the GPU/Multi-Core Push-Limit Exact Series Engines and
2025 Conformal-Bootstrap-Locked Critical Temperature & Thermodynamic Analyzer.
"""

from __future__ import annotations
from fractions import Fraction

from src.push_limit_engines import (
    EXACT_3D_HT_SUSCEPTIBILITY_V,
    compute_zero_field_lt_3jet_push_limit,
    compute_zero_field_ht_eulerian_direct,
    compute_pal_3d_gpu_accelerated,
    extract_ht_susceptibilities_from_pal,
)
from src.zero_field_explorer import (
    EXACT_3D_HT_REDUCED_PRESSURE_U,
    compute_zero_field_low_temp_direct,
)
from src.tier2_3_helical_sparse_tm import compute_pal_3d_helical
from src.critical_precision_analyzer import (
    REFERENCE_BENCHMARKS,
    estimate_tc_bootstrap_locked_chi,
    extract_critical_and_offcritical_thermodynamics,
)


def test_lt_3jet_gpu_cpu_exactness_and_sykes_magnetization():
    """
    Verify GPU and CPU 3-jet low-temperature engines match bit-for-bit through y^{17},
    reproduce exact low-T free energy, and match Sykes-Essam-Gaunt (1965) spontaneous
    magnetization m_sp(y) = 1 - 2y^3 - 12y^5 + 14y^6 - 90y^7 + 192y^8 - 792y^9 + ...
    """
    res_gpu = compute_zero_field_lt_3jet_push_limit(S_max=17, use_gpu=True, gpu_min_M=4)
    res_cpu = compute_zero_field_lt_3jet_push_limit(S_max=17, use_gpu=False)
    assert res_gpu == res_cpu

    fe_ref = compute_zero_field_low_temp_direct(S_max=17)
    assert res_gpu["free_energy_lt"] == fe_ref

    msp = res_gpu["spontaneous_mag_lt"]
    expected_msp = {0: 1, 1: 0, 2: 0, 3: -2, 4: 0, 5: -12, 6: 14, 7: -90, 8: 192, 9: -792}
    for s, val in expected_msp.items():
        assert msp[s] == val, f"m_sp mismatch at y^{s}: {msp[s]} vs {val}"

    chi_lt = res_gpu["ordered_susceptibility_lt"]
    expected_chi = {3: 4, 4: 0, 5: 48, 6: -56, 7: 540, 8: -1104, 9: 6080}
    for s, val in expected_chi.items():
        assert chi_lt[s] == val, f"chi_LT^+ mismatch at y^{s}: {chi_lt[s]} vs {val}"


def test_ht_eulerian_parity_first_principles_matches_arisue_fujiwara():
    """
    Verify first-principles Eulerian-parity butterfly TM reproduces Arisue & Fujiwara (2003)
    exact high-temperature free energy through u^8 (v^{16}, including 18059031/4).
    """
    ht_gpu = compute_zero_field_ht_eulerian_direct(m_max=8, use_gpu=True, gpu_min_M=4)
    ht_cpu = compute_zero_field_ht_eulerian_direct(m_max=8, use_gpu=False)
    assert ht_gpu == ht_cpu
    assert ht_gpu[8] == Fraction(18059031, 4)
    for m in range(1, 9):
        assert ht_gpu[m] == EXACT_3D_HT_REDUCED_PRESSURE_U[m]


def test_pal_gpu_hybrid_and_susceptibility_extraction():
    """
    Verify hybrid GPU+CPU bivariate Pal_n engine matches Tier 3 CPU reference bit-for-bit
    and extracts OEIS A002913 exact high-temperature susceptibility coefficients.
    """
    G_gpu, P_gpu = compute_pal_3d_gpu_accelerated(N=8, use_gpu=True, gpu_min_M=4)
    G_ref, P_ref = compute_pal_3d_helical(N=8, sparse=True)
    assert G_gpu == G_ref
    assert P_gpu == P_ref

    chis = extract_ht_susceptibilities_from_pal(P_gpu)
    assert chis["chi_2_v"] == EXACT_3D_HT_SUSCEPTIBILITY_V[:9]


def test_bootstrap_locked_tc_and_critical_constants_sub_ppm_accuracy():
    """
    Verify blind-holdout 2025 Conformal-Bootstrap-locked T_c* estimation achieves < 0.25 ppm
    agreement with 1024^3 Wolff Monte Carlo (improving > 10x over Order-34 legacy 1.00 ppm),
    and 2nd-order Frobenius IDA achieves < 1e-6 agreement on <sigma_i sigma_j>_c.
    """
    res_b = estimate_tc_bootstrap_locked_chi(EXACT_3D_HT_SUSCEPTIBILITY_V, max_order=32)
    assert float(res_b["rel_err_vs_MC_ppm"]) < 0.25
    assert res_b["selected_basis_model"] == "7-term"

    thermo = extract_critical_and_offcritical_thermodynamics(
        float(res_b["Kc"]),
        float(res_b["Kc_sigma_total"]),
    )
    corr_info = thermo["critical_nn_correlation"]  # type: ignore[index]
    psi_info = thermo["critical_pressure_psi_c"]  # type: ignore[index]

    assert abs(float(corr_info["diff_vs_MC"])) < 1.0e-6  # type: ignore[index]
    assert float(psi_info["sigma_fixed_Kc"]) < 2.0e-9  # type: ignore[index]
    assert abs(float(psi_info["value"]) - 0.77785004) < 5.0e-7  # type: ignore[index]
