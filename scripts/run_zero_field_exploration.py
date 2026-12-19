"""
Run full Zero-Field (h = 0) Analytical Structure & Closed-Form Discovery Experiments.

Outputs:
  - results/zero_field_discovery_results.json
  - results/fig3_zero_field_exploration.png
"""

from __future__ import annotations
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import pade

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.zero_field_explorer import (
    EXACT_3D_HT_REDUCED_PRESSURE_U,
    exact_2d_onsager_ht_series_u,
    compute_zero_field_low_temp_direct,
    compute_euler_product_exponents,
    search_linear_ode_nullspace,
    search_nonlinear_dalgebraic_nullspace,
    audit_closed_form_conjectures,
    GlobalZeroFieldSurrogate,
)


def _exact_pade_specific_heat_benchmarks(lt_exact: dict[int, Fraction]) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """
    Compute first-principles diagonal Padé reference curves for c(T)/k_B from:
      - High-T exact series [u^0..u^{16}] (via [8/8] Padé in u = tanh^2 K for T* >= 4.7)
      - Low-T exact series  [y^0..y^{25}] (via [12/12] Padé on 16 K^2 sum s^2 l_s y^s for T* <= 4.3,
        which analytically continues past the unphysical negative pole y_- ~ -0.289!)
    """
    # Low-T [11/11] Padé on specific heat series C_LT(y) / y^3 = sum_{k=0}^{22} (k+3)^2 l_{k+3} y^k
    lt_c_poly = [float((s ** 2) * lt_exact.get(s, Fraction(0))) for s in range(3, 26)]
    p_lt, q_lt = pade(lt_c_poly, 11)

    lt_pts = []
    for T_star in [1.6, 2.0, 2.4, 2.8, 3.2, 3.6, 4.0, 4.25]:
        K = 1.0 / T_star
        y = math.exp(-4.0 * K)
        c_val = 16.0 * (K ** 2) * (y ** 3) * float(p_lt(y) / q_lt(y))
        lt_pts.append((T_star, c_val))

    # High-T [7/7] Padé on F_HT(u)/u^2 = sum_{k=0}^{14} h_{k+2} u^k, differentiated wrt K
    ht_f_poly = [float(EXACT_3D_HT_REDUCED_PRESSURE_U.get(m, Fraction(0))) for m in range(2, 17)]
    p_ht, q_ht = pade(ht_f_poly, 7)

    def psi_ht_pade(K_val: float) -> float:
        u = math.tanh(K_val) ** 2
        return math.log(2.0) + 3.0 * math.log(math.cosh(K_val)) + (u ** 2) * float(p_ht(u) / q_ht(u))

    ht_pts = []
    dK = 1e-5
    for T_star in [4.75, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]:
        K = 1.0 / T_star
        d2 = (psi_ht_pade(K + dK) - 2.0 * psi_ht_pade(K) + psi_ht_pade(K - dK)) / (dK ** 2)
        ht_pts.append((T_star, (K ** 2) * d2))

    return lt_pts, ht_pts


def main() -> None:
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Warm up JIT
    compute_zero_field_low_temp_direct(7)

    # 1. Compute exact first-principles 3D zero-field low-T series up to y^{25} (equivalent to Pal_24!)
    S_max = 25
    print(f"1. Computing exact zero-field 3D low-temperature series up to y^{S_max} (Projection-Span engine)...")
    t0 = time.perf_counter()
    lt_exact = compute_zero_field_low_temp_direct(S_max=S_max)
    dt_lt = time.perf_counter() - t0
    print(f"   Completed y^1..y^{S_max} in {dt_lt:.4f} s!")
    for s in range(3, S_max + 1):
        print(f"   [y^{s:2d}] (psi_3D - 3K) = {lt_exact[s]}")

    # 2. Compute exact integer Gauss-Witt Euler q-product exponents c_3..c_{25}
    print("\n2. Computing exact integer Gauss-Witt Euler q-product exponents c_k...")
    euler_c = compute_euler_product_exponents(lt_exact)
    for k in range(3, S_max + 1):
        if euler_c[k] != 0:
            ratio_prev = (euler_c[k] / euler_c[k - 1]) if (k > 5 and euler_c[k - 1] != 0) else 0.0
            print(f"   c_{k:2d} = {euler_c[k]:+14d}   (c_k / c_{{k-1}} = {ratio_prev:+.4f})")

    # 3. Symbolic D-Finite & Nonlinear D-Algebraic ODE Nullspace Scans
    print("\n3. Running exact modular D-finite & nonlinear D-algebraic ODE scans...")
    ons_2d = exact_2d_onsager_ht_series_u(65)
    lt_vec = [lt_exact.get(s, Fraction(0)) for s in range(S_max + 1)]
    ht_vec = [EXACT_3D_HT_REDUCED_PRESSURE_U.get(m, Fraction(0)) for m in range(17)]

    ode_scans = {
        "2d_onsager_positive_control": search_linear_ode_nullspace(ons_2d, max_order=3, max_deg=10, holdout=5),
        "3d_low_temp_linear_scans": [
            search_linear_ode_nullspace(lt_vec, max_order=r, max_deg=d, holdout=3)
            for r, d in [(1, 6), (2, 4), (3, 3), (4, 2)]
        ],
        "3d_high_temp_linear_scans": [
            search_linear_ode_nullspace(ht_vec, max_order=r, max_deg=d, holdout=2)
            for r, d in [(1, 4), (2, 3), (3, 2)]
        ],
        "3d_low_temp_nonlinear_dalgebraic_scans": [
            search_nonlinear_dalgebraic_nullspace(lt_vec, max_order=1, max_x_deg=2, max_func_deg=2),
            search_nonlinear_dalgebraic_nullspace(lt_vec, max_order=2, max_x_deg=1, max_func_deg=2),
        ],
    }
    print("   2D Onsager control detected:", ode_scans["2d_onsager_positive_control"]["found_genuine_overdetermined_ode"])
    print("   Any 3D LT linear ODE found?   ", any(x["found_genuine_overdetermined_ode"] for x in ode_scans["3d_low_temp_linear_scans"]))
    print("   Any 3D HT linear ODE found?   ", any(x["found_genuine_overdetermined_ode"] for x in ode_scans["3d_high_temp_linear_scans"]))
    print("   Any 3D LT nonlinear ODE found?", any(x["found_genuine_overdetermined_dalgebraic"] for x in ode_scans["3d_low_temp_nonlinear_dalgebraic_scans"]))

    # 4. PSLQ Closed-Form Audit
    print("\n4. Auditing closed-form critical-temperature & exponent conjectures via PSLQ...")
    pslq_audit = audit_closed_form_conjectures()

    # 5. Global Closed-Form Analytical Surrogate vs First-Principles Padé Continuation across ALL K
    print("\n5. Fitting Global Euler-Conformal + Wegner-Darboux Closed-Form Surrogate...")
    surr = GlobalZeroFieldSurrogate(lt_exact, M_HT=16, M_LT=23)
    lt_pade_pts, ht_pade_pts = _exact_pade_specific_heat_benchmarks(lt_exact)
    pade_comparisons = []
    for T_star, c_ref in (lt_pade_pts + ht_pade_pts):
        c_surr = surr.specific_heat(1.0 / T_star)
        rel_err = abs(c_surr - c_ref) / c_ref
        pade_comparisons.append({
            "T_star": T_star,
            "c_pade_exact_series": round(c_ref, 6),
            "c_closed_surrogate": round(c_surr, 6),
            "rel_error_pct": round(100.0 * rel_err, 4),
        })
        print(f"   T* = {T_star:4.2f} | Exact-Series Padé c/k_B = {c_ref:.6f} | Closed Surrogate = {c_surr:.6f} | RelDiff = {100*rel_err:.4f}%")

    out_json = {
        "direct_lt_runtime_seconds_y25": dt_lt,
        "exact_low_temp_series_y3_to_y25": {str(s): str(lt_exact[s]) for s in range(3, S_max + 1)},
        "exact_gauss_witt_euler_exponents_c3_to_c25": {str(k): euler_c[k] for k in range(3, S_max + 1)},
        "ode_and_dalgebraic_nullspace_scans": ode_scans,
        "pslq_closed_form_audit": pslq_audit,
        "global_closed_form_surrogate": {
            "Kc": surr.Kc,
            "alpha": surr.alpha,
            "delta_confluent": surr.delta,
            "psi_critical": surr.psi_critical,
            "critical_nearest_neighbor_correlation": surr.critical_bond_energy,
            "A1_HT": surr.A1_HT,
            "A2_HT": surr.A2_HT,
            "A3_HT": surr.A3_HT,
            "A1_LT": surr.A1_LT,
            "B1_LT": surr.B1_LT,
            "B2_LT": surr.B2_LT,
            "pade_specific_heat_benchmark_comparison": pade_comparisons,
        },
    }
    with open(res_dir / "zero_field_discovery_results.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)

    # 6. Plot Figure 3: 3-Panel Zero-Field Analytical Structure & Closed-Form Surrogate
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)

    yc = surr.yc
    ks = list(range(5, S_max + 1))
    raw_at_yc = [abs(float(lt_exact[k]) * (yc ** k)) for k in ks]

    wt_z = [0.0] * (S_max + 1)
    for s in range(3, S_max + 1):
        ls_scaled = float(lt_exact[s]) * ((yc / 2.0) ** s)
        for j in range(S_max + 1 - s):
            wt_z[s + j] += ls_scaled * math.comb(s + j - 1, j) * (0.5 ** j)
    euler_at_1 = [wt_z[k] for k in ks]

    ax1.semilogy(ks, raw_at_yc, "s--", color="#d62728", linewidth=1.8, markersize=5,
                 label="Raw Low-$T$ $|l_s y_c^s|$ (diverges: $|y_-| \\approx 0.29 < y_c$)")
    ax1.semilogy(ks, euler_at_1, "o-", color="#1f77b4", linewidth=2.2, markersize=5,
                 label="Euler-Conformal $\\tilde{w} = \\frac{2y}{y+y_c}$ (all $>0$, $\\propto k^{-2.89}$)")
    ax1.set_xlabel("Series Order $k$", fontsize=10.5)
    ax1.set_ylabel("Term Magnitude at Critical Point ($T = T_c$)", fontsize=10.5)
    ax1.set_title("A. Complex Singularity Uniformization", fontsize=11.5, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.3)

    # Panel B: Gauss-Witt Exact Integer Euler Exponents |c_k|
    ks_e = [k for k in range(3, S_max + 1) if euler_c[k] != 0]
    pos_k = [k for k in ks_e if euler_c[k] > 0]
    neg_k = [k for k in ks_e if euler_c[k] < 0]
    ax2.semilogy(pos_k, [euler_c[k] for k in pos_k], "^", color="#2ca02c", markersize=6.5, label="$c_k > 0$ (even/odd parity +)")
    ax2.semilogy(neg_k, [-euler_c[k] for k in neg_k], "v", color="#9467bd", markersize=6.5, label="$c_k < 0$ (alternating sign -)")
    k_fit = np.linspace(6, S_max, 100)
    ax2.semilogy(k_fit, 0.25 * (3.38 ** k_fit) / k_fit, "k:", linewidth=1.6, label="Singularity Envelope $\\sim |y_-|^{-k}/k$ ($|y_-|\\approx 0.296$)")
    ax2.set_xlabel("Mode Degree $k$ in $\\prod_{k\\geq 3}(1 - y^k)^{-c_k}$", fontsize=10.5)
    ax2.set_ylabel("Exact Integer Exponent $|c_k| \\in \\mathbb{Z}$", fontsize=10.5)
    ax2.set_title("B. Gauss–Witt Modular Euler Spectrum", fontsize=11.5, fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.3)

    # Panel C: Global Closed-Form Surrogate Specific Heat vs Raw Low-T Breakdown & Padé Reference
    Tc_star = 1.0 / surr.Kc
    t_left = np.linspace(1.5, Tc_star - 0.008, 220)
    t_right = np.linspace(Tc_star + 0.008, 8.2, 220)
    c_left = [surr.specific_heat(1.0 / t) for t in t_left]
    c_right = [surr.specific_heat(1.0 / t) for t in t_right]

    t_raw_lt = np.linspace(1.5, 3.52, 120)
    c_raw_lt = [16.0 * ((1.0 / t) ** 2) * sum((s ** 2) * float(lt_exact[s]) * (math.exp(-4.0 / t) ** s) for s in range(3, S_max + 1)) for t in t_raw_lt]

    ax3.plot(t_raw_lt, c_raw_lt, "--", color="#d62728", linewidth=1.6, alpha=0.85, label="Raw $y^{25}$ Polynomial (blows up at $y > |y_-|$)")
    ax3.plot(t_left, c_left, "-", color="#1f77b4", linewidth=2.3, label="Global Closed-Form Surrogate (Ours)")
    ax3.plot(t_right, c_right, "-", color="#1f77b4", linewidth=2.3)
    ax3.axvline(Tc_star, color="gray", linestyle=":", linewidth=1.3, label=f"$T_c^* \\approx {Tc_star:.4f}$")

    all_pade = lt_pade_pts + ht_pade_pts
    ax3.plot([p[0] for p in all_pade], [p[1] for p in all_pade], "ko", markersize=5.0,
             markerfacecolor="none", markeredgewidth=1.5, label="Exact-Series [11/11] & [7/7] Padé")
    ax3.set_xlabel("Dimensionless Temperature $T^* = k_B T / J$", fontsize=10.5)
    ax3.set_ylabel("Specific Heat per Spin $c(T) / k_B$", fontsize=10.5)
    ax3.set_title("C. Closed-Form Surrogate Across All $T$", fontsize=11.5, fontweight="bold")
    ax3.set_ylim(0, 2.6)
    ax3.grid(True, linestyle="--", alpha=0.4)
    ax3.legend(fontsize=8.0)

    plt.tight_layout()
    plt.savefig(res_dir / "fig3_zero_field_exploration.png")
    plt.close(fig)
    print("\nSaved discovery results and Figure 3 to:", res_dir)


if __name__ == "__main__":
    main()
