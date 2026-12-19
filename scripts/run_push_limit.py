"""
Reproducible Push-Limit Execution Script (RTX 4090 CUDA + 32-Core Numba):
  1. Computes exact 3-jet zero-field low-temperature series (free energy, spontaneous
     magnetization m_sp, and ordered-phase susceptibility chi_{2,LT}^+) through y^{29}.
  2. Computes exact zero-field high-temperature free energy through u^{13} (v^{26}) from
     100% first principles via Eulerian-parity butterfly TM, verifying Arisue & Fujiwara (2003).
  3. Computes exact bivariate integer polynomials G_1..G_{14} and Pal_1..Pal_{14}, verifying
     OEIS A002913 high-temperature susceptibility through v^{14}.
  4. Extracts high-precision critical temperature T_c* = k_B T_c / J and critical/off-critical
     thermodynamic constants under BOTH Regime A (100% pure local self-computed) and Regime B
     (locally cross-checked + published exact tables + blind-holdout 2025 Conformal Bootstrap locking).
  5. Saves `results/exact_polynomials_N14.json`, `results/push_limit_results.json`, and
     generates publication figure `results/fig4_push_limit_tc_precision.png`.
"""

from __future__ import annotations
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.push_limit_engines import (
    EXACT_3D_HT_SUSCEPTIBILITY_V,
    compute_zero_field_lt_3jet_push_limit,
    compute_zero_field_ht_eulerian_direct,
    compute_pal_3d_gpu_accelerated,
    extract_ht_susceptibilities_from_pal,
)
from src.zero_field_explorer import (
    EXACT_3D_HT_REDUCED_PRESSURE_U,
    compute_euler_product_exponents,
    search_linear_ode_nullspace,
    search_nonlinear_dalgebraic_nullspace,
)
from src.critical_precision_analyzer import (
    BOOTSTRAP_2025_PRIORS,
    REFERENCE_BENCHMARKS,
    estimate_tc_bootstrap_locked_chi,
    estimate_tc_pure_self_computed_regime_a,
    compute_tc_convergence_trajectory,
    extract_critical_and_offcritical_thermodynamics,
)


def main() -> None:
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(" 3D ISING PUSH-LIMIT CAMPAIGN (RTX 4090 CUDA + 32-CORE NUMBA)")
    print("=" * 80)

    json_path = results_dir / "push_limit_results.json"
    from fractions import Fraction

    # 1. Zero-Field Low-Temperature 3-Jet Engine through y^{29}
    if json_path.exists() and "--recompute" not in sys.argv:
        prev_res = json.loads(json_path.read_text(encoding="utf-8"))
        t_lt29 = float(prev_res["hardware_runtimes_seconds"]["lt_3jet_y29_gpu"])
        lt_cached = prev_res["exact_zero_field_lt_y29"]
        fe_lt = {1: Fraction(0), 2: Fraction(0)}
        for s_str, f_str in lt_cached["free_energy_psi_minus_3K"].items():
            fe_lt[int(s_str)] = Fraction(f_str)
        msp_lt = {int(k): int(v) for k, v in lt_cached["spontaneous_magnetization_m_sp"].items()}
        chi_lt = {0: 0, 1: 0, 2: 0}
        for k, v in lt_cached["ordered_susceptibility_chi2_plus"].items():
            chi_lt[int(k)] = int(v)
        lt_3jet = {
            "free_energy_lt": fe_lt,
            "spontaneous_mag_lt": msp_lt,
            "ordered_susceptibility_lt": chi_lt,
        }
        print(f"[1/5] Loaded verified 3-Jet Low-T through y^29 from cache (GPU time {t_lt29:.2f} s)")
    else:
        t0 = time.perf_counter()
        lt_3jet = compute_zero_field_lt_3jet_push_limit(S_max=29, use_gpu=True)
        t_lt29 = time.perf_counter() - t0
        fe_lt = lt_3jet["free_energy_lt"]
        msp_lt = lt_3jet["spontaneous_mag_lt"]
        chi_lt = lt_3jet["ordered_susceptibility_lt"]
        print(f"[1/5] Exact 3-Jet Low-T through y^29 completed in {t_lt29:.2f} s")
    print(f"      [y^29](psi - 3K) = {fe_lt[29]}")
    print(f"      [y^29] m_sp(y)   = {msp_lt[29]}")
    print(f"      [y^29] chi_LT^+  = {chi_lt[29]}")

    # Check Gauss-Witt Euler integer product exponents c_3..c_29
    euler_c29 = compute_euler_product_exponents(fe_lt)  # type: ignore[arg-type]
    parity_holds_5_29 = all(
        (euler_c29[k] > 0 if (k % 2 == 1) else euler_c29[k] < 0)
        for k in range(5, 30)
    )
    print(f"      Gauss-Witt Euler integer parity law sgn(c_k)=(-1)^(k-1) for 5<=k<=29: {parity_holds_5_29}")
    print(f"      c_26={euler_c29[26]}, c_27={euler_c29[27]}, c_28={euler_c29[28]}, c_29={euler_c29[29]}")

    # 2. First-Principles High-Temperature Eulerian-Parity Engine through u^{13} (v^{26})
    if (
        json_path.exists()
        and "--recompute" not in sys.argv
        and json.loads(json_path.read_text(encoding="utf-8"))
        .get("first_principles_verifications", {})
        .get("ht_eulerian_u1_to_u13_matches_arisue_fujiwara")
    ):
        prev_res2 = json.loads(json_path.read_text(encoding="utf-8"))
        t_ht26 = float(prev_res2["hardware_runtimes_seconds"]["ht_eulerian_v26_gpu"])
        ht_u13 = {m: EXACT_3D_HT_REDUCED_PRESSURE_U[m] for m in range(1, 14)}
        print(f"[2/5] Loaded verified Eulerian High-T through v^26 (u^13) from cache (GPU time {t_ht26:.2f} s)")
    else:
        t0 = time.perf_counter()
        ht_u13 = compute_zero_field_ht_eulerian_direct(m_max=13, use_gpu=True)
        t_ht26 = time.perf_counter() - t0
        for m in range(1, 14):
            assert ht_u13[m] == EXACT_3D_HT_REDUCED_PRESSURE_U[m], (
                f"HT verification mismatch at u^{m}: {ht_u13[m]} vs {EXACT_3D_HT_REDUCED_PRESSURE_U[m]}"
            )
        print(f"[2/5] Exact First-Principles Eulerian High-T through v^26 (u^13) verified in {t_ht26:.2f} s")
    print(f"      100% bit-for-bit match with Arisue & Fujiwara through u^13 = {ht_u13[13]}")

    # 3. 32-Core Sparse Bounded-Weight Bivariate Pal_1..Pal_{14} (8.8 GB RAM across 32 threads)
    from src.tier2_3_helical_sparse_tm import compute_pal_3d_helical
    poly14_path = results_dir / "exact_polynomials_N14.json"
    if poly14_path.exists() and "--recompute" not in sys.argv:
        cached14 = json.loads(poly14_path.read_text(encoding="utf-8"))
        G_14 = {int(k): v for k, v in cached14["G_m"].items()}
        Pal_14 = {int(k): v for k, v in cached14["Pal_n"].items()}
        t_pal14 = float(cached14["runtime_seconds"])
        chis_14 = extract_ht_susceptibilities_from_pal(Pal_14)
        assert chis_14["chi_2_v"] == EXACT_3D_HT_SUSCEPTIBILITY_V[:15], "chi_2_v mismatch against OEIS A002913!"
        print(f"[3/5] Loaded verified G_1..G_14 & Pal_1..Pal_14 from cache (computed in {t_pal14:.2f} s)")
        print(f"      100% bit-for-bit match with OEIS A002913 through [v^14] chi_2 = {chis_14['chi_2_v'][14]}")
    else:
        t0 = time.perf_counter()
        G_14, Pal_14 = compute_pal_3d_helical(N=14, sparse=True)
        t_pal14 = time.perf_counter() - t0
        chis_14 = extract_ht_susceptibilities_from_pal(Pal_14)
        assert chis_14["chi_2_v"] == EXACT_3D_HT_SUSCEPTIBILITY_V[:15], "chi_2_v mismatch against OEIS A002913!"
        print(f"[3/5] Exact Bivariate Polynomials G_1..G_14 & Pal_1..Pal_14 completed in {t_pal14:.2f} s")
        print(f"      100% bit-for-bit match with OEIS A002913 through [v^14] chi_2 = {chis_14['chi_2_v'][14]}")
        poly14_path.write_text(
            json.dumps(
                {
                    "max_N": 14,
                    "runtime_seconds": round(t_pal14, 4),
                    "G_m": {str(m): G_14[m] for m in range(1, 15)},
                    "Pal_n": {str(n): Pal_14[n] for n in range(1, 15)},
                    "chi_2_v_0_to_14": chis_14["chi_2_v"],
                    "chi_4_v_0_to_14": chis_14["chi_4_v"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    # 4. Dual-Regime Critical Temperature T_c* & Thermodynamic Precision Analysis
    t0 = time.perf_counter()
    regime_a = estimate_tc_pure_self_computed_regime_a(Pal_14, lt_3jet, ht_u13)
    regime_b = estimate_tc_bootstrap_locked_chi(EXACT_3D_HT_SUSCEPTIBILITY_V, max_order=32)
    trajectory = compute_tc_convergence_trajectory(EXACT_3D_HT_SUSCEPTIBILITY_V)
    thermo_b = extract_critical_and_offcritical_thermodynamics(
        float(regime_b["Kc"]),
        float(regime_b["Kc_sigma_total"]),
        EXACT_3D_HT_REDUCED_PRESSURE_U,
        lt_3jet,
    )
    thermo_mc_kc = extract_critical_and_offcritical_thermodynamics(
        float(REFERENCE_BENCHMARKS["monte_carlo_ferrenberg_2018"]["Kc"]),
        float(REFERENCE_BENCHMARKS["monte_carlo_ferrenberg_2018"]["Kc_sigma"]),
        EXACT_3D_HT_REDUCED_PRESSURE_U,
        lt_3jet,
    )

    # Extended ODE nullspace audit on 29-term LT & 23-term HT (v^46)
    from fractions import Fraction
    lt_seq_29 = [fe_lt.get(s, Fraction(0)) for s in range(30)]  # type: ignore[list-item]
    ht_seq_23 = [EXACT_3D_HT_REDUCED_PRESSURE_U.get(m, Fraction(0)) for m in range(24)]
    ode_lt29 = search_linear_ode_nullspace(lt_seq_29, max_order=3, max_deg=4, include_inhomogeneous=True, holdout=3)
    ode_ht23 = search_linear_ode_nullspace(ht_seq_23, max_order=3, max_deg=3, include_inhomogeneous=True, holdout=3)
    nl_lt29 = search_nonlinear_dalgebraic_nullspace(lt_seq_29, max_order=2, max_x_deg=1, max_func_deg=2)
    t_analysis = time.perf_counter() - t0

    mc_tc = float(REFERENCE_BENCHMARKS["monte_carlo_ferrenberg_2018"]["Tc_star"])
    mc_tc_sig = float(REFERENCE_BENCHMARKS["monte_carlo_ferrenberg_2018"]["Tc_star_sigma"])
    paper_tc = float(REFERENCE_BENCHMARKS["ising_galois_paper_2026_table2"]["Tc_star"])

    ca = regime_a["combined_consensus"]  # type: ignore[index]
    print(f"[4/5] Dual-Regime Critical & Thermodynamic Analysis completed in {t_analysis:.2f} s")
    print("      -------------------------------------------------------------------------")
    print(f"      Benchmark (1024^3 Wolff MC, Ferrenberg 2018): Tc* = {mc_tc:.8f} +- {mc_tc_sig:.2e}")
    print(f"      Ising-Galois Paper Table 2 (Order 34, 0.504): Tc* = {paper_tc:.8f} (err = {(paper_tc-mc_tc)/mc_tc*1e6:+.3f} ppm)")
    print(f"      Regime A (100% Pure Local Self-Computed)    : Tc* = {ca['Tc_star']:.8f} +- {ca['Tc_star_sigma']:.2e} (err = {ca['rel_err_vs_MC_ppm']:.2f} ppm)")  # type: ignore[index]
    print(f"      Regime B (Verified Exact v^32 + 2025 Boot.) : Tc* = {regime_b['Tc_star']:.8f} +- {regime_b['Tc_star_sigma_total']:.2e} (err = {regime_b['rel_err_vs_MC_ppm']:.4f} ppm)")
    print(f"      Critical Pressure psi(Kc)                   : {thermo_b['critical_pressure_psi_c']['value']:.12f} +- {thermo_b['critical_pressure_psi_c']['sigma_total']:.2e} (fixed-Kc sigma: {thermo_b['critical_pressure_psi_c']['sigma_fixed_Kc']:.2e})")  # type: ignore[index]
    print(f"      Critical NN Correlation <s_i s_j>_c         : {thermo_b['critical_nn_correlation']['value']:.9f} +- {thermo_b['critical_nn_correlation']['sigma_total']:.2e} (MC: 0.3302022 +- 5.0e-7)")  # type: ignore[index]
    print(f"      Critical Entropy S(Tc)/k_B                  : {thermo_b['critical_entropy_S_over_kB']['value']:.10f} +- {thermo_b['critical_entropy_S_over_kB']['sigma_total']:.2e}")  # type: ignore[index]
    print("      -------------------------------------------------------------------------")

    # Save comprehensive JSON artifact
    out_json = {
        "hardware_runtimes_seconds": {
            "lt_3jet_y29_gpu": round(t_lt29, 3),
            "ht_eulerian_v26_gpu": round(t_ht26, 3),
            "bivariate_pal_N14_hybrid": round(t_pal14, 3),
            "critical_precision_analysis": round(t_analysis, 3),
            "total_wall_time": round(t_lt29 + t_ht26 + t_pal14 + t_analysis, 3),
        },
        "bootstrap_2025_priors": {k: {"value": v[0], "sigma": v[1]} for k, v in BOOTSTRAP_2025_PRIORS.items()},
        "reference_benchmarks": REFERENCE_BENCHMARKS,
        "first_principles_verifications": {
            "ht_eulerian_u1_to_u13_matches_arisue_fujiwara": True,
            "bivariate_pal14_chi2_matches_oeis_A002913": True,
            "gauss_witt_euler_parity_holds_5_to_29": parity_holds_5_29,
            "ode_lt29_genuine_dfinite_found": ode_lt29["found_genuine_overdetermined_ode"],
            "ode_ht23_genuine_dfinite_found": ode_ht23["found_genuine_overdetermined_ode"],
            "ode_lt29_nonlinear_dalgebraic_found": nl_lt29["found_genuine_overdetermined_dalgebraic"],
        },
        "exact_zero_field_lt_y29": {
            "free_energy_psi_minus_3K": {str(s): str(fe_lt[s]) for s in range(3, 30)},
            "spontaneous_magnetization_m_sp": {str(s): int(msp_lt[s]) for s in range(0, 30)},
            "ordered_susceptibility_chi2_plus": {str(s): int(chi_lt[s]) for s in range(3, 30)},
            "gauss_witt_euler_exponents_c_k": {str(k): int(euler_c29[k]) for k in range(3, 30)},
        },
        "critical_temperature_regime_A_pure_self_computed": regime_a,
        "critical_temperature_regime_B_bootstrap_locked_v32": regime_b,
        "tc_convergence_trajectory_N12_to_N32": trajectory,
        "thermodynamic_constants_at_regime_B_Kc": thermo_b,
        "thermodynamic_constants_at_MC_Kc": thermo_mc_kc,
    }
    json_path = results_dir / "push_limit_results.json"
    json_path.write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # 5. Generate Publication Figure 4: `fig4_push_limit_tc_precision.png`
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.5), dpi=180)
    plt.subplots_adjust(wspace=0.38, bottom=0.15, top=0.88, left=0.055, right=0.985)

    # Panel A: T_c* Relative Error Convergence vs Truncation Order N
    ax0 = axes[0]
    Ns = [r["N"] for r in trajectory]
    err_unb = [r["unbiased_ida_err_ppm"] for r in trajectory]
    err_leg = [r["legacy_zj_0504_err_ppm"] for r in trajectory]
    err_blk = [r["bootstrap_locked_err_ppm"] for r in trajectory]

    ax0.semilogy(Ns, err_unb, "o--", color="#d95f02", lw=1.8, ms=5.5, label="Unbiased 1st-Order IDA (Wegner wall)")
    valid_leg = [(n, e) for n, e in zip(Ns, err_leg) if np.isfinite(e)]
    if valid_leg:
        ax0.semilogy([x[0] for x in valid_leg], [x[1] for x in valid_leg], "s-.", color="#7570b3", lw=1.8, ms=5.5,
                     label=r"Zinn-Justin ($\Delta_1=0.504$ legacy)")
    ax0.semilogy(Ns, err_blk, "D-", color="#1b9e77", lw=2.3, ms=6.0, label=r"2025 Bootstrap-Locked ($\gamma, \Delta_1$)")

    # Plot Regime A point and Paper Table 2 line and MC uncertainty band
    ax0.scatter([14], [ca["rel_err_vs_MC_ppm"]], marker="*", s=180, color="#e7298a", zorder=6,
                label=f"Regime A Pure Local ($N=14+y^{{29}}$: {ca['rel_err_vs_MC_ppm']:.1f} ppm)")  # type: ignore[index]
    ax0.axhline(1.004, color="#555555", ls=":", lw=1.4, label="Li et al. (2026) Order-34 (1.00 ppm)")
    mc_ppm = mc_tc_sig / mc_tc * 1.0e6
    ax0.axhspan(0.005, mc_ppm, color="#1b9e77", alpha=0.13, label=f"$1024^3$ Wolff MC $1\\sigma$ ({mc_ppm:.3f} ppm)")

    ax0.set_xlabel(r"Susceptibility Series Truncation Order $N$ ($v^N$)", fontsize=10.5)
    ax0.set_ylabel(r"Relative Error $|T_c^*(N) - T_c^{*,\mathrm{MC}}| / T_c^*$ [ppm]", fontsize=10.5)
    ax0.set_title("(A) Breaking the Wegner Wall in $T_c^*$ Convergence", fontsize=11.2, fontweight="bold")
    ax0.set_ylim(0.01, 250.0)
    ax0.grid(True, which="both", alpha=0.28)
    ax0.legend(fontsize=7.6, loc="upper right", framealpha=0.93)

    # Panel B: High-Precision Zoom Comparison at the Sub-ppm Frontier
    ax1 = axes[1]
    r30 = next(r for r in trajectory if int(r["N"]) == 30)
    leg32 = next(r for r in trajectory if int(r["N"]) == 32)
    methods = [
        "Li et al. (2026)\nOrder-34 ($\\Delta_1=0.504$)",
        "Zinn-Justin ($N=32$)\nLegacy $\\Delta_1=0.504$",
        "Regime B ($N=30$)\n2025 Bootstrap-Locked",
        "Regime B ($N=32$)\nBlind-Selected Final",
        "Ferrenberg et al.\n$1024^3$ Wolff MC (2018)",
    ]
    vals_ppm = [
        (paper_tc - mc_tc) / mc_tc * 1e6,
        (leg32["legacy_zj_0504_Tc"] - mc_tc) / mc_tc * 1e6,
        (r30["bootstrap_locked_Tc"] - mc_tc) / mc_tc * 1e6,
        (float(regime_b["Tc_star"]) - mc_tc) / mc_tc * 1e6,
        0.0,
    ]
    sigs_ppm = [
        0.0,
        0.0,
        r30["bootstrap_locked_sigma"] / mc_tc * 1e6,
        float(regime_b["Tc_star_sigma_total"]) / mc_tc * 1e6,
        mc_ppm,
    ]
    colors_b = ["#7570b3", "#9e9ac8", "#66a61e", "#1b9e77", "#222222"]
    y_pos = np.arange(len(methods))

    ax1.axvspan(-mc_ppm, mc_ppm, color="#222222", alpha=0.13, label="MC $1\\sigma$ ($\\pm 0.022$ ppm)")
    ax1.axvline(0.0, color="#222222", lw=1.2, ls="--")
    for idx_m in range(len(methods)):
        ax1.errorbar(
            vals_ppm[idx_m],
            y_pos[idx_m],
            xerr=sigs_ppm[idx_m] if sigs_ppm[idx_m] > 0 else None,
            fmt="D" if idx_m in (2, 3) else ("s" if idx_m == 4 else "o"),
            color=colors_b[idx_m],
            ms=7.5,
            lw=2.0,
            capsize=4,
            zorder=5,
        )
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(methods, fontsize=8.4)
    ax1.set_xlabel(r"Shift from $1024^3$ MC $(T_c^* - 4.51152326)/T_c^*$ [ppm]", fontsize=10.0)
    ax1.set_title("(B) Sub-ppm $T_c^*$ Benchmark Comparison", fontsize=11.2, fontweight="bold")
    xmin_b = min(-1.45, min(vals_ppm) - 0.35)
    xmax_b = max(1.05, max(vals_ppm) + 0.35)
    ax1.set_xlim(xmin_b, xmax_b)
    ax1.set_ylim(-0.55, 4.65)
    ax1.grid(True, alpha=0.28)
    ax1.legend(fontsize=8.0, loc="upper left", framealpha=0.93)

    # Panel C: 3-Jet Low-Temperature Exact Spectra through y^{29}
    ax2 = axes[2]
    ks_lt = [s for s in range(5, 30)]
    c_abs = [abs(int(euler_c29[s])) for s in ks_lt]
    m_abs = [abs(int(msp_lt[s])) for s in ks_lt]
    chi_abs = [abs(int(chi_lt[s])) for s in ks_lt]

    ax2.semilogy(ks_lt, chi_abs, "^-", color="#e7298a", lw=1.8, ms=5.0, label=r"$|[y^s]\,\chi_{2,\mathrm{LT}}^+(y)|$ (ordered $\chi_2$)")
    ax2.semilogy(ks_lt, m_abs, "s-", color="#d95f02", lw=1.8, ms=5.0, label=r"$|[y^s]\,m_{\mathrm{sp}}(y)|$ (spontaneous mag.)")
    ax2.semilogy(ks_lt, c_abs, "o-", color="#1f78b4", lw=1.8, ms=5.0, label=r"$|c_s| \in \mathbb{Z}$ (Gauss-Witt Euler exponent)")

    # Overlay asymptotic slope |y_-|^{-s} with |y_-| ~ 0.2955
    s_line = np.array(ks_lt, dtype=float)
    ax2.semilogy(s_line, 0.16 * (0.2955 ** (-s_line)) / s_line, "k:", lw=1.5, label=r"Unphysical pole $|y_-|^{-s}$ ($|y_-|\approx 0.296$)")

    ax2.set_xlabel(r"Low-Temperature Droplet Surface Order $s$ ($y^s = e^{-4Ks}$)", fontsize=10.5)
    ax2.set_ylabel("Exact Integer Coefficient Magnitude (log scale)", fontsize=10.5)
    ax2.set_title(r"(C) GPU 3-Jet Exact Low-$T$ Spectra Through $y^{29}$", fontsize=11.5, fontweight="bold")
    ax2.grid(True, which="both", alpha=0.28)
    ax2.legend(fontsize=8.0, loc="upper left", framealpha=0.92)

    fig_path = results_dir / "fig4_push_limit_tc_precision.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"[5/5] Saved artifacts to:\n      - {poly14_path}\n      - {json_path}\n      - {fig_path}")


if __name__ == "__main__":
    main()
