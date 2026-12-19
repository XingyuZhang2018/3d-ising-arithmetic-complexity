"""
Comprehensive empirical & theoretical complexity benchmark suite.

Outputs:
  - results/exact_polynomials_N12.json
  - results/benchmark_metrics.json
  - results/fig1_generation_complexity.png
  - results/fig2_zero_field_acceleration.png
"""

from __future__ import annotations
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.tier1_naive_layer_tm import compute_pal_3d_tier1
from src.tier2_3_helical_sparse_tm import compute_pal_3d_helical
from src.tier4_animal_cluster import compute_pal_3d_animals, enumerate_oh_canonical_animals
from src.series_acceleration import (
    paper_partial_sum_pressure,
    gauss_stieltjes_pressure_bounds,
    beta_singularity_accelerated_pressure,
    extract_high_temp_series_v,
    extract_low_temp_series_y,
)


def sparse_vs_dense_state_counts(max_N: int = 34) -> list[dict[str, float]]:
    """Compare dense frontier entries (N+1)*2^{M} vs sparse bounded-weight entries L_sparse(M, N)."""
    rows = []
    for N in range(2, max_N + 1, 2):
        # Worst-case cross-section a*b with a <= b <= c and a + b + c = N + 2
        a = (N + 2) // 3
        b = (N + 2 - a) // 2
        M = a * b
        dense_entries = (N + 1) * (2 ** M)
        sparse_entries = sum(math.comb(M, k) * (N - k + 1) for k in range(min(M, N) + 1))
        kummer_terms_log10 = ((2 * N + 1) ** 3) * math.log10(7.0)
        rows.append({
            "N": N,
            "max_ab": M,
            "dense_entries": dense_entries,
            "sparse_entries": sparse_entries,
            "compression_ratio": dense_entries / sparse_entries,
            "kummer_log10_terms": kummer_terms_log10,
        })
    return rows


def main() -> None:
    res_dir = ROOT / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    # Warm up Numba JIT compilers before wall-clock timing
    print("Warming up Numba JIT kernels...")
    compute_pal_3d_helical(3, sparse=False)
    compute_pal_3d_helical(3, sparse=True)
    compute_pal_3d_animals(3)

    timings: dict[str, dict[int, float]] = {
        "tier1_naive_layer_tm": {},
        "tier2_dense_helical_crt": {},
        "tier3_sparse_helical_crt": {},
        "tier4_oh_animal_sos": {},
    }

    print("\n1. Benchmarking Tier 1 (Naive Layer TM, O(4^{ab}))...")
    for n in range(2, 9):
        t0 = time.perf_counter()
        compute_pal_3d_tier1(n)
        dt = time.perf_counter() - t0
        timings["tier1_naive_layer_tm"][n] = dt
        print(f"   Tier 1 | N={n:2d}: {dt:.4f} s")

    print("\n2. Benchmarking Tier 4 (Single-Exponential O_h-Animal + SOS Zeta, exp(O(N)))...")
    animal_orbit_table = {}
    for n in range(2, 9):
        t0 = time.perf_counter()
        _, _, stats = compute_pal_3d_animals(n)
        dt = time.perf_counter() - t0
        timings["tier4_oh_animal_sos"][n] = dt
        if n == 8:
            animals_8 = enumerate_oh_canonical_animals(8)
            fixed_by_k = {k: 0 for k in range(1, 9)}
            for k, mult, _ in animals_8:
                fixed_by_k[k] += mult
            for k in range(1, 9):
                animal_orbit_table[k] = {
                    "fixed_polycubes": fixed_by_k[k],
                    "oh_orbits": stats[k],
                    "symmetry_speedup": round(fixed_by_k[k] / stats[k], 2),
                }
        print(f"   Tier 4 | N={n:2d}: {dt:.4f} s")

    print("\n3. Benchmarking Tier 2 (Dense Helical Butterfly + CRT, O(2^{ab}))...")
    for n in range(2, 12):
        t0 = time.perf_counter()
        compute_pal_3d_helical(n, sparse=False)
        dt = time.perf_counter() - t0
        timings["tier2_dense_helical_crt"][n] = dt
        print(f"   Tier 2 | N={n:2d}: {dt:.4f} s")

    print("\n4. Benchmarking Tier 3 (Sparse Bounded-Weight Helical Butterfly + CRT, exp(O(N log N)))...")
    G_max, Pal_max = {}, {}
    max_N_run = 12
    for n in range(2, max_N_run + 1):
        t0 = time.perf_counter()
        g_cur, p_cur = compute_pal_3d_helical(n, sparse=True)
        dt = time.perf_counter() - t0
        timings["tier3_sparse_helical_crt"][n] = dt
        if n == max_N_run:
            G_max, Pal_max = g_cur, p_cur
        print(f"   Tier 3 | N={n:2d}: {dt:.4f} s")

    # Extract High-T and Low-T exact series from N = 12
    ht_series = extract_high_temp_series_v(Pal_max, max_N_run)
    lt_series = extract_low_temp_series_y(G_max)

    poly_dump = {
        "max_N": max_N_run,
        "G_m": {str(m): coeffs for m, coeffs in G_max.items()},
        "Pal_n": {str(n): coeffs for n, coeffs in Pal_max.items()},
        "high_temp_reduced_pressure_v": {str(m): str(ht_series[m]) for m in range(len(ht_series)) if ht_series[m] != 0},
        "low_temp_reduced_pressure_y": {str(s): str(lt_series[s]) for s in range(len(lt_series)) if lt_series[s] != 0},
    }
    with open(res_dir / "exact_polynomials_N12.json", "w", encoding="utf-8") as f:
        json.dump(poly_dump, f, indent=2)

    # 5. Zero-Field Convergence Acceleration Benchmarks
    # (a) High-temperature zero-field: K = 0.12 < K_c ~ 0.2216546 (exact reference via v^12 HT series + known v^14, v^16)
    # Known simple-cubic 3D Ising high-T free energy coefficients [v^{2k}] (Arisue & Fujiwara 2003):
    # v^4: 3, v^6: 22, v^8: 375/2, v^10: 1980, v^12: 24044, v^14: 319170, v^16: 35817429/8
    K_ht = 0.12
    v_ht = math.tanh(K_ht)
    known_ht = {
        4: 3.0,
        6: 22.0,
        8: 375.0 / 2.0,
        10: 1980.0,
        12: float(ht_series[12]),
        14: 319170.0,
        16: 35817429.0 / 8.0,
    }
    psi_ht_ref = math.log(2.0) + 3.0 * math.log(math.cosh(K_ht)) + sum(c * (v_ht ** k) for k, c in known_ht.items())

    ht_conv = []
    for n in range(2, max_N_run + 1):
        p_pap, lb_pap, ub_pap = paper_partial_sum_pressure(Pal_max, K_ht, 0.0, N=n)
        gs = gauss_stieltjes_pressure_bounds(Pal_max, K_ht, 0.0, N=n)
        ht_conv.append({
            "N": n,
            "paper_err": abs(p_pap - psi_ht_ref),
            "paper_bound": ub_pap - lb_pap,
            "gauss_ub_err": abs(gs["psi_gauss_ub"] - psi_ht_ref),
        })

    # (b) Ordered-phase zero-field: K = 0.80 > K_c (y = e^{-3.2} ~ 0.04076, where low-T series up to y^{15} is exact to < 1e-16!)
    K_lt = 0.80
    y_lt = math.exp(-4.0 * K_lt)
    psi_lt_ref = 3.0 * K_lt + sum(float(lt_series[s]) * (y_lt ** s) for s in range(1, len(lt_series)))
    # Exact low-T spontaneous magnetization expansion on simple cubic lattice (Sykes, Essam & Gaunt 1965):
    # m_sp(y) = 1 - 2 y^3 - 12 y^5 + 14 y^6 - 90 y^7 + 192 y^8 - 792 y^9 + ...
    m_sp_lt_ref = (
        1.0
        - 2.0 * (y_lt ** 3)
        - 12.0 * (y_lt ** 5)
        + 14.0 * (y_lt ** 6)
        - 90.0 * (y_lt ** 7)
        + 192.0 * (y_lt ** 8)
        - 792.0 * (y_lt ** 9)
    )

    lt_conv = []
    for n in range(2, max_N_run + 1):
        p_pap, _, _ = paper_partial_sum_pressure(Pal_max, K_lt, 0.0, N=n)
        gs = gauss_stieltjes_pressure_bounds(Pal_max, K_lt, 0.0, N=n)
        b1 = beta_singularity_accelerated_pressure(Pal_max, K_lt, N=n, n_basis=1)
        b3 = beta_singularity_accelerated_pressure(Pal_max, K_lt, N=n, n_basis=3)
        lt_conv.append({
            "N": n,
            "paper_err": abs(p_pap - psi_lt_ref),
            "gauss_ub_err": abs(gs["psi_gauss_ub"] - psi_lt_ref),
            "beta1_err": abs(b1["psi_accelerated"] - psi_lt_ref),
            "beta3_err": abs(b3["psi_accelerated"] - psi_lt_ref),
            "msp_paper_err": abs(b3["m_sp_paper_tauberian"] - m_sp_lt_ref),
            "msp_beta3_err": abs(b3["m_sp_accelerated"] - m_sp_lt_ref),
        })

    state_scaling = sparse_vs_dense_state_counts(34)

    metrics = {
        "timings_seconds": timings,
        "animal_oh_orbits": animal_orbit_table,
        "state_space_scaling": state_scaling,
        "high_temp_K0.12_convergence": ht_conv,
        "low_temp_K0.80_convergence": lt_conv,
    }
    with open(res_dir / "benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # 6. Plot Figure 1: Coefficient Generation Complexity & State-Space Reduction
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)

    for key, label, marker, color in [
        ("tier1_naive_layer_tm", "Tier 1: Naive Layer TM $O(4^{N^2/9})$", "s-", "#d62728"),
        ("tier4_oh_animal_sos", "Tier 4: $O_h$-Animal SOS-Zeta $\\exp(O(N))$", "^-", "#9467bd"),
        ("tier2_dense_helical_crt", "Tier 2: Dense Helical + CRT $O(2^{N^2/9})$", "o--", "#ff7f0e"),
        ("tier3_sparse_helical_crt", "Tier 3: Sparse Helical + CRT $\\exp(O(N\\log N))$", "*-", "#1f77b4"),
    ]:
        ns = sorted(timings[key].keys())
        ts = [timings[key][k] for k in ns]
        ax1.semilogy(ns, ts, marker, linewidth=2, markersize=6, label=label, color=color)

    ax1.set_xlabel("Polynomial Order $N$ ($\\mathrm{Pal}_1 \\dots \\mathrm{Pal}_N$)", fontsize=11)
    ax1.set_ylabel("Wall-Clock Runtime (seconds)", fontsize=11)
    ax1.set_title("Empirical Coefficient Generation Runtime", fontsize=12, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=8.8)

    ns_sc = [r["N"] for r in state_scaling]
    dense_log10 = [math.log10(r["dense_entries"]) for r in state_scaling]
    sparse_log10 = [math.log10(r["sparse_entries"]) for r in state_scaling]
    ax2.plot(ns_sc, dense_log10, "o--", color="#d62728", linewidth=2, label="Dense Frontier $(N+1)2^{\\lfloor N^2/9\\rfloor}$ [$\\exp(\\Theta(N^2))$]")
    ax2.plot(ns_sc, sparse_log10, "*-", color="#1f77b4", linewidth=2.2, label="Sparse Bounded-Weight $L_{\\mathrm{sparse}}$ [$\\exp(O(N\\log N))$]")
    ax2.fill_between(ns_sc, sparse_log10, dense_log10, color="#1f77b4", alpha=0.12, label="Pruned Dead Frontier States (up to $10^{10}\\times$ at $N=34$)")
    ax2.set_xlabel("Target Order $N$", fontsize=11)
    ax2.set_ylabel("$\\log_{10}(\\text{Active Scalar DP States})$", fontsize=11)
    ax2.set_title("Asymptotic Frontier State-Space Compression", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.8)

    plt.tight_layout()
    plt.savefig(res_dir / "fig1_generation_complexity.png")
    plt.close(fig)

    # 7. Plot Figure 2: Zero-Field Pressure Convergence Acceleration (Disordered & Ordered Phases)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=160)

    ns_ht = [r["N"] for r in ht_conv]
    ax1.semilogy(ns_ht, [r["paper_bound"] for r in ht_conv], "k:", linewidth=1.8, label="Paper Error Bound $1/\\sqrt{N}$ (Eq. 1.3)")
    ax1.semilogy(ns_ht, [max(1e-16, r["paper_err"]) for r in ht_conv], "s--", color="#d62728", linewidth=2, label="Paper Partial Sum $|\\psi^{[N]} - \\psi_{\\mathrm{3D}}|$")
    ax1.semilogy(ns_ht, [max(1e-16, r["gauss_ub_err"]) for r in ht_conv], "o-", color="#1f77b4", linewidth=2.2, label="Certified Gauss/Left-Radau Upper Bound (Ours)")
    ax1.set_xlabel("Series Order $N$", fontsize=11)
    ax1.set_ylabel("Absolute Zero-Field Pressure Error ($h = 0$)", fontsize=11)
    ax1.set_title("Disordered Phase ($K = 0.12 < K_c$, $h = 0$)", fontsize=12, fontweight="bold")
    ax1.grid(True, which="both", linestyle="--", alpha=0.4)
    ax1.legend(fontsize=9)

    ns_lt = [r["N"] for r in lt_conv]
    ax2.semilogy(ns_lt, [r["paper_err"] for r in lt_conv], "s--", color="#d62728", linewidth=2, label="Paper Partial Sum $\\psi^{[N]}$ [$O(N^{-1/2})$]")
    ax2.semilogy(ns_lt, [r["gauss_ub_err"] for r in lt_conv], "^-.", color="#ff7f0e", linewidth=1.8, label="Certified Gauss Upper Bound [$O(N^{-1})$]")
    ax2.semilogy(ns_lt, [max(1e-16, r["beta1_err"]) for r in lt_conv], "d-", color="#2ca02c", linewidth=2, label="1-Term Arcsine-Beta Subtraction [$O(N^{-3/2})$]")
    ax2.semilogy(ns_lt, [max(1e-16, r["beta3_err"]) for r in lt_conv], "*-", color="#1f77b4", linewidth=2.3, markersize=7, label="3-Term Arcsine-Beta Subtraction [$O(N^{-7/2})$]")
    ax2.set_xlabel("Series Order $N$", fontsize=11)
    ax2.set_ylabel("Absolute Zero-Field Pressure Error ($h = 0$)", fontsize=11)
    ax2.set_title("Ordered Phase ($K = 0.80 > K_c$, $h = 0$)", fontsize=12, fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", alpha=0.4)
    ax2.legend(fontsize=8.8)

    plt.tight_layout()
    plt.savefig(res_dir / "fig2_zero_field_acceleration.png")
    plt.close(fig)

    print("\nAll benchmarks and plots saved successfully to:", res_dir)


if __name__ == "__main__":
    main()
