"""
Tier 0: Reference implementation of the paper's Differential Galois / Kummer Trace
and Cyclotomic Norm construction (Sections 3 & 4, Eqs. 3.14, 3.23, 4.45).

Complexity:
  - Kummer trace for Q_G(t, y) on a graph G = (Lambda, E_G) of max degree <= 6:
    O(q^V * (V + |E_G|)) where q = 1 + max_v d_v (q = 7 on the 3D cubic torus, V = (2N+1)^3).
  - Cyclotomic norm extraction of H_m[Q]: O(m^3) complex/cyclotomic operations per order.

Because 7^{(2N+1)^3} >= 7^{27} ~ 6.5e22 even at N = 1 on the periodic torus,
we expose the exact Kummer trace on arbitrary finite graphs / small boxes (where q = 1 + Delta(G))
to mathematically verify Theorem 3.1, Theorem 3.2, and Theorem F.1, and compare its runtime
against direct subset enumeration O(2^V) and transfer-matrix / cluster methods.
"""

from __future__ import annotations
import itertools
import time
import numpy as np


def build_box_graph(a: int, b: int, c: int) -> tuple[int, list[tuple[int, int]], list[int]]:
    """Build nearest-neighbour graph of an a x b x c box (plus boundary conditions)."""
    v_count = a * b * c
    edges: list[tuple[int, int]] = []
    degrees = [0] * v_count

    def idx(x: int, y: int, z: int) -> int:
        return (x * b + y) * c + z

    for x in range(a):
        for y in range(b):
            for z in range(c):
                u = idx(x, y, z)
                if x + 1 < a:
                    v = idx(x + 1, y, z)
                    edges.append((u, v))
                    degrees[u] += 1
                    degrees[v] += 1
                if y + 1 < b:
                    v = idx(x, y + 1, z)
                    edges.append((u, v))
                    degrees[u] += 1
                    degrees[v] += 1
                if z + 1 < c:
                    v = idx(x, y, z + 1)
                    edges.append((u, v))
                    degrees[u] += 1
                    degrees[v] += 1
    return v_count, edges, degrees


def kummer_trace_box_Q(a: int, b: int, c: int, y_val: float, q_phases: int | None = None) -> np.ndarray:
    """
    Evaluate Q_{abc}(t, y_val) as a polynomial in t using the paper's Kummer trace (Eq. 3.14 / F.2):
        Q_G(t, y) = q^{-V} sum_{j in {0..q-1}^V} prod_v (1 + t y^3 zeta^{-d_v j_v})
                    * prod_{e={u,v}} (1 + zeta^{j_u} + zeta^{j_v} + y^{-1} zeta^{j_u + j_v})
    Minimum valid uniform phase order is q = 1 + max_v d_v (up to 7 in 3D).
    """
    v_count, edges, degrees = build_box_graph(a, b, c)
    max_deg = max(degrees) if degrees else 0
    q = q_phases if q_phases is not None else (max_deg + 1)
    if q <= max_deg:
        raise ValueError(f"Kummer phase order q={q} must exceed max degree {max_deg}")

    zeta = np.exp(2j * np.pi / q)
    zeta_pows = np.array([zeta ** k for k in range(2 * q)], dtype=np.complex128)
    inv_y = 1.0 / y_val
    y3 = y_val ** 3

    accum_poly = np.zeros(v_count + 1, dtype=np.complex128)

    for j_tuple in itertools.product(range(q), repeat=v_count):
        edge_prod = 1.0 + 0.0j
        for u, v in edges:
            ju = j_tuple[u]
            jv = j_tuple[v]
            edge_prod *= (1.0 + zeta_pows[ju] + zeta_pows[jv] + inv_y * zeta_pows[ju + jv])

        # Multiply vertex linear factors in t: prod_v (1 + t * y^3 * zeta^{-d_v * j_v})
        v_poly = np.zeros(v_count + 1, dtype=np.complex128)
        v_poly[0] = edge_prod
        cur_deg = 0
        for v in range(v_count):
            neg_exp = (-degrees[v] * j_tuple[v]) % q
            alpha = y3 * zeta_pows[neg_exp]
            # v_poly <- v_poly * (1 + alpha * t)
            v_poly[1 : cur_deg + 2] += alpha * v_poly[0 : cur_deg + 1]
            cur_deg += 1

        accum_poly += v_poly

    accum_poly /= (q ** v_count)
    return np.real(accum_poly)


def cyclotomic_norm_Hm(q_poly: np.ndarray, m: int) -> float:
    """
    Extract H_m[Q] = [t^m] prod_{j=0}^{m-1} Q(zeta_m^j t) via Theorem 3.2 (Eq. 3.23).
    Demonstrates the O(m^3) complex multiplication overhead vs O(m^2) real Newton recursion.
    """
    zeta_m = np.exp(2j * np.pi / m)
    trunc = np.zeros(m + 1, dtype=np.complex128)
    lim = min(len(q_poly), m + 1)
    trunc[:lim] = q_poly[:lim]

    prod = np.zeros(m + 1, dtype=np.complex128)
    prod[0] = 1.0
    powers = np.arange(m + 1)

    for j in range(m):
        phase_vec = (zeta_m ** (j * powers))
        factor = trunc * phase_vec
        # Multiply prod * factor mod t^{m+1}
        new_prod = np.zeros(m + 1, dtype=np.complex128)
        for s in range(m + 1):
            if prod[s] != 0:
                new_prod[s : m + 1] += prod[s] * factor[0 : m + 1 - s]
        prod = new_prod

    return float(np.real(prod[m]))
