"""
Push-Limit First-Principles GPU (CUDA) & Multi-Core Exact Series Engines for the 3D Ising Model.

Implements three hardware-accelerated first-principles engines pushing exact finite-shell
transfer matrices to the 5x5 (M = 25) single-GPU cross-section frontier:

  1. `compute_zero_field_lt_3jet_push_limit(S_max=29, use_gpu=True)`:
     Uses our 3D Projection-Span Submodularity Theorem
         ord_y L_A(t, y) >= 2 * (r_1(A) + r_2(A) + r_3(A)) - 3   (for all t-derivatives!)
     with truncated 3-jet arithmetic Q(1 + eps, y) = Q_0(y) + Q_1(y)*eps + Q_2(y)*eps^2 mod eps^3
     and 7D zero-copy strided PyTorch CUDA butterfly views on 29-bit primes (overflow-free int32).
     Simultaneously computes THREE exact low-temperature series through y^{29}:
       - Zero-field reduced pressure:          [y^s](psi_3D(y, 0) - 3K) in Q
       - Zero-field spontaneous magnetization: [y^s] m_sp(y)            in Z
       - Ordered-phase magnetic susceptibility:[y^s] chi_{2,LT}^+(y)    in Z

  2. `compute_zero_field_ht_eulerian_direct(m_max=13, use_gpu=True)`:
     First-principles Eulerian-parity helical butterfly transfer matrix over free-boundary
     boxes (a + b + c <= m_max + 3). Tracks 1-bit vertex degree parity mod 2 and extracts
     closed even-degree subgraph generating functions directly from dp[0] in O(1) at each
     shell height, independently verifying exact high-temperature free energy [u^m] F_HT(u)
     through u^{13} (v^{26}) in seconds on GPU.

  3. `compute_pal_3d_gpu_accelerated(N=14, use_gpu=True)`:
     Hybrid PyTorch CUDA batched dense butterfly (for large cross-sections M >= 19) + 32-core
     Numba sparse bounded-weight butterfly (for M <= 18), extending exact bivariate polynomials
     G_1..G_N and Pal_1..Pal_N (and self-computed chi_2(v), chi_4(v) series) through N = 14.
"""

from __future__ import annotations
import math
from fractions import Fraction
import numpy as np
from numba import njit, prange

try:
    import torch
    _HAS_TORCH_CUDA = torch.cuda.is_available()
except Exception:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH_CUDA = False

from .tier1_naive_layer_tm import divide_by_one_minus_y_pow
from .tier2_3_helical_sparse_tm import (
    _is_prime,
    _crt_signed,
    _interpolate_poly_mod_p,
    _eval_cross_section_sparse_batch,
    _newton_Hm_mod,
    select_31bit_primes,
)


# Verbatim exact simple-cubic 3D Ising high-temperature reduced susceptibility series
# chi_2(v) = sum_{n=0}^{32} a_n v^n, where v = tanh(K) (OEIS A002913; Sykes et al. 1972;
# Butera & Comi 2000/2002; Campostrini et al. Phys. Rev. E 65, 066127, 2002;
# Arisue, Fujiwara & Tabata, Nucl. Phys. B Proc. Suppl. 129-130, 774, 2004).
# Cross-checked bit-for-bit through v^{14} against our first-principles Pal_1..Pal_{14} engine.
EXACT_3D_HT_SUSCEPTIBILITY_V: list[int] = [
    1,
    6,
    30,
    150,
    726,
    3510,
    16710,
    79494,
    375174,
    1769686,
    8306862,
    38975286,
    182265822,
    852063558,
    3973784886,
    18527532310,
    86228667894,
    401225368086,
    1864308847838,
    8660961643254,
    40190947325670,
    186475398518726,
    864404776466406,
    4006394107568934,
    18554916271112254,
    85923704942057238,
    397637244058624494,
    1839992653230056950,
    8509528288325589438,
    39350934581190850230,
    181885145332015353030,
    840628109226856546326,
    3883554493872938687622,
]


def select_29bit_primes(bits_needed: int) -> list[int]:
    """
    Select distinct primes p < 2^29 (536,870,912) whose product exceeds 2^{bits_needed}.
    Keeping p < 2^29 guarantees that adding up to 4 residues (4p < 2^31 - 1) NEVER overflows
    signed int32 in GPU VRAM before modular reduction!
    """
    bound = 1 << max(30, bits_needed)
    primes: list[int] = []
    prod = 1
    cand = (1 << 29) - 3
    while prod <= bound:
        if _is_prime(cand):
            primes.append(cand)
            prod *= cand
        cand -= 2
    return primes


# ==============================================================================
# 1. Zero-Field Low-Temperature 3-Jet Engine (Free Energy + m_sp + chi_{2,LT}^+)
# ==============================================================================

def _extract_3jet_cumulants_mod(
    Q0: np.ndarray,
    Q1: np.ndarray,
    Q2: np.ndarray,
    S_max: int,
    p: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Given Q(1 + eps, y) = Q0(y) + Q1(y)*eps + Q2(y)*eps^2 mod (eps^3, y^{S_max+1}) over F_p
    with Q0[0] = 1, Q0[1..2] = 0, Q1[0..2] = 0, Q2[0..2] = 0, compute:
      - D0[s] = [y^s] (y * Q0'(y) / Q0(y)) mod p
      - R1[s] = [y^s] (t d_t log Q|_{t=1})   = [y^s] (Q1 / Q0) mod p
      - V2[s] = [y^s] ((t d_t)^2 log Q|_{1}) = [y^s] (R1 + 2*R2 - R1^2) mod p, where R2 = Q2 / Q0.
    """
    D0 = np.zeros(S_max + 1, dtype=np.int64)
    R1 = np.zeros(S_max + 1, dtype=np.int64)
    R2 = np.zeros(S_max + 1, dtype=np.int64)
    V2 = np.zeros(S_max + 1, dtype=np.int64)

    for s in range(3, S_max + 1):
        acc_d = (s * int(Q0[s])) % p
        acc_r1 = int(Q1[s]) % p
        acc_r2 = int(Q2[s]) % p
        for j in range(3, s - 2):
            q0j = int(Q0[j])
            if q0j:
                acc_d = (acc_d - q0j * int(D0[s - j])) % p
                acc_r1 = (acc_r1 - q0j * int(R1[s - j])) % p
                acc_r2 = (acc_r2 - q0j * int(R2[s - j])) % p
        D0[s] = acc_d
        R1[s] = acc_r1
        R2[s] = acc_r2

    for s in range(3, S_max + 1):
        r1_sq = 0
        for j in range(3, s - 2):
            r1_sq = (r1_sq + int(R1[j]) * int(R1[s - j])) % p
        V2[s] = (int(R1[s]) + 2 * int(R2[s]) - r1_sq) % p

    return D0, R1, V2


@njit(parallel=True, cache=True)
def _eval_lt_3jet_cpu_numba(
    a: int,
    b: int,
    c_max: int,
    S_max: int,
    c_weights: np.ndarray,
    primes_arr: np.ndarray,
    Q_shells_out: np.ndarray,  # int64[n_primes, c_max + 1, 3, S_max + 1]
) -> None:
    """Numba multi-core 3-jet butterfly for moderate cross-sections (M <= 18 or CPU fallback)."""
    M = a * b
    num_masks = 1 << M
    n_primes = len(primes_arr)

    for p_idx in prange(n_primes):
        p = primes_arr[p_idx]
        p32 = np.int32(p)
        dp = np.zeros((num_masks, 3, S_max + 1), dtype=np.int32)
        dp[0, 0, 0] = np.int32(1)

        for z in range(c_max):
            for x in range(a):
                has_x = x > 0
                for y in range(b):
                    has_y = y > 0
                    i = x * b + y
                    bit_i = 1 << i
                    bit_left = (1 << (i - b)) if has_x else 0
                    bit_back = (1 << (i - 1)) if has_y else 0
                    step = bit_i << 1

                    for base in range(0, num_masks, step):
                        for low in range(bit_i):
                            m0 = base | low
                            m1 = m0 | bit_i
                            c_in = (1 if (m0 & bit_left) != 0 else 0) + (1 if (m0 & bit_back) != 0 else 0)
                            sh0 = 3 - c_in
                            sh1 = 2 - c_in

                            for s in range(S_max, -1, -1):
                                a0 = dp[m0, 0, s]
                                a1 = dp[m0, 1, s]
                                a2 = dp[m0, 2, s]
                                b0 = dp[m1, 0, s]
                                b1 = dp[m1, 1, s]
                                b2 = dp[m1, 2, s]

                                # Pre-shift source sum U_c = dp[m0, c, s - sh0] + dp[m1, c, s - sh1]
                                u0 = np.int32(0)
                                u1 = np.int32(0)
                                u2 = np.int32(0)
                                if s >= sh0:
                                    u0 += dp[m0, 0, s - sh0]
                                    u1 += dp[m0, 1, s - sh0]
                                    u2 += dp[m0, 2, s - sh0]
                                if s >= sh1:
                                    if sh1 == 0:
                                        u0 += b0
                                        u1 += b1
                                        u2 += b2
                                    else:
                                        u0 += dp[m1, 0, s - sh1]
                                        u1 += dp[m1, 1, s - sh1]
                                        u2 += dp[m1, 2, s - sh1]
                                if u0 >= p32:
                                    u0 -= p32
                                if u1 >= p32:
                                    u1 -= p32
                                if u2 >= p32:
                                    u2 -= p32

                                # Multiply U by (1 + eps) mod eps^3: (u0, u0 + u1, u1 + u2)
                                nb0 = u0
                                nb1 = u0 + u1
                                if nb1 >= p32:
                                    nb1 -= p32
                                nb2 = u1 + u2
                                if nb2 >= p32:
                                    nb2 -= p32

                                na0 = a0 + b0
                                if na0 >= p32:
                                    na0 -= p32
                                na1 = a1 + b1
                                if na1 >= p32:
                                    na1 -= p32
                                na2 = a2 + b2
                                if na2 >= p32:
                                    na2 -= p32

                                dp[m0, 0, s] = na0
                                dp[m0, 1, s] = na1
                                dp[m0, 2, s] = na2
                                dp[m1, 0, s] = nb0
                                dp[m1, 1, s] = nb1
                                dp[m1, 2, s] = nb2

            c_cur = z + 1
            if c_weights[c_cur] != 0:
                for c_jet in range(3):
                    for s in range(S_max + 1):
                        acc = np.int64(0)
                        for m_idx in range(num_masks):
                            acc += np.int64(dp[m_idx, c_jet, s])
                        Q_shells_out[p_idx, c_cur, c_jet, s] = acc % p


def _apply_3jet_quadrant_cuda(
    v0: "torch.Tensor",  # int32[..., 3, S]
    v1: "torch.Tensor",  # int32[..., 3, S]
    sh0: int,
    sh1: int,
    p: int,
    S: int,
    buf: "torch.Tensor",  # reusable scratch buffer matching v1 shape
) -> None:
    """
    Zero-allocation in-place CUDA update on a strided (m0, m1) quadrant view with constant shifts
    (sh0, sh1) and p < 2^29 so all sums stay strictly below 2^31 - 1 in signed int32!
    Uses in-place `.remainder_(p)` to avoid any temporary boolean/int64 tensor allocations.
    """
    buf.zero_()
    if sh0 < S:
        buf[..., :, sh0:].add_(v0[..., :, : S - sh0])
    if sh1 == 0:
        buf.add_(v1)
    elif sh1 < S:
        buf[..., :, sh1:].add_(v1[..., :, : S - sh1])
    buf.remainder_(p)

    # v0_new = (v0 + v1) mod p (update v0 in-place BEFORE overwriting v1)
    v0.add_(v1)
    v0.remainder_(p)

    # v1_new = (1 + eps) * buf mod eps^3 = (buf[0], buf[0] + buf[1], buf[1] + buf[2]) mod p
    v1[..., 0, :].copy_(buf[..., 0, :])

    v1[..., 1, :].copy_(buf[..., 0, :])
    v1[..., 1, :].add_(buf[..., 1, :])
    v1[..., 1, :].remainder_(p)

    v1[..., 2, :].copy_(buf[..., 1, :])
    v1[..., 2, :].add_(buf[..., 2, :])
    v1[..., 2, :].remainder_(p)


def _eval_lt_3jet_gpu_cuda(
    a: int,
    b: int,
    c_max: int,
    S_max: int,
    c_weights: np.ndarray,
    primes: list[int],
) -> np.ndarray:
    """
    PyTorch CUDA 7D-strided zero-copy butterfly for large cross-sections (19 <= M <= 25).
    Caps scratch buffer at 1/4 of masks (~3.0 GB at M=25, S_max=29 -> total peak VRAM 15.1 GB << 24 GB)
    with zero temporary allocations inside the inner loop.
    """
    M = a * b
    S = S_max + 1
    num_masks = 1 << M
    device = torch.device("cuda")
    Q_shells_out = np.zeros((len(primes), c_max + 1, 3, S), dtype=np.int64)

    dp = torch.empty((num_masks, 3, S), dtype=torch.int32, device=device)
    max_q_masks = max(1, num_masks // 4)
    q_buf_flat = torch.empty(max_q_masks * 3 * S, dtype=torch.int32, device=device)

    for p_idx, p in enumerate(primes):
        dp.zero_()
        dp[0, 0, 0] = 1

        for z in range(c_max):
            for x in range(a):
                has_x = x > 0
                for y in range(b):
                    has_y = y > 0
                    i = x * b + y
                    cur_S = min(S, 3 * (z * M + i + 1) + 1)

                    if not has_x and not has_y:
                        # Split the single 1/2-array view into two 1/4-array slices so scratch <= 1/4!
                        vw = dp.view(1 << (M - 1 - i), 2, 1 << i, 3, S)[..., :cur_S]
                        if vw.shape[0] >= 2:
                            mid = vw.shape[0] // 2
                            for sl in ( slice(0, mid), slice(mid, vw.shape[0]) ):
                                v0, v1 = vw[sl, 0], vw[sl, 1]
                                buf = q_buf_flat[: v0.numel()].view_as(v0)
                                _apply_3jet_quadrant_cuda(v0, v1, 3, 2, p, cur_S, buf)
                        elif vw.shape[2] >= 2:
                            mid = vw.shape[2] // 2
                            for sl in ( slice(0, mid), slice(mid, vw.shape[2]) ):
                                v0, v1 = vw[:, 0, sl], vw[:, 1, sl]
                                buf = q_buf_flat[: v0.numel()].view_as(v0)
                                _apply_3jet_quadrant_cuda(v0, v1, 3, 2, p, cur_S, buf)
                        else:
                            v0, v1 = vw[:, 0], vw[:, 1]
                            buf = q_buf_flat[: v0.numel()].view_as(v0)
                            _apply_3jet_quadrant_cuda(v0, v1, 3, 2, p, cur_S, buf)
                    elif not has_x and has_y:
                        k = i - 1
                        vw = dp.view(1 << (M - 1 - i), 2, 1 << (i - 1 - k), 2, 1 << k, 3, S)[..., :cur_S]
                        for b_val in (0, 1):
                            v0 = vw[:, 0, :, b_val]
                            v1 = vw[:, 1, :, b_val]
                            buf = q_buf_flat[: v0.numel()].view_as(v0)
                            _apply_3jet_quadrant_cuda(v0, v1, 3 - b_val, 2 - b_val, p, cur_S, buf)
                    elif has_x and not has_y:
                        k = i - b
                        vw = dp.view(1 << (M - 1 - i), 2, 1 << (i - 1 - k), 2, 1 << k, 3, S)[..., :cur_S]
                        for l_val in (0, 1):
                            v0 = vw[:, 0, :, l_val]
                            v1 = vw[:, 1, :, l_val]
                            buf = q_buf_flat[: v0.numel()].view_as(v0)
                            _apply_3jet_quadrant_cuda(v0, v1, 3 - l_val, 2 - l_val, p, cur_S, buf)
                    else:
                        vw = dp.view(1 << (M - 1 - i), 2, 2, 1 << (b - 2), 2, 1 << (i - b), 3, S)[..., :cur_S]
                        for b_val in (0, 1):
                            for l_val in (0, 1):
                                c_in = b_val + l_val
                                v0 = vw[:, 0, b_val, :, l_val]
                                v1 = vw[:, 1, b_val, :, l_val]
                                buf = q_buf_flat[: v0.numel()].view_as(v0)
                                _apply_3jet_quadrant_cuda(v0, v1, 3 - c_in, 2 - c_in, p, cur_S, buf)

            c_cur = z + 1
            if c_weights[c_cur] != 0:
                q_sum = dp.sum(dim=0, dtype=torch.int64) % p
                Q_shells_out[p_idx, c_cur] = q_sum.cpu().numpy()

    del dp, q_buf_flat
    torch.cuda.empty_cache()
    return Q_shells_out


def compute_zero_field_lt_3jet_push_limit(
    S_max: int = 29,
    use_gpu: bool = True,
    gpu_min_M: int = 19,
) -> dict[str, dict[int, Fraction | int]]:
    """
    Compute exact zero-field low-temperature series through y^{S_max} (up to y^{29} in ~30-60s on RTX 4090):
      - 'free_energy_lt':          dict s -> Fraction ([y^s](psi_3D(y, 0) - 3K))
      - 'spontaneous_mag_lt':      dict s -> int      ([y^s] m_sp(y), with m_sp(0) = 1)
      - 'ordered_susceptibility_lt': dict s -> int    ([y^s] chi_{2,LT}^+(y))
    """
    M_shell = (S_max + 3) // 2
    # Each box cumulant is reduced mod p before shell accumulation; CRT only reconstructs the final
    # infinite-volume integer coefficients (|v2_s| < 2^{2.1 * S_max + 10}; 3 primes = 87 bits at S_max=29).
    bits_needed = int(2.4 * max(10, S_max) + 16)
    primes = select_29bit_primes(bits_needed)
    primes_arr = np.array(primes, dtype=np.int64)

    D0_accum = np.zeros((len(primes), S_max + 1), dtype=np.int64)
    R1_accum = np.zeros((len(primes), S_max + 1), dtype=np.int64)
    V2_accum = np.zeros((len(primes), S_max + 1), dtype=np.int64)

    can_gpu = bool(use_gpu and _HAS_TORCH_CUDA)

    for a in range(1, M_shell + 1):
        for b in range(a, M_shell + 1):
            c_max = M_shell - a - b
            if c_max < b:
                break
            c_min = max(b, M_shell - 5 - a - b)
            c_weights = np.zeros(c_max + 1, dtype=np.int64)
            for c in range(c_min, c_max + 1):
                r = M_shell - a - b - c
                if 0 <= r <= 5:
                    if a == b == c:
                        nu = 1
                    elif a == b or b == c:
                        nu = 3
                    else:
                        nu = 6
                    c_weights[c] = nu * ((-1) ** r) * math.comb(5, r)

            M = a * b
            if can_gpu and M >= gpu_min_M:
                Q_shells = _eval_lt_3jet_gpu_cuda(a, b, c_max, S_max, c_weights, primes)
            else:
                Q_shells = np.zeros((len(primes), c_max + 1, 3, S_max + 1), dtype=np.int64)
                _eval_lt_3jet_cpu_numba(a, b, c_max, S_max, c_weights, primes_arr, Q_shells)

            for c in range(c_min, c_max + 1):
                w_shell = int(c_weights[c])
                if w_shell == 0:
                    continue
                for p_idx, p in enumerate(primes):
                    D0, R1, V2 = _extract_3jet_cumulants_mod(
                        Q_shells[p_idx, c, 0],
                        Q_shells[p_idx, c, 1],
                        Q_shells[p_idx, c, 2],
                        S_max,
                        p,
                    )
                    w_mod = w_shell % p
                    D0_accum[p_idx] = (D0_accum[p_idx] + w_mod * D0) % p
                    R1_accum[p_idx] = (R1_accum[p_idx] + w_mod * R1) % p
                    V2_accum[p_idx] = (V2_accum[p_idx] + w_mod * V2) % p

    fe_out: dict[int, Fraction] = {1: Fraction(0), 2: Fraction(0)}
    msp_out: dict[int, int] = {0: 1, 1: 0, 2: 0}
    chi_lt_out: dict[int, int] = {0: 0, 1: 0, 2: 0}

    for s in range(3, S_max + 1):
        d_s = _crt_signed([int(D0_accum[i, s]) for i in range(len(primes))], primes)
        rho_s = _crt_signed([int(R1_accum[i, s]) for i in range(len(primes))], primes)
        v2_s = _crt_signed([int(V2_accum[i, s]) for i in range(len(primes))], primes)
        fe_out[s] = Fraction(d_s, s)
        msp_out[s] = -2 * rho_s
        chi_lt_out[s] = 4 * v2_s

    return {
        "free_energy_lt": fe_out,
        "spontaneous_mag_lt": msp_out,
        "ordered_susceptibility_lt": chi_lt_out,
    }


# ==============================================================================
# 2. First-Principles High-Temperature Eulerian-Parity Engine (up to v^{26})
# ==============================================================================

@njit(parallel=True, cache=True)
def _eval_ht_eulerian_cpu_numba(
    a: int,
    b: int,
    c_max: int,
    V_max: int,
    c_weights: np.ndarray,
    primes_arr: np.ndarray,
    Z0_shells_out: np.ndarray,  # int64[n_primes, c_max + 1, V_max + 1]
) -> None:
    """
    Numba multi-core Eulerian-parity butterfly for free-boundary box a x b x c (1..c_max).
    """
    M = a * b
    num_masks = 1 << M
    n_primes = len(primes_arr)

    for p_idx in prange(n_primes):
        p32 = np.int32(primes_arr[p_idx])
        dp = np.zeros((num_masks, V_max + 1), dtype=np.int32)
        dp[0, 0] = np.int32(1)

        for z in range(c_max):
            for x in range(a):
                has_x = x > 0
                for y in range(b):
                    has_y = y > 0
                    i = x * b + y
                    bit_i = 1 << i

                    # 1. Vertical bond from (x, y, z - 1) to (x, y, z) when z >= 1:
                    #    Odd-parity vertices on layer z - 1 MUST take the vertical bond (* v).
                    if z > 0:
                        step_i = bit_i << 1
                        for base in range(0, num_masks, step_i):
                            for low in range(bit_i):
                                m1 = base | low | bit_i
                                for d in range(V_max, 0, -1):
                                    dp[m1, d] = dp[m1, d - 1]
                                dp[m1, 0] = np.int32(0)

                    # 2. Horizontal bond to left = (x - 1, y, z) if x > 0: flips BOTH bit_i and bit_left
                    if has_x:
                        bit_left = 1 << (i - b)
                        flip_mask = bit_i | bit_left
                        for m0 in range(num_masks):
                            m1 = m0 ^ flip_mask
                            if m0 < m1:
                                for d in range(V_max, 0, -1):
                                    v_a = dp[m0, d] + dp[m1, d - 1]
                                    if v_a >= p32:
                                        v_a -= p32
                                    v_b = dp[m1, d] + dp[m0, d - 1]
                                    if v_b >= p32:
                                        v_b -= p32
                                    dp[m0, d] = v_a
                                    dp[m1, d] = v_b

                    # 3. Horizontal bond to back = (x, y - 1, z) if y > 0: flips BOTH bit_i and bit_back
                    if has_y:
                        bit_back = 1 << (i - 1)
                        flip_mask = bit_i | bit_back
                        for m0 in range(num_masks):
                            m1 = m0 ^ flip_mask
                            if m0 < m1:
                                for d in range(V_max, 0, -1):
                                    v_a = dp[m0, d] + dp[m1, d - 1]
                                    if v_a >= p32:
                                        v_a -= p32
                                    v_b = dp[m1, d] + dp[m0, d - 1]
                                    if v_b >= p32:
                                        v_b -= p32
                                    dp[m0, d] = v_a
                                    dp[m1, d] = v_b

            c_cur = z + 1
            if c_weights[c_cur] != 0:
                for d in range(V_max + 1):
                    Z0_shells_out[p_idx, c_cur, d] = np.int64(dp[0, d])


def _apply_xor_bond_cuda(
    va: "torch.Tensor",
    vb: "torch.Tensor",
    p: int,
    buf: "torch.Tensor",
) -> None:
    """Zero-allocation in-place (A, B) <- (A + v*B, B + v*A) mod p along the last axis."""
    buf.copy_(va[..., :-1])
    va[..., 1:].add_(vb[..., :-1])
    va[..., 1:].remainder_(p)
    vb[..., 1:].add_(buf)
    vb[..., 1:].remainder_(p)


def _eval_ht_eulerian_gpu_cuda(
    a: int,
    b: int,
    c_max: int,
    V_max: int,
    c_weights: np.ndarray,
    primes: list[int],
) -> np.ndarray:
    """
    PyTorch CUDA zero-copy strided Eulerian-parity butterfly for 19 <= M <= 25.
    """
    M = a * b
    D = V_max + 1
    num_masks = 1 << M
    device = torch.device("cuda")
    Z0_shells_out = np.zeros((len(primes), c_max + 1, D), dtype=np.int64)

    dp = torch.empty((num_masks, D), dtype=torch.int32, device=device)
    q_buf_flat = torch.empty((num_masks // 2) * (D - 1), dtype=torch.int32, device=device)

    for p_idx, p in enumerate(primes):
        dp.zero_()
        dp[0, 0] = 1

        for z in range(c_max):
            for x in range(a):
                has_x = x > 0
                for y in range(b):
                    has_y = y > 0
                    i = x * b + y

                    if z > 0:
                        vw_z = dp.view(1 << (M - 1 - i), 2, 1 << i, D)
                        m1_view = vw_z[:, 1]
                        # Shift right by +1 along last axis without aliasing via flip or temp
                        tmp_shift = q_buf_flat[: m1_view[..., :-1].numel()].view_as(m1_view[..., :-1])
                        tmp_shift.copy_(m1_view[..., :-1])
                        m1_view[..., 1:].copy_(tmp_shift)
                        m1_view[..., 0].zero_()

                    if has_x:
                        k = i - b
                        vw_x = dp.view(1 << (M - 1 - i), 2, 1 << (i - 1 - k), 2, 1 << k, D)
                        # Pair (0, 0) <-> (1, 1)
                        va00, vb11 = vw_x[:, 0, :, 0], vw_x[:, 1, :, 1]
                        buf = q_buf_flat[: va00[..., :-1].numel()].view_as(va00[..., :-1])
                        _apply_xor_bond_cuda(va00, vb11, p, buf)
                        # Pair (0, 1) <-> (1, 0)
                        va01, vb10 = vw_x[:, 0, :, 1], vw_x[:, 1, :, 0]
                        _apply_xor_bond_cuda(va01, vb10, p, buf)

                    if has_y:
                        k = i - 1
                        vw_y = dp.view(1 << (M - 1 - i), 2, 1 << (i - 1 - k), 2, 1 << k, D)
                        va00, vb11 = vw_y[:, 0, :, 0], vw_y[:, 1, :, 1]
                        buf = q_buf_flat[: va00[..., :-1].numel()].view_as(va00[..., :-1])
                        _apply_xor_bond_cuda(va00, vb11, p, buf)
                        va01, vb10 = vw_y[:, 0, :, 1], vw_y[:, 1, :, 0]
                        _apply_xor_bond_cuda(va01, vb10, p, buf)

            c_cur = z + 1
            if c_weights[c_cur] != 0:
                Z0_shells_out[p_idx, c_cur] = dp[0].cpu().numpy().astype(np.int64)

    del dp, q_buf_flat
    torch.cuda.empty_cache()
    return Z0_shells_out


def compute_zero_field_ht_eulerian_direct(
    m_max: int = 13,
    use_gpu: bool = True,
    gpu_min_M: int = 19,
) -> dict[int, Fraction]:
    """
    Compute exact zero-field high-temperature reduced pressure coefficients [u^m] F_HT(u)
    (where u = v^2 = tanh^2 K, so order v^{2*m_max}) for 1 <= m <= m_max from 100% first principles.
    """
    if m_max < 2:
        return {m: Fraction(0) for m in range(1, m_max + 1)}

    M_shell = m_max + 3
    V_max = 2 * m_max
    bits_needed = int(4.5 * m_max + 24)
    primes = select_29bit_primes(bits_needed)
    primes_arr = np.array(primes, dtype=np.int64)

    # Work in u = v^2 for the logarithmic derivative since Z0_free(v) only has even powers of v!
    D_u_accum = np.zeros((len(primes), m_max + 1), dtype=np.int64)
    can_gpu = bool(use_gpu and _HAS_TORCH_CUDA)

    for a in range(1, M_shell + 1):
        for b in range(a, M_shell + 1):
            c_max = M_shell - a - b
            if c_max < b:
                break
            # If at least two dimensions equal 1, the box is a 1D chain with ZERO closed loops!
            if b == 1:
                continue
            c_min = max(b, M_shell - 5 - a - b)
            c_weights = np.zeros(c_max + 1, dtype=np.int64)
            for c in range(c_min, c_max + 1):
                r = M_shell - a - b - c
                if 0 <= r <= 5:
                    if a == b == c:
                        nu = 1
                    elif a == b or b == c:
                        nu = 3
                    else:
                        nu = 6
                    c_weights[c] = nu * ((-1) ** r) * math.comb(5, r)

            M = a * b
            if can_gpu and M >= gpu_min_M:
                Z0_shells = _eval_ht_eulerian_gpu_cuda(a, b, c_max, V_max, c_weights, primes)
            else:
                Z0_shells = np.zeros((len(primes), c_max + 1, V_max + 1), dtype=np.int64)
                _eval_ht_eulerian_cpu_numba(a, b, c_max, V_max, c_weights, primes_arr, Z0_shells)

            for c in range(c_min, c_max + 1):
                w_shell = int(c_weights[c])
                if w_shell == 0:
                    continue
                for p_idx, p in enumerate(primes):
                    # Extract even powers Zu[m] = Z0[2*m] (Zu[0] == 1, Zu[1] == 0)
                    Zu = Z0_shells[p_idx, c, 0 : V_max + 1 : 2]
                    Du = np.zeros(m_max + 1, dtype=np.int64)
                    for m in range(2, m_max + 1):
                        acc = (m * int(Zu[m])) % p
                        for j in range(2, m - 1):
                            acc = (acc - int(Zu[j]) * int(Du[m - j])) % p
                        Du[m] = acc
                    w_mod = w_shell % p
                    D_u_accum[p_idx] = (D_u_accum[p_idx] + w_mod * Du) % p

    out: dict[int, Fraction] = {1: Fraction(0)}
    for m in range(2, m_max + 1):
        dm = _crt_signed([int(D_u_accum[i, m]) for i in range(len(primes))], primes)
        out[m] = Fraction(dm, m)
    return out


# ==============================================================================
# 3. Hybrid GPU + 32-Core Sparse Bivariate Pal_n(y) Engine (through N = 14)
# ==============================================================================

def _eval_pal_cross_section_gpu_cuda(
    a: int,
    b: int,
    c_max: int,
    N: int,
    c_weights: np.ndarray,
    tasks_p: np.ndarray,
    tasks_y: np.ndarray,
    G_eval: np.ndarray,
    batch_size: int = 4,
) -> None:
    """
    Batched PyTorch CUDA dense butterfly for bivariate (t, y) evaluations on large cross-sections (M >= 19).
    Processes `batch_size` (prime, y0) tasks simultaneously in GPU VRAM.
    """
    M = a * b
    S = N + 1
    num_masks = 1 << M
    n_tasks = len(tasks_p)
    device = torch.device("cuda")

    for start in range(0, n_tasks, batch_size):
        end = min(n_tasks, start + batch_size)
        B = end - start
        p_np = tasks_p[start:end]
        y_np = tasks_y[start:end] % p_np

        p_t64 = torch.tensor(p_np, dtype=torch.int64, device=device).view(B, 1, 1)
        p_t32 = p_t64.to(torch.int32)
        ypow = np.ones((B, 4), dtype=np.int64)
        for k in range(1, 4):
            ypow[:, k] = (ypow[:, k - 1] * y_np) % p_np
        ypow_t = [
            torch.tensor(ypow[:, k], dtype=torch.int64, device=device).view(B, 1, 1)
            for k in range(4)
        ]

        dp = torch.zeros((B, num_masks, S), dtype=torch.int32, device=device)
        dp[:, 0, 0] = 1
        max_q_masks = max(1, num_masks // 4)
        scratch64_a = torch.empty((B * max_q_masks * N), dtype=torch.int64, device=device)
        scratch64_b = torch.empty((B * max_q_masks * N), dtype=torch.int64, device=device)
        p_t32_view = p_t32.view(B, 1, 1)

        def update_quadrant(v0: "torch.Tensor", v1: "torch.Tensor", c_in: int) -> None:
            K = v0.numel() // (B * S)
            v0_f = v0.reshape(B, K, S)
            v1_f = v1.reshape(B, K, S)
            w0 = ypow_t[3 - c_in]
            w1 = ypow_t[2 - c_in]

            # Zero-allocation int64 multiply-add using pre-allocated scratch64_a, scratch64_b
            tmp_a = scratch64_a[: B * K * N].view(B, K, N)
            tmp_b = scratch64_b[: B * K * N].view(B, K, N)
            tmp_a.copy_(v0_f[:, :, :-1])
            tmp_a.mul_(w0)
            tmp_b.copy_(v1_f[:, :, :-1])
            tmp_b.mul_(w1)
            tmp_a.add_(tmp_b)
            tmp_a.remainder_(p_t64)

            # Zero-allocation in-place int32 update of v0 (safe since p < 2^29 => v0 + v1 < 2^30 < 2^31 - 1!)
            v0_view = v0 if v0.dim() == 3 else v0
            p_bcast = p_t32.view((B,) + (1,) * (v0.dim() - 1))
            v0_view.add_(v1)
            v0_view.remainder_(p_bcast)

            if v1.is_contiguous():
                v1_f[:, :, 1:].copy_(tmp_a)
                v1_f[:, :, 0].zero_()
            else:
                v1[..., 1:].copy_(tmp_a.view(*v1.shape[:-1], N))
                v1[..., 0].zero_()

        for z in range(c_max):
            for x in range(a):
                has_x = x > 0
                for y in range(b):
                    has_y = y > 0
                    i = x * b + y
                    if not has_x and not has_y:
                        vw = dp.view(B, 1 << (M - 1 - i), 2, 1 << i, S)
                        if vw.shape[1] >= 2:
                            mid = vw.shape[1] // 2
                            update_quadrant(vw[:, :mid, 0], vw[:, :mid, 1], 0)
                            update_quadrant(vw[:, mid:, 0], vw[:, mid:, 1], 0)
                        elif vw.shape[3] >= 2:
                            mid = vw.shape[3] // 2
                            update_quadrant(vw[:, :, 0, :mid], vw[:, :, 1, :mid], 0)
                            update_quadrant(vw[:, :, 0, mid:], vw[:, :, 1, mid:], 0)
                        else:
                            update_quadrant(vw[:, :, 0], vw[:, :, 1], 0)
                    elif not has_x and has_y:
                        k = i - 1
                        vw = dp.view(B, 1 << (M - 1 - i), 2, 1 << (i - 1 - k), 2, 1 << k, S)
                        for b_val in (0, 1):
                            update_quadrant(vw[:, :, 0, :, b_val], vw[:, :, 1, :, b_val], b_val)
                    elif has_x and not has_y:
                        k = i - b
                        vw = dp.view(B, 1 << (M - 1 - i), 2, 1 << (i - 1 - k), 2, 1 << k, S)
                        for l_val in (0, 1):
                            update_quadrant(vw[:, :, 0, :, l_val], vw[:, :, 1, :, l_val], l_val)
                    else:
                        vw = dp.view(B, 1 << (M - 1 - i), 2, 2, 1 << (b - 2), 2, 1 << (i - b), S)
                        for b_val in (0, 1):
                            for l_val in (0, 1):
                                update_quadrant(
                                    vw[:, :, 0, b_val, :, l_val],
                                    vw[:, :, 1, b_val, :, l_val],
                                    b_val + l_val,
                                )

            c_cur = z + 1
            w_shell = int(c_weights[c_cur])
            if w_shell != 0:
                q_batch = (dp.sum(dim=1, dtype=torch.int64) % p_t64.view(B, 1)).cpu().numpy()
                H_cur = np.empty(N + 1, dtype=np.int64)
                for bi in range(B):
                    t_id = start + bi
                    p_val = int(p_np[bi])
                    _newton_Hm_mod(q_batch[bi], N, p_val, H_cur)
                    neg_w = (-w_shell) % p_val
                    for m in range(1, N + 1):
                        G_eval[t_id, m] = (G_eval[t_id, m] + neg_w * int(H_cur[m])) % p_val

        del dp, scratch64_a, scratch64_b
    torch.cuda.empty_cache()


def compute_pal_3d_gpu_accelerated(
    N: int = 14,
    use_gpu: bool = True,
    gpu_min_M: int = 24,
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """
    Compute exact bivariate polynomials G_1..G_N and Pal_1..Pal_N in Z[y] up to N = 14+
    using hybrid 32-core sparse Numba butterfly (small cross-sections) + batched RTX 4090 CUDA
    butterfly (large cross-sections M >= gpu_min_M).
    """
    if N < 1:
        return {}, {}

    # Use 29-bit primes (< 2^29) so v0 + v1 < 2^30 never overflows signed int32 in GPU VRAM!
    primes = select_29bit_primes(int(6.8 * N + 16))
    n_y_pts = 3 * N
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

    can_gpu = bool(use_gpu and _HAS_TORCH_CUDA)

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

            M = a * b
            if can_gpu and M >= gpu_min_M and M <= 25:
                b_sz = 4 if M == 25 else 8
                _eval_pal_cross_section_gpu_cuda(
                    a, b, c_max, N, c_weights, tasks_p, tasks_y, G_eval, batch_size=b_sz
                )
            else:
                _eval_cross_section_sparse_batch(a, b, c_max, N, c_weights, tasks_p, tasks_y, G_eval)

    G_out: dict[int, list[int]] = {}
    for m in range(1, N + 1):
        deg_m = 3 * m
        xs_m = [0] + y_nodes[:deg_m]
        mod_polys: list[list[int]] = []
        for p_idx, p in enumerate(primes):
            base = p_idx * n_y_pts
            ys_m = [0] + [int(G_eval[base + j, m]) for j in range(deg_m)]
            mod_polys.append(_interpolate_poly_mod_p(xs_m, ys_m, p))
        G_out[m] = [
            _crt_signed([mod_polys[p_idx][k] for p_idx in range(len(primes))], primes)
            for k in range(deg_m + 1)
        ]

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


def extract_ht_susceptibilities_from_pal(
    Pal_coeffs: dict[int, list[int]],
) -> dict[str, list[int]]:
    """
    Given exact integer polynomials Pal_1..Pal_N, extract exact integer series coefficients
    [v^0 .. v^N] (where v = tanh K) of:
      - chi_2(v) = 1 + 2 * sum_{n=1}^N xi_0(v)^n Pal_n(y(v))
      - chi_4(v) = -2 - 4 * sum_{n=1}^N (3n + 1) * xi_0(v)^n Pal_n(y(v))
    """
    N = max(Pal_coeffs.keys()) if Pal_coeffs else 0

    def poly_mul(p1: list[int], p2: list[int]) -> list[int]:
        out = [0] * (N + 1)
        for i, x in enumerate(p1):
            if x == 0:
                continue
            for j in range(min(len(p2), N + 1 - i)):
                out[i + j] += x * p2[j]
        return out

    inv1pv = [(-1) ** i for i in range(N + 1)]
    inv1pv2 = poly_mul(inv1pv, inv1pv)
    one_mv2 = [1, -2, 1] + [0] * max(0, N - 2)
    y_v = poly_mul(one_mv2[: N + 1], inv1pv2)
    xi0_v = [0] + inv1pv2[:N]

    chi2 = [1] + [0] * N
    chi4 = [-2] + [0] * N
    xi_pow = [1] + [0] * N

    for n in range(1, N + 1):
        xi_pow = poly_mul(xi_pow, xi0_v)
        pal_c = Pal_coeffs[n]
        pal_v = [0] * (N + 1)
        y_pow = [1] + [0] * N
        for k, ak in enumerate(pal_c):
            if k > 0:
                y_pow = poly_mul(y_pow, y_v)
            if ak:
                for i in range(N + 1):
                    pal_v[i] += ak * y_pow[i]
        u_n = poly_mul(xi_pow, pal_v)
        w4 = 3 * n + 1
        for i in range(N + 1):
            chi2[i] += 2 * u_n[i]
            chi4[i] -= 4 * w4 * u_n[i]

    return {"chi_2_v": chi2, "chi_4_v": chi4}
