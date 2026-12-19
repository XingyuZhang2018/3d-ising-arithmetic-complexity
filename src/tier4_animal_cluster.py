"""
Tier 4: Single-Exponential exp(O(N)) Connected Lattice-Animal + O_h Symmetry + Fast Subset-Zeta Engine.

Asymptotic Time & Space Complexity Theorem:
  - Unlike the paper's Kummer trace exp(Theta(N^3)) and 3D box transfer matrices exp(Theta(N^2))
    or exp(O(N log N)), directly summing the Möbius cumulants U_m(A) over connected 3D polycubes
    [A] of size k = |A| <= N (Lemma A.2 & Eq. A.11):
        G_m(y) = - sum_{[A] connected, 1 <= |A| <= m} U_m(A)
    achieves TRUE SINGLE-EXPONENTIAL TIME exp(O(N)) and O(2^N * N) working memory:
      * Number of translation classes of 3D polycubes of size k is A_k = O(lambda_3D^k) with
        Klarner's constant lambda_3D ~ 8.346 (provably <= 6e via spanning-tree encoding).
      * Quotienting by the 48-element octahedral symmetry group O_h of Z^3 reduces the number
        of distinct induced-graph evaluations by ~48x with O(k) memory (lex-minimal orbit test).
      * For each O_h-canonical animal A of size k, Fast Subset Zeta Transform (SOS DP) computes
        Q_D(t, y_0) for ALL 2^k subsets D <= A simultaneously in O(k^2 2^k) operations, followed
        by O(N^2 2^k) modular Newton recursion.
      * Total time: O(poly(N) * (2 * lambda_3D)^N / 48) = exp(O(N)).
"""

from __future__ import annotations
import itertools
import math
import numpy as np
from numba import njit, prange
from .tier1_naive_layer_tm import divide_by_one_minus_y_pow
from .tier2_3_helical_sparse_tm import (
    select_31bit_primes,
    _interpolate_poly_mod_p,
    _crt_signed,
)


def _build_oh_transforms():
    """Generate all 48 signed permutation matrices of the cubic octahedral group O_h."""
    perms = list(itertools.permutations((0, 1, 2)))
    signs = list(itertools.product((-1, 1), repeat=3))
    transforms = []
    for p in perms:
        for s in signs:
            transforms.append((p[0], p[1], p[2], s[0], s[1], s[2]))
    return transforms


_OH_TRANSFORMS = _build_oh_transforms()
_NEIGHBORS_3D = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def enumerate_oh_canonical_animals(max_N: int) -> list[tuple[int, int, np.ndarray]]:
    """
    Enumerate all O_h-canonical connected 3D polycubes of size 1 <= k <= max_N
    using Redelmeier's duplicate-free tree search + 48-way O_h canonical orbit filtering.

    Returns list of (k, orbit_multiplicity, adj_masks_int32[k]).
    """
    results: list[tuple[int, int, np.ndarray]] = []
    origin = (0, 0, 0)

    def is_valid_pos(pt: tuple[int, int, int]) -> bool:
        return pt > origin

    def process_animal(pts: list[tuple[int, int, int]]) -> None:
        k = len(pts)
        # Canonical translation representative of pts itself (sorted tuple; min is already (0,0,0))
        canon_self = tuple(sorted(pts))

        # Apply 48 O_h symmetries, translate min to (0,0,0), check if canon_self is lex-minimum
        distinct_images = set()
        for p0, p1, p2, s0, s1, s2 in _OH_TRANSFORMS:
            mapped = [
                (s0 * pt[p0], s1 * pt[p1], s2 * pt[p2])
                for pt in pts
            ]
            min_x, min_y, min_z = min(mapped)
            shifted = tuple(sorted((x - min_x, y - min_y, z - min_z) for x, y, z in mapped))
            if shifted < canon_self:
                return  # Not the canonical representative of its O_h orbit; skip!
            distinct_images.add(shifted)

        orbit_mult = len(distinct_images)
        # Build k-vertex adjacency bitmasks
        pt_to_idx = {pt: idx for idx, pt in enumerate(canon_self)}
        adj = np.zeros(k, dtype=np.int32)
        for idx, (x, y, z) in enumerate(canon_self):
            mask = 0
            for dx, dy, dz in _NEIGHBORS_3D:
                nb_idx = pt_to_idx.get((x + dx, y + dy, z + dz))
                if nb_idx is not None:
                    mask |= (1 << nb_idx)
            adj[idx] = mask

        results.append((k, orbit_mult, adj))

    # Redelmeier's recursive search
    animal: list[tuple[int, int, int]] = [origin]
    initial_untried = [nb for nb in _NEIGHBORS_3D if is_valid_pos(nb)]
    seen: set[tuple[int, int, int]] = {origin} | set(initial_untried)

    def recurse(untried: list[tuple[int, int, int]]) -> None:
        process_animal(animal)
        if len(animal) == max_N:
            return

        # Work on a local copy of untried candidates; excluded items remain in `seen` until return
        added_to_seen_here: list[tuple[int, int, int]] = []
        idx = 0
        while idx < len(untried):
            u = untried[idx]
            idx += 1
            animal.append(u)

            new_untried = untried[idx:]
            newly_discovered: list[tuple[int, int, int]] = []
            ux, uy, uz = u
            for dx, dy, dz in _NEIGHBORS_3D:
                w = (ux + dx, uy + dy, uz + dz)
                if is_valid_pos(w) and w not in seen:
                    seen.add(w)
                    newly_discovered.append(w)
                    new_untried.append(w)

            recurse(new_untried)

            # Undo discovery of neighbors of u, and pop u from animal,
            # while keeping u itself in `seen` for the rest of this sibling loop!
            for w in newly_discovered:
                seen.remove(w)
            animal.pop()

    recurse(initial_untried)
    return results


@njit(cache=True)
def _popcount32(x: int) -> int:
    x = x - ((x >> 1) & 0x55555555)
    x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
    return (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24


@njit(cache=True)
def _ctz32(x: int) -> int:
    c = 0
    while (x & 1) == 0:
        x >>= 1
        c += 1
    return c


@njit(parallel=True, cache=True)
def _eval_animal_group_batch(
    k: int,
    N: int,
    adj_batch: np.ndarray,      # int32[n_animals, k]
    mult_batch: np.ndarray,     # int64[n_animals]
    tasks_p: np.ndarray,        # int64[n_tasks]
    tasks_y: np.ndarray,        # int64[n_tasks]
    G_out_eval: np.ndarray,     # int64[n_tasks, N + 1]
) -> None:
    """
    Evaluate Möbius cumulants U_m(A) (k <= m <= N) for all O_h-canonical animals of size k
    using Fast Subset Zeta Transform (SOS DP) in O(k^2 2^k + N^2 2^k) per animal.
    """
    n_animals = len(mult_batch)
    n_subsets = 1 << k
    n_tasks = len(tasks_p)

    # Precompute subset sizes and parity signs (-1)^{k - |D|}
    sz = np.empty(n_subsets, dtype=np.int32)
    sz[0] = 0
    for s_mask in range(1, n_subsets):
        sz[s_mask] = sz[s_mask >> 1] + (s_mask & 1)

    # Precompute boundary exponent 3|S| - e_A(S) for every animal in the batch (independent of y_0!)
    p_exp = np.empty((n_animals, n_subsets), dtype=np.int32)
    for a_idx in prange(n_animals):
        p_exp[a_idx, 0] = 0
        edges_s = np.empty(n_subsets, dtype=np.int32)
        edges_s[0] = 0
        for s_mask in range(1, n_subsets):
            lsb = s_mask & -s_mask
            v = _ctz32(lsb)
            prev = s_mask ^ lsb
            e_cnt = edges_s[prev] + _popcount32(int(adj_batch[a_idx, v]) & prev)
            edges_s[s_mask] = e_cnt
            p_exp[a_idx, s_mask] = 3 * sz[s_mask] - e_cnt

    # Parallelize over (prime, y_0) tasks so there are zero write races on G_out_eval
    max_p_val = 3 * k
    for t_id in prange(n_tasks):
        p = tasks_p[t_id]
        y0 = tasks_y[t_id] % p
        ypows = np.empty(max_p_val + 1, dtype=np.int64)
        ypows[0] = 1
        for e in range(1, max_p_val + 1):
            ypows[e] = (ypows[e - 1] * y0) % p

        zeta = np.empty((n_subsets, k + 1), dtype=np.int64)
        H_cur = np.empty(N + 1, dtype=np.int64)
        local_G = np.zeros(N + 1, dtype=np.int64)

        for a_idx in range(n_animals):
            zeta[:, :] = 0
            for s_mask in range(n_subsets):
                zeta[s_mask, sz[s_mask]] = ypows[p_exp[a_idx, s_mask]]

            # Fast Subset Zeta Transform (SOS DP): O(k^2 * 2^k)
            for bit in range(k):
                bmask = 1 << bit
                step = bmask << 1
                for base in range(0, n_subsets, step):
                    for low in range(bmask):
                        d0 = base | low
                        d1 = d0 | bmask
                        for deg_s in range(k + 1):
                            val = zeta[d1, deg_s] + zeta[d0, deg_s]
                            if val >= p:
                                val -= p
                            zeta[d1, deg_s] = val

            # Möbius sum over nonempty subsets D <= A: U_m(A) = sum_D (-1)^{k - |D|} H_m[Q_D]
            u_accum = np.zeros(N + 1, dtype=np.int64)
            for d_mask in range(1, n_subsets):
                d_sz = sz[d_mask]
                # Newton recursion H_m = m Q_m - sum_{j=1}^{min(m-1, d_sz)} Q_j H_{m-j}
                for m in range(1, N + 1):
                    acc = (np.int64(m) * zeta[d_mask, m]) % p if m <= d_sz else np.int64(0)
                    j_lim = m - 1 if (m - 1) < d_sz else d_sz
                    for j in range(1, j_lim + 1):
                        acc = (acc - (zeta[d_mask, j] * H_cur[m - j]) % p) % p
                    if acc < 0:
                        acc += p
                    H_cur[m] = acc

                if ((k - d_sz) & 1) == 0:
                    for m in range(k, N + 1):
                        val = u_accum[m] + H_cur[m]
                        if val >= p:
                            val -= p
                        u_accum[m] = val
                else:
                    for m in range(k, N + 1):
                        val = u_accum[m] - H_cur[m]
                        if val < 0:
                            val += p
                        u_accum[m] = val

            # G_m = - sum_{[A]} U_m(A)
            neg_mult = (-mult_batch[a_idx]) % p
            if neg_mult < 0:
                neg_mult += p
            for m in range(k, N + 1):
                local_G[m] = (local_G[m] + neg_mult * u_accum[m]) % p

        for m in range(k, N + 1):
            G_out_eval[t_id, m] = (G_out_eval[t_id, m] + local_G[m]) % p


def compute_pal_3d_animals(N: int) -> tuple[dict[int, list[int]], dict[int, list[int]], dict[int, int]]:
    """
    Compute exact G_1..G_N and Pal_1..Pal_N in Z[y] via Tier 4 single-exponential exp(O(N))
    O_h-canonical connected lattice-animal engine.

    Also returns animal_stats = {k: num_oh_orbits} for complexity analysis.
    """
    if N < 1:
        return {}, {}, {}

    animals = enumerate_oh_canonical_animals(N)
    by_size: dict[int, list[tuple[int, np.ndarray]]] = {k: [] for k in range(1, N + 1)}
    for k, mult, adj in animals:
        by_size[k].append((mult, adj))

    animal_stats = {k: len(by_size[k]) for k in range(1, N + 1)}

    primes = select_31bit_primes(N)
    n_y_pts = 3 * N
    y_nodes = list(range(1, n_y_pts + 1))

    tasks_p = np.array([p for p in primes for _ in y_nodes], dtype=np.int64)
    tasks_y = np.array([y0 for _ in primes for y0 in y_nodes], dtype=np.int64)
    G_eval = np.zeros((len(tasks_p), N + 1), dtype=np.int64)

    for k in range(1, N + 1):
        grp = by_size[k]
        if not grp:
            continue
        mult_arr = np.array([m for m, _ in grp], dtype=np.int64)
        adj_arr = np.stack([a for _, a in grp], axis=0).astype(np.int32)
        _eval_animal_group_batch(k, N, adj_arr, mult_arr, tasks_p, tasks_y, G_eval)

    G_out: dict[int, list[int]] = {}
    for m in range(1, N + 1):
        deg_m = 3 * m
        xs_m = [0] + y_nodes[:deg_m]
        mod_polys = []
        for p_idx, p in enumerate(primes):
            base = p_idx * n_y_pts
            ys_m = [0] + [int(G_eval[base + j, m]) for j in range(deg_m)]
            mod_polys.append(_interpolate_poly_mod_p(xs_m, ys_m, p))
        G_out[m] = [
            _crt_signed([mod_polys[p_idx][idx_k] for p_idx in range(len(primes))], primes)
            for idx_k in range(deg_m + 1)
        ]

    Pal_out: dict[int, list[int]] = {}
    for n in range(1, N + 1):
        Cn: dict[int, int] = {0: math.comb(2 * n, n) // 2}
        for m in range(1, n + 1):
            cb = math.comb(2 * n, n + m)
            for idx_k, val in enumerate(G_out[m]):
                if val:
                    Cn[idx_k] = Cn.get(idx_k, 0) + cb * val
        Pal_out[n] = divide_by_one_minus_y_pow(Cn, n, 2 * n)

    return G_out, Pal_out, animal_stats
