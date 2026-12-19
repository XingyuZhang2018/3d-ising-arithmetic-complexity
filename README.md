# Algorithmic Complexity Reduction & Moment Acceleration for the 3D Ising Folded High-Field Series

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

**English** | **[简体中文 (Chinese Documentation)](README_zh.md)**

---

## Overview

This repository provides a rigorous mathematical and algorithmic analysis—together with high-performance Numba-compiled implementations and exact polynomial datasets—for the **folded high-field series representation** of the three-dimensional simple-cubic ferromagnetic Ising model, recently revisited under the framework of *"the arithmetic construction"* (J. Li, Y. Li, Y. Qi, and H.-Y. Sun, Dec 2026; building on the Lee–Yang circle theorem [1952] and the Diophantine moment polynomials of Bessis, Drouffe, and Moussa [1976, 1983]).

In terms of $K = J/(k_B T) > 0$, $h = H/(k_B T) \in \mathbb{R}$, $y = e^{-4K} \in (0, 1]$, and the spin-reversal-invariant variable $\xi = \frac{1 - y}{4 \cosh^2 h}$, the dimensionless pressure $\psi_{\mathrm{3D}}(y, h) = \lim_{L\to\infty} L^{-3} \log Z_{L^3}(K, h)$ admits the globally convergent series

$$\psi_{\mathrm{3D}}(y, h) = \log(2 \cosh h) + 3K - \sum_{n=1}^{\infty} \frac{\mathrm{Pal}_n(y)}{n} \left(\frac{1 - y}{4 \cosh^2 h}\right)^n, \qquad \mathrm{Pal}_n(y) = \sum_{k=0}^{2n} a_{n,k} y^k \in \mathbb{Z}[y].$$

### Structural Assessment: What the Series Solves vs. Why Two Computational Bottlenecks Remain

1. **Global convergence vs. non-integrability**: Mapping the Lee–Yang zeros $r_j = e^{i\theta_j}$ to $\lambda_j = \cos^2(\theta_j/2) \in [0, 1)$ identifies $m_n(y) = 2\left(\frac{1-y}{4}\right)^n \mathrm{Pal}_n(y) = \int_0^1 \lambda^n \, d\nu_y(\lambda)$ as moments of a probability measure satisfying $0 \le m_n(y) \le (n+1)^{-1/2}$, ensuring uniform convergence down to $h = 0$ across all temperatures $T > 0$. However, this construction relies only on ferromagnetic Lee–Yang stability and spin-reversal symmetry (applying identically in $d = 2, 3, 4, \dots$ dimensions without resolving 3D non-integrability). Moreover, cubic spin droplets of volume $\ell^3$ and surface $6\ell^2$ render $\psi_{\mathrm{3D}}(y, h)$ **differentially transcendental** in $h$, ruling out closed-form finite-angle Onsager-type integrals.
2. **Exact Bethe-tree + 3D loop decomposition**: From the Mayer–Bethe density functional equation for $T \ge T_c$ ($\rho_+ = 1/2$), the 6-regular Bethe tree contribution integrates in closed form, isolating all 3D lattice topology into the differentially transcendental 2-connected loop functional $\widehat{\mathcal{I}}_y(r)$:

$$\psi_{\mathrm{3D}}(y, 0) = \underbrace{\log 2 + 3 \log\cosh K}_{\text{Exact Bethe tree } T_6} + \underbrace{\int_0^{1/2} \widehat{\mathcal{I}}_y(r)\,dr}_{\text{Pure 3D lattice loops}}, \qquad \frac{4}{\chi_2(y)} = 12\sqrt{y} - 8 - \widehat{\mathcal{I}}_y'\!\left(\frac{1}{2}\right).$$

3. **Two severe computational bottlenecks in the unaccelerated arithmetic construction**:
   - **Bottleneck I (Coefficient generation)**: Evaluating $\mathrm{Pal}_n(y)$ via the main-text $C_7^V$ Kummer trace on a periodic torus of side $L = 2n + 1$ ($V = (2n+1)^3$) requires summing **$7^{(2n+1)^3}$ terms** ($\approx 6.5 \times 10^{22}$ terms already at $n = 1$, and $\approx 10^{13204}$ terms at $n = 12$). Naive layer-by-layer transfer matrices on finite shells still scale as $\tilde{O}(4^{N^2/9}) = \exp(\Theta(N^2))$.
   - **Bottleneck II (Zero-field $O(N^{-1/2})$ truncation tail)**: In the ordered phase ($T < T_c, h = 0$), the partial sum error decays optimally as $\psi^{[N]}(y, 0) - \psi_{\mathrm{3D}}(y, 0) \sim \frac{m_{\mathrm{sp}}(y)}{\sqrt{\pi N}}$. Reaching rigorous error $\varepsilon$ requires $N = \Theta(\varepsilon^{-2})$ terms, resulting in $\exp(\Theta(\varepsilon^{-6}))$ end-to-end complexity via the Kummer trace (or $\exp(\Theta(\varepsilon^{-4}))$ via naive transfer matrices)—asymptotically slower than direct finite-box evaluation on $L = \Theta(\varepsilon^{-1})$.

This project attacks **both** bottlenecks simultaneously, achieving asymptotic reductions in coefficient generation complexity alongside **2 to 9+ orders of magnitude** accuracy improvements at fixed polynomial order $N$.

---

## Summary of End-to-End Complexity Reductions

| Algorithmic Pipeline | Order-$N$ Coefficient Generation Time | Zero-Field ($T < T_c$) Order $N(\varepsilon)$ for Error $\varepsilon$ | End-to-End Complexity $T(\varepsilon)$ |
| :--- | :--- | :--- | :--- |
| **Tier 0 (Main-Text Kummer Trace + Raw Partial Sum)** | $\tilde{O}\!\left(7^{(2N+1)^3}\right) = \exp(\Theta(N^3))$ | $\Theta(\varepsilon^{-2})$ | $\exp(\Theta(\varepsilon^{-6}))$ |
| **Tier 1 (Naive Layer Finite-Shell TM + Raw Partial Sum)** | $\tilde{O}\!\left(4^{N^2/9}\right) = \exp(\Theta(N^2))$ | $\Theta(\varepsilon^{-2})$ | $\exp(\Theta(\varepsilon^{-4}))$ |
| **Tier 2 (Dense Helical Butterfly TM + 31-bit CRT)** | $\tilde{O}\!\left(2^{N^2/9}\right) = \exp\!\left(\frac{\ln 2}{9}N^2\right)$ | — | — |
| **Tier 3 + Beta Acceleration (Practical Fastest, $N \le 18$)** | $\tilde{O}\!\left(\binom{N^2/9}{N}\right) = \exp(O(N \log N))$ | $\Theta(\varepsilon^{-2/(2K+1)})$ *(Disordered: $O(\log\varepsilon^{-1})$)* | $\exp\!\left(\tilde{O}(\varepsilon^{-2/(2K+1)})\right)$ |
| **Tier 4 + Beta Acceleration (Asymptotic Optimal, $N \to \infty$)** | $\tilde{O}\!\left(\frac{(2\lambda_{\mathrm{3D}})^N}{48}\right) = \exp(O(N))$ | $\Theta(\varepsilon^{-2/(2K+1)})$ | $\exp\!\left(O(\varepsilon^{-2/(2K+1)})\right)$ |

---

## Key Algorithmic Innovations

### 1. Exact Polynomial Generation: $\exp(\Theta(N^3)) \to \exp(\Theta(N^2)) \to \exp(O(N \log N)) \to \exp(O(N))$

![Coefficient Generation Complexity and Frontier Compression](results/fig1_generation_complexity.png)

* **In-Place Helical Single-Site $2\times 2$ Butterfly & Single-Pass $c$-Shell Sharing (`src/tier2_3_helical_sparse_tm.py`)**:
  Sweeping one vertex at a time across an $a \times b$ cross-section converts dense $4^{ab}$ layer transitions into zero-allocation in-place $2\times 2$ Walsh–Hadamard-like butterflies with strictly non-negative local $y$-exponents ($3 - c_{\mathrm{in}}$ and $2 - c_{\mathrm{in}}$). A single pass up to $c_{\max} = N + 2 - a - b$ simultaneously emits $Q_{a,b,c}$ for all active finite-difference shells.
* **Multi-Prime 31-bit Modular CRT vs. $27N^2$-bit Kronecker Bignums**:
  Replacing Kronecker substitution $y = 2^{9N}$ (which forces $27N^2$-bit arbitrary-precision arithmetic at every DP step) with lock-free `numba.prange` evaluation at scalar field points $y_0 \in \mathbb{F}_{p_r}$ across $\lceil(N\log_2 108 + 2)/30.9\rceil$ 31-bit primes (only **3 primes** at $N = 12$) using `int32` DP buffers reduces per-thread working memory by $3N\times$ while preserving exact $\mathbb{Z}[y]$ reconstruction via modular Newton interpolation and the Chinese Remainder Theorem (CRT).
* **Sparse Bounded-Hamming-Weight Frontier Pruning — $\exp(O(N \log N))$ (`Tier 3`)**:
  Every occupied bit on the helical frontier is already counted in the accumulated minus-spin budget $s \le N$, enforcing the exact invariant $k = \mathrm{popcount}(\mathrm{mask}) \le s \le N$. Allocating contiguous slices of length $N - k + 1$ only for masks with $k \le N$ (generated directly via Gosper's hack) plus dynamic early-layer spin caps `cur_max_s = min(N, z*M + i + 1)` reduces the worst-case state count from $(N+1)2^{\lfloor N^2/9\rfloor} = \exp(\Theta(N^2))$ to:

$$L_{\mathrm{sparse}}(M, N) = \sum_{k=0}^{\min(M, N)} \binom{M}{k}(N - k + 1) = \exp(N \ln N + O(N)).$$

  At $N = 34$ ($M = 144$), this prunes dead frontier states by **$3.24 \times 10^{11}\times$**. Empirically, Tier 3 runs **158x faster** than Tier 1 at $N = 8$ (`0.0176 s` vs `2.78 s`), **4.3x faster** than Dense Helical Tier 2 at $N = 10$ (`0.30 s` vs `1.29 s`), and computes all exact integer polynomials $\mathrm{Pal}_1(y) \dots \mathrm{Pal}_{12}(y)$ in **`11.08 s`** on a single desktop CPU.
* **True Single-Exponential $\exp(O(N))$ $O_h$-Canonical Lattice-Animal Engine (`src/tier4_animal_cluster.py`, `Tier 4`)**:
  Using Redelmeier's duplicate-free tree search with on-the-fly canonical orbit filtering under the **48-element cubic octahedral group $O_h$** ($O(N)$ stack overhead, compressing $162,913$ fixed 3D polycubes at $k = 8$ into just **$3,811$ $O_h$-orbits — a $42.75\times$ speedup**) combined with **Fast Subset Zeta Transform (SOS DP)** ($O(k^2 2^k)$ per orbit), Tier 4 achieves provable single-exponential $\tilde{O}((2\lambda_{\mathrm{3D}})^N / 48) = \exp(O(N))$ time and $O(N 2^N)$ working memory.

---

### 2. Zero-Field & Nonzero-Field Series Acceleration from Fixed $N$ Moments (`src/series_acceleration.py`)

![Zero-Field Pressure Convergence Acceleration](results/fig2_zero_field_acceleration.png)

The raw series truncates the Taylor expansion of $-\log(1 - w\lambda)$ at $\lambda = 0$, wasting approximation power away from the $\lambda \to 1$ phase-transition edge. Using **only the exact same first $N$ polynomials $\mathrm{Pal}_1 \dots \mathrm{Pal}_N$**, we provide two accelerators:

1. **Certified Markov–Stieltjes / Gauss & Left-Pinned Gauss–Radau Bounds (`gauss_stieltjes_pressure_bounds`)**:
   - Because $f(\lambda) = -\log(1 - w\lambda)$ satisfies $f^{(r)}(\lambda) > 0$ on $[0, 1)$ for all $r \ge 1$, $M$-point Gauss quadrature (odd $N = 2M - 1$) and $k$-point Gauss quadrature on the shifted measure $\lambda\,d\nu_y(\lambda)$ (= $(k+1)$-point Left Gauss–Radau pinned at $\lambda_0 = 0$, utilizing 100% of even moments $m_1 \dots m_{2k}$ for $N = 2k$) yield an **unconditional rigorous mathematical upper bound** on $\psi_{\mathrm{3D}}(y, h)$ at all temperatures and fields. High-precision (100+ digit `Decimal`) Chebyshev tridiagonalization completely eliminates Hankel matrix ill-conditioning.
   - **Disordered Phase ($K = 0.12 < K_c, h = 0, N = 12$)**: Achieves optimal Chebyshev exponential convergence $\exp(-2N\sqrt{1-\Lambda})$, reducing error to **`8.43e-5`** (**97x more accurate** than the raw partial sum `8.16e-3`, and **3,426x tighter** than the $1/\sqrt{12} = 0.289$ bound).
   - **Nonzero Field ($K = 0.25, h = 0.50, N = 10$)**: Paired with right-pinned Gauss–Radau ($\lambda = 1$), produces a certified two-sided bracket **`7,760x` tighter** than the raw truncation bound.

2. **Lee–Yang Edge-Singularity Arcsine-Beta Tail Subtraction (`beta_singularity_accelerated_pressure`)**:
   - Below $T_c$, Lee–Yang zeros accumulate at $\theta = 0$ ($\lambda = 1$) with edge expansion $d\nu_y(\lambda) \sim \sum_{j \ge 0} c_j b_j(\lambda)\,d\lambda$ in the arcsine-Jacobi basis $b_j(\lambda) = \frac{\Gamma(j+1)}{\sqrt{\pi}\Gamma(j+1/2)} \lambda^{-1/2}(1-\lambda)^{j-1/2}$, whose moments and infinite logarithmic sums admit exact closed forms:

$$\mu_{j,n} = \frac{j!}{(n+1)(n+2)\cdots(n+j)} 4^{-n}\binom{2n}{n}, \qquad S_j = \sum_{n=1}^{\infty} \frac{\mu_{j,n}}{n} = 2\ln 2 + \sum_{r=1}^{j}\left(\frac{1}{r} - \frac{2}{2r - 1}\right).$$

   - Matching $(c_0, \dots, c_{K-1})$ on the trailing $K$ moments accelerates zero-field ordered-phase convergence from **$O(N^{-1/2})$ to $O(N^{-(2K+1)/2})$** while extracting spontaneous magnetization $m_{\mathrm{sp}}(y) \approx c_0$ to $O(N^{-K})$.
   - **Ordered Phase Benchmark ($K = 0.80 > K_c, h = 0$, using ONLY $N = 12$ polynomials)**:
     - Raw partial sum $\psi^{[12]}(y, 0)$ error: **`1.59e-1`** *(reaching `2.78e-11` via raw partial sums would require **$N \approx 3.9 \times 10^{20}$ orders**!)*
     - 3-term Arcsine-Beta accelerated error: **`2.78e-11`** (**$5.7 \times 10^{9}\times$ accuracy gain**)
     - Spontaneous magnetization $m_{\mathrm{sp}}(y)$ error: **`4.03e-10`** vs raw Tauberian $\sqrt{\pi N} m_N(y)$ error `1.03e-2` (**$2.5 \times 10^{7}\times$ accuracy gain**).

---

### 3. Exploring the Unknown at Zero Field ($h = 0$): Analytical Structure, Obstructions, & Global Closed-Form Surrogate (`src/zero_field_explorer.py`)

![Zero-Field Analytical Structure and Global Closed-Form Surrogate](results/fig3_zero_field_exploration.png)

While $\psi_{\mathrm{3D}}(y, h)$ is proven differentially transcendental in $h \ne 0$, whether the **isotropic zero-field pressure** $\psi_{\mathrm{3D}}(y, 0)$ admits a hidden closed-form, modular, or D-finite/D-algebraic representation remains open. We provide an experimental mathematics laboratory probing five structural directions:

1. **Direct $t = 1$ Projection-Span Engine (`compute_zero_field_low_temp_direct`) — Exact $y^{25}$ Series in `3.0 s`**:
   - By bounding coordinate-plane projections of any connected 3D spin cluster $A$ spanning an $r_1 \times r_2 \times r_3$ box, we prove $\mathrm{ord}_y L_A(1, y) \ge 2(r_1 + r_2 + r_3) - 3$.
   - Specializing directly to $h = 0$ ($t = 1$) halves the required finite-shell perimeter from $a + b + c \le \lfloor(S_{\max}/3)^{3/2}\rfloor + 2$ ($= 24$ at $S_{\max} = 25$) down to $M_{\mathrm{shell}} = \lfloor(S_{\max} + 3)/2\rfloor$ ($= 14$ at $S_{\max} = 25$), cutting cross-section area $ab$ by $\sim 4\times$ and eliminating the $t$-polynomial axis altogether (with a division-free addition-only inner butterfly). Computes all exact rational coefficients $[y^3 \dots y^{25}](\psi_{\mathrm{3D}} - 3K)$ in **`3.0 s`**.
2. **Gauss–Witt Modular Euler $q$-Product Spectrum (`compute_euler_product_exponents`)**:
   - Proves and verifies through $y^{25}$ that all fractional denominators in $\psi_{\mathrm{3D}}(y, 0) - 3K$ vanish identically under plethystic / Euler factoring:

$$\exp\big(\psi_{\mathrm{3D}}(y, 0) - 3K\big) = \prod_{k=3}^{\infty} (1 - y^k)^{-c_k}, \qquad c_k \in \mathbb{Z}$$

   - Uncovers **strict parity alternation** $\mathrm{sgn}(c_k) = (-1)^{k-1}$ for every $5 \le k \le 25$ ($c_3 = +1, c_5 = +3, c_6 = -4, c_7 = +15, \dots, c_{24} = -2198562644, c_{25} = +7110521070$) with exponential growth $|c_k| \sim C k^{-1} |y_-|^{-k}$ governed by a non-physical negative/complex singularity at $|y_-| \approx 0.296 < y_c = 0.41205$.
3. **Exact Modular D-Finite & Nonlinear D-Algebraic ODE Nullspace Scans (`search_linear_ode_nullspace`, `search_nonlinear_dalgebraic_nullspace`)**:
   - Over $\mathbb{F}_{2^{61}-1}$ with out-of-sample holdout validation, our ODE hunter automatically rediscovers the exact overdetermined 3rd-order Fuchsian ODE of 2D Onsager's zero-field series (`nullity = 1` across 63 equations), while confirming **zero** overdetermined linear or quadratic nonlinear (Riccati/Chazy-type) differential relations in the 25-term 3D low-$T$ and 16-term 3D high-$T$ series (every candidate matrix maintains full column rank).
4. **PSLQ Closed-Form & Rational-Exponent Audit (`audit_closed_form_conjectures`)**:
   - Audits historical closed-form $K_c$ proposals (ruled out at $> 9.5 \times 10^4 \sigma$) and shows that **every rational candidate $\alpha = p/q$ with denominator $q < 200$** (the best being $12/109$) is already excluded at **$> 13.3\sigma$** by the conformal bootstrap bound $\alpha = 0.11008708(35)$—strongly obstructing classical algebraic-period / Picard–Fuchs integral representations.
5. **Global Euler-Conformal + Wegner-Darboux Closed-Form Surrogate (`GlobalZeroFieldSurrogate`)**:
   - Applying the Euler conformal map $\tilde{w} = \frac{2y}{y + y_c} \in (0, 1]$ banishes the unphysical low-$T$ singularity $y_- \approx -0.296$ out to $\tilde{w} \approx -6.4$, converting the wildly diverging alternating $y$-series at $T_c$ into a **strictly positive, monotonically decaying power-law series** ($\propto k^{-(3-\alpha)}$; Panel A).
   - Combining exact $v^0 \dots v^{32}$ high-$T$ matching, exact $y^0 \dots y^{23}$ low-$T$ droplet matching, Wegner confluent singularities $(1 - z)^{2-\alpha} + \kappa (1 - z)^{2-\alpha+\Delta}$, universal amplitude ratio $A_+/A_- = 0.5365$, and exact $C^1$ continuity across $K_c$ yields a single compact closed-form analytical surrogate agreeing with full `[11/11]` & `[7/7]` Padé continuations to **`0.0000%`–`0.47%`** across the entire temperature axis $T^* \in [1.6, 8.0]$ (Panel C).

---

### 4. Precision Ceiling Analysis & Push-Limit Roadmap

If we push exact series generation to the hardware limit of a modern single workstation (e.g., 32-core CPU + 64 GB RAM + 24 GB GPU VRAM with $D_4 / \mathbb{Z}_2^2$ cross-section symmetry and span-deficit pruning), how far can each series go, and what is the **fundamental mathematical precision ceiling** for each physical observable?

#### A. Single-Workstation Reachable Exact Orders

| Target Exact Series | Current Baseline (Runtime) | Hardware-Limit Optimizations (GPU Butterfly + Symmetry + Span Pruning) | Single-Workstation Reachable Order |
| :--- | :--- | :--- | :--- |
| **Bivariate Polynomials $\mathrm{Pal}_n(y)$** (all $h \in \mathbb{R}$) | $N = 12$ (`11.1 s` CPU) | $D_4$ 8-fold square symmetry + CUDA bitwise butterfly $\to$ connected span-deficit pruning | Pure frontier: **$N \approx 16\text{–}18$**; with span-deficit pruning: **$N \approx 24\text{–}30$** |
| **Zero-Field Low-$T$ Series $F_{\mathrm{LT}}(y)$** ($h = 0$) | $y^{25}$ (`3.0 s` CPU, max $ab = 20$) | $y^{29}$ requires max $ab = 25$ ($< 500\text{ MB}$ after $D_4$ quotient); $y^{31}$ requires max $ab = 30$ ($\approx 32\text{ GB}$ after $\mathbb{Z}_2^2$ quotient) | **$y^{29}$ (seconds on GPU) to $y^{31\text{–}35}$ (hours in 64 GB RAM)** |
| **Zero-Field High-$T$ Series $F_{\mathrm{HT}}(v)$** ($h = 0$) | $v^{12}$ local + $v^{32}$ ref | Eulerian cut-parity bound ($a + b + c \le k_{\mathrm{HT}} + 3$) + published exact tables (Arisue & Tabata) | Local self-verification: **$v^{32\text{–}36}$**; combined exact tables: **$v^{46}$** |

#### B. Observable-by-Observable Precision Ceilings & Comparison with MC / Conformal Bootstrap

| Physical Observable / Regime | Precision Ceiling at Push-Limit | Standing vs. Monte Carlo (MC) & Conformal Bootstrap | Governing Mathematical Mechanism |
| :--- | :--- | :--- | :--- |
| **1. Off-Critical Free Energy & Magnetization** ($\lvert T - T_c\rvert / T_c \ge 10\%$ or $\lvert h\rvert \ge 0.05$) | **$16\text{–}30+$ significant digits** ($10^{-16} \sim 10^{-30}$) | **Far exceeds MC & Tensor Networks** (MC statistical noise floors at $10^{-5}\sim 10^{-6}$) | Strictly inside analyticity domain; Gauss/Padé/Beta accelerators converge **exponentially**, limited only by `Decimal` working precision |
| **2. Critical Free Energy $\psi(K_c)$ & Critical Entropy $S(T_c)/k_B$** | **$10\text{–}12$ significant digits** ($\sim 10^{-11}$) | **Superior to MC** (MC requires thermodynamic integration across $T$ to access absolute entropy) | Leading singularity $(1 - z)^{2-\alpha} \approx (1 - z)^{1.89}$ has fast $k^{-2.89}$ coefficient decay |
| **3. Critical Nearest-Neighbor Correlation $\langle\sigma_i\sigma_j\rangle_c = \frac{1}{3}\psi'(K_c)$** | **$7\text{–}8$ significant digits** ($\sim 5 \times 10^{-8}$) | **Matches world-record cluster MC** (`0.3302022(5)` at $L = 1024$) | First derivative lowers regularity to $(1 - z)^{1-\alpha} \approx (1 - z)^{0.89}$ ($k^{-1.89}$ decay) |
| **4. Critical Coupling $K_c = J/(k_B T_c)$**<br>*(a) Unbiased pure-series extrapolation*<br>*(b) Bootstrap-locked differential approximants* | *(a)* **$6.5\text{–}7.5$ digits** ($\sim 0.3\text{ ppm}$)<br>*(b)* **$8\text{–}9$ digits** ($\sim 0.01\text{ ppm}$) | *(a)* Slightly behind top MC (`0.02 ppm`)<br>*(b)* **Rivals or surpasses world-record MC** | Unbiased fits hit the **Wegner confluent singularity wall**; locking universal exponents removes dominant drift |
| **5. Universal Critical Exponents (e.g., $\alpha$)** *(unbiased pure lattice series)* | **$3\text{–}4$ significant digits** ($\alpha \approx 0.1101 \pm 0.0004$) | **2–3 orders behind 3D Conformal Bootstrap** (`0.11008708(35)`, **7.5 digits**) | Small $\alpha \approx 0.11$ cusp is buried under analytic background and collinear with $\Delta_1$ |

#### C. Why Pure Series Extrapolation Hits the "Wegner Confluent Singularity Wall"

Near the critical point $u \to u_c^-$, lattice observables expand in an infinite tower of renormalization-group (RG) irrelevant operators:

$$f(u) \sim A_0 \left(1 - \frac{u}{u_c}\right)^{-\zeta} \left[ 1 + a_1 \left(1 - \frac{u}{u_c}\right)^{\Delta_1} + a_2 \left(1 - \frac{u}{u_c}\right)^{2\Delta_1} + a_3 \left(1 - \frac{u}{u_c}\right)^{1} + a_4 \left(1 - \frac{u}{u_c}\right)^{\Delta_2} + \cdots \right] + B_{\mathrm{reg}}(u).$$

Two intrinsic degeneracies cap unbiased pure-series exponent extraction even at order $N \approx 45$:
1. **$\alpha$–$\Delta_1$ collinearity**: Because $\Delta_1 = \omega\nu \approx 0.5233$, $N^{-\Delta_1} \approx 45^{-0.5233} \approx 0.136$ decays slowly; shifting an assumed $\Delta_1$ by $\pm 0.03$ shifts $\alpha$ by $\pm 0.0011$.
2. **Exponent collision at $2\Delta_1 \approx 1$**: The second harmonic $2\Delta_1 \approx 1.0466$ lies within **$0.047$** of the first analytic correction exponent $1.0000$, making finite-order separation of $k^{-2.0466}$ from $k^{-2.0000}$ exponentially ill-conditioned.

#### D. Strategic Frontier: "Bootstrap-Locked Exact Lattice Series"

While 3D Conformal Bootstrap achieves 7–8 digits on **universal** continuum exponents ($\alpha = 0.11008708(35)$, $\gamma = 1.2370755(5)$, $\Delta_1 = \omega\nu = 0.52328(9)$), it provides **zero information** on **non-universal lattice quantities** ($K_c$, $\psi(K_c)$, critical entropy, critical amplitudes $A_\pm$, and the global $(T, h)$ equation of state). Injecting Conformal Bootstrap's exact universal exponents as fixed priors into high-order ($y^{29+} / v^{46}$) differential approximants and two-point Euler-conformal surrogates unlocks the highest-precision roadmap for all non-universal 3D simple-cubic benchmarks.

---

### 5. Push-Limit Campaign Results: RTX 4090 CUDA + 32-Core Execution & Sub-ppm Critical Benchmarks (`src/push_limit_engines.py`, `src/critical_precision_analyzer.py`)

![Push-Limit Critical Temperature Convergence and Exact 3-Jet Low-Temperature Spectra](results/fig4_push_limit_tc_precision.png)

Executing the hardware-accelerated push-limit campaign on a single workstation (**NVIDIA GeForce RTX 4090 24 GB VRAM + 32-thread Intel CPU + 64 GB RAM**) advances all three first-principles exact series to the $5 \times 5$ ($M = 25$) frontier and breaks the $1\text{ ppm}$ Wegner wall on $T_c^*$:

#### A. First-Principles Exact Series Milestones Achieved

1. **GPU 3-Jet Zero-Field Low-Temperature Engine Through $y^{29}$ (`152.1 s` on RTX 4090)**:
   - Using submodularity of cut-perimeter $p_G$ and Möbius support covering, we prove $\mathrm{ord}_y L_A(t, y) \ge 2(r_1 + r_2 + r_3) - 3$ holds identically for **all** $t$-derivatives. Propagating the truncated 3-jet $Q_{abc}(1 + \varepsilon, y) \equiv Q_0(y) + Q_1(y)\varepsilon + Q_2(y)\varepsilon^2 \pmod{\varepsilon^3}$ via zero-allocation 7D strided PyTorch CUDA butterfly views over 29-bit primes (`15.1 GB` peak VRAM, zero overflow in native `int32`) simultaneously computes **three** exact 29th-order low-$T$ series (equivalent to $\mathrm{Pal}_{30}$ depth):
     - $[y^{29}](\psi_{\mathrm{3D}}(y, 0) - 3K) = 800\,606\,679\,471$
     - $[y^{29}]\,m_{\mathrm{sp}}(y) = -18\,918\,470\,423\,736$ *(matching Sykes–Essam–Gaunt through low orders and extending to $y^{29}$)*
     - $[y^{29}]\,\chi_{2,\mathrm{LT}}^+(y) = 447\,215\,127\,845\,208$ *(ordered-phase zero-field susceptibility)*
   - **Gauss–Witt Euler Parity Law Confirmed Through $k = 29$**: The integer Euler exponents $c_k \in \mathbb{Z}$ continue strict sign alternation $\mathrm{sgn}(c_k) = (-1)^{k-1}$ unbroken across all $5 \le k \le 29$ ($c_{26} = -23\,065\,955\,826$, $c_{27} = +75\,045\,653\,088$, $c_{28} = -244\,806\,881\,325$, $c_{29} = +800\,606\,679\,471$), while rational IDA pole analysis of $\chi_{2,\mathrm{LT}}^+(y)$ resolves the unphysical interior complex singularities ($\lvert y\rvert \approx 0.232, 0.285, 0.341 < y_c = 0.41205$) responsible for screening low-$T$ polynomial extrapolations.
   - **Extended ODE Exclusion**: Exact modular ($\mathbb{F}_{2^{61}-1}$) linear D-finite and quadratic nonlinear D-algebraic scans on the 29-term low-$T$ and verbatim 23-term ($v^{46}$) high-$T$ free-energy series confirm full column rank (**zero** genuine overdetermined differential equations).
2. **GPU First-Principles Eulerian-Parity High-$T$ Engine Through $v^{26}$ (`38.4 s` on RTX 4090)**:
   - Tracks 1-bit vertex degree parity $\bmod\,2$ across free-boundary boxes ($a + b + c \le 16$) and reads closed even-degree subgraph generating functions directly from `dp[0]` in $O(1)$, independently verifying Arisue & Fujiwara's (`hep-lat/0209002`) exact rational coefficients bit-for-bit through $u^{13} = v^{26}$ ($[u^{13}]F_{\mathrm{HT}} = 4\,437\,596\,650\,548$).
3. **32-Core Sparse Bivariate Polynomials $\mathrm{Pal}_1(y) \dots \mathrm{Pal}_{14}(y)$ (`805.9 s`, `8.1 GB` RAM)**:
   - Extends exact integer polynomials $G_m(y)$ and $\mathrm{Pal}_n(y)$ to $N = 14$ (`results/exact_polynomials_N14.json`), independently reproducing OEIS `A002913` high-temperature susceptibility bit-for-bit through $[v^{14}]\chi_2 = 3\,973\,784\,886$.

#### B. Dual-Regime Critical Temperature $T_c^* = k_B T_c / J$ & Critical Constant Benchmarks

We report two strictly separated regimes—**Regime A** (using 100% locally generated first-principles series only, zero external tables) and **Regime B** (combining locally cross-checked exact published high-order tables $\chi_2$ to $v^{32}$ [OEIS `A002913`] and $F_{\mathrm{HT}}$ to $v^{46}$ [`hep-lat/0209002`] with **blind out-of-sample holdout selection** and 2025 Conformal Bootstrap priors $\gamma = 1.23707551(30)$, $\alpha = 0.11008708(35)$, $\Delta_1 = 0.52328(9)$):

| Benchmark / Quantity | Our Push-Limit Result | World-Record Reference ($1024^3$ Wolff MC / Order-34 Paper) | Relative Deviation / Precision |
| :--- | :--- | :--- | :--- |
| **$T_c^*$ — Regime A (100% Pure Local Self-Computed: $\mathrm{Pal}_{14} + v^{26} + y^{29}$)** | **`4.511374(162)`** | `4.51152326(10)` *(Ferrenberg et al. 2018 MC)* | **`33.0 ppm`** ($0.92\sigma$ consistent, **~5 digits** from scratch) |
| **$T_c^*$ — Li et al. (Dec 2026, Table 2, Order-34 with legacy $\Delta_1 = 0.504$)** | *(Paper baseline: `4.51151873`)* | `4.51152326(10)` *(Ferrenberg et al. 2018 MC)* | **`-1.003 ppm`** (**6.0 digits**; limited by legacy $\Delta_1 = 0.504$) |
| **$T_c^*$ — Regime B (Verified $v^{32}$ $\chi_2$ + Blind-Selected 2025 Bootstrap Lock)** | **`4.51152361(92)`** | `4.51152326(10)` *(Ferrenberg et al. 2018 MC)* | **`+0.079 ppm`** (**`12.7x` more accurate** than Order-34 paper; $0.39\sigma$ MC match, **~7.5–8 digits**) |
| **Critical Coupling $K_c = J/(k_B T_c)$ (Regime B)** | **`0.221654609(45)`** | `0.221654626(5)` *(Ferrenberg et al. 2018 MC)* | **`-0.079 ppm`** ($-1.7 \times 10^{-8}$ absolute difference) |
| **Critical Dimensionless Pressure $\psi_{\mathrm{3D}}(K_c, 0)$**<br>*(2nd-Order Bootstrap-Locked Frobenius IDA on $v^{46}$)* | **`0.777850031(45)`**<br>*(at $K_c^{\mathrm{MC}}$: **`0.77785004830(49)`**)* | *(Inaccessible to direct MC without $T$-integration)* | **8–10+ significant digits** *(fixed-$K_c$ IDA spread **`3.5e-10`**, ~10.3 digits)* |
| **Critical Nearest-Neighbor Correlation $\langle\sigma_i\sigma_j\rangle_c = \frac{1}{3}\psi'(K_c)$** | **`0.33020243(53)`** | `0.3302022(5)` *(Ferrenberg et al. 2018 MC)* | **`+2.3e-7` diff** ($0.33\sigma$ match with $1024^3$ MC, **~7 digits**) |
| **Critical Entropy per Spin $S(T_c)/k_B = \psi(K_c) - 3K_c\langle\sigma_i\sigma_j\rangle_c$** | **`0.55827736(35)`** | *(Thermodynamic-integration bottleneck for MC)* | **~7 digits** ($\pm 3.5 \times 10^{-7}$) |
| **Off-Critical Benchmarks ($K = 0.10$ disordered / $K = 0.60$ ordered)** | `0.70844189208207314878...`<br>`1.800763709818541852...` | Certified series truncation $< 1.2\times 10^{-21}$ / $< 4.8\times 10^{-19}$ | **18–20+ certified exact digits** (raw series alone) |

---

## Repository Structure

```text
├── pyproject.toml                       # Package configuration & pytest settings
├── requirements.txt                     # Dependencies (numpy, scipy, numba, matplotlib, pytest; optional torch CUDA)
├── LICENSE                              # MIT License
├── README.md                            # English documentation
├── README_zh.md                         # Chinese documentation (中文说明)
├── src/
│   ├── tier0_galois_trace.py            # Reference Kummer trace & cyclotomic norm O(q^V)
│   ├── tier1_naive_layer_tm.py          # Baseline finite-shell dense layer TM O(4^{N^2/9})
│   ├── tier2_3_helical_sparse_tm.py     # Dense O(2^{N^2/9}) & Sparse exp(O(N log N)) helical butterfly + CRT
│   ├── tier4_animal_cluster.py          # Single-exponential exp(O(N)) O_h-animal + Fast Subset-Zeta engine
│   ├── series_acceleration.py           # Certified Gauss/Radau moment bounds & Arcsine-Beta subtraction
│   ├── zero_field_explorer.py           # Direct y^25 engine, Euler spectrum, ODE/PSLQ hunters & global surrogate
│   ├── push_limit_engines.py            # RTX 4090 CUDA 3-jet y^29 LT, Eulerian v^26 HT & hybrid Pal_14 engines
│   └── critical_precision_analyzer.py   # Blind-holdout 2025 Bootstrap-locked Tc* & 2nd-order Frobenius IDA analyzer
├── tests/
│   ├── test_exact_equivalence.py        # Exact integer equivalence across Tiers 0-4, OEIS & bound verification
│   ├── test_zero_field_explorer.py      # Direct LT, Gauss-Witt integrality, 2D/3D ODE control & surrogate tests
│   └── test_push_limit.py               # GPU==CPU 3-jet/Eulerian/Pal exactness & sub-ppm Bootstrap-locked Tc* tests
├── scripts/
│   ├── run_benchmarks.py                # Reproduces complexity benchmarks, N=12 polynomials, and Figs 1-2
│   ├── run_zero_field_exploration.py    # Reproduces y^25 zero-field discovery experiments and Fig 3
│   └── run_push_limit.py                # Reproduces y^29 / v^26 / Pal_14 push-limit campaign and Fig 4
└── results/
    ├── exact_polynomials_N12.json       # Exact integer coefficients of G_1..G_12, Pal_1..Pal_12, HT & LT series
    ├── exact_polynomials_N14.json       # Exact integer coefficients of G_1..G_14, Pal_1..Pal_14, chi_2 & chi_4
    ├── benchmark_metrics.json           # Full timing, state-compression, and convergence metrics
    ├── zero_field_discovery_results.json # Exact y^25 series, Euler exponents c_3..c_25, ODE/PSLQ & surrogate data
    ├── push_limit_results.json          # Exact y^29 3-jet series, c_3..c_29, Regime A/B Tc* & critical constants
    ├── fig1_generation_complexity.png   # Runtime & asymptotic state-space compression plot
    ├── fig2_zero_field_acceleration.png # Disordered & ordered zero-field convergence plot
    ├── fig3_zero_field_exploration.png  # Complex singularity uniformization, Euler spectrum & global surrogate
    └── fig4_push_limit_tc_precision.png # Sub-ppm Tc* Wegner-wall breakthrough & GPU 3-jet y^29 spectra
```

---

## Quickstart & Reproduction

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests (14 Tests Verifying Tiers 0–4, Zero-Field Explorer, & GPU/CPU Push-Limit Engines)

```bash
python -m pytest -v
```

### 3. Reproduce All Benchmarks, Zero-Field Explorations, Push-Limit Campaign, and Figures 1–4

```bash
python scripts/run_benchmarks.py
python scripts/run_zero_field_exploration.py
python scripts/run_push_limit.py               # Uses verified cached N=14/y^29 tables if present; pass --recompute to rerun GPU/32-core from scratch
```

### 4. Minimal Python API Example

```python
from src.tier2_3_helical_sparse_tm import compute_pal_3d_helical
from src.series_acceleration import (
    gauss_stieltjes_pressure_bounds,
    beta_singularity_accelerated_pressure,
)

# 1. Generate exact integer polynomials G_1..G_10 and Pal_1..Pal_10 in ~0.3s
G_coeffs, Pal_coeffs = compute_pal_3d_helical(N=10, sparse=True)
print("Pal_3(y) =", Pal_coeffs[3])  # [10, 30, 60, 85, 105, 84, 64]

# 2. Rigorous certified bounds above T_c at zero field (K = 0.12 < K_c, h = 0)
bounds = gauss_stieltjes_pressure_bounds(Pal_coeffs, K_coupling=0.12, h_field=0.0, N=10)
print("Certified upper bound on psi_3D:", bounds["psi_gauss_ub"])

# 3. Singularity-subtracted zero-field pressure & spontaneous magnetization below T_c (K = 0.80 > K_c)
ordered = beta_singularity_accelerated_pressure(Pal_coeffs, K_coupling=0.80, N=10, n_basis=3)
print("Accelerated psi_3D(y, 0):", ordered["psi_accelerated"])
print("Accelerated m_sp(y):     ", ordered["m_sp_accelerated"])
```

---

## License

Released under the [MIT License](LICENSE).
