# 三维伊辛模型折叠强场级数的算法降复杂度与零场矩加速研究

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

**[English Documentation](README.md)** | **简体中文**

---

## 研究背景与问题剖析

本仓库针对三维简立方铁磁伊辛模型（3D Simple-Cubic Ising Model）的**折叠强场级数表示**（近期预印本 *"An exact solution to the three-dimensional Ising model: the arithmetic construction"*, J. Li, Y. Li, Y. Qi & H.-Y. Sun, Dec 2026；其数学结构源于 Lee–Yang 单位圆定理 [1952] 与 Bessis, Drouffe & Moussa [1976, 1983] 的偶配位数丢番图矩多项式），提供了系统的**理论计算复杂度分析、从 $\exp(\Theta(N^3))$ 到 $\exp(O(N\log N))$ 与 $\exp(O(N))$ 的精确多项式生成引擎、零场矩求积/奇异性加速算法，以及前 12 阶精确多项式数据集**。

记无量纲耦合 $K = J/(k_B T) > 0$、约化外场 $h = H/(k_B T) \in \mathbb{R}$、温度变量 $y = e^{-4K} \in (0, 1]$ 以及自旋反转不变量 $\xi = \frac{1 - y}{4\cosh^2 h}$，热力学极限无量纲压强 $\psi_{\mathrm{3D}}(y, h) = \lim_{L\to\infty} L^{-3}\log Z_{L^3}(K, h)$ 可写为全局收敛级数：

$$\psi_{\mathrm{3D}}(y, h) = \log(2\cosh h) + 3K - \sum_{n=1}^{\infty} \frac{\mathrm{Pal}_n(y)}{n}\left(\frac{1 - y}{4\cosh^2 h}\right)^n, \qquad \mathrm{Pal}_n(y) = \sum_{k=0}^{2n} a_{n,k} y^k \in \mathbb{Z}[y].$$

### 核心数学评估：该级数解决了什么，又留下了哪两座计算大山？

1. **全局收敛性与不可积性的边界**：将单位圆上的 Lee–Yang 零点 $r_j = e^{i\theta_j}$ 折叠映射为 $\lambda_j = \cos^2(\theta_j/2) \in [0, 1)$ 后，$m_n(y) = 2\left(\frac{1-y}{4}\right)^n\mathrm{Pal}_n(y) = \int_0^1 \lambda^n\,d\nu_y(\lambda)$ 恰为概率测度矩且满足 $0 \le m_n(y) \le (n+1)^{-1/2}$，从而保证级数在 $h = 0$（含相变临界点 $T_c$）一致收敛。但这一构造仅依赖铁磁 Lee–Yang 稳定性与自旋反转对称（在 $d = 2, 3, 4, \dots$ 任意维均原样成立，并未跨越三维非平面图不可积与 #P-hard 屏障）；同时边长 $\ell$ 的三维立方翻转液滴（体积 $\ell^3$、边界 $6\ell^2$）使 $\psi_{\mathrm{3D}}(y, h)$ 关于外场 $h$ **微分超越**，排除了任意有限重角度的 Onsager 型封闭对数积分。
2. **精确 Bethe 树 + 纯三维闭合回路积分分解**：在高温相及临界点（$T \ge T_c, \rho_+ = 1/2$），从 Mayer–Bethe 密度泛函方程可将配位数为 6 的正则树（Bethe 晶格 $T_6$）部分**严格解析积出**，将三维晶格的全部非平庸拓扑压缩进微分超越的双连通回路泛函 $\widehat{\mathcal{I}}_y(r)$：

$$\psi_{\mathrm{3D}}(y, 0) = \underbrace{\log 2 + 3\log\cosh K}_{\text{无回路 Bethe 树精确解}} + \underbrace{\int_0^{1/2} \widehat{\mathcal{I}}_y(r)\,dr}_{\text{纯三维晶格闭合回路贡献}}, \qquad \frac{4}{\chi_2(y)} = 12\sqrt{y} - 8 - \widehat{\mathcal{I}}_y'\!\left(\frac{1}{2}\right).$$

3. **未加速算术构造的两大严重复杂度瓶颈**：
   - **瓶颈 I（系数生成超指数爆炸）**：原论文正文用周期环面 $L = 2n+1$（$V = (2n+1)^3$）上的 $C_7^V$ Kummer 迹公式（Eq. 3.14）表达 $\mathrm{Pal}_n(y)$，求和项数高达 **$7^{(2n+1)^3}$**（$n=1$ 即达 $6.5\times 10^{22}$ 项，$n=12$ 达 $10^{13204}$ 项）；即便改用朴素有限壳层逐层转移矩阵，复杂度仍高达 $\tilde{O}(4^{N^2/9}) = \exp(\Theta(N^2))$。
   - **瓶颈 II（零场有序相 $O(N^{-1/2})$ 极慢收敛）**：在零场有序相（$T < T_c, h = 0$），部分和截断误差最优为 $\psi^{[N]}(y,0) - \psi_{\mathrm{3D}}(y,0) \sim \frac{m_{\mathrm{sp}}(y)}{\sqrt{\pi N}}$。要达到严格误差 $\varepsilon$ 需算到 $N = \Theta(\varepsilon^{-2})$ 阶，端到端复杂度高达 $\exp(\Theta(\varepsilon^{-6}))$（Kummer 迹）或 $\exp(\Theta(\varepsilon^{-4}))$（朴素转移矩阵）——渐近效率甚至劣于直接在边长 $L = \Theta(\varepsilon^{-1})$ 的有限立方体上硬算配分函数。

本项目从**精确系数生成**与**零场矩求积/奇异性加速**两端同时突破上述复杂度壁垒。

---

## 端到端复杂度降低总览

| 算法管线 | 第 $N$ 阶精确多项式生成时间 | 零场（$T < T_c$）达误差 $\varepsilon$ 所需阶数 $N(\varepsilon)$ | 端到端总时间复杂度 $T(\varepsilon)$ |
| :--- | :--- | :--- | :--- |
| **Tier 0（原论文正文 Kummer 迹 + 直接截断求和）** | $\tilde{O}\!\left(7^{(2N+1)^3}\right) = \exp(\Theta(N^3))$ | $\Theta(\varepsilon^{-2})$ | $\exp(\Theta(\varepsilon^{-6}))$ |
| **Tier 1（朴素有限壳层逐层 TM + 直接截断求和）** | $\tilde{O}\!\left(4^{N^2/9}\right) = \exp(\Theta(N^2))$ | $\Theta(\varepsilon^{-2})$ | $\exp(\Theta(\varepsilon^{-4}))$ |
| **Tier 2（稠密螺旋原位蝶形 TM + 31-bit CRT）** | $\tilde{O}\!\left(2^{N^2/9}\right) = \exp\!\left(\frac{\ln 2}{9}N^2\right)$ | — | — |
| **Tier 3 + Beta 奇异性加速（中等阶最快，$N \le 18$）** | $\tilde{O}\!\left(\binom{N^2/9}{N}\right) = \mathbf{\exp(O(N\log N))}$ | **$\Theta(\varepsilon^{-2/(2K+1)})$** *（无序相 $O(\log\varepsilon^{-1})$）* | **$\exp\!\left(\tilde{O}(\varepsilon^{-2/(2K+1)})\right)$** |
| **Tier 4 + Beta 奇异性加速（渐近最优，$N \to \infty$）** | $\tilde{O}\!\left(\frac{(2\lambda_{\mathrm{3D}})^N}{48}\right) = \mathbf{\exp(O(N))}$ | **$\Theta(\varepsilon^{-2/(2K+1)})$** | **$\exp\!\left(O(\varepsilon^{-2/(2K+1)})\right)$** |

---

## 核心算法创新与实测表现

### 1. 精确系数生成：$\exp(\Theta(N^3)) \to \exp(\Theta(N^2)) \to \exp(O(N\log N)) \to \exp(O(N))$

![系数生成耗时与渐近状态空间压缩对比](results/fig1_generation_complexity.png)

* **原位螺旋单格点 $2\times 2$ 蝶形更新与单遍 $c$-壳层共享（`src/tier2_3_helical_sparse_tm.py`）**：
  将 $a\times b$ 截面上的逐层转移（$4^{ab}$）改为逐格点螺旋推进，每步对第 $i$ 比特为 $0/1$ 的掩码对做零额外内存分配的原位 $2\times 2$ 蝶形更新（局部 $y$ 指数恒为非负的 $3-c_{\mathrm{in}}$ 与 $2-c_{\mathrm{in}}$）；对固定 $(a,b)$ 单遍扫至 $c_{\max} = N+2-a-b$ 即可同时输出全部有效差分壳层的 $Q_{a,b,c}$。
* **多素数 31-bit 模运算 + 中国剩余定理（CRT）替代 $27N^2$-bit 大整数打包**：
  摒弃原论文附录 B 中 $y = 2^{9N}$ 造成的 $27N^2$-bit 大整数运算，改在 $\lceil(N\log_2 108 + 2)/30.9\rceil$ 个 31-bit 素数（$N=12$ 仅需 **3 个素数**）与 $3N$ 个标量求值点 $y_0 \in \mathbb{F}_p$ 上用紧凑 `int32` 数组做无锁多核并行（`numba.prange`），单线程内存占用降低 $3N$ 倍，再经模 Newton 插值与 CRT 逐比特精确还原 $\mathbb{Z}[y]$。
* **稀疏受限汉明权重剪枝 — $\exp(O(N\log N))$（`Tier 3`）**：
  利用螺旋波前严格不变量 $k = \operatorname{popcount}(\mathrm{mask}) \le s \le N$（结合 Gosper 组合枚举与首层动态自旋上限 `cur_max_s = min(N, z*M + i + 1)`），仅对 $k \le N$ 的有效掩码分配长度 $N-k+1$ 的切片，将最坏状态数从 $(N+1)2^{\lfloor N^2/9\rfloor} = \exp(\Theta(N^2))$ 严格压缩为：

$$L_{\mathrm{sparse}}(M, N) = \sum_{k=0}^{\min(M, N)} \binom{M}{k}(N - k + 1) = \exp(N\ln N + O(N)).$$

  在 $N=34$（$M=144$）时裁除 **$3.24 \times 10^{11}$ 倍**无效状态。实测在单台桌面 CPU 上：$N=8$ 比 Tier 1 快 **158 倍**（`0.0176 s` vs `2.78 s`），$N=10$ 比稠密螺旋 Tier 2 快 **4.3 倍**（`0.30 s` vs `1.29 s`），**`11.08 s` 即可精确算出 $\mathrm{Pal}_1(y)\dots\mathrm{Pal}_{12}(y)$ 全部整数系数**。
* **真正单指数时间 $\exp(O(N))$ 的 $O_h$ 对称连通动物引擎（`src/tier4_animal_cluster.py`，`Tier 4`）**：
  在 Redelmeier 无重复树搜索中引入立方晶格 **48 阶完全八面体对称群 $O_h$** 在线规范轨道过滤（仅需 $O(N)$ 栈内存，在 $k=8$ 时将 $162,913$ 个固定多立方体压缩为 **$3,811$ 个轨道，实测对称加速 $42.75$ 倍**），配合**快速子集 Zeta 变换（SOS DP）**在 $O(k^2 2^k)$ 内同时算出全部 $2^k$ 个子图配分多项式，严格达到单指数时间 $\tilde{O}((2\lambda_{\mathrm{3D}})^N / 48) = \exp(O(N))$ 与 $O(N 2^N)$ 内存。

---

### 2. 固定阶数 $N$ 下的零场与非零场级数收敛加速（`src/series_acceleration.py`）

![零场无序相与有序相压强收敛加速对比](results/fig2_zero_field_acceleration.png)

**在不增加任何额外多项式阶数 $N$ 的前提下**，直接挖掘前 $N$ 阶精确矩 $m_1(y)\dots m_N(y)$ 的积分结构：

1. **Markov–Stieltjes / Gauss 与左端固定 Gauss–Radau 严格认证上下界（`gauss_stieltjes_pressure_bounds`）**：
   - 利用 $f(\lambda) = -\log(1 - w\lambda)$ 全阶导数 $f^{(r)}(\lambda) > 0\ (\forall r \ge 1)$，通过 100+ 位 `Decimal` 高精度 Chebyshev 三项递推（彻底消除 Hankel 矩矩阵病态性），对奇数阶 $N=2M-1$ 构造 $M$ 点 Gauss 求积，对偶数阶 $N=2k$ 在移位测度 $\lambda\,d\nu_y(\lambda)$ 上构造 $k$ 点 Gauss 求积（等价于左端固定 $\lambda_0=0$ 的 $(k+1)$ 点左 Gauss–Radau 求积，100% 利用全部偶阶矩），在**任意温度和外场下均给出 $\psi_{\mathrm{3D}}(y, h)$ 严格更紧的数学上界**：
     - **高温无序相（$K = 0.12 < K_c, h = 0, N = 12$）**：达到最优 Chebyshev 指数收敛率 $\exp(-2N\sqrt{1-\Lambda})$，误差降至 **`8.43e-5`**（比未加速部分和 `8.16e-3` 准 **97 倍**，比 $1/\sqrt{12}=0.289$ 误差界紧 **3,426 倍**）；
     - **外场双侧严格夹逼（$K = 0.25, h = 0.50, N = 10$）**：配合右端固定 $\lambda=1$ 的 Gauss–Radau 下界，认证区间宽度比原论文紧 **7,760 倍**。

2. **Lee–Yang 边缘奇异性 Arcsine-Beta 基闭式尾项消去（`beta_singularity_accelerated_pressure`）**：
   - 针对低温有序相（$T < T_c, h = 0$）Lee–Yang 零点在 $\lambda \to 1$ 处的边缘奇异展开 $d\nu_y(\lambda) \sim \sum_{j\ge 0} c_j b_j(\lambda)\,d\lambda$，选取基函数 $b_j(\lambda) = \frac{\Gamma(j+1)}{\sqrt{\pi}\Gamma(j+1/2)}\lambda^{-1/2}(1-\lambda)^{j-1/2}$，其矩与无穷对数和均有**精确闭式表达**：

$$\mu_{j,n} = \frac{j!}{(n+1)(n+2)\cdots(n+j)} 4^{-n}\binom{2n}{n}, \qquad S_j = \sum_{n=1}^{\infty} \frac{\mu_{j,n}}{n} = 2\ln 2 + \sum_{r=1}^{j}\left(\frac{1}{r} - \frac{2}{2r - 1}\right).$$

   - 匹配末尾 $K$ 阶矩消去奇异尾项后，将零场有序相收敛率从 **$O(N^{-1/2})$ 提升至 $O(N^{-(2K+1)/2})$**，并同时以 $O(N^{-K})$ 精度提取自发磁化强度 $m_{\mathrm{sp}}(y) \approx c_0$。
   - **低温有序相实测（$K = 0.80 > K_c, h = 0$，仅用前 $N = 12$ 阶多项式）**：
     - 未加速部分和 $\psi^{[12]}(y, 0)$ 误差：**`1.59e-1`** *（若靠未加速级数达到 `2.78e-11` 精度，需算到 **$N \approx 3.9 \times 10^{20}$ 阶**！）*
     - 3 阶 Arcsine-Beta 加速误差：**`2.78e-11`**（**精度提升 $5.7 \times 10^9$ 倍**）
     - 自发磁化强度 $m_{\mathrm{sp}}(y)$ 误差：**`4.03e-10`** vs 原论文推论 7.2（$\sqrt{\pi N} m_N(y)$）误差 `1.03e-2`（**精度提升 $2.5 \times 10^7$ 倍**）。

---

### 3. 探索零磁场（$h = 0$）的未知解析结构、数学阻碍与全局封闭解析代理公式（`src/zero_field_explorer.py`）

![零场解析结构探索与全温区封闭代理公式](results/fig3_zero_field_exploration.png)

虽然 $h \ne 0$ 时三维压强已被严格证明为微分超越函数，但**各向同性零磁场压强 $\psi_{\mathrm{3D}}(y, 0)$** 是否隐藏着未知的微分方程、模乘积结构或全局共形一致化封闭近似，依然是极具价值的探索方向。我们为此构建了五项实验数学探测模块：

1. **零场（$t = 1$）投影跨度直算引擎（`compute_zero_field_low_temp_direct`）——`3.0 s` 精确算出 $y^{25}$**：
   - 利用三维连通团簇在三个坐标平面投影的连通跨度下界，严格证明 $\operatorname{ord}_y L_A(1, y) \ge 2(r_1 + r_2 + r_3) - 3$。
   - 直接固定 $t = 1$（零磁场）后，有限壳层所需盒子周长从原论文途径的 $a + b + c \le \lfloor(S_{\max}/3)^{3/2}\rfloor + 2$（$S_{\max}=25$ 时需 $24$）直接**折半**至 $M_{\mathrm{shell}} = \lfloor(S_{\max}+3)/2\rfloor = 14$，最大横截面面积 $ab$ 缩小约 **4 倍**，且完全消去 $t$ 多项式维度（内层蝶形仅含纯整数加减法、零乘除取模），仅需 **`3.0 s` 即从第一性原理精确算出 $[y^3 \dots y^{25}](\psi_{\mathrm{3D}} - 3K)$ 全部有理系数**（相当于 $\mathrm{Pal}_{24}$ 的低温深度）。
2. **Gauss–Witt 模形式风格 Euler 无穷乘积整数谱（`compute_euler_product_exponents`）**：
   - 严格证明并在 $y^3 \dots y^{25}$ 上验证：自由能展开中的所有分数分母（如 $-7/2, 313/3, -9847/4, 346966/5, -17588511087/8$）在 Euler 乘积分解下**100% 精确消去为纯整数指数**：

$$\exp\big(\psi_{\mathrm{3D}}(y, 0) - 3K\big) = \prod_{k=3}^{\infty} (1 - y^k)^{-c_k}, \qquad c_k \in \mathbb{Z}$$

   - 发现 **严格奇偶交替律**：对 $5 \le k \le 25$ 所有阶数恒有 $\operatorname{sgn}(c_k) = (-1)^{k-1}$（$c_3=+1, c_5=+3, c_6=-4, c_7=+15, \dots, c_{25}=+7110521070$），且 $|c_k| \sim C k^{-1} |y_-|^{-k}$ 的增长率直接定位出复 $y$ 平面上比物理相变点 $y_c = 0.41205$ 更靠近原点的**非物理负轴/复奇点 $|y_-| \approx 0.296$**（图 B）。
3. **精确模域 D-finite 线性与 D-algebraic 非线性微分方程零空间扫描（`search_linear_ode_nullspace` / `search_nonlinear_dalgebraic_nullspace`）**：
   - 在 61 位梅森素数域 $\mathbb{F}_{2^{61}-1}$ 上配合高阶留出集（holdout）外推检验：搜索器自动锁定二维 Onsager 零场级数的精确 3 阶超定 Fuchsian 微分方程（63 个方程上零空间维数稳定为 1），而在三维 25 阶低温级数与 16 阶高温级数可检验的全部 $(r, d)$ 网格上，所有线性及二次非线性（Riccati / Chazy 型）候选矩阵**全部保持满列秩（零超定解）**。
4. **PSLQ 封闭临界常数与有理临界指数审计（`audit_closed_form_conjectures`）**：
   - 检验历史封闭临界点猜想（均偏离蒙特卡洛基准 $> 9.5\times 10^4 \sigma$），并发现**分母 $q < 200$ 的所有有理数候选 $\alpha = p/q$**（最优为 $12/109$）均已被共形自举结果 $\alpha = 0.11008708(35)$ 以 **$> 13.3\sigma$** 排除——从实验数学角度解释了为何经典代数簇周期积分（Picard–Fuchs 方程必给出有理临界指数）无法直接描述三维零场临界奇点。
5. **全温区 $C^1$ 连续 Euler 共形 + Wegner–Darboux 封闭解析代理公式（`GlobalZeroFieldSurrogate`）**：
   - 针对低温级数在 $y > |y_-| \approx 0.296$（即 $T^* > 3.3$）发散爆炸的核心障碍，引入 **Euler 共形变换** $\tilde{w} = \frac{2y}{y + y_c} \in (0, 1]$，将非物理奇点 $y_- \approx -0.296$ 推远至单位圆外 $\tilde{w} \approx -6.4$，使原本在 $T_c$ 处剧烈震荡发散的低温系数瞬间转化为**全正且按临界幂律 $k^{-2.89}$ 平滑单调衰减的收敛序列**（图 A）。
   - 将精确 $v^0\dots v^{32}$ 高温系数、精确 $y^0\dots y^{23}$ 低温液滴系数、主奇异项 $(1-z)^{2-\alpha}$ 与 Wegner 汇合修正 $(1-z)^{2-\alpha+\Delta}$、普适振幅比 $A_+/A_- = 0.5365$ 及临界点精确 $C^1$ 连续性融合为一个显式初等+分数幂封闭公式，在 $T^* \in [1.6, 8.0]$ 全温区与精确级数 `[11/11]` & `[7/7]` Padé 延拓的比热相对偏差仅 **`0.0000%`–`0.47%`**（图 C）。

---

## 目录结构与快速复现

```text
├── pyproject.toml                       # 项目配置与 pytest 选项
├── requirements.txt                     # 依赖列表 (numpy, scipy, numba, matplotlib, pytest)
├── LICENSE                              # MIT 开源许可证
├── README.md                            # 英文文档 (English Documentation)
├── README_zh.md                         # 中文文档
├── src/
│   ├── tier0_galois_trace.py            # Kummer 迹与分圆范数参考实现 O(q^V)
│   ├── tier1_naive_layer_tm.py          # 朴素有限壳层稠密逐层转移矩阵 O(4^{N^2/9})
│   ├── tier2_3_helical_sparse_tm.py     # 稠密 O(2^{N^2/9}) 与稀疏 exp(O(N log N)) 螺旋蝶形 TM + CRT
│   ├── tier4_animal_cluster.py          # 单指数 exp(O(N)) O_h-对称连通动物 + 快速子集 Zeta 引擎
│   ├── series_acceleration.py           # Gauss/Radau 严格认证上下界与 Arcsine-Beta 奇异性消去
│   └── zero_field_explorer.py           # 零场 y^25 直算、Euler 整数谱、ODE/PSLQ 探测与全温区封闭公式
├── tests/
│   ├── test_exact_equivalence.py        # Tier 0-4 逐比特整数等价性、OEIS 多立方体计数与上下界严格性测试
│   └── test_zero_field_explorer.py      # 零场直算、Gauss-Witt 整性、2D/3D 微分方程对照与全局代理公式测试
├── scripts/
│   ├── run_benchmarks.py                # 一键复现复杂度基准、N=12 精确多项式与图 1-2
│   └── run_zero_field_exploration.py    # 一键复现 y^25 零场未知解析结构探索实验与图 3
└── results/
    ├── exact_polynomials_N12.json       # 前 12 阶精确整数多项式 G_m, Pal_n 及高/低温级数归档
    ├── benchmark_metrics.json           # 完整计时、状态空间压缩率与收敛误差数据
    ├── zero_field_discovery_results.json # y^25 精确低温级数、Euler 指数 c_3..c_25、ODE/PSLQ 及全局公式参数
    ├── fig1_generation_complexity.png   # 系数生成耗时与波前状态压缩对比图
    ├── fig2_zero_field_acceleration.png # 零场无序相/有序相收敛加速对比图
    └── fig3_zero_field_exploration.png  # 复奇点共形一致化、Gauss-Witt Euler 谱与全温区封闭比热曲线
```

### 运行命令

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行全部 10 项单元测试
python -m pytest -v

# 3. 复现复杂度基准与零场未知解析结构探索实验
python scripts/run_benchmarks.py
python scripts/run_zero_field_exploration.py
```

---

## 开源许可

本项目采用 [MIT License](LICENSE) 开源发布。
