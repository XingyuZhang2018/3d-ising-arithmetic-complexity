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
| **Tier 3 + Beta 奇异性加速（中等阶最快，$N \le 18$）** | $\tilde{O}\!\left(\binom{N^2/9}{N}\right) = \exp(O(N\log N))$ | $\Theta(\varepsilon^{-2/(2K+1)})$ *（无序相 $O(\log\varepsilon^{-1})$）* | $\exp\!\left(\tilde{O}(\varepsilon^{-2/(2K+1)})\right)$ |
| **Tier 4 + Beta 奇异性加速（渐近最优，$N \to \infty$）** | $\tilde{O}\!\left(\frac{(2\lambda_{\mathrm{3D}})^N}{48}\right) = \exp(O(N))$ | $\Theta(\varepsilon^{-2/(2K+1)})$ | $\exp\!\left(O(\varepsilon^{-2/(2K+1)})\right)$ |

---

## 核心算法创新与实测表现

### 1. 精确系数生成：$\exp(\Theta(N^3)) \to \exp(\Theta(N^2)) \to \exp(O(N\log N)) \to \exp(O(N))$

![系数生成耗时与渐近状态空间压缩对比](results/fig1_generation_complexity.png)

* **原位螺旋单格点 $2\times 2$ 蝶形更新与单遍 $c$-壳层共享（`src/tier2_3_helical_sparse_tm.py`）**：
  将 $a\times b$ 截面上的逐层转移（$4^{ab}$）改为逐格点螺旋推进，每步对第 $i$ 比特为 $0/1$ 的掩码对做零额外内存分配的原位 $2\times 2$ 蝶形更新（局部 $y$ 指数恒为非负的 $3-c_{\mathrm{in}}$ 与 $2-c_{\mathrm{in}}$）；对固定 $(a,b)$ 单遍扫至 $c_{\max} = N+2-a-b$ 即可同时输出全部有效差分壳层的 $Q_{a,b,c}$。
* **多素数 31-bit 模运算 + 中国剩余定理（CRT）替代 $27N^2$-bit 大整数打包**：
  摒弃原论文附录 B 中 $y = 2^{9N}$ 造成的 $27N^2$-bit 大整数运算，改在 $\lceil(N\log_2 108 + 2)/30.9\rceil$ 个 31-bit 素数（$N=12$ 仅需 **3 个素数**）与 $3N$ 个标量求值点 $y_0 \in \mathbb{F}_p$ 上用紧凑 `int32` 数组做无锁多核并行（`numba.prange`），单线程内存占用降低 $3N$ 倍，再经模 Newton 插值与 CRT 逐比特精确还原 $\mathbb{Z}[y]$。
* **稀疏受限汉明权重剪枝 — $\exp(O(N\log N))$（`Tier 3`）**：
  利用螺旋波前严格不变量 $k = \mathrm{popcount}(\mathrm{mask}) \le s \le N$（结合 Gosper 组合枚举与首层动态自旋上限 `cur_max_s = min(N, z*M + i + 1)`），仅对 $k \le N$ 的有效掩码分配长度 $N-k+1$ 的切片，将最坏状态数从 $(N+1)2^{\lfloor N^2/9\rfloor} = \exp(\Theta(N^2))$ 严格压缩为：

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
   - 利用三维连通团簇在三个坐标平面投影的连通跨度下界，严格证明 $\mathrm{ord}_y L_A(1, y) \ge 2(r_1 + r_2 + r_3) - 3$。
   - 直接固定 $t = 1$（零磁场）后，有限壳层所需盒子周长从原论文途径的 $a + b + c \le \lfloor(S_{\max}/3)^{3/2}\rfloor + 2$（$S_{\max}=25$ 时需 $24$）直接**折半**至 $M_{\mathrm{shell}} = \lfloor(S_{\max}+3)/2\rfloor = 14$，最大横截面面积 $ab$ 缩小约 **4 倍**，且完全消去 $t$ 多项式维度（内层蝶形仅含纯整数加减法、零乘除取模），仅需 **`3.0 s` 即从第一性原理精确算出 $[y^3 \dots y^{25}](\psi_{\mathrm{3D}} - 3K)$ 全部有理系数**（相当于 $\mathrm{Pal}_{24}$ 的低温深度）。
2. **Gauss–Witt 模形式风格 Euler 无穷乘积整数谱（`compute_euler_product_exponents`）**：
   - 严格证明并在 $y^3 \dots y^{25}$ 上验证：自由能展开中的所有分数分母（如 $-7/2, 313/3, -9847/4, 346966/5, -17588511087/8$）在 Euler 乘积分解下**100% 精确消去为纯整数指数**：

$$\exp\big(\psi_{\mathrm{3D}}(y, 0) - 3K\big) = \prod_{k=3}^{\infty} (1 - y^k)^{-c_k}, \qquad c_k \in \mathbb{Z}$$

   - 发现 **严格奇偶交替律**：对 $5 \le k \le 25$ 所有阶数恒有 $\mathrm{sgn}(c_k) = (-1)^{k-1}$（$c_3=+1, c_5=+3, c_6=-4, c_7=+15, \dots, c_{25}=+7110521070$），且 $|c_k| \sim C k^{-1} |y_-|^{-k}$ 的增长率直接定位出复 $y$ 平面上比物理相变点 $y_c = 0.41205$ 更靠近原点的**非物理负轴/复奇点 $|y_-| \approx 0.296$**（图 B）。
3. **精确模域 D-finite 线性与 D-algebraic 非线性微分方程零空间扫描（`search_linear_ode_nullspace` / `search_nonlinear_dalgebraic_nullspace`）**：
   - 在 61 位梅森素数域 $\mathbb{F}_{2^{61}-1}$ 上配合高阶留出集（holdout）外推检验：搜索器自动锁定二维 Onsager 零场级数的精确 3 阶超定 Fuchsian 微分方程（63 个方程上零空间维数稳定为 1），而在三维 25 阶低温级数与 16 阶高温级数可检验的全部 $(r, d)$ 网格上，所有线性及二次非线性（Riccati / Chazy 型）候选矩阵**全部保持满列秩（零超定解）**。
4. **PSLQ 封闭临界常数与有理临界指数审计（`audit_closed_form_conjectures`）**：
   - 检验历史封闭临界点猜想（均偏离蒙特卡洛基准 $> 9.5\times 10^4 \sigma$），并发现**分母 $q < 200$ 的所有有理数候选 $\alpha = p/q$**（最优为 $12/109$）均已被共形自举结果 $\alpha = 0.11008708(35)$ 以 **$> 13.3\sigma$** 排除——从实验数学角度解释了为何经典代数簇周期积分（Picard–Fuchs 方程必给出有理临界指数）无法直接描述三维零场临界奇点。
5. **全温区 $C^1$ 连续 Euler 共形 + Wegner–Darboux 封闭解析代理公式（`GlobalZeroFieldSurrogate`）**：
   - 针对低温级数在 $y > |y_-| \approx 0.296$（即 $T^* > 3.3$）发散爆炸的核心障碍，引入 **Euler 共形变换** $\tilde{w} = \frac{2y}{y + y_c} \in (0, 1]$，将非物理奇点 $y_- \approx -0.296$ 推远至单位圆外 $\tilde{w} \approx -6.4$，使原本在 $T_c$ 处剧烈震荡发散的低温系数瞬间转化为**全正且按临界幂律 $k^{-2.89}$ 平滑单调衰减的收敛序列**（图 A）。
   - 将精确 $v^0\dots v^{32}$ 高温系数、精确 $y^0\dots y^{23}$ 低温液滴系数、主奇异项 $(1-z)^{2-\alpha}$ 与 Wegner 汇合修正 $(1-z)^{2-\alpha+\Delta}$、普适振幅比 $A_+/A_- = 0.5365$ 及临界点精确 $C^1$ 连续性融合为一个显式初等+分数幂封闭公式，在 $T^* \in [1.6, 8.0]$ 全温区与精确级数 `[11/11]` & `[7/7]` Padé 延拓的比热相对偏差仅 **`0.0000%`–`0.47%`**（图 C）。

---

### 4. 极限推进（Push Limit）的精度天花板分析与最优技术路线

如果在单台现代高性能工作站（如 32 线程 CPU + 64 GB 内存 + 24 GB 显存 GPU，结合 $D_4 / \mathbb{Z}_2^2$ 截面群对称约化与连通跨度剪枝）上把精确级数推到硬件极限，各阶数能推到多高？各个物理量的**理论与数值精度天花板**分别是多少？

#### A. 单工作站可达精确阶数上限

| 目标精确级数 | 当前已实现基线（耗时） | 单机极限优化手段（GPU 蝶形核 + 对称群约化 + 跨度亏格剪枝） | 单工作站可达阶数上限 |
| :--- | :--- | :--- | :--- |
| **全磁场双变量多项式 $\mathrm{Pal}_n(y)$** | $N = 12$（CPU `11.1 s`） | $D_4$ 截面 8 重对称 + CUDA 显存并行蝶形核 $\to$ 连通跨度亏格剪枝（Span-deficit pruning） | 纯波前 **$N \approx 16\text{–}18$**；加连通跨度剪枝 **$N \approx 24\text{–}30$** |
| **零场低温精确级数 $F_{\mathrm{LT}}(y)$** | $y^{25}$（CPU `3.0 s`，最大截面 $4\times 5$） | $y^{29}$ 最大截面仅 $5\times 5$（$D_4$ 约化后 $< 500\text{ MB}$）；$y^{31}$ 最大截面 $5\times 6$（$\mathbb{Z}_2^2$ 约化后 $\approx 32\text{ GB}$） | **$y^{29}$（GPU 秒级）至 $y^{31\text{–}35}$（64 GB 内存小时级）** |
| **零场高温精确级数 $F_{\mathrm{HT}}(v)$** | $v^{12}$ 自算 + $v^{32}$ 引用 | 偶子图欧拉割偶性界（$a + b + c \le k_{\mathrm{HT}} + 3$）自算校验 + 文献公开精确表（Arisue & Tabata） | 本机独立自算 **$v^{32\text{–}36}$**；结合公开精确系数表 **$v^{46}$** |

#### B. 不同物理量的真实精度天花板（对比蒙特卡洛与共形自举）

| 物理量 / 温区 | Push Limit 后的精度上限 | 相比蒙特卡洛（MC）与共形自举（Bootstrap）的地位 | 决定天花板的数学物理机制 |
| :--- | :--- | :--- | :--- |
| **1. 非临界区自由能与磁化强度**（$\lvert T - T_c\rvert / T_c \ge 10\%$ 或外场 $\lvert h\rvert \ge 0.05$） | **$16\text{–}30+$ 位有效数字**（$10^{-16} \sim 10^{-30}$） | **全面超越 MC 与张量网络**（MC 统计涨落通常受限于 $10^{-5}\sim 10^{-6}$） | 严格处于解析收敛域内部，Gauss/Padé/Beta 加速器呈**指数收敛**，仅受 `Decimal` 浮点字长限制 |
| **2. 临界点绝对自由能 $\psi(K_c)$ 与临界熵 $S(T_c)/k_B$** | **$10\text{–}12$ 位有效数字**（$\sim 10^{-11}$） | **显著优于 MC**（MC 测绝对自由能/熵需跨温区热力学积分，极难超 6–7 位） | 自由能主奇异项 $(1 - z)^{2-\alpha} \approx (1 - z)^{1.89}$ 系数按 $k^{-2.89}$ 快速衰减，微分逼近极稳健 |
| **3. 临界内能 / 最近邻自旋关联 $\langle\sigma_i\sigma_j\rangle_c = \frac{1}{3}\psi'(K_c)$** | **$7\text{–}8$ 位有效数字**（$\sim 5 \times 10^{-8}$） | **追平世界纪录级簇 MC**（$L = 1024$ MC 为 `0.3302022(5)`） | 求一阶导数后奇异项降为 $(1 - z)^{1-\alpha} \approx (1 - z)^{0.89}$，系数衰减放缓一阶（$k^{-1.89}$） |
| **4. 简立方临界点 $K_c = J/(k_B T_c)$**<br>*(a) 纯级数无偏外推*<br>*(b) 注入自举普适指数先验* | *(a)* **$6.5\text{–}7.5$ 位**（$\sim 0.3\text{ ppm}$）<br>*(b)* **$8\text{–}9$ 位**（$\sim 0.01\text{ ppm}$） | *(a)* 略逊于顶级 MC（`0.02 ppm`）<br>*(b)* **有望追平甚至刷新世界纪录级 MC** | 无偏拟合受限于 **Wegner 汇合奇异性简并墙**；注入自举精确普适指数可消除主导系统漂移 |
| **5. 普适临界指数（如比热指数 $\alpha$）** *（纯晶格级数无偏提取）* | **仅 $3\text{–}4$ 位有效数字**（$\alpha \approx 0.1101 \pm 0.0004$） | **落后三维共形自举 2–3 个量级**（Bootstrap 已达 **7.5 位**：`0.11008708(35)`） | $\alpha \approx 0.11$ 尖点极弱，被光滑解析背景掩盖且与修正指数 $\Delta_1$ 强共线退化 |

#### C. 为什么纯级数无偏提取临界指数存在硬天花板？（Wegner 汇合奇异性墙）

在临界点 $u \to u_c^-$ 附近，晶格热力学量由无穷串重整化群无关算符叠加而成：

$$f(u) \sim A_0 \left(1 - \frac{u}{u_c}\right)^{-\zeta} \left[ 1 + a_1 \left(1 - \frac{u}{u_c}\right)^{\Delta_1} + a_2 \left(1 - \frac{u}{u_c}\right)^{2\Delta_1} + a_3 \left(1 - \frac{u}{u_c}\right)^{1} + a_4 \left(1 - \frac{u}{u_c}\right)^{\Delta_2} + \cdots \right] + B_{\mathrm{reg}}(u).$$

即使推到 $N \approx 45$ 阶，纯级数无偏拟合仍面临两重固有病态退化：
1. **$\alpha$–$\Delta_1$ 强共线退化**：领头修正指数 $\Delta_1 = \omega\nu \approx 0.5233$ 使 $N^{-\Delta_1} \approx 45^{-0.5233} \approx 0.136$ 衰减极慢；修正指数仅偏移 $\pm 0.03$ 即可引起 $\alpha$ 漂移 $\pm 0.0011$。
2. **$2\Delta_1 \approx 1$ 指数碰撞**：二次谐波 $2\Delta_1 \approx 1.0466$ 与首项整数解析修正指数 $1.0000$ 仅相差 **$0.047$**，有限阶离散系数中分离 $k^{-2.0466}$ 与 $k^{-2.0000}$ 的线性逆问题条件数呈指数发散。

#### D. 最具价值的破局路线：“共形自举锁定的高阶精确晶格级数（Bootstrap-Locked Exact Series）”

三维共形自举直接在连续极限不动点上给出了 7–8 位有效数字的**普适临界指数**（$\alpha = 0.11008708(35)$，$\gamma = 1.2370755(5)$，$\Delta_1 = \omega\nu = 0.52328(9)$），但**完全无法计算任何晶格非普适物理量**（$K_c$、临界自由能 $\psi(K_c)$、临界熵、临界振幅 $A_\pm$ 及全温区具体状态方程）。将共形自举的精确普适指数作为固定先验锁入高阶（$y^{29+} / v^{46}$）非齐次微分逼近器与双点 Euler 共形封闭公式中，正是冲击三维简立方非普适物理量最高精度基准的黄金路线。

---

### 5. 极限推进（Push Limit）实战结果：RTX 4090 CUDA + 32 核并行与亚 ppm 级临界温度突破（`src/push_limit_engines.py`、`src/critical_precision_analyzer.py`）

![极限推进临界温度亚 ppm 级收敛与 GPU 三元组低温 y^29 精确整数谱](results/fig4_push_limit_tc_precision.png)

在本机单工作站（**NVIDIA GeForce RTX 4090 24 GB 显存 + 32 线程 CPU + 64 GB 内存**）上执行极限推进实战后，我们一方面将三套第一性原理精确级数全部推进至 $5\times 5$（$M = 25$）截面极限，另一方面通过盲留出集优选的 **2025 共形自举双指数锁定**一举击穿了临界温度的 `1 ppm` Wegner 奇异性墙：

#### A. 第一性原理精确级数实测里程碑

1. **GPU 零场低温三元组（3-Jet）直算引擎推进至 $y^{29}$（RTX 4090 耗时 `152.1 s`）**：
   - 利用割周长 $p_G$ 的次模性与 Möbius 连通支撑覆盖定理，严格证明三维投影跨度界 $\mathrm{ord}_y L_A(t, y) \ge 2(r_1 + r_2 + r_3) - 3$ 对**任意阶磁场导数**恒成立；在 29-bit 素数域（原生 `int32` 零溢出、峰值显存稳控在 `15.1 GB < 24 GB`）上用零额外内存分配的 7D 步幅视图传播三阶截断流 $Q_{abc}(1+\varepsilon, y) \equiv Q_0(y) + Q_1(y)\varepsilon + Q_2(y)\varepsilon^2 \pmod{\varepsilon^3}$，**单遍同时从第一性原理精确算出三套 29 阶低温级数**（等效于 $\mathrm{Pal}_{30}$ 的低温深度）：
     - 零场约化自由能：$[y^{29}](\psi_{\mathrm{3D}}(y, 0) - 3K) = 800\,606\,679\,471$
     - 零场自发磁化强度：$[y^{29}]\,m_{\mathrm{sp}}(y) = -18\,918\,470\,423\,736$（前低阶与 Sykes–Essam–Gaunt 1965 完全吻合，并一路推至 $y^{29}$）
     - 有序相（`+` 纯态）零场磁化率：$[y^{29}]\,\chi_{2,\mathrm{LT}}^+(y) = 447\,215\,127\,845\,208$
   - **Gauss–Witt Euler 整数谱奇偶交替律验证至 $k = 29$**：对全部 $5 \le k \le 29$ 严格保持 $\mathrm{sgn}(c_k) = (-1)^{k-1}$（$c_{26} = -23\,065\,955\,826$，$c_{27} = +75\,045\,653\,088$，$c_{28} = -244\,806\,881\,325$，$c_{29} = +800\,606\,679\,471$）；同时对 $\chi_{2,\mathrm{LT}}^+(y)$ 的有理微分逼近极点谱直接解析出复 $y$ 平面内部屏蔽物理临界点 $y_c = 0.41205$ 的非物理复奇点簇（$\lvert y\rvert \approx 0.232, 0.285, 0.341 < y_c$）。
   - **更高阶微分超越性验证**：在 29 阶低温级数与 23 阶（$v^{46}$）高温精确级数上，$\mathbb{F}_{2^{61}-1}$ 模域线性 D-finite 与二次非线性 D-algebraic 零空间扫描均保持满列秩（**零**超定微分方程解）。
2. **GPU 高温欧拉偶子图（Eulerian-Parity）第一性原理直算引擎推进至 $v^{26}$（RTX 4090 耗时 `38.4 s`）**：
   - 在自由边界盒子（$a + b + c \le 16$）上仅追踪 1 比特顶点度数奇偶性 $\bmod\,2$，每层以 $O(1)$ 直接读取 `dp[0]` 即得闭合偶子图生成多项式，**100% 独立复现并逐比特核验了 Arisue & Fujiwara（`hep-lat/0209002`）前 26 阶高温自由能有理系数**（至 $[u^{13}]F_{\mathrm{HT}} = 4\,437\,596\,650\,548$）。
3. **32 核稀疏双变量多项式推进至 $\mathrm{Pal}_1(y) \dots \mathrm{Pal}_{14}(y)$（耗时 `805.9 s`，内存仅占 `8.1 GB`）**：
   - 完整生成 $G_1\dots G_{14}$ 与 $\mathrm{Pal}_1\dots\mathrm{Pal}_{14}$ 精确整数系数（`results/exact_polynomials_N14.json`），提取出的高温磁化率与 OEIS `A002913` 至 $[v^{14}]\chi_2 = 3\,973\,784\,886$ 逐比特完全一致。

#### B. 双口径临界温度 $T_c^* = k_B T_c / J$ 与热力学临界常数最终精度基准表

我们严格区分**口径 A（100% 纯本机从零自算级数，不引入任何外部系数表）**与**口径 B（本机低阶逐比特核验 + 公开精确整数/有理数高阶表 $\chi_2$ 至 $v^{32}$ [OEIS `A002913`] 与 $F_{\mathrm{HT}}$ 至 $v^{46}$ [`hep-lat/0209002`] + 完全盲于蒙特卡洛的留出集模型选择 + 2025 三维共形自举精确指数 $\gamma = 1.23707551(30), \alpha = 0.11008708(35), \Delta_1 = 0.52328(9)$ 锁定）**：

| 物理量 / 评估口径 | 本项目 Push Limit 实测结果 | 世界纪录级基准（$1024^3$ Wolff MC / 原论文 34 阶表 2） | 相对偏差 / 有效精度评估 |
| :--- | :--- | :--- | :--- |
| **$T_c^*$ — 口径 A（100% 纯本机从零自算：$\mathrm{Pal}_{14} + v^{26} + y^{29}$）** | **`4.511374(162)`** | `4.51152326(10)` *（Ferrenberg 等 2018 MC）* | **`33.0 ppm`**（与 MC 在 $0.92\sigma$ 内一致，纯自算达 **~5 位有效数字**） |
| **$T_c^*$ — 原论文 Table 2 基线（34 阶级数 + 过时 $\Delta_1 = 0.504$）** | *（原论文报告值：`4.51151873`）* | `4.51152326(10)` *（Ferrenberg 等 2018 MC）* | **`-1.003 ppm`**（**6.0 位有效数字**；受限于 2002 年旧修正指数 `0.504`） |
| **$T_c^*$ — 口径 B（核验精确 $v^{32}$ $\chi_2$ + 盲选 2025 共形自举双指数锁定）** | **`4.51152361(92)`** | `4.51152326(10)` *（Ferrenberg 等 2018 MC）* | **`+0.079 ppm`**（**比原论文 34 阶结果准 `12.7` 倍**；与 $1024^3$ MC 在 $0.39\sigma$ 内吻合，达 **~7.5–8 位有效数字**） |
| **简立方临界耦合 $K_c = J/(k_B T_c)$（口径 B）** | **`0.221654609(45)`** | `0.221654626(5)` *（Ferrenberg 等 2018 MC）* | **`-0.079 ppm`**（绝对偏差仅 $-1.7 \times 10^{-8}$） |
| **临界点无量纲压强 $\psi_{\mathrm{3D}}(K_c, 0)$**<br>*（$v^{46}$ 二阶自举双根锁定 Frobenius IDA 闭式尾项积分）* | **`0.777850031(45)`**<br>*（固定 $K_c^{\mathrm{MC}}$ 时：**`0.77785004830(49)`**）* | *（MC 无法单点直测，需跨全温区积分）* | **8–10+ 位有效数字** *（固定 $K_c$ 时逼近器内禀离散度仅 **`3.5e-10`**，达 10.3 位）* |
| **临界最近邻自旋关联 $\langle\sigma_i\sigma_j\rangle_c = \frac{1}{3}\psi'(K_c)$** | **`0.33020243(53)`** | `0.3302022(5)` *（Ferrenberg 等 2018 MC）* | **绝对差仅 `+2.3e-7`**（与 $1024^3$ 世界纪录 MC 在 $0.33\sigma$ 内一致，**~7 位有效数字**） |
| **临界点单自旋熵 $S(T_c)/k_B = \psi(K_c) - 3K_c\langle\sigma_i\sigma_j\rangle_c$** | **`0.55827736(35)`** | *（MC 热力学积分瓶颈量）* | **~7 位有效数字**（$\pm 3.5 \times 10^{-7}$） |
| **非临界区高精度基准（无序相 $K = 0.10$ / 有序相 $K = 0.60$）** | `0.70844189208207314878...`<br>`1.800763709818541852...` | 级数末项严格截断界 $< 1.2\times 10^{-21}$ / $< 4.8\times 10^{-19}$ | **18–20+ 位严格认证有效数字**（仅靠精确级数直算） |

---

## 目录结构与快速复现

```text
├── pyproject.toml                       # 项目配置与 pytest 选项
├── requirements.txt                     # 依赖列表 (numpy, scipy, numba, matplotlib, pytest; 可选 torch CUDA)
├── LICENSE                              # MIT 开源许可证
├── README.md                            # 英文文档 (English Documentation)
├── README_zh.md                         # 中文文档
├── src/
│   ├── tier0_galois_trace.py            # Kummer 迹与分圆范数参考实现 O(q^V)
│   ├── tier1_naive_layer_tm.py          # 朴素有限壳层稠密逐层转移矩阵 O(4^{N^2/9})
│   ├── tier2_3_helical_sparse_tm.py     # 稠密 O(2^{N^2/9}) 与稀疏 exp(O(N log N)) 螺旋蝶形 TM + CRT
│   ├── tier4_animal_cluster.py          # 单指数 exp(O(N)) O_h-对称连通动物 + 快速子集 Zeta 引擎
│   ├── series_acceleration.py           # Gauss/Radau 严格认证上下界与 Arcsine-Beta 奇异性消去
│   ├── zero_field_explorer.py           # 零场 y^25 直算、Euler 整数谱、ODE/PSLQ 探测与全温区封闭公式
│   ├── push_limit_engines.py            # RTX 4090 CUDA 低温 y^29 三元组、高温 v^26 欧拉核与 Pal_14 极限引擎
│   └── critical_precision_analyzer.py   # 盲留出集 2025 共形自举锁定 Tc* 与二阶 Frobenius IDA 临界常数提取器
├── tests/
│   ├── test_exact_equivalence.py        # Tier 0-4 逐比特整数等价性、OEIS 多立方体计数与上下界严格性测试
│   ├── test_zero_field_explorer.py      # 零场直算、Gauss-Witt 整性、2D/3D 微分方程对照与全局代理公式测试
│   └── test_push_limit.py               # GPU==CPU 三元组/欧拉核/Pal 等价性与亚 ppm 临界温度精度测试
├── scripts/
│   ├── run_benchmarks.py                # 一键复现复杂度基准、N=12 精确多项式与图 1-2
│   ├── run_zero_field_exploration.py    # 一键复现 y^25 零场未知解析结构探索实验与图 3
│   └── run_push_limit.py                # 一键复现 y^29 / v^26 / Pal_14 极限推进实验与图 4
└── results/
    ├── exact_polynomials_N12.json       # 前 12 阶精确整数多项式 G_m, Pal_n 及高/低温级数归档
    ├── exact_polynomials_N14.json       # 前 14 阶精确整数多项式 G_m, Pal_n 及自算磁化率 chi_2, chi_4 归档
    ├── benchmark_metrics.json           # 完整计时、状态空间压缩率与收敛误差数据
    ├── zero_field_discovery_results.json # y^25 精确低温级数、Euler 指数 c_3..c_25、ODE/PSLQ 及全局公式参数
    ├── push_limit_results.json          # y^29 低温三元组精确级数、c_3..c_29、双口径 Tc* 与临界常数完整数据
    ├── fig1_generation_complexity.png   # 系数生成耗时与波前状态压缩对比图
    ├── fig2_zero_field_acceleration.png # 零场无序相/有序相收敛加速对比图
    ├── fig3_zero_field_exploration.png  # 复奇点共形一致化、Gauss-Witt Euler 谱与全温区封闭比热曲线
    └── fig4_push_limit_tc_precision.png # 亚 ppm 级临界温度突破 Wegner 墙与 GPU 三元组 y^29 精确整数谱图
```

### 运行命令

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行全部 14 项单元测试
python -m pytest -v

# 3. 复现复杂度基准、零场未知结构探索与 Push Limit 极限推进实验（含图 1-4）
python scripts/run_benchmarks.py
python scripts/run_zero_field_exploration.py
python scripts/run_push_limit.py               # 默认优先复用已校验的 N=14/y^29 精确表缓存；传入 --recompute 可从零重跑 GPU/32 核直算
```

---

## 开源许可

本项目采用 [MIT License](LICENSE) 开源发布。
