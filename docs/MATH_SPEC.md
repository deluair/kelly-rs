# Mathematical Specification (`kelly-rs`)

**Crate prefix:** `kelly` (`kelly-core`, `kelly-cli`)  
**Scope:** Equal Risk Contribution (ERC) & General Risk Budgeting, Hierarchical Risk Parity (HRP), Multi-Asset Fractional Kelly Growth-Optimal Allocation, Ledoit-Wolf & Oracle Approximating Covariance Shrinkage, and Purged/Embargoed Walk-Forward Backtesting with Statistical Inference.  
**Precision Target:** IEEE-754 `f64`; parity tolerance $\le 10^{-9}$ against independent double-precision reference implementations on ERC weights and risk contributions, HRP weights, Ledoit-Wolf shrinkage intensity and covariance entries, and Kelly weights and growth rates.

---

## 1. Notation, Return Conventions, and Numerical Foundations

### 1.1 Matrix Dimensions and Return Conventions

Let $N \ge 1$ denote the number of risky assets and $T \ge 2$ denote the number of discrete time observations.

- **Simple (arithmetic) return matrix:** $R \in \mathbb{R}^{T \times N}$ with row $t \in \{1, \dots, T\}$ denoted $r_t^\top \in \mathbb{R}^{1 \times N}$ and entry $r_{t,i} = P_{t,i}/P_{t-1,i} - 1 > -1$.
- **Risk-free rate vector:** $r_f \in \mathbb{R}^T$ (or scalar constant $r_f > -1$ per period). Excess return vector at time $t$ is $\tilde{r}_t = r_t - r_{f,t}\mathbf{1}_N \in \mathbb{R}^N$.
- **Portfolio weight vector:** $w \in \mathbb{R}^N$ on risky assets, with residual risk-free cash weight $w_0 = 1 - \mathbf{1}_N^\top w$.
- **Simple vs. log returns:** Cross-sectional portfolio returns aggregate linearly ONLY in simple returns:
  $$R_{p,t}(w) = w_0 r_{f,t} + w^\top r_t = r_{f,t} + w^\top \tilde{r}_t.$$
  Log returns $\ell_{t,i} = \ln(1 + r_{t,i})$ are additive across time but NOT linear across assets ($\ln(1 + w^\top r_t) \ne w^\top \ell_t$). All portfolio return series, covariance estimators (unless explicitly fed log returns by caller), and exact Kelly log-wealth growth objectives operate on simple net returns $r_{t,i} > -1$.
- **Simplex and box sets:**
  $$\Delta_N = \left\{w \in \mathbb{R}^N : w_i \ge 0,\; \mathbf{1}_N^\top w = 1\right\}, \qquad \Delta_N^\circ = \left\{w \in \mathbb{R}_{++}^N : \mathbf{1}_N^\top w = 1\right\}.$$
  $$\mathcal{B}(l, u) = \{w \in \mathbb{R}^N : l_i \le w_i \le u_i \;\forall i\}, \qquad \mathcal{C}_{=}(l, u, s) = \mathcal{B}(l, u) \cap \{w : \mathbf{1}_N^\top w = s\},$$
  $$\mathcal{C}_{\le}(l, u, L_{\max}) = \mathcal{B}(l, u) \cap \{w : \mathbf{1}_N^\top w \le L_{\max}\}.$$
- **Matrix storage:** Dense matrices $A \in \mathbb{R}^{m \times n}$ are stored in contiguous row-major `Vec<f64>` of length $m \cdot n$ with entry $A_{ij}$ at flat index $i \cdot n + j$.

### 1.2 Numerical Stability Primitives

1. **Compensated summation (Neumaier 1974):** For accumulating sums $\sum_{k=1}^M x_k$ with potentially large cancelling terms (e.g., long return series or inner products):
   $$t = s + x_k, \qquad c \leftarrow c + \begin{cases} (s - t) + x_k & |s| \ge |x_k|, \\ (x_k - t) + s & |s| < |x_k|, \end{cases} \qquad s \leftarrow t,$$
   returning $s + c$. This reduces summation error from $O(M \varepsilon_{\text{mach}})$ to $O(\varepsilon_{\text{mach}})$ even when $|x_k| > |s|$.
2. **Online mean and covariance (Welford 1962; Pébay 2008):** Single-pass centered accumulation for sample means and cross-products:
   $$\delta_t = r_t - \mu_{t-1}, \qquad \mu_t = \mu_{t-1} + \frac{\delta_t}{t}, \qquad \delta_t' = r_t - \mu_t, \qquad M_{2,t} = M_{2,t-1} + \delta_t (\delta_t')^\top,$$
   avoiding catastrophic cancellation in $\sum r_t r_t^\top - T \bar{r}\bar{r}^\top$. For two-pass batch covariance, compute $\hat{\mu}$ with Neumaier summation, center $X_{t,i} = r_{t,i} - \hat{\mu}_i$, and compute $S = \frac{1}{T - \nu} X^\top X$ with exact symmetry enforcement $S_{ji} = S_{ij}$.
3. **Log-sum-exp:** For vector $z \in \mathbb{R}^M$ with $m = \max_k z_k$,
   $$\mathrm{lse}(z) = m + \ln\!\left(\sum_{k=1}^M \exp(z_k - m)\right),$$
   preventing IEEE-754 overflow and underflow.
4. **Cholesky factorization ($A = L L^\top$, $A \in \mathbb{S}_{++}^N$):**
   For $j = 0, \dots, N-1$:
   $$L_{jj} = \sqrt{A_{jj} - \sum_{k=0}^{j-1} L_{jk}^2}, \qquad L_{ij} = \frac{1}{L_{jj}}\left(A_{ij} - \sum_{k=0}^{j-1} L_{ik} L_{jk}\right) \quad (i > j).$$
   Fails cleanly with `KellyError::NotPositiveDefinite` if the Schur pivot $A_{jj} - \sum_{k<j} L_{jk}^2 \le 0$ (or non-finite). Complexity: $\frac{1}{3}N^3 + O(N^2)$ flops.
5. **LU factorization with partial pivoting ($P A = L U$, $A \in \mathbb{R}^{N \times N}$):**
   At column $k$, select pivot row $p = \arg\max_{i \ge k} |A_{ik}|$. If $|A_{pk}| \le \tau_{\text{sing}} \|A\|_\infty$ (default $\tau_{\text{sing}} = 10^{-14}$), return `KellyError::SingularMatrix`. Complexity: $\frac{2}{3}N^3 + O(N^2)$ flops.
6. **Cyclic Jacobi symmetric eigendecomposition ($A = Q \Lambda Q^\top$, $A \in \mathbb{S}^N$):**
   Exact orthogonal Givens rotations annihilating off-diagonal $(p, q)$ via Rutishauser's cancellation-free formula:
   $$\tau = \frac{A_{qq} - A_{pp}}{2 A_{pq}}, \qquad t = \frac{\operatorname{sgn}(\tau)}{|\tau| + \sqrt{1 + \tau^2}}, \qquad c = \frac{1}{\sqrt{1 + t^2}}, \qquad s = t c,$$
   updating eigenvalues via $A'_{pp} = A_{pp} - t A_{pq}$, $A'_{qq} = A_{qq} + t A_{pq}$, $A'_{pq} = 0$, until $\max_{p < q} |A_{pq}| \le 10^{-15} \|A\|_F$. Eigenvalues are sorted in descending order $\lambda_1 \ge \dots \ge \lambda_N$. Used for condition number diagnostics $\kappa_2(A) = \lambda_1 / \lambda_N$ and spectral PSD projection $A_+ = Q \operatorname{diag}(\max(\lambda_i, \epsilon)) Q^\top$. Complexity: $O(N^3)$ per sweep (typically 5–10 sweeps for machine precision).

---

## 2. Covariance Estimation & Ledoit-Wolf Shrinkage

### 2.1 Sample Covariance & Degrees of Freedom

Given $R \in \mathbb{R}^{T \times N}$ ($T \ge 2$), let $\hat{\mu} = \frac{1}{T} R^\top \mathbf{1}_T \in \mathbb{R}^N$ and centered matrix $X = R - \mathbf{1}_T \hat{\mu}^\top \in \mathbb{R}^{T \times N}$. For degrees-of-freedom adjustment $\nu \in \{0, 1\}$ (`ddof`, requiring $T > \nu$):
$$S(\nu) = \frac{1}{T - \nu} X^\top X \in \mathbb{S}_+^N.$$

- **Standard unbiased sample covariance:** $\nu = 1$, $\mathbb{E}[S(1)] = \Sigma$.
- **MLE sample covariance:** $\nu = 0$, $S(0) = \frac{1}{T} X^\top X$.
- **Correlation and volatility decomposition:** $\sigma_i = \sqrt{\max(0, S_{ii})}$. For $\sigma_i > 0, \sigma_j > 0$,
  $$\rho_{ij} = \operatorname{clip}\!\left(\frac{S_{ij}}{\sigma_i \sigma_j},\; -1,\; 1\right), \qquad \rho_{ii} = 1.$$
  Zero-variance assets ($\sigma_i = 0$) trigger `KellyError::ZeroVarianceAsset` unless explicitly permitted by caller policy.

### 2.2 Exponentially Weighted Moving Covariance (EWMA)

For decay factor $\lambda \in (0, 1)$, define normalized exponential weights over $t = 1, \dots, T$ (with $t = T$ the most recent observation):
$$\omega_t = \frac{(1 - \lambda)\lambda^{T - t}}{1 - \lambda^T}, \qquad \sum_{t=1}^T \omega_t = 1.$$
Weighted mean $\hat{\mu}_{\text{ew}} = \sum_{t=1}^T \omega_t r_t$, effective sample size $T_{\text{eff}} = \left(\sum_{t=1}^T \omega_t^2\right)^{-1}$. With exact Bessel reliability-weight correction ($\nu = 1$):
$$S_{\text{ew}} = \frac{1}{1 - \sum_{t=1}^T \omega_t^2} \sum_{t=1}^T \omega_t (r_t - \hat{\mu}_{\text{ew}})(r_t - \hat{\mu}_{\text{ew}})^\top.$$
As $\lambda \to 1^-$, $\omega_t \to 1/T$ and $1 - \sum \omega_t^2 \to (T-1)/T$, recovering $S(1)$ identically. For MLE ($\nu = 0$), omit the $(1 - \sum \omega_t^2)^{-1}$ factor.

### 2.3 Ledoit-Wolf Linear Shrinkage Toward Scaled Identity (Ledoit & Wolf 2004a)

Let $X \in \mathbb{R}^{T \times N}$ be the centered return matrix and $S = \frac{1}{T} X^\top X$ (MLE divisor $t = T$, matching Ledoit & Wolf 2004a and `sklearn.covariance.LedoitWolf`; an optional `ddof = 1` mode scales $t = T - 1$ consistently across $S$ and $\bar{b}^2$).

Define the normalized Frobenius inner product $\langle A, B \rangle = \frac{1}{N} \operatorname{tr}(A B^\top)$ and norm $\|A\|_N^2 = \frac{1}{N} \|A\|_F^2$.

1. **Shrinkage target (spherical / scaled identity):**
   $$m = \langle S, I_N \rangle = \frac{1}{N} \operatorname{tr}(S), \qquad F_{\text{id}} = m I_N.$$
2. **Sample-to-target squared distance:**
   $$\hat{d}^2 = \|S - m I_N\|_N^2 = \frac{1}{N} \|S - m I_N\|_F^2 = \frac{1}{N}\sum_{i=1}^N \sum_{j=1}^N (S_{ij} - m \delta_{ij})^2.$$
3. **Asymptotic variance estimate of $S$:**
   $$\bar{b}^2 = \frac{1}{T^2} \sum_{k=1}^T \|x_k x_k^\top - S\|_N^2 = \frac{1}{N T^2} \sum_{k=1}^T \|x_k x_k^\top - S\|_F^2.$$
   When $S = \frac{1}{T} X^\top X$, expanding the Frobenius norm yields the exact identity:
   $$\sum_{k=1}^T \|x_k x_k^\top - S\|_F^2 = \sum_{k=1}^T \|x_k\|_2^4 - 2\sum_{k=1}^T x_k^\top S x_k + T \|S\|_F^2 = \sum_{k=1}^T \|x_k\|_2^4 - T \|S\|_F^2,$$
   because $\sum_{k=1}^T x_k^\top S x_k = \operatorname{tr}\!\left(S \sum_k x_k x_k^\top\right) = T \operatorname{tr}(S^2) = T \|S\|_F^2$.
   For general $\nu \in \{0, 1\}$ with $t = T - \nu$ and $S = \frac{1}{t} X^\top X$, compute directly (or via $\sum_k \|x_k\|_2^4 - 2 t \|S\|_F^2 + T \|S\|_F^2$) and clamp from below at $0$ for numerical safety.
4. **Optimal shrinkage intensity and shrunk covariance:**
   $$\hat{b}^2 = \min(\bar{b}^2, \hat{d}^2), \qquad \hat{\delta}_{\text{id}}^* = \begin{cases} 0 & \hat{d}^2 = 0, \\ \dfrac{\hat{b}^2}{\hat{d}^2} \in [0, 1] & \hat{d}^2 > 0, \end{cases}$$
   $$\hat{\Sigma}_{\text{LW-id}} = \hat{\delta}_{\text{id}}^* \, m I_N + (1 - \hat{\delta}_{\text{id}}^*) S.$$

**Complexity:** $O(T N^2)$ to form $S$ plus $O(T N + N^2)$ for $\hat{\delta}_{\text{id}}^*$.

### 2.4 Ledoit-Wolf Linear Shrinkage Toward Constant Correlation (Ledoit & Wolf 2004b)

Let $X \in \mathbb{R}^{T \times N}$ be the centered return matrix, $t = T - \nu$ (where Wolf's reference `covCor.m` uses $t = T - 1$ for demeaned returns and $t = T$ for zero-mean returns; configurable via `DofConvention`), and $S = \frac{1}{t} X^\top X$ with diagonal variances $s_{ii} = S_{ii} > 0$.

1. **Constant-correlation target $F_{\text{cc}} \in \mathbb{S}^N$:**
   Compute sample correlations $r_{ij} = S_{ij} / \sqrt{s_{ii} s_{jj}}$ and average off-diagonal correlation:
   $$\bar{r} = \begin{cases} 1 & N = 1, \\ \dfrac{2}{N(N-1)} \sum_{i=1}^{N-1} \sum_{j=i+1}^{N} r_{ij} & N \ge 2. \end{cases}$$
   Define $F_{\text{cc}}$ by:
   $$(F_{\text{cc}})_{ii} = s_{ii}, \qquad (F_{\text{cc}})_{ij} = \bar{r}\sqrt{s_{ii} s_{jj}} \quad (i \ne j).$$
   Note that $F_{\text{cc}} = D^{1/2}\big((1 - \bar{r}) I_N + \bar{r} \mathbf{1}_N \mathbf{1}_N^\top\big) D^{1/2}$ ($D = \operatorname{diag}(s_{11}, \dots, s_{NN})$), which is strictly positive definite iff $s_{ii} > 0\;\forall i$ and $-\frac{1}{N-1} < \bar{r} < 1$.
2. **Squared Frobenius misspecification distance $\hat{\gamma}$:**
   $$\hat{\gamma} = \|F_{\text{cc}} - S\|_F^2 = \sum_{i=1}^N \sum_{j \ne i} \big((F_{\text{cc}})_{ij} - S_{ij}\big)^2.$$
3. **Asymptotic variance sum $\hat{\pi}$:**
   $$\hat{\pi}_{ij} = \frac{1}{t} \sum_{k=1}^T \big(x_{k,i} x_{k,j} - S_{ij}\big)^2, \qquad \hat{\pi} = \sum_{i=1}^N \sum_{j=1}^N \hat{\pi}_{ij}.$$
   Notice the matrix factorization speedup: letting $Y_{k,i} = x_{k,i}^2$,
   $$\sum_{k=1}^T x_{k,i}^2 x_{k,j}^2 = (Y^\top Y)_{ij},$$
   so when $S = \frac{1}{t} X^\top X$:
   $$\hat{\pi}_{ij} = \frac{1}{t}(Y^\top Y)_{ij} - 2 S_{ij}^2 + \frac{T}{t} S_{ij}^2 = \frac{1}{t}(Y^\top Y)_{ij} - \left(2 - \frac{T}{t}\right) S_{ij}^2$$
   (which simplifies to $\frac{1}{T}(Y^\top Y)_{ij} - S_{ij}^2$ for $t = T$). Computing via $Y^\top Y$ reduces $\hat{\pi}$ to a single $N \times N$ symmetric rank-$T$ update in $O(T N^2)$.
4. **Asymptotic covariance sum $\hat{\rho}$ (Ledoit & Wolf 2004b, Appendix B):**
   By the first-order delta method applied to $(F_{\text{cc}})_{ij} = \bar{r} s_{ii}^{1/2} s_{jj}^{1/2}$:
   $$\hat{\vartheta}_{ii,ij} = \frac{1}{t} \sum_{k=1}^T (x_{k,i}^2 - s_{ii})(x_{k,i} x_{k,j} - S_{ij}) = \frac{1}{t} \sum_{k=1}^T x_{k,i}^3 x_{k,j} - \left(2 - \frac{T}{t}\right) s_{ii} S_{ij},$$
   $$\hat{\vartheta}_{jj,ij} = \frac{1}{t} \sum_{k=1}^T (x_{k,j}^2 - s_{jj})(x_{k,i} x_{k,j} - S_{ij}) = \frac{1}{t} \sum_{k=1}^T x_{k,j}^3 x_{k,i} - \left(2 - \frac{T}{t}\right) s_{jj} S_{ij}.$$
   Notice $\hat{\vartheta}_{ii,ij} = \frac{1}{t} (Z^\top X)_{ij} - (2 - T/t) s_{ii} S_{ij}$ where $Z_{k,i} = x_{k,i}^3$, and $\hat{\vartheta}_{jj,ij} = \hat{\vartheta}_{ii,ji}$ (transpose!). Thus:
   $$\hat{\rho} = \sum_{i=1}^N \hat{\pi}_{ii} + \frac{\bar{r}}{2} \sum_{i=1}^N \sum_{j \ne i} \left( \sqrt{\frac{s_{jj}}{s_{ii}}}\,\hat{\vartheta}_{ii,ij} + \sqrt{\frac{s_{ii}}{s_{jj}}}\,\hat{\vartheta}_{jj,ij} \right).$$
5. **Optimal shrinkage intensity and shrunk covariance:**
   $$\hat{\kappa} = \frac{\hat{\pi} - \hat{\rho}}{\hat{\gamma}}, \qquad \hat{\delta}_{\text{cc}}^* = \begin{cases} 0 & \hat{\gamma} = 0, \\ \operatorname{clip}\!\left(\dfrac{\hat{\kappa}}{t},\; 0,\; 1\right) & \hat{\gamma} > 0, \end{cases}$$
   $$\hat{\Sigma}_{\text{LW-cc}} = \hat{\delta}_{\text{cc}}^* F_{\text{cc}} + (1 - \hat{\delta}_{\text{cc}}^*) S.$$

**Complexity:** $O(T N^2)$ total time, $O(N^2 + T N)$ space.

### 2.5 Oracle Approximating Shrinkage (OAS, Chen et al. 2010)

For Gaussian observations shrunk toward $F_{\text{id}} = \frac{\operatorname{tr}(S)}{N} I_N$ with $S = \frac{1}{T} X^\top X$:
$$\hat{\delta}_{\text{OAS}} = \begin{cases} 1 & \operatorname{tr}(S^2) \le \frac{(\operatorname{tr} S)^2}{N}, \\ \min\!\left(1,\; \dfrac{(1 - 2/N)\operatorname{tr}(S^2) + (\operatorname{tr} S)^2}{(T + 1 - 2/N)\left[\operatorname{tr}(S^2) - \frac{(\operatorname{tr} S)^2}{N}\right]}\right) & \text{otherwise,} \end{cases}$$
$$\hat{\Sigma}_{\text{OAS}} = \hat{\delta}_{\text{OAS}} F_{\text{id}} + (1 - \hat{\delta}_{\text{OAS}}) S.$$

---

## 3. Equal Risk Contribution (ERC) & General Risk Budgeting

**References:** Maillard, Roncalli & Teiletche (2010); Spinu (2013); Griveau-Billion, Richard & Roncalli (2013); Roncalli (2013).

### 3.1 Risk Decomposition & Existence/Uniqueness

Let $\Sigma \in \mathbb{S}_{++}^N$ and risk budget vector $b \in \Delta_N^\circ$ ($b_i > 0$, $\sum_{i=1}^N b_i = 1$; for ERC, $b_i = 1/N$).

For $w \in \Delta_N^\circ$, portfolio volatility $\sigma_p(w) = \sqrt{w^\top \Sigma w}$ is positively homogeneous of degree 1. By Euler's theorem:
$$\sigma_p(w) = \sum_{i=1}^N \mathrm{RC}_i(w), \qquad \mathrm{MRC}_i(w) = \frac{\partial \sigma_p(w)}{\partial w_i} = \frac{(\Sigma w)_i}{\sigma_p(w)}, \qquad \mathrm{RC}_i(w) = w_i\,\mathrm{MRC}_i(w) = \frac{w_i (\Sigma w)_i}{\sigma_p(w)}.$$
The **relative (fractional) risk contribution** is
$$r_i(w) = \frac{\mathrm{RC}_i(w)}{\sigma_p(w)} = \frac{w_i (\Sigma w)_i}{w^\top \Sigma w}, \qquad \sum_{i=1}^N r_i(w) = 1.$$
The risk budgeting problem seeks $w^* \in \Delta_N^\circ$ satisfying the nonlinear system:
$$w_i^* (\Sigma w^*)_i = b_i \big(w^{*\top} \Sigma w^*\big) \quad \forall i \in \{1, \dots, N\}.$$

**Theorem (Existence & Uniqueness; Maillard et al. 2010; Spinu 2013):** For any $\Sigma \succ 0$ and $b \in \Delta_N^\circ$, there exists a unique $w^* \in \Delta_N^\circ$ solving the risk budgeting equations. Furthermore, for ERC ($b_i = 1/N$), portfolio volatility satisfies the universal ordering:
$$\sigma_p(w_{\text{MV}}) \le \sigma_p(w_{\text{ERC}}) \le \sigma_p(w_{\text{EW}}),$$
where $w_{\text{MV}} = \arg\min_{w \in \Delta_N} w^\top \Sigma w$ and $w_{\text{EW}} = \frac{1}{N}\mathbf{1}_N$.

### 3.2 Spinu (2013) Strictly Convex Log-Barrier Formulation

Define unnormalized variable $y \in \mathbb{R}_{++}^N$ and objective $\phi : \mathbb{R}_{++}^N \to \mathbb{R}$:
$$\phi(y) = \frac{1}{2} y^\top \Sigma y - \sum_{i=1}^N b_i \ln y_i.$$
Its gradient and Hessian are:
$$\nabla \phi(y) = \Sigma y - b \oslash y, \qquad \nabla^2 \phi(y) = \Sigma + \operatorname{diag}\!\left(\frac{b_1}{y_1^2}, \dots, \frac{b_N}{y_N^2}\right) \succ 0.$$
Since $\phi$ is strictly convex and coercive ($\phi(y) \to +\infty$ as $\|y\| \to \infty$ or $\min_i y_i \to 0^+$), its unique global minimizer $y^* \in \mathbb{R}_{++}^N$ satisfies:
$$(\Sigma y^*)_i = \frac{b_i}{y_i^*} \iff y_i^* (\Sigma y^*)_i = b_i \quad \forall i = 1, \dots, N.$$
Summing over $i$ yields $y^{*\top} \Sigma y^* = \sum_{i=1}^N b_i = 1$. Normalizing recovers the unique risk budgeting portfolio and its volatility:
$$w^* = \frac{y^*}{\mathbf{1}_N^\top y^*} \in \Delta_N^\circ, \qquad \sigma_p(w^*) = \frac{1}{\mathbf{1}_N^\top y^*}.$$

### 3.3 Initialization

Construct the diagonal-exact warm start:
$$v_i = \sqrt{\frac{b_i}{\Sigma_{ii}}}, \qquad y^{(0)} = \frac{v}{\sqrt{v^\top \Sigma v}}.$$
If $\Sigma$ is diagonal, $y^{(0)}$ is exact in zero iterations since $v^\top \Sigma v = \sum b_i = 1$ and $y_i^{(0)} (\Sigma y^{(0)})_i = \Sigma_{ii} (b_i/\Sigma_{ii}) = b_i$.

### 3.4 Solver A: Cyclical Coordinate Descent (CCD; Griveau-Billion, Richard & Roncalli 2013)

Minimizing $\phi(y)$ cyclically over coordinate $i \in \{1, \dots, N\}$ with $y_{-i}$ fixed solves:
$$\Sigma_{ii} y_i^2 + c_i y_i - b_i = 0, \qquad c_i = (\Sigma y)_i - \Sigma_{ii} y_i = \sum_{j \ne i} \Sigma_{ij} y_j.$$
Because $\Sigma_{ii} > 0$ and $b_i > 0$, the unique strictly positive root is computed in cancellation-free form:
$$y_i^{\text{new}} = \begin{cases} \dfrac{-c_i + \sqrt{c_i^2 + 4\Sigma_{ii} b_i}}{2\Sigma_{ii}} & c_i \le 0, \\[10pt] \dfrac{2 b_i}{c_i + \sqrt{c_i^2 + 4\Sigma_{ii} b_i}} & c_i > 0. \end{cases}$$

**Incremental $O(N^2)$ Sweep:** Maintain $u = \Sigma y \in \mathbb{R}^N$. For each coordinate $i = 0, \dots, N-1$:
1. $c_i \leftarrow u_i - \Sigma_{ii} y_i$.
2. Compute $y_i^{\text{new}}$ via the cancellation-free branch above; $\Delta_i \leftarrow y_i^{\text{new}} - y_i$.
3. Set $y_i \leftarrow y_i^{\text{new}}$ and update $u \leftarrow u + \Delta_i \Sigma_{:,i}$ in $O(N)$.
4. Recompute $u \leftarrow \Sigma y$ directly every $K = 20$ sweeps to prevent floating-point drift.

Each coordinate step strictly decreases $\phi(y)$ unless $g_i(y) = 0$. Globally convergent from any $y^{(0)} \in \mathbb{R}_{++}^N$ at linear rate governed by $\kappa_2(\Sigma)$.

### 3.5 Solver B: Damped Newton Method (Spinu 2013)

At iterate $y^{(k)} \in \mathbb{R}_{++}^N$:
1. Form $g_k = \Sigma y^{(k)} - b \oslash y^{(k)}$ and $H_k = \Sigma + \operatorname{diag}(b \oslash (y^{(k)})^{\circ 2}) \succ 0$.
2. Factor $H_k = L_k L_k^\top$ via Cholesky ($O(N^3/3)$) and solve $H_k \Delta y_k = -g_k$.
3. Compute Newton decrement $\lambda_k = \sqrt{\max(0, -g_k^\top \Delta y_k)}$.
4. Enforce strict positivity via fraction-to-the-boundary maximum step ($\tau = 0.99$):
   $$\alpha_{\max} = \min\!\left(1,\; \tau \min_{i : \Delta y_{k,i} < 0} \left(-\frac{y_i^{(k)}}{\Delta y_{k,i}}\right)\right).$$
5. Backtrack $\alpha \leftarrow \beta \alpha$ ($\beta = 0.5$) from $\alpha = \alpha_{\max}$ until Armijo sufficient decrease holds ($c_1 = 10^{-4}$):
   $$\phi(y^{(k)} + \alpha \Delta y_k) \le \phi(y^{(k)}) + c_1 \alpha \, g_k^\top \Delta y_k.$$
6. Update $y^{(k+1)} = y^{(k)} + \alpha \Delta y_k$.

Once $\lambda_k$ enters the quadratic convergence region, $\alpha = 1$ is accepted and error squares per step, achieving $\|r(w) - b\|_\infty < 10^{-14}$ in typically 5–12 iterations.

### 3.6 Hybrid Solver & Termination Criteria

- **Hybrid mode (default):** Execute $K_{\text{warm}} = 5$ sweeps of $O(N^2)$ CCD to enter the quadratic basin, then transition to Damped Newton (or remain on pure CCD when $N > 250$ if configured for speed).
- **Convergence test:** Terminate when
  $$\max_{1 \le i \le N} \big|r_i(w^{(k)}) - b_i\big| \le \varepsilon_{\text{rc}} \quad \text{and} \quad \frac{\|g_k\|_\infty}{\max(10^{-15}, \|\Sigma y^{(k)}\|_\infty)} \le \varepsilon_g,$$
  with defaults $\varepsilon_{\text{rc}} = 10^{-12}$, $\varepsilon_g = 10^{-12}$ (three orders of magnitude tighter than the $10^{-9}$ parity target).
- **Analytical benchmarks:**
  - $N = 2$, $b = (1/2, 1/2)$: $w_i^* = \sigma_i^{-1} / (\sigma_1^{-1} + \sigma_2^{-1})$, independent of $\rho_{12} \in (-1, 1)$.
  - General $N$ with equicorrelated $\rho_{ij} = \rho > -\frac{1}{N-1}$ ($i \ne j$) and $b_i = 1/N$: $w_i^* = \sigma_i^{-1} / \sum_{j=1}^N \sigma_j^{-1}$.

### 3.7 Edge Cases

- $N = 1$: returns $w^* = [1.0]$, $r = [1.0]$, $\sigma_p = \sqrt{\Sigma_{11}}$ immediately.
- Non-positive-definite $\Sigma$ (Cholesky failure or $\Sigma_{ii} \le 0$): returns `KellyError::NotPositiveDefinite` unless an explicit positive ridge $\eta I_N$ is configured by the caller.
- Non-positive or unnormalized budgets $b_i \le 0$ or $|\sum b_i - 1| > 10^{-10}$: returns `KellyError::InvalidRiskBudget`.

---

## 4. Hierarchical Risk Parity (HRP)

**References:** López de Prado (2016); Murtagh & Legendre (2014).

Given $\Sigma \in \mathbb{S}_{++}^N$ (or positive-diagonal PSD covariance with $\Sigma_{ii} > 0$), HRP proceeds in three deterministic stages without inverting $\Sigma$.

### 4.1 Stage 1: Correlation Distance & Agglomerative Clustering

1. **Correlation matrix:** $\rho_{ij} = \operatorname{clip}(\Sigma_{ij} / \sqrt{\Sigma_{ii} \Sigma_{jj}}, -1, 1)$, $\rho_{ii} = 1$.
2. **Base correlation angular distance** (López de Prado 2016, Eq. 1):
   $$d_{ij} = \sqrt{\frac{1}{2}(1 - \rho_{ij})} \in [0, 1].$$
   This is a proper Euclidean metric on unit-norm centered return vectors $z_i = (r_i - \bar{r}_i)/\sigma_i$, since $d_{ij} = \frac{1}{2}\|z_i - z_j\|_2$.
3. **Distance-of-distances metric** (López de Prado 2016, Eq. 2):
   $$\tilde{d}_{ij} = \sqrt{\sum_{k=1}^N (d_{ki} - d_{kj})^2} = \|D_{:,i} - D_{:,j}\|_2.$$
   Both `CorrelationEuclidean` ($\tilde{d}_{ij}$, matching `scipy.cluster.hierarchy.linkage(D, method)` on the full $N \times N$ matrix $D$, as in López de Prado 2016 Appendix) and `CorrelationAngular` ($d_{ij}$, matching `linkage(squareform(D), method)` as in modern SciPy/PyPortfolioOpt condensed-distance usage) are supported explicitly via `DistanceMetric`.
4. **Agglomerative Clustering (Lance-Williams Update):**
   Initialize $N$ singleton clusters $C_i = \{i\}$ ($i = 0, \dots, N-1$) with size $n_i = 1$ and pairwise dissimilarity $\Delta(C_i, C_j) = \delta_{ij}$.
   For step $m = 0, \dots, N-2$:
   - Select active pair $(A, B)$ with $A < B$ minimizing $\Delta(A, B)$ (deterministic lexicographic tie-break: minimal $\Delta$, then minimal $A$, then minimal $B$).
   - Form merged cluster $U = A \cup B$ with cluster identifier $N + m$, size $n_U = n_A + n_B$, merge height $h_m = \Delta(A, B)$, storing linkage row $Z_m = (A, B, h_m, n_U)$.
   - For every remaining active cluster $K \notin \{A, B\}$, update $\Delta(U, K)$:
     - **Single linkage** (López de Prado 2016 default):
       $$\Delta(U, K) = \min\!\big(\Delta(A, K),\; \Delta(B, K)\big).$$
     - **Complete linkage:**
       $$\Delta(U, K) = \max\!\big(\Delta(A, K),\; \Delta(B, K)\big).$$
     - **UPGMA (Average linkage):**
       $$\Delta(U, K) = \frac{n_A \Delta(A, K) + n_B \Delta(B, K)}{n_A + n_B}.$$
     - **Ward minimum-variance linkage** (Wishart 1969; Murtagh & Legendre 2014; exact SciPy `ward` convention):
       $$\Delta^2(U, K) = \frac{n_A + n_K}{n_U + n_K} \Delta^2(A, K) + \frac{n_B + n_K}{n_U + n_K} \Delta^2(B, K) - \frac{n_K}{n_U + n_K} \Delta^2(A, B),$$
       $$\Delta(U, K) = \sqrt{\max\!\big(0,\; \Delta^2(U, K)\big)},$$
       which equals $\sqrt{\frac{2 n_U n_K}{n_U + n_K}}\|\mu_U - \mu_K\|_2$ for Euclidean embeddings and satisfies $\Delta(\{i\}, \{j\}) = \delta_{ij}$ at initialization.

**Complexity:** $O(N^2)$ distance calculation for $d_{ij}$ ($O(N^3)$ for $\tilde{d}_{ij}$); $O(N^3)$ exact deterministic min-pair scan (or $O(N^2)$ via Murtagh's nearest-neighbor chain when distances are strictly distinct). Space: $O(N^2)$.

### 4.2 Stage 2: Quasi-Diagonalization (Seriation)

Given linkage matrix $Z \in \mathbb{R}^{(N-1) \times 4}$, perform deterministic left-before-right depth-first expansion from root node $2N - 2$:

- Maintain stack initialized with $[Z_{N-2, 1}, Z_{N-2, 0}]$ (so left child $Z_{N-2, 0}$ is popped first).
- Pop node $c$: if $c < N$, append $c$ to leaf ordering $\pi$; otherwise push $Z_{c-N, 1}$ then $Z_{c-N, 0}$.

This produces permutation $\pi = (\pi_0, \dots, \pi_{N-1})$ of $\{0, \dots, N-1\}$ in $O(N)$ time and space, matching `getQuasiDiag` in López de Prado (2016) identically.

### 4.3 Stage 3: Recursive Bisection

Initialize $w_i = 1$ for $i = 0, \dots, N-1$ and active cluster list $\mathcal{Q} = [\pi]$.

While $\mathcal{Q}$ is non-empty, form next-level queue $\mathcal{Q}' = []$. For each cluster $C \in \mathcal{Q}$ with $|C| > 1$:
1. Bisect at midpoint $m = \lfloor |C| / 2 \rfloor$:
   $$C_L = C[0 \dots m-1], \qquad C_R = C[m \dots |C|-1].$$
2. For each subcluster $S \in \{C_L, C_R\}$, extract principal submatrix $\Sigma_{S,S} \in \mathbb{S}_{++}^{|S|}$ and compute cluster variance $\tilde{V}(S)$:
   - **Inverse-Variance Portfolio (IVP; López de Prado 2016 default):**
     $$v_i = \frac{(\Sigma_{S,S})_{ii}^{-1}}{\sum_{j \in S} (\Sigma_{S,S})_{jj}^{-1}}, \qquad \tilde{V}(S) = v^\top \Sigma_{S,S} v.$$
   - **Minimum-Variance subcluster (optional):** $v = \frac{\Sigma_{S,S}^{-1}\mathbf{1}}{\mathbf{1}^\top \Sigma_{S,S}^{-1}\mathbf{1}}$, $\tilde{V}(S) = (\mathbf{1}^\top \Sigma_{S,S}^{-1}\mathbf{1})^{-1}$.
   - **Equal-Weight subcluster (optional):** $v = \frac{1}{|S|}\mathbf{1}$, $\tilde{V}(S) = \frac{1}{|S|^2}\mathbf{1}^\top \Sigma_{S,S}\mathbf{1}$.
3. Compute split allocation factor:
   $$\alpha = 1 - \frac{\tilde{V}(C_L)}{\tilde{V}(C_L) + \tilde{V}(C_R)} = \frac{\tilde{V}(C_R)}{\tilde{V}(C_L) + \tilde{V}(C_R)} \in (0, 1).$$
4. Rescale weights:
   $$w_i \leftarrow \alpha w_i \quad (i \in C_L), \qquad w_i \leftarrow (1 - \alpha) w_i \quad (i \in C_R).$$
5. Push $C_L$ (if $|C_L| > 1$) and $C_R$ (if $|C_R| > 1$) to $\mathcal{Q}'$.

**Complexity Proof:** At recursion depth $\ell \in \{0, \dots, \lceil \log_2 N \rceil\}$, there are at most $2^\ell$ clusters each of size $\approx N / 2^\ell$. Computing the quadratic forms $v^\top \Sigma_{S,S} v$ at depth $\ell$ requires $\sum_{S} O(|S|^2) \approx 2^\ell \cdot (N/2^\ell)^2 = N^2 / 2^\ell$ operations. Summing across all levels:
$$\sum_{\ell=0}^{\lceil \log_2 N \rceil} \frac{N^2}{2^\ell} < 2 N^2 = O(N^2).$$
Thus recursive bisection with IVP runs in **$O(N^2)$** time and $O(N)$ auxiliary space.

**Properties & Edge Cases:**
- $w_i > 0\;\forall i$ and $\sum_{i=1}^N w_i = 1$ (up to machine rounding).
- $N = 1 \implies w = [1.0]$.
- $N = 2 \implies w_i = \Sigma_{ii}^{-1} / (\Sigma_{11}^{-1} + \Sigma_{22}^{-1})$, identical to 2-asset ERC.
- Works even when $\Sigma$ is rank-deficient ($T < N$), provided $\Sigma_{ii} > 0\;\forall i$ and cluster variances $\tilde{V}(S) > 0$.

---

## 5. Multi-Asset Fractional Kelly Growth-Optimal Portfolio

**References:** Kelly (1956); Breiman (1961); Thorp (1997, 2006); MacLean, Thorp & Ziemba (2011); Bertsekas (1982); Busseti, Ryu & Boyd (2016).

### 5.1 Objectives

Let $\kappa \in (0, 1]$ denote the Kelly fraction (with $\kappa = 1$ full Kelly, $\kappa = 0.5$ half-Kelly) and $\gamma = 1/\kappa \ge 1$ the corresponding relative risk aversion.

#### Mode A: Continuous-Time / Second-Order Quadratic Log-Growth Approximation

Given expected return vector $\mu \in \mathbb{R}^N$, covariance $\Sigma \in \mathbb{S}_{++}^N$, and risk-free rate $r_f$, the expected log-growth rate under a second-order expansion is
$$g_{\text{quad}}(w) = r_f + w^\top (\mu - r_f \mathbf{1}_N) - \frac{1}{2} w^\top \Sigma w.$$
The fractional-Kelly concave objective (equivalent to CRRA $\gamma = 1/\kappa$ in continuous time) maximizes:
$$g_\kappa(w) = r_f + w^\top (\mu - r_f \mathbf{1}_N) - \frac{1}{2\kappa} w^\top \Sigma w.$$
Minimizing $f(w) = -g_\kappa(w)$ has exact gradient and constant SPD Hessian:
$$\nabla f(w) = \frac{1}{\kappa} \Sigma w - (\mu - r_f \mathbf{1}_N), \qquad \nabla^2 f(w) = \frac{1}{\kappa} \Sigma \succ 0.$$

**Unconstrained Closed Form & Half-Kelly Theorem:**
$$w_{\text{uncon}}^*(\kappa) = \kappa \, \Sigma^{-1}(\mu - r_f \mathbf{1}_N).$$
Let $S^2 = (\mu - r_f \mathbf{1}_N)^\top \Sigma^{-1} (\mu - r_f \mathbf{1}_N)$ be the squared maximum Sharpe ratio. Then:
$$g_{\text{quad}}\!\big(w_{\text{uncon}}^*(\kappa)\big) - r_f = \left(\kappa - \frac{\kappa^2}{2}\right) S^2 = (2\kappa - \kappa^2)\Big(g_{\text{quad}}\!\big(w_{\text{uncon}}^*(1)\big) - r_f\Big),$$
$$\operatorname{Var}\!\big(w_{\text{uncon}}^*(\kappa)^\top r\big) = \kappa^2 S^2.$$
At half-Kelly ($\kappa = 1/2$), excess log-growth is $75\%$ of full Kelly while variance drops to $25\%$ (volatility drops by $50\%$).

#### Mode B: Exact Discrete-Time Empirical Log-Growth & CRRA Fractional Kelly

Given simple return matrix $R \in \mathbb{R}^{T \times N}$ and risk-free rates $r_{f,t}$, define gross portfolio wealth factor in period $t$:
$$s_t(w) = 1 + r_{f,t} + w^\top \tilde{r}_t, \qquad \tilde{r}_t = r_t - r_{f,t}\mathbf{1}_N,$$
over the open solvency polytope $\mathcal{D} = \{w \in \mathbb{R}^N : s_t(w) > 0\;\forall t = 1, \dots, T\}$.

- **Full Kelly ($\kappa = 1$):** Maximize empirical expected log-wealth growth:
  $$G(w) = \frac{1}{T} \sum_{t=1}^T \ln s_t(w).$$
  Minimizing $f(w) = -G(w)$ yields exact gradient and exact PSD Hessian:
  $$\nabla f(w) = -\frac{1}{T} \sum_{t=1}^T \frac{\tilde{r}_t}{s_t(w)}, \qquad \nabla^2 f(w) = \frac{1}{T} \sum_{t=1}^T \frac{\tilde{r}_t \tilde{r}_t^\top}{s_t(w)^2} \succeq 0.$$
- **Fractional Kelly ($\kappa \in (0, 1)$):** Two modes are supported explicitly via `FractionalScaling`:
  1. **CRRA Risk-Aversion Scaling (`Crra`, $\gamma = 1/\kappa > 1$):** Maximize
     $$U_\kappa(w) = \frac{1}{T} \sum_{t=1}^T \frac{s_t(w)^{1 - \gamma} - 1}{1 - \gamma},$$
     with $f(w) = -U_\kappa(w)$,
     $$\nabla f(w) = -\frac{1}{T} \sum_{t=1}^T s_t(w)^{-\gamma} \tilde{r}_t, \qquad \nabla^2 f(w) = \frac{\gamma}{T} \sum_{t=1}^T s_t(w)^{-\gamma - 1} \tilde{r}_t \tilde{r}_t^\top \succeq 0.$$
     Note $\lim_{\kappa \to 1^-} U_\kappa(w) = G(w)$, and $U_\kappa(w)$ operates seamlessly under full-investment simplex constraints $\mathbf{1}^\top w = 1$.
  2. **Cash-Blend Scaling (`CashBlend`):** Solve full Kelly $w_{\text{full}}^* = \arg\max_{w \in \mathcal{C}} G(w)$ and form $w_\kappa = \kappa w_{\text{full}}^*$ with cash weight $w_0 = 1 - \kappa \mathbf{1}_N^\top w_{\text{full}}^*$ (applicable when cash / inequality budget $\mathbf{1}_N^\top w \le L_{\max}$ or box-only constraints are active).

In all cases, the **realized empirical log-growth rate** $G(w^*)$ and **quadratic log-growth rate** $g_{\text{quad}}(w^*)$ are reported independently alongside $U_\kappa(w^*)$.

### 5.2 Constraint Sets & Exact Euclidean Projections

Supported feasible sets $\mathcal{C} \subset \mathbb{R}^N$:
1. **Box constraints:** $\mathcal{B}(l, u) = \{w : l_i \le w_i \le u_i\}$, feasible iff $l_i \le u_i\;\forall i$. Projection: $[\Pi_{\mathcal{B}}(z)]_i = \operatorname{clip}(z_i, l_i, u_i)$ in $O(N)$.
2. **Box-constrained simplex (equality budget):** $\mathcal{C}_{=}(l, u, s) = \{w : l \le w \le u,\; \mathbf{1}_N^\top w = s\}$, feasible iff $l_i \le u_i\;\forall i$ and $\sum_i l_i \le s \le \sum_i u_i$.
   The Euclidean projection $w^* = \arg\min_{w \in \mathcal{C}_{=}} \frac{1}{2}\|w - z\|_2^2$ satisfies KKT conditions:
   $$w_i(\lambda) = \operatorname{clip}(z_i - \lambda, l_i, u_i), \qquad \psi(\lambda) = \sum_{i=1}^N w_i(\lambda) - s = 0.$$
   Because $\psi(\lambda)$ is continuous, monotone non-increasing, and piecewise-linear with $2N$ breakpoints $\{z_i - u_i, z_i - l_i\}_{i=1}^N$, sorting the breakpoints finds the exact active bracket $[\lambda_k, \lambda_{k+1}]$ with slope $-m_k \in \{-N, \dots, -1\}$, giving exact closed-form root:
   $$\lambda^* = \lambda_k + \frac{\psi(\lambda_k)}{m_k}$$
   in $O(N \log N)$ time to machine precision ($|\mathbf{1}^\top w^* - s| \le 10^{-15}$).
3. **Box-constrained capped budget (cash allowed):** $\mathcal{C}_{\le}(l, u, L_{\max}) = \{w : l \le w \le u,\; \mathbf{1}_N^\top w \le L_{\max}\}$, feasible iff $l_i \le u_i\;\forall i$ and $\sum_i l_i \le L_{\max}$.
   Compute $v = \Pi_{\mathcal{B}}(z)$. If $\mathbf{1}_N^\top v \le L_{\max}$, then $\Pi_{\mathcal{C}_{\le}}(z) = v$; otherwise $\lambda^* > 0$ binds and $\Pi_{\mathcal{C}_{\le}}(z) = \Pi_{\mathcal{C}_{=}(l, u, L_{\max})}(z)$.

### 5.3 Projected Newton Solver (Bertsekas Active-Set & Reduced KKT Newton)

To minimize smooth convex $f(w)$ over $\mathcal{C}$ starting from feasible solvent $w^{(0)} \in \mathcal{C} \cap \mathcal{D}$:

1. **KKT Stationarity Metric:**
   $$r_{\text{PG}}(w) = \big\|w - \Pi_{\mathcal{C}}\!\big(w - \nabla f(w)\big)\big\|_\infty.$$
   For convex $f$ and closed convex $\mathcal{C}$, $r_{\text{PG}}(w^*) = 0 \iff w^*$ is a global minimizer.
2. **Hessian Regularization (if needed):**
   Let $H_k = \nabla^2 f(w^{(k)}) + \eta_k I_N$, with $\eta_k = 0$ whenever $H_k$ is well-conditioned SPD (default for quadratic mode and full-rank empirical panels), increasing $\eta_k \in \{10^{-12}, 10^{-10}, \dots\}$ only if Cholesky fails (e.g., $T < N$ in empirical log-growth).
3. **Active Set & Reduced Newton Direction:**
   - **Under box constraints $\mathcal{B}$ (or inactive cap $\mathbf{1}^\top w^{(k)} < L_{\max}$):**
     Identify Bertsekas (1982) binding set with $\epsilon_k = \min\!\big(10^{-8}, \|w^{(k)} - \Pi_{\mathcal{C}}(w^{(k)} - g_k)\|_2\big)$:
     $$\mathcal{A}_k = \{i : w_i^{(k)} \le l_i + \epsilon_k \text{ and } g_{k,i} > 0\} \cup \{i : w_i^{(k)} \ge u_i - \epsilon_k \text{ and } g_{k,i} < 0\}, \qquad \mathcal{F}_k = \{1, \dots, N\} \setminus \mathcal{A}_k.$$
     Solve $H_{\mathcal{F}_k \mathcal{F}_k} d_{\mathcal{F}_k} = -g_{\mathcal{F}_k}$ via Cholesky, and set $d_i = -g_{k,i} / \max(H_{k,ii}, 10^{-12})$ for $i \in \mathcal{A}_k$.
   - **Under equality constraint $\mathbf{1}^\top w = s$ (or active cap $\mathbf{1}^\top w^{(k)} = L_{\max}$ with dual multiplier $\hat{\nu}_k > 0$):**
     Compute equality multiplier estimate from strictly interior variables $\mathcal{I}_k = \{i : l_i + \epsilon_k < w_i^{(k)} < u_i - \epsilon_k\}$:
     $$\hat{\nu}_k = \begin{cases} -\dfrac{1}{|\mathcal{I}_k|} \sum_{i \in \mathcal{I}_k} g_{k,i} & \mathcal{I}_k \ne \emptyset, \\ +\lambda_{\text{proj}}(w^{(k)} - g_k) & \mathcal{I}_k = \emptyset, \end{cases}$$
     where $\lambda_{\text{proj}}$ is the exact dual scalar from $\Pi_{\mathcal{C}_{=}}(w^{(k)} - g_k)$ satisfying $w_i = \operatorname{clip}(z_i - \lambda_{\text{proj}}, l_i, u_i)$. Define reduced gradient $\tilde{g}_k = g_k + \hat{\nu}_k \mathbf{1}_N$ and binding set $\mathcal{A}_k$ using $\tilde{g}_k$ (releasing any bound variable whose sign of $\tilde{g}_{k,i}$ points strictly into the feasible box).
     On the free subspace $\mathcal{F}_k = \{1, \dots, N\} \setminus \mathcal{A}_k$ (when $|\mathcal{F}_k| \ge 2$), solve the equality-constrained Newton KKT system via a single Cholesky factorization $H_{\mathcal{F}_k \mathcal{F}_k} = L L^\top$:
     $$\begin{pmatrix} H_{\mathcal{F}_k \mathcal{F}_k} & \mathbf{1}_{\mathcal{F}_k} \\ \mathbf{1}_{\mathcal{F}_k}^\top & 0 \end{pmatrix} \begin{pmatrix} d_{\mathcal{F}_k} \\ \delta\nu \end{pmatrix} = \begin{pmatrix} -g_{\mathcal{F}_k} \\ 0 \end{pmatrix} \implies \begin{cases} u = H_{\mathcal{F}_k \mathcal{F}_k}^{-1} g_{\mathcal{F}_k}, \quad v = H_{\mathcal{F}_k \mathcal{F}_k}^{-1} \mathbf{1}_{\mathcal{F}_k}, \\ \delta\nu = -\dfrac{\mathbf{1}_{\mathcal{F}_k}^\top u}{\mathbf{1}_{\mathcal{F}_k}^\top v}, \quad d_{\mathcal{F}_k} = -(u + \delta\nu\, v), \quad d_{\mathcal{A}_k} = 0. \end{cases}$$
     Since $\mathbf{1}_{\mathcal{F}_k}^\top d_{\mathcal{F}_k} = 0$ and $g_k^\top d_k = -d_{\mathcal{F}_k}^\top H_{\mathcal{F}_k \mathcal{F}_k} d_{\mathcal{F}_k} < 0$ whenever $d_{\mathcal{F}_k} \ne 0$, $d_k$ is a strict feasible descent direction on the active face. If $\|d_{\mathcal{F}_k}\|_\infty \le 10^{-14}$ while $r_{\text{PG}}(w^{(k)}) > \varepsilon_{\text{kkt}}$ (face stationary but a bound constraint must be released, or $|\mathcal{F}_k| < 2$), fall back for that step to the projected gradient direction $d_k = \Pi_{\mathcal{C}}(w^{(k)} - \gamma_{\text{BB}} g_k) - w^{(k)}$ with safeguarded Barzilai-Borwein step size $\gamma_{\text{BB}}$.
4. **Projected Armijo Backtracking Line Search with Solvency Guard:**
   Define trial point $w(\alpha) = \Pi_{\mathcal{C}}(w^{(k)} + \alpha d_k)$. Starting from $\alpha = 1$, backtrack $\alpha \leftarrow \frac{1}{2}\alpha$ until:
   - Solvency holds (empirical/CRRA mode): $\min_{1 \le t \le T} s_t(w(\alpha)) > \epsilon_{\text{solv}}$ (default $10^{-12}$);
   - Armijo decrease holds: $f(w(\alpha)) \le f(w^{(k)}) + c_1 \, g_k^\top (w(\alpha) - w^{(k)})$ ($c_1 = 10^{-4}$).
5. **Termination:** Stop when $r_{\text{PG}}(w^{(k)}) \le \varepsilon_{\text{kkt}}$ (default $10^{-12}$).

**Complexity:** $O(N^3 / 3)$ per iteration for quadratic mode; $O(T N^2 + N^3 / 3)$ per iteration for exact empirical log-growth / CRRA mode. Typically converges in 5–25 iterations.

### 5.4 Edge Cases

- Infeasible constraints ($l_i > u_i$, $\sum l_i > s$, $\sum u_i < s$): returns `KellyError::InfeasibleConstraints`.
- Empirical bankruptcy risk (no feasible point keeps $1 + r_{f,t} + w^\top \tilde{r}_t > 0$ for all $t$): returns `KellyError::InsolventPortfolio`.
- Invalid Kelly fraction ($\kappa \le 0$ or non-finite): returns `KellyError::InvalidParameter`.

---

## 6. Purged & Embargoed Walk-Forward Backtesting & Inference

**References:** López de Prado (2018, Ch. 7, 12, 14); Bailey & López de Prado (2012, 2014); Politis & Romano (1994).

### 6.1 Purged & Embargoed Walk-Forward Partitioning

Let the return matrix $R \in \mathbb{R}^{T \times N}$ be indexed by $t \in \{0, 1, \dots, T-1\}$. Given:
- Training window length $W_{\text{train}} \ge 2$ (`train_window`),
- Out-of-sample rebalance horizon $H \ge 1$ (`rebalance_step`),
- Purge gap $p \ge 0$ (`purge_window`, representing label/estimator horizon overlap),
- Embargo length $e \ge 0$ (`embargo_window`, applied whenever a training set includes observations strictly after a test fold, as in Purged K-Fold / CPCV),
- Window mode (`Rolling` vs. `Expanding`).

The first out-of-sample index is $t_0 = W_{\text{train}} + p$ (requiring $t_0 < T$). For fold $k = 0, 1, \dots, K-1$ with $K = \lceil (T - t_0) / H \rceil$:
- **Test window:** $[\tau_k^{\text{test,start}},\; \tau_k^{\text{test,end}}) = [t_0 + k H,\; \min(t_0 + (k+1)H, T))$.
- **Training window:**
  - Rolling: $[\tau_k^{\text{test,start}} - p - W_{\text{train}},\; \tau_k^{\text{test,start}} - p)$.
  - Expanding: $[0,\; \tau_k^{\text{test,start}} - p)$.
- **Zero-leakage invariant:** Every observation index $t$ used to fit $(\hat{\mu}_k, \hat{\Sigma}_k, w_k^*)$ satisfies $t < \tau_k^{\text{test,start}} - p$. For Purged K-Fold cross-validation (optional diagnostic mode), any fold training index $t$ must additionally satisfy $t \notin [\tau^{\text{test,end}}, \tau^{\text{test,end}} + e)$ to enforce post-test embargoing.

**Parallelism:** Because fold optimizations $k = 0, \dots, K-1$ depend only on their respective read-only training slices $R_{\text{train}, k}$, all $K$ target weight vectors $\{w_k^*\}_{k=0}^{K-1}$ are solved in parallel via `std::thread::scope`, then stitched chronologically in exact order to compute path-dependent mark-to-market drift and transaction costs. Results are bit-for-bit identical regardless of thread count.

### 6.2 Weight Drift, Turnover, and Transaction Costs

At the start of fold $k$:
- Target risky weights $w_k^* \in \mathbb{R}^N$, cash weight $w_{k,0}^* = 1 - \mathbf{1}_N^\top w_k^*$.
- Arriving pre-rebalance weights $w_k^{\text{pre}}$ equal the drifted weights from the final day of fold $k-1$ (for $k = 0$, $w_0^{\text{pre}} = 0$ if `charge_initial_allocation = true`, else $w_0^{\text{pre}} = w_0^*$).
- **Two-sided risky turnover** and **one-way turnover**:
  $$\mathrm{TO}_{k,\text{2way}} = \sum_{i=1}^N \big|w_{k,i}^* - w_{k,i}^{\text{pre}}\big|, \qquad \mathrm{TO}_{k,\text{1way}} = \frac{1}{2} \mathrm{TO}_{k,\text{2way}}.$$
- **Transaction cost** under proportional cost rate $c_{\text{prop}} = \text{bps} \times 10^{-4}$ plus optional quadratic market impact $c_{\text{imp}}$:
  $$\mathrm{TC}_k = c_{\text{prop}} \sum_{i=1}^N \big|w_{k,i}^* - w_{k,i}^{\text{pre}}\big| + c_{\text{imp}} \sum_{i=1}^N \big(w_{k,i}^* - w_{k,i}^{\text{pre}}\big)^2.$$
- **Intra-fold evolution** for $t = \tau_k^{\text{test,start}}, \dots, \tau_k^{\text{test,end}} - 1$ (initializing $w_{\cdot, \tau_k^{\text{test,start}}} = w_k^*$):
  $$R_{p,t}^{\text{gross}} = w_{0,t} r_{f,t} + \sum_{i=1}^N w_{i,t} r_{t,i},$$
  $$1 + R_{p,t}^{\text{net}} = \begin{cases} (1 - \mathrm{TC}_k)(1 + R_{p,t}^{\text{gross}}) & t = \tau_k^{\text{test,start}}, \\ 1 + R_{p,t}^{\text{gross}} & \text{otherwise}, \end{cases}$$
  $$w_{i,t+1} = \frac{w_{i,t}(1 + r_{t,i})}{1 + R_{p,t}^{\text{gross}}}, \qquad w_{0,t+1} = \frac{w_{0,t}(1 + r_{f,t})}{1 + R_{p,t}^{\text{gross}}}, \qquad W_{t+1} = W_t (1 + R_{p,t}^{\text{net}}), \quad W_0 = 1.$$

### 6.3 Performance, Risk & Multiple-Testing Statistics

Over the $M = T - t_0$ out-of-sample periods with annualization factor $A > 0$ (e.g. $A = 252$ daily, $A = 12$ monthly), net returns $R_{p,t} = R_{p,t}^{\text{net}}$, excess returns $e_t = R_{p,t} - r_{f,t}$:

| Metric | Exact Formula | DOF / Convention |
| :--- | :--- | :--- |
| Cumulative Return | $R_{\text{cum}} = W_M - 1$ | Exact compounded wealth |
| CAGR | $\mathrm{CAGR} = W_M^{A / M} - 1$ | Undefined / $-1$ if $W_M \le 0$ |
| Annualized Mean | $\mu_{\text{ann}} = A \cdot \frac{1}{M}\sum_{t=1}^M R_{p,t}$ | Arithmetic |
| Annualized Volatility | $\sigma_{\text{ann}} = \sqrt{A \cdot \frac{1}{M-1}\sum_{t=1}^M (R_{p,t} - \bar{R}_p)^2}$ | $\nu = 1$ (requires $M \ge 2$) |
| Sharpe Ratio (non-ann / ann) | $\widehat{\mathrm{SR}} = \bar{e} / s_e, \quad \widehat{\mathrm{SR}}_{\text{ann}} = \sqrt{A}\,\widehat{\mathrm{SR}}$ | $s_e$ uses $\nu = 1$ |
| Sortino Ratio (ann) | $\sqrt{A}\,\frac{\bar{e}}{\sqrt{\frac{1}{M}\sum_{t=1}^M \min(0, e_t)^2}}$ | Full $M$ denominator (Sortino & van der Meer 1991) |
| Drawdown & Max Drawdown | $D_t = 1 - \frac{W_t}{\max_{0 \le s \le t} W_s}, \quad \mathrm{MDD} = \max_t D_t$ | $D_t \in [0, 1]$ |
| Calmar Ratio | $\mathrm{CAGR} / \mathrm{MDD}$ | $\text{NaN}$ if $\mathrm{MDD} = 0$ |
| Ulcer Index | $\sqrt{\frac{1}{M}\sum_{t=1}^M D_t^2}$ | RMS drawdown |
| Empirical $\mathrm{VaR}_\alpha$ & $\mathrm{CVaR}_\alpha$ | Sorted losses $L_{(1)} \le \dots \le L_{(M)}$ ($L_t = -R_{p,t}$); $k = \lceil \alpha M \rceil$; $\mathrm{VaR}_\alpha = L_{(k)}$; $\mathrm{CVaR}_\alpha = \frac{1}{(1-\alpha)M}\left[\sum_{j=k+1}^M L_{(j)} + (k - \alpha M) L_{(k)}\right]$ | Exact Rockafellar-Uryasev (2000) tail average |

#### Probabilistic & Deflated Sharpe Ratios (Bailey & López de Prado 2012, 2014)

Let $\hat{\gamma}_3$ and $\hat{\gamma}_4$ denote the sample skewness and (non-excess) kurtosis of excess returns $e_t$:
$$\hat{\mu}_r = \frac{1}{M}\sum_{t=1}^M (e_t - \bar{e})^r, \qquad \hat{\gamma}_3 = \frac{\hat{\mu}_3}{\hat{\mu}_2^{3/2}}, \qquad \hat{\gamma}_4 = \frac{\hat{\mu}_4}{\hat{\mu}_2^2}.$$
Under non-normal i.i.d. returns (Mertens 2002; Bailey & López de Prado 2012), the standard error of the non-annualized Sharpe ratio $\widehat{\mathrm{SR}}$ is:
$$\widehat{\sigma}(\widehat{\mathrm{SR}}) = \sqrt{\frac{1 - \hat{\gamma}_3 \widehat{\mathrm{SR}} + \frac{\hat{\gamma}_4 - 1}{4} \widehat{\mathrm{SR}}^2}{M - 1}}.$$
The **Probabilistic Sharpe Ratio** against benchmark $\mathrm{SR}^*$ (non-annualized) is:
$$\mathrm{PSR}(\mathrm{SR}^*) = \Phi\!\left(\frac{\widehat{\mathrm{SR}} - \mathrm{SR}^*}{\widehat{\sigma}(\widehat{\mathrm{SR}})}\right),$$
where $\Phi(\cdot)$ is the standard normal CDF computed via rational Chebyshev / Abramowitz-Stegun / Cody `erfc` approximation to $< 10^{-15}$ accuracy.

For $K_{\text{trials}} > 1$ strategy trials with cross-trial Sharpe variance $V_{\mathrm{SR}}$, the expected maximum null Sharpe ratio threshold is (Bailey & López de Prado 2014, Eq. 8):
$$\mathrm{SR}_0^* = \sqrt{V_{\mathrm{SR}}}\left[(1 - \gamma_{\text{EM}})\,\Phi^{-1}\!\left(1 - \frac{1}{K_{\text{trials}}}\right) + \gamma_{\text{EM}}\,\Phi^{-1}\!\left(1 - \frac{1}{K_{\text{trials}} e}\right)\right],$$
with Euler-Mascheroni constant $\gamma_{\text{EM}} \approx 0.5772156649015328606$, and $\mathrm{DSR} = \mathrm{PSR}(\mathrm{SR}_0^*)$ (for $K_{\text{trials}} = 1$, $\mathrm{SR}_0^* = 0$ and $\mathrm{DSR} = \mathrm{PSR}(0)$).

### 6.4 Stationary Block Bootstrap Confidence Intervals (Politis & Romano 1994)

To account for serial correlation and volatility clustering in out-of-sample returns $\{e_0, \dots, e_{M-1}\}$:
- Choose geometric continuation probability $q = 1 - 1/\bar{L}$ where $\bar{L} \ge 1$ is the expected block length (default $\bar{L} = \max(1, \lfloor M^{1/3} \rfloor)$).
- For each replicate $b \in \{0, \dots, B-1\}$ (seeded deterministically with `SplitMix64(base_seed ^ b)`):
  - Sample initial index $I_0 \sim \mathrm{Uniform}\{0, \dots, M-1\}$.
  - For $j = 1, \dots, M-1$: with probability $1/\bar{L}$, draw fresh $I_j \sim \mathrm{Uniform}\{0, \dots, M-1\}$; otherwise advance circularly $I_j = (I_{j-1} + 1) \bmod M$.
  - Compute replicate Sharpe $\widehat{\mathrm{SR}}_{\text{ann}}^{(b)}$, CAGR $\mathrm{CAGR}^{(b)}$, and max drawdown $\mathrm{MDD}^{(b)}$.
- Construct percentile confidence intervals at level $1 - \alpha$ (default $95\%$: quantiles $\alpha/2$ and $1 - \alpha/2$ with linear interpolation) across the $B$ replicates. Parallelized over replicates via `std::thread::scope`.

---

## 7. Complexity & Parity Tolerance Summary

| Estimator / Routine | Time Complexity | Space Complexity | Parity Target |
| :--- | :--- | :--- | :--- |
| Sample Covariance (`ddof` $\in \{0,1\}$) | $O(T N^2)$ | $O(N^2)$ | $\le 10^{-13}$ |
| Ledoit-Wolf Shrinkage (Identity & Constant-Corr) | $O(T N^2)$ | $O(N^2 + T N)$ | $\le 10^{-11}$ |
| ERC — CCD | $O(K_{\text{sweep}} N^2)$ | $O(N^2)$ | $\le 10^{-9}$ |
| ERC — Damped Newton / Hybrid | $O(K_{\text{it}} N^3 / 3)$ | $O(N^2)$ | $\le 10^{-12}$ |
| HRP — Linkage (Single / Complete / Avg / Ward) | $O(N^3)$ (exact tie-break) / $O(N^2)$ | $O(N^2)$ | $\le 10^{-12}$ |
| HRP — Quasi-Diag & Recursive Bisection (IVP) | $O(N^2)$ | $O(N^2)$ | $\le 10^{-12}$ |
| Kelly — Quadratic Projected Newton | $O(K_{\text{it}} N^3 / 3)$ | $O(N^2)$ | $\le 10^{-9}$ |
| Kelly — Empirical Log-Growth / CRRA Projected Newton | $O(K_{\text{it}}(T N^2 + N^3 / 3))$ | $O(T N + N^2)$ | $\le 10^{-9}$ |
| Purged Walk-Forward Backtest ($K$ folds, $P$ cores) | $O((K / P) \cdot C_{\text{strat}} + M N)$ | $O(K N + M)$ | $\le 10^{-11}$ |
| Stationary Bootstrap ($B$ draws, $P$ cores) | $O((B / P) \cdot M)$ | $O(B + M)$ | Bit-exact given seed |

---

## 8. Academic Citations

1. **Bailey, D. H., & López de Prado, M. (2012).** The Sharpe ratio efficient frontier. *Journal of Risk*, 15(2), 3–44.
2. **Bailey, D. H., & López de Prado, M. (2014).** The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting, and non-normality. *Journal of Portfolio Management*, 40(5), 94–107.
3. **Bertsekas, D. P. (1982).** Projected Newton methods for optimization problems with simple constraints. *SIAM Journal on Control and Optimization*, 20(2), 221–246.
4. **Breiman, L. (1961).** Optimal gambling systems for favorable games. *Proceedings of the Fourth Berkeley Symposium on Mathematical Statistics and Probability*, Vol. 1, 65–78.
5. **Busseti, E., Ryu, E. K., & Boyd, S. (2016).** Risk-constrained Kelly gambling. *Journal of Investing*, 25(3), 118–134.
6. **Chen, Y., Wiesel, A., Eldar, Y. C., & Hero, A. O. (2010).** Shrinkage algorithms for MMSE covariance estimation. *IEEE Transactions on Signal Processing*, 58(10), 5016–5029.
7. **Griveau-Billion, T., Richard, J.-C., & Roncalli, T. (2013).** A fast algorithm for computing high-dimensional risk parity portfolios. *SSRN Working Paper 2325255*.
8. **Kelly, J. L., Jr. (1956).** A new interpretation of information rate. *Bell System Technical Journal*, 35(4), 917–926.
9. **Ledoit, O., & Wolf, M. (2004a).** A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
10. **Ledoit, O., & Wolf, M. (2004b).** Honey, I shrunk the sample covariance matrix. *Journal of Portfolio Management*, 30(4), 110–119.
11. **López de Prado, M. (2016).** Building diversified portfolios that outperform out-of-sample. *Journal of Portfolio Management*, 42(4), 59–69.
12. **López de Prado, M. (2018).** *Advances in Financial Machine Learning*. John Wiley & Sons.
13. **MacLean, L. C., Thorp, E. O., & Ziemba, W. T. (Eds.) (2011).** *The Kelly Capital Growth Investment Criterion: Theory and Practice*. World Scientific Publishing.
14. **Maillard, S., Roncalli, T., & Teïletche, J. (2010).** The properties of equally weighted risk contribution portfolios. *Journal of Portfolio Management*, 36(4), 60–70.
15. **Mertens, E. (2002).** Comments on variance of the IID estimator in Lo (2002). *Working Paper, University of Basel*.
16. **Murtagh, F., & Legendre, P. (2014).** Ward's hierarchical agglomerative clustering method: Which algorithms implement Ward's criterion? *Journal of Classification*, 31(3), 274–295.
17. **Neumaier, A. (1974).** Rundungsfehleranalyse einiger Verfahren zur Summation endlicher Summen. *Zeitschrift für Angewandte Mathematik und Mechanik*, 54(1), 39–51.
18. **Politis, D. N., & Romano, J. P. (1994).** The stationary bootstrap. *Journal of the American Statistical Association*, 89(428), 1303–1313.
19. **Rockafellar, R. T., & Uryasev, S. (2000).** Optimization of conditional value-at-risk. *Journal of Risk*, 2(3), 21–41.
20. **Roncalli, T. (2013).** *Introduction to Risk Parity and Budgeting*. Chapman & Hall/CRC.
21. **Spinu, F. (2013).** An algorithm for computing risk parity weights. *SSRN Working Paper 2297383*.
22. **Thorp, E. O. (2006).** The Kelly criterion in blackjack, sports betting, and the stock market. In *Handbook of Asset and Liability Management*, Vol. 1 (pp. 385–428). North-Holland.
23. **Welford, B. P. (1962).** Note on a method for calculating corrected sums of squares and products. *Technometrics*, 4(3), 419–420.
