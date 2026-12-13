# Mathematical Theory and Algorithms (`errprop`)

This reference summarises the mathematical formulations implemented in
`errprop` and derived step by step across Parts I–V.

---

## 1. Multivariate GUM Law of Propagation (`errprop.propagation`)

Let $\mathbf{X} = (X_1, \dots, X_m)^{\mathsf{T}}$ have best estimate
$\mathbf{x}$ and symmetric positive semi-definite covariance matrix
$\mathsf{C}_x$, and let $\mathbf{Y} = \mathbf{f}(\mathbf{X}) \in \mathbb{R}^q$
be differentiable at $\mathbf{x}$. Expanding $\mathbf{f}$ to first order around
$\mathbf{x}$,

$$
\mathbf{f}(\mathbf{X}) \approx \mathbf{f}(\mathbf{x}) + \mathsf{J}\,(\mathbf{X} - \mathbf{x}),
\qquad J_{ki} = \left.\frac{\partial f_k}{\partial X_i}\right|_{\mathbf{x}},
$$

yields the multivariate propagation law (JCGM 100:2008 §5.2; JCGM 102:2011 §6):

$$
\mathsf{C}_y = \mathsf{J}\,\mathsf{C}_x\,\mathsf{J}^{\mathsf{T}}.
$$

For a scalar output ($q = 1$) with independent inputs ($\mathsf{C}_x = \operatorname{diag}(u_1^2, \dots, u_m^2)$),

$$
u_c^2(y) = \sum_{i=1}^m c_i^2 u_i^2, \qquad w_i = \frac{c_i^2 u_i^2}{u_c^2(y)}, \qquad \sum_{i=1}^m w_i = 1,
$$

where $w_i$ is the variance share reported by `ep.budget`.

### Scale-Aware Central Finite Differences

In `ep.jacobian`, each partial derivative $c_i$ is approximated by second-order
central differences using a characteristic input scale
$s_i = \max(\lvert x_i \rvert, u_i)$ (falling back to $1$ only when
$x_i = u_i = 0$):

$$
h_i = \max\bigl(\eta\,s_i,\;\sqrt{\varepsilon_{\mathrm{mach}}}\,\max(\lvert x_i \rvert, 10^{-300})\bigr),
\qquad
\frac{\partial \mathbf{f}}{\partial x_i} \approx \frac{\mathbf{f}(\mathbf{x} + h_i \mathbf{e}_i) - \mathbf{f}(\mathbf{x} - h_i \mathbf{e}_i)}{(x_i + h_i) - (x_i - h_i)},
$$

with $\eta = 10^{-5} \approx \varepsilon_{\mathrm{mach}}^{1/3}$, balancing
$O(h_i^2)$ truncation error against $O(\varepsilon_{\mathrm{mach}} / h_i)$
subtractive cancellation (Chapter 19) while preserving exact scale invariance
even when $x_i = 0$ and $\mathsf{C}_x$ is supplied in large physical units.

### Second-Order Nonlinearity Bias and JCGM 101 Monte Carlo

When $\mathbf{f}$ is strongly curved over $\pm u_i$, a second-order Taylor
expansion of scalar $f(X)$ for independent Gaussian inputs gives

$$
\mathbb{E}[f(X)] \approx f(\mathbf{x}) + \frac{1}{2}\sum_{i=1}^m \frac{\partial^2 f}{\partial x_i^2}\,u_i^2,
\qquad
\operatorname{Var}[f(X)] \approx \sum_{i=1}^m c_i^2 u_i^2 + \frac{1}{2}\sum_{i,j=1}^m \left(\frac{\partial^2 f}{\partial x_i \partial x_j}\right)^2 u_i^2 u_j^2.
$$

`ep.monte_carlo` implements JCGM 101:2008 by drawing $M$ samples from joint
Gaussian, rectangular ($\pm \sqrt{3}\,u_i$), or symmetric triangular
($\pm \sqrt{6}\,u_i$) input distributions and summarising the output sample
directly via empirical quantiles in `ep.summarize`.

---

## 2. SVD-Stabilised Weighted Linear and Nonlinear Least Squares (`errprop.fitting`, `errprop.extra`)

For the weighted linear model $\mathbf{y} = \mathsf{A}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$
with $\operatorname{Cov}(\boldsymbol{\varepsilon}) = \operatorname{diag}(\sigma_1^2, \dots, \sigma_N^2)$,
forming normal equations $\mathsf{A}^{\mathsf{T}}\mathsf{W}\mathsf{A}$ squares
the condition number:
$\kappa(\mathsf{A}^{\mathsf{T}}\mathsf{W}\mathsf{A}) = \kappa(\mathsf{W}^{1/2}\mathsf{A})^2$.

Instead, `ep.general_linear_fit` whitens the system directly,
$\mathsf{A}_w = \mathsf{W}^{1/2}\mathsf{A}$ and
$\mathbf{y}_w = \mathsf{W}^{1/2}\mathbf{y}$, and computes the thin singular-value
decomposition $\mathsf{A}_w = \mathsf{U}\,\boldsymbol{\Sigma}\,\mathsf{V}^{\mathsf{T}}$
($\boldsymbol{\Sigma} = \operatorname{diag}(s_1, \dots, s_p)$):

$$
\hat{\boldsymbol{\beta}} = \mathsf{V}\,\boldsymbol{\Sigma}^{-1}\mathsf{U}^{\mathsf{T}}\mathbf{y}_w,
\qquad
\mathsf{C}_{\hat{\beta}} = \mathsf{V}\,\boldsymbol{\Sigma}^{-2}\mathsf{V}^{\mathsf{T}}.
$$

Rank deficiency is detected whenever
$s_{\min} \le \max(N, p)\,\varepsilon_{\mathrm{mach}}\,s_1$. When $\sigma_i$ are
omitted (unweighted OLS, $N > p$), $\mathsf{C}_{\hat{\beta}}$ is scaled by the
unbiased residual variance $\hat{s}^2 = \operatorname{RSS} / (N - p)$.

For nonlinear models $y_i = g(x_i; \boldsymbol{\theta}) + \varepsilon_i$,
`ep.nonlinear_fit` minimises
$\chi^2(\boldsymbol{\theta}) = \sum_{i=1}^N \bigl((y_i - g(x_i; \boldsymbol{\theta}))/\sigma_i\bigr)^2$
by Levenberg–Marquardt (or Trust-Region Reflective when parameter bounds are
present) and evaluates the asymptotic parameter covariance from the thin SVD of
the whitened Jacobian $J_{ij} = -\sigma_i^{-1}\,\partial g(x_i; \hat{\boldsymbol{\theta}})/\partial \theta_j$.

---

## 3. Correlated Time Series: Sokal Windowing and Flyvbjerg–Petersen Blocking (`errprop.stats`)

For a stationary time series $X_1, \dots, X_N$ with variance $\sigma_X^2$ and
normalised autocorrelation $\rho(t) = \operatorname{Cov}(X_s, X_{s+t})/\sigma_X^2$,
the asymptotic variance of the sample mean $\bar{X}$ is

$$
\operatorname{Var}(\bar{X}) \approx \frac{2\tau_{\mathrm{int}}\,\sigma_X^2}{N},
\qquad
\tau_{\mathrm{int}} = \frac{1}{2} + \sum_{t=1}^{\infty}\rho(t).
$$

Because empirical $\hat{\rho}(t)$ contributes $O(1/N)$ variance per lag in the
tail, `ep.integrated_autocorrelation_time` truncates the sum at the smallest
window $M$ satisfying Sokal's self-consistent criterion $M \ge c\,\hat{\tau}_{\mathrm{int}}(M)$
(default $c = 5$, Sokal 1997).

Independently, `ep.blocking_curve` groups the series into $n_b = \lfloor N / b \rfloor$
non-overlapping blocks of dyadic length $b = 1, 2, 4, \dots$ with block means
$B_k = \frac{1}{b}\sum_{j=1}^b X_{(k-1)b+j}$. As $b \gg \tau_{\mathrm{int}}$,
consecutive blocks decouple and

$$
\hat{u}(b) = \frac{s_B}{\sqrt{n_b}} \longrightarrow u(\bar{X}),
\qquad
u\bigl(\hat{u}(b)\bigr) \approx \frac{\hat{u}(b)}{\sqrt{2(n_b - 1)}}
$$

(Flyvbjerg & Petersen 1989).

---

## 4. Exact Garwood Counting Intervals and Mean-Centred Sobol Indices (`errprop.extra`, `errprop.sensitivity`)

1. **Garwood (1936) Central Poisson Interval:** Exploiting the exact identity
   $\sum_{k=0}^{n-1} \mu^k e^{-\mu} / \Gamma(k + 1) = \mathbb{P}(\chi^2_{2n} > 2\mu)$,
   `ep.poisson_interval(n, cl)` returns

   $$
   \mu_{\mathrm{low}} = \begin{cases} 0, & n = 0, \\ \tfrac{1}{2}\chi^2_{\alpha/2,\,2n}, & n \ge 1, \end{cases}
   \qquad
   \mu_{\mathrm{high}} = \tfrac{1}{2}\chi^2_{1 - \alpha/2,\,2(n + 1)},
   \qquad \alpha = 1 - \mathrm{cl},
   $$

   guaranteeing frequentist coverage $\mathbb{P}(\mu \in [\mu_{\mathrm{low}}(N), \mu_{\mathrm{high}}(N)]) \ge \mathrm{cl}$
   for every $\mu > 0$.

2. **Affine-Invariant Pick-Freeze Sobol Estimators:** Given two independent
   $(M \times k)$ input sample matrices $\mathsf{A}, \mathsf{B}$ and hybrid
   matrices $\mathsf{A}_B^{(i)}$ (all columns from $\mathsf{A}$ except column $i$
   from $\mathsf{B}$), `ep.sobol_indices` centres $\mathbf{f}(\mathsf{B})$ by the
   pooled mean $\hat{\mu} = \frac{1}{2}(\overline{f(\mathsf{A})} + \overline{f(\mathsf{B})})$
   in Saltelli's (2010) first-order estimator alongside Jansen's (1999)
   total-effect estimator:

   $$
   \hat{S}_i = \frac{\frac{1}{M}\sum_{j=1}^M \bigl(f(\mathsf{B})_j - \hat{\mu}\bigr)\bigl(f(\mathsf{A}_B^{(i)})_j - f(\mathsf{A})_j\bigr)}{\widehat{\operatorname{Var}}(Y)},
   \qquad
   \hat{S}_{Ti} = \frac{\frac{1}{2M}\sum_{j=1}^M \bigl(f(\mathsf{A})_j - f(\mathsf{A}_B^{(i)})_j\bigr)^2}{\widehat{\operatorname{Var}}(Y)}.
   $$

   Subtracting $\hat{\mu}$ eliminates the spurious $O(\mu^2 / M)$ finite-sample
   variance inflation when $\lvert \mathbb{E}[Y] \rvert \gg \sigma_Y$, making
   both $\hat{S}_i$ and $\hat{S}_{Ti}$ invariant to machine precision under any
   non-degenerate affine rescaling $Y \mapsto c_0 + c_1 Y$.

---

## 5. Grid Convergence Verification and Richardson Extrapolation (`errprop.extra`)

For three solutions $f_1, f_2, f_3$ computed on monotone grids of step sizes
$h,\;r h,\;r^2 h$ ($r > 1$) inside the asymptotic regime
$f(h) = f_{\ast} + C h^p + O(h^{p+q})$, consecutive differences $(f_3 - f_2)$
and $(f_2 - f_1)$ must be non-zero and carry the **same sign** (Roache 1998).
`ep.observed_order` verifies $(f_3 - f_2)(f_2 - f_1) > 0$ and evaluates

$$
\hat{p} = \frac{\ln\bigl((f_3 - f_2) / (f_2 - f_1)\bigr)}{\ln r},
\qquad
f_{\mathrm{Rich}} = f_1 + \frac{f_1 - f_2}{r^p - 1}.
$$
