# %% [markdown]
# # 12. Covariance and the limits of linearisation
#
# **Track:** advanced &nbsp;·&nbsp; **Prerequisites:** Chapters 3, 4 and 11, matrix notation
#
# **Reading:** Taylor, ch. 3.11 and 9 · Bevington & Robinson, ch. 3.2 ·
# Fornasini, ch. 8.4 · Rouaud, ch. II.B · JCGM 100:2008 (GUM), clause 5.2 ·
# JCGM 101:2008 · JCGM 102:2011
#
# The scalar quadrature formula of Chapter 3,
# $u_y^2 = \sum_i (\partial f/\partial x_i)^2 u_i^2$, relies on two idealisations:
# statistically independent inputs and local linearity of $f$ across the width
# of the input distributions. Realistic engineering and scientific analyses
# violate both routinely. Fitted parameters covary, paired measurements on a
# single instrument share its calibration offset, and nonlinear operations —
# Arrhenius exponentials, power laws near zero, and ratios with noisy
# denominators — skew and shift output distributions once relative uncertainties
# approach $10\,\%$ to $30\,\%$.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
# * **Conceptual:** Formulate the multivariate first-order covariance
#   propagation law $\mathsf{C}_y = \mathsf{J}\mathsf{C}_x\mathsf{J}^{\mathsf{T}}$
#   (GUM clause 5.2 and JCGM 102:2011), explain why staged calculations must
#   carry intermediate covariances, and derive second-order Taylor bias and
#   variance corrections.
# * **Algorithmic:** Implement scale-aware central-difference Jacobians, matrix
#   covariance propagation, and JCGM 101 vectorised Monte Carlo distribution
#   propagation transparently in NumPy before calling `ep.jacobian`,
#   `ep.propagate`, and `ep.monte_carlo`.
# * **Verification:** Verify exact equivalence between direct one-stage and
#   covariance-aware two-stage propagation, test the dimensionless curvature
#   criterion $|f''(x)u/f'(x)| \ll 1$, and validate analytical log-normal and
#   reciprocal quantile formulas against Monte Carlo ensembles.
#
# ## Physical Principles and Statistical Foundations
#
# For a vector measurement model $\boldsymbol{y} = \boldsymbol{f}(\boldsymbol{x})$
# mapping $n$ input quantities $\boldsymbol{x} = (x_1, \dots, x_n)^{\mathsf{T}}$
# with input covariance matrix $(\mathsf{C}_x)_{ij} = \langle\delta x_i\,\delta x_j\rangle = \rho_{ij} u_i u_j$
# onto $m$ output quantities $\boldsymbol{y} = (y_1, \dots, y_m)^{\mathsf{T}}$,
# first-order Taylor linearisation $\delta\boldsymbol{y} = \mathsf{J}\,\delta\boldsymbol{x}$
# with Jacobian $J_{ki} = \partial f_k / \partial x_i$ yields the multivariate
# law of propagation of uncertainty (JCGM 102:2011):
#
# $$ \mathsf{C}_y = \langle \delta\boldsymbol{y}\,\delta\boldsymbol{y}^{\mathsf{T}} \rangle
#    = \mathsf{J}\,\mathsf{C}_x\,\mathsf{J}^{\mathsf{T}} . $$
#
# Retaining the second-order Hessian $H_{ij} = \partial^2 f / \partial x_i \partial x_j$
# for a scalar output $y = f(\boldsymbol{x})$ reveals a curvature-induced bias
# $\langle y\rangle - f(\boldsymbol{\mu}) \approx \frac{1}{2}\operatorname{tr}(\mathsf{H}\mathsf{C}_x)$
# and, for a single Gaussian input $\delta x \sim \mathcal{N}(0, u^2)$,
#
# $$ \langle y \rangle = f(x) + \frac{1}{2}f''(x)\,u^2 + O(u^4), \qquad
#    \operatorname{var}(y) = [f'(x)]^2 u^2 + \frac{1}{2}[f''(x)]^2 u^4 + O(u^6) . $$
#
# First-order linearisation is therefore reliable only when the dimensionless
# nonlinearity ratio satisfies $\eta = |f''(x)\,u / f'(x)| \ll 1$.
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $\boldsymbol{x},\ \boldsymbol{y}$ | Input vector (with $n$ quantities) and output vector (with $m$ quantities) | $[x],\ [y]$ |
# | $\mathsf{C}_x,\ \mathsf{C}_y$ | Symmetric positive semi-definite input and output covariance matrices | $[x]^2,\ [y]^2$ |
# | $\rho_{ij}$ | Linear correlation coefficient $u_{ij}/(u_i u_j) \in [-1, 1]$ | $-$ |
# | $\mathsf{J},\ \mathsf{H}$ | First-order Jacobian $\partial f_k/\partial x_i$ and scalar Hessian $\partial^2 f/\partial x_i\partial x_j$ | $[y]/[x],\ [y]/[x]^2$ |
# | $s,\ b_{\mathrm{sys}}$ | Independent repeatability std. dev. and shared systematic std. uncertainty | $[x],\ [x]$ |
# | $\eta$ | Dimensionless curvature nonlinearity index $\lvert f''(x)u / f'(x) \rvert$ | $-$ |

# %%
if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(11)

# %% [markdown]
# ## 12.1 The general law of propagation
#
# Specialising $\mathsf{C}_y = \mathsf{J}\mathsf{C}_x\mathsf{J}^{\mathsf{T}}$ to
# a single scalar output $y = f(x_1, \dots, x_n)$ with sensitivity coefficients
# $c_i = \partial f / \partial x_i$ gives (GUM clause 5.2)
#
# $$ u_y^2 = \sum_{i=1}^{n} c_i^2 u_i^2 + 2\sum_{i < j} c_i c_j\,\rho_{ij}\,u_i u_j . $$
#
# Depending on the signs of $c_i c_j$ and $\rho_{ij}$, the covariance sum can
# either amplify the uncertainty up to linear error addition or cancel it down
# to zero.
#
# ### Sum and difference of two correlated quantities
#
# For $y_{\pm} = x_1 \pm x_2$ with equal uncertainties $u_1 = u_2 = u$ and
# correlation $\rho$,
#
# $$ u(x_1 \pm x_2) = u\sqrt{2(1 \pm \rho)} . $$
#
# At $\rho = +1$, $u(x_1 - x_2) = 0$ and $u(x_1 + x_2) = 2u$. This cancellation
# is the metrological foundation of differential measurements: two temperatures
# read on the same calibrated RTD share its offset error, so $\Delta T = T_2 - T_1$
# is known far more accurately than either absolute temperature. Specifically, if
# $\delta x_i = \varepsilon_i + \beta$ combines independent random scatter
# $\operatorname{var}(\varepsilon_i) = s^2$ with a shared calibration offset
# $\operatorname{var}(\beta) = b_{\mathrm{sys}}^2$, then
#
# $$ u_1^2 = u_2^2 = s^2 + b_{\mathrm{sys}}^2, \qquad
#    u_{12} = \langle (\varepsilon_1 + \beta)(\varepsilon_2 + \beta) \rangle = b_{\mathrm{sys}}^2, \qquad
#    \rho = \frac{b_{\mathrm{sys}}^2}{s^2 + b_{\mathrm{sys}}^2} , $$
#
# and $u^2(x_1 - x_2) = 2(s^2 + b_{\mathrm{sys}}^2) - 2b_{\mathrm{sys}}^2 = 2s^2$:
# the shared calibration error cancels identically.
#
# ## Inside the Algorithm
#
# Before invoking `ep.propagate`, we write a scale-aware central-difference
# Jacobian and matrix covariance propagator $\mathsf{C}_y = \mathsf{J}\mathsf{C}_x\mathsf{J}^{\mathsf{T}}$
# from scratch and verify exact agreement across correlations $\rho \in [-1, 1]$.
#
# > **Numerical Watch-Outs:**
# > * **Scale finite-difference steps with $\max(|x_i|, u_i)$, never $|x_i|$ alone:**
# >   If an input sits at $x_i = 0$ (such as a zeroed gauge offset with
# >   $x_i = 0.00 \pm 0.05$ units), a purely multiplicative step $h_i = 10^{-5}|x_i|$
# >   collapses to $h_i = 0$ and causes `0 / 0`, whereas incorporating $u_i$
# >   selects a physically meaningful step across the uncertainty width.
# > * **Symmetrise propagated covariance matrices:** Floating-point matrix
# >   products $\mathsf{J}\mathsf{C}_x\mathsf{J}^{\mathsf{T}}$ can differ from
# >   their transpose at $10^{-16}$; enforcing
# >   $\mathsf{C}_y \leftarrow \frac{1}{2}(\mathsf{C}_y + \mathsf{C}_y^{\mathsf{T}})$
# >   prevents downstream symmetry checks from failing.
# > * **Never rely on sample standard deviations for ratios near $b = 0$:**
# >   When a Gaussian denominator $b$ has $>20\,\%$ relative uncertainty, its
# >   density at $b = 0$ is non-negligible and $a/b$ develops Cauchy-like
# >   $y^{-2}$ tails with infinite true variance; summarise Monte Carlo draws
# >   using medians and central quantile intervals (`ep.summarize`).

# %%
def jacobian_scratch(fn, x_pt, u_scale, rel_step=1e-5):
    """Scale-aware central-difference Jacobian J_{ki} = df_k / dx_i."""
    x_arr = np.asarray(x_pt, dtype=float)
    u_arr = np.asarray(u_scale, dtype=float)
    y0 = np.atleast_1d(np.asarray(fn(*x_arr), dtype=float))
    J_mat = np.empty((y0.size, x_arr.size), dtype=float)
    for i in range(x_arr.size):
        scale = max(abs(float(x_arr[i])), float(u_arr[i]), 1.0)
        h = rel_step * scale
        xp, xm = x_arr.copy(), x_arr.copy()
        xp[i] += h
        xm[i] -= h
        yp = np.atleast_1d(np.asarray(fn(*xp), dtype=float))
        ym = np.atleast_1d(np.asarray(fn(*xm), dtype=float))
        J_mat[:, i] = (yp - ym) / (xp[i] - xm[i])
    return J_mat


def propagate_cov_scratch(fn, x_pt, cov_in):
    """Multivariate first-order covariance propagation C_y = J C_x J^T."""
    C_x = np.asarray(cov_in, dtype=float)
    u_sc = np.sqrt(np.maximum(np.diag(C_x), 0.0))
    J_mat = jacobian_scratch(fn, x_pt, u_sc)
    C_y = 0.5 * (J_mat @ C_x @ J_mat.T + (J_mat @ C_x @ J_mat.T).T)
    y_val = np.asarray(fn(*x_pt), dtype=float)
    if y_val.ndim == 0:
        return float(y_val), float(np.sqrt(max(float(C_y[0, 0]), 0.0)))
    return y_val, C_y


diff = lambda a, b: a - b
summ = lambda a, b: a + b

u_base = 0.10
print("  rho    u(a - b)   u(a + b)")
for rho in (-1.0, -0.5, 0.0, 0.5, 0.9, 1.0):
    C_ab = u_base**2 * np.array([[1.0, rho], [rho, 1.0]])
    _, u_diff_ep = ep.propagate(diff, [20.0, 15.0], cov=C_ab)
    _, u_sum_ep = ep.propagate(summ, [20.0, 15.0], cov=C_ab)
    _, u_diff_sc = propagate_cov_scratch(diff, [20.0, 15.0], C_ab)
    assert np.isclose(u_diff_ep, u_diff_sc, atol=1e-9)
    assert np.isclose(u_diff_ep, u_base * np.sqrt(2.0 * (1.0 - rho)), atol=1e-9)
    assert np.isclose(u_sum_ep, u_base * np.sqrt(2.0 * (1.0 + rho)), atol=1e-9)
    print(f"{rho:+5.1f}    {u_diff_ep:.4f}     {u_sum_ep:.4f}")

# %% [markdown]
# ## 12.2 Intermediate results must carry their covariance
#
# Multi-stage data reduction pipelines pass outputs of Stage 1 into Stage 2. Even
# when the primary measurements are independent, intermediate variables computed
# from common primary inputs become correlated. Consider independent $a \pm u_a$
# and $b \pm u_b$, mapped first to $(s, d) = (a + b,\ a - b)$ and then to
# $p = s\,d = a^2 - b^2$. Stage 1 has Jacobian
# $\mathsf{J}_1 = \begin{pmatrix}1 & 1\\ 1 & -1\end{pmatrix}$, giving
#
# $$ \mathsf{C}_{sd} = \mathsf{J}_1 \begin{pmatrix}u_a^2 & 0\\ 0 & u_b^2\end{pmatrix} \mathsf{J}_1^{\mathsf{T}}
#    = \begin{pmatrix} u_a^2 + u_b^2 & u_a^2 - u_b^2 \\ u_a^2 - u_b^2 & u_a^2 + u_b^2 \end{pmatrix} , $$
#
# which carries nonzero off-diagonal covariance whenever $u_a \ne u_b$.

# %%
a_val, b_val, u_a, u_b = 5.0, 3.0, 0.20, 0.05

# Direct one-stage propagation from primary independent inputs
p_dir, u_p_dir = ep.propagate(lambda a, b: a**2 - b**2, [a_val, b_val], [u_a, u_b])

# Staged propagation carrying full 2x2 intermediate covariance C_sd
sd_val, C_sd = ep.propagate(lambda a, b: np.array([a + b, a - b]), [a_val, b_val], [u_a, u_b])
_, C_sd_sc = propagate_cov_scratch(lambda a, b: np.array([a + b, a - b]), [a_val, b_val], np.diag([u_a**2, u_b**2]))
_, u_p_cov = ep.propagate(lambda s, d: s * d, sd_val, cov=C_sd)

# Naive staged propagation discarding off-diagonal covariance
_, u_p_nocov = ep.propagate(lambda s, d: s * d, sd_val, u=np.sqrt(np.diag(C_sd)))

assert np.allclose(C_sd, C_sd_sc, rtol=1e-10)
assert np.isclose(u_p_dir, u_p_cov, rtol=1e-10)
assert abs(u_p_nocov - u_p_dir) / u_p_dir > 0.15  # 16% error when covariance is dropped

print(f"covariance matrix of (s, d):\n{C_sd}")
print(f"correlation coefficient rho_sd: {C_sd[0, 1] / np.sqrt(C_sd[0, 0] * C_sd[1, 1]):+.3f}\n")
print(f"u(p), direct one-stage          : {u_p_dir:.4f}")
print(f"u(p), two stages with covariance: {u_p_cov:.4f}")
print(f"u(p), two stages, cov. ignored  : {u_p_nocov:.4f}   (underestimated by 16 %)")

# %% [markdown]
# By the chain rule $\mathsf{J} = \mathsf{J}_2 \mathsf{J}_1$, carrying
# $\mathsf{C}_{sd} = \mathsf{J}_1 \mathsf{C}_{ab} \mathsf{J}_1^{\mathsf{T}}$ into
# Stage 2 reproduces $\mathsf{J}_2 \mathsf{C}_{sd} \mathsf{J}_2^{\mathsf{T}} = \mathsf{J}\mathsf{C}_{ab}\mathsf{J}^{\mathsf{T}}$
# identically. Dropping the off-diagonal entry understates $u(p)$ by $16\,\%$
# here, and can err by an order of magnitude when strongly correlated Arrhenius
# parameters are combined ([Chapter 22](../part5_examples/22_arrhenius_activation_energy.ipynb)).
# Whenever possible, compose the calculation into a single function of the
# primary independent measurements; whenever intermediate numbers are archived,
# publish their full covariance matrix.
#
# ## 12.3 Beyond first order
#
# Comparing the second-order variance correction $\frac{1}{2}(f'')^2 u^4$ with
# the linear term $(f')^2 u^2$ yields the local linearity criterion
# $\eta = |f''(x) u / f'(x)| \ll 1$. For a power law $f(x) = x^n$,
# $\eta = |n - 1|\,u / |x|$, directly linking linearisation accuracy to the
# relative input uncertainty. Three canonical nonlinear regimes illustrate what
# happens when $\eta$ ceases to be small:
#
# | Model | First-order linear approximation | Exact / full distributional behaviour |
# |---|---|---|
# | $y = e^{x},\ x \sim \mathcal{N}(\mu, \sigma^2)$ | $y = e^\mu,\ u_y = e^\mu\sigma$ | Log-normal: $\langle y\rangle = e^{\mu + \sigma^2/2}$, right-skewed |
# | $y = x^2$ at $x = 0 \pm \sigma$ | $f'(0) = 0 \implies u_y = 0$ | Scaled $\chi^2_1$: $\langle y\rangle = \sigma^2,\ \operatorname{std}(y) = \sqrt{2}\,\sigma^2$ |
# | $y = a/b$ with $u_b / \lvert b \rvert = 0.30$ | Symmetric Gaussian $a/b \pm u_0$ | Heavy-tailed ratio; mean and variance do not exist |
#
# ## 12.4 Monte Carlo propagation
#
# JCGM 101:2008 bypasses Taylor truncation entirely by propagating the joint
# input probability distribution through $M$ direct evaluations of $f$
# (`ep.monte_carlo`) and summarising the output sample via its median and
# central coverage quantiles (`ep.summarize`).

# %%
M_mc = 400_000
fig, axes = ep.figure(2, 2, height=7.2)


def gauss_pdf(grid, m_val, s_val):
    return np.exp(-0.5 * ((grid - m_val) / s_val) ** 2) / (s_val * np.sqrt(2.0 * np.pi))


# (a) Sum and difference normalized uncertainty against correlation rho
ax = axes[0, 0]
rho_grid = np.linspace(-1.0, 1.0, 201)
ax.plot(rho_grid, np.sqrt(2.0 * (1.0 + rho_grid)), color=ep.COLORS["cobalt"], label="$a + b$")
ax.plot(rho_grid, np.sqrt(2.0 * (1.0 - rho_grid)), color=ep.COLORS["crimson"], label="$a - b$")
ax.axhline(np.sqrt(2.0), color="0.25", ls=":", lw=1.0)
ax.text(-0.96, np.sqrt(2.0) + 0.05, "independent inputs", fontsize=8.5, color="0.2")
ax.set_xlabel(r"correlation coefficient $\rho$ (-)")
ax.set_ylabel("normalized uncertainty $u_y / u$ (-)")
ax.legend(loc="lower center")
ep.panel_label(ax, "(a)", x=0.45)

# (b) Exponential of a Gaussian variable: log-normal skew and second-order mean shift
ax = axes[0, 1]
mu_e, sig_e = 0.0, 0.5
y_exp_mc = ep.monte_carlo(np.exp, [mu_e], [sig_e], n=M_mc, rng=rng)
g_exp = np.linspace(-1.0, 5.0, 400)
ax.hist(y_exp_mc, bins=np.linspace(-1.0, 5.0, 121), density=True, color=ep.COLORS["sky"], edgecolor="none", label="Monte Carlo")
ax.plot(g_exp, gauss_pdf(g_exp, np.exp(mu_e), np.exp(mu_e) * sig_e), color=ep.COLORS["crimson"], label="linear law")
ax.axvline(y_exp_mc.mean(), color=ep.COLORS["cobalt"], ls="--", lw=1.2)
ax.axvline(np.exp(mu_e), color=ep.COLORS["crimson"], ls="--", lw=1.2)
ax.set_xlabel(r"$y = e^{x}$ for $x = 0.0 \pm 0.5$ (-)")
ax.set_ylabel("probability density (-)")
ax.set_xlim(-1.0, 5.0)
ax.legend(loc="upper right")
ep.panel_label(ax, "(b)")
mc_exp = ep.summarize(y_exp_mc)

# (c) Ratio with a 30% uncertain denominator
ax = axes[1, 0]
ratio_fn = lambda a, b: a / b
x_r, u_r = [1.0, 1.0], [0.05, 0.30]
yr_mc = ep.monte_carlo(ratio_fn, x_r, u_r, n=M_mc, rng=rng)
y0_lin, u0_lin = ep.propagate(ratio_fn, x_r, u_r)
g_rat = np.linspace(-0.5, 4.0, 400)
ax.hist(yr_mc, bins=np.linspace(-0.5, 4.0, 136), density=True, color=ep.COLORS["sky"], edgecolor="none", label="Monte Carlo")
ax.plot(g_rat, gauss_pdf(g_rat, y0_lin, u0_lin), color=ep.COLORS["crimson"], label="linear law")
ax.set_xlabel(r"$y = a/b$ ($a = 1.00 \pm 0.05,\ b = 1.0 \pm 0.3$) (-)")
ax.set_ylabel("probability density (-)")
ax.set_xlim(-0.5, 4.0)
ax.legend(loc="upper right")
ep.panel_label(ax, "(c)")
mc_ratio = ep.summarize(yr_mc)

# (d) Quantitative degradation of linear law on y = 1/x across relative uncertainty q
ax = axes[1, 1]
rel_q = np.array([0.01, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30])
hw_ratio, asym_ratio = [], []
for q_val in rel_q:
    s_inv = ep.summarize(ep.monte_carlo(lambda x: 1.0 / x, [1.0], [float(q_val)], n=M_mc, rng=rng))
    hw_ratio.append(0.5 * (s_inv["high"] - s_inv["low"]) / q_val)
    asym_ratio.append((s_inv["high"] - s_inv["median"]) / (s_inv["median"] - s_inv["low"]))
qq = np.linspace(0.005, 0.30, 100)
ax.plot(qq * 100.0, 1.0 / (1.0 - qq**2), color=ep.COLORS["cobalt"], lw=1.2)
ax.plot(qq * 100.0, (1.0 + qq) / (1.0 - qq), color=ep.COLORS["crimson"], lw=1.2)
ax.plot(rel_q * 100.0, hw_ratio, "o", color=ep.COLORS["cobalt"], label=r"68 % half-width / linear $u_y$")
ax.plot(rel_q * 100.0, asym_ratio, "s", color=ep.COLORS["crimson"], label="upper / lower interval half")
ax.axhline(1.0, color="0.25", ls=":", lw=1.0)
ax.set_xlabel(r"relative uncertainty $u_x / x$ (%)")
ax.set_ylabel("interval ratio (-)")
ax.set_ylim(0.90, 2.05)
ax.legend(loc="upper left", fontsize=8.2)
ep.panel_label(ax, "(d) $y = 1/x$", x=0.05, y=0.68)
plt.show()

# %%
exact_lognorm_mean = float(np.exp(mu_e + 0.5 * sig_e**2))
assert abs(mc_exp["mean"] - exact_lognorm_mean) < 5e-3
assert np.allclose(hw_ratio, 1.0 / (1.0 - rel_q**2), rtol=0.025)
assert np.allclose(asym_ratio, (1.0 + rel_q) / (1.0 - rel_q), rtol=0.025)

print("y = exp(x), x = 0.0 +/- 0.5")
print(f"  linear law : {np.exp(mu_e):.3f} +/- {np.exp(mu_e) * sig_e:.3f}")
print(
    f"  Monte Carlo: mean {mc_exp['mean']:.3f} (exact {exact_lognorm_mean:.3f}), "
    f"median {mc_exp['median']:.3f}, 68 % interval [{mc_exp['low']:.3f}, {mc_exp['high']:.3f}]"
)
print(f"  second-order Taylor mean estimate: {np.exp(mu_e) * (1.0 + 0.5 * sig_e**2):.3f}")
print("\ny = a / b, a = 1.00 +/- 0.05, b = 1.0 +/- 0.3")
print(f"  linear law : {y0_lin:.3f} +/- {u0_lin:.3f}")
print(
    f"  Monte Carlo: median {mc_ratio['median']:.3f}, 68 % interval "
    f"[{mc_ratio['low']:.3f}, {mc_ratio['high']:.3f}], sample std {mc_ratio['std']:.1f} (non-convergent)"
)
tail_frac = float(np.mean(np.abs(yr_mc - y0_lin) > 3.0 * u0_lin))
assert tail_frac > 0.015  # heavy upper tail far exceeds Gaussian 0.0027
print(f"  fraction of samples outside y0 +/- 3 u0: {tail_frac:.4f} (Gaussian reference: 0.0027)")

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a) — Exact correlated linear combinations:** Solid curves plot
#   $u(a \pm b) / u = \sqrt{2(1 \pm \rho)}$ from Section 12.1 relative to the
#   dotted uncorrelated quadrature level $\sqrt{2}$.
# * **Panel (b) — Tier 1 log-normal nonlinearity audit:** Shaded Monte Carlo
#   histogram $(M = 4\times 10^5)$ of $y = e^x$ sits strictly in $y > 0$ with a
#   long right tail and mean $e^{\sigma^2/2} = 1.133$ (cobalt dashed line),
#   whereas the symmetric linear-law Gaussian (crimson curve with mean $1.000$ exactly)
#   assigns unphysical probability to $y < 0$.
# * **Panel (c) — Heavy-tailed ratio near zero denominator:** Shaded Monte Carlo
#   density of $y = a/b$ at $u_b / b = 0.30$ displays severe positive skewness
#   and a sixfold excess of $>3\,u_0$ excursions over the linear Gaussian curve.
# * **Panel (d) — Tier 1 quantile verification on $y = 1/x$:** Markers from
#   Monte Carlo match the exact monotone-quantile identities $1/(1 - q^2)$
#   (half-width inflation) and $(1 + q)/(1 - q)$ (upper-to-lower asymmetry):
#   asymmetry reaches $1.22$ already at $q = 10\,\%$ while the half-width
#   changes by only $1\,\%$.
#
# ## 12.5 Practical guidance
#
# * Express the measurement model directly in terms of the primary,
#   independently measured inputs and propagate in a single step whenever
#   feasible.
# * Represent shared systematic offsets either as explicit common input
#   parameters or through off-diagonal covariance entries $u_{ij} = b_{\mathrm{sys}}^2$.
# * Evaluate $\eta = |f''(x)u/f'(x)|$ or run a three-line `ep.monte_carlo` check
#   whenever relative uncertainties exceed a few per cent.
# * For skewed strictly positive quantities (rate constants, permeabilities,
#   pre-exponential factors), work in $\ln y$ or report the median and central
#   $68\,\%$ / $95\,\%$ quantile interval.
# * When a denominator is statistically compatible with zero, reformulate the
#   measurand (for example, report compliance $1/k$ rather than stiffness $k$ directly).
#
# ## Summary and Self-Check Questions
#
# * First-order multivariate propagation obeys $\mathsf{C}_y = \mathsf{J}\mathsf{C}_x\mathsf{J}^{\mathsf{T}}$;
#   correlations can either amplify output uncertainty or cancel shared
#   systematic errors in differential measurements.
# * Any multi-stage calculation must pass the full intermediate covariance
#   matrix between stages to remain consistent with single-stage propagation.
# * Model curvature $f'' \ne 0$ shifts the output expectation by
#   $\frac{1}{2}\operatorname{tr}(\mathsf{H}\mathsf{C}_x)$ and skews the output
#   distribution once $|f'' u / f'|$ ceases to be small.
# * JCGM 101 Monte Carlo propagation (`ep.monte_carlo` + `ep.summarize`)
#   captures correlation, curvature, and distribution shape simultaneously
#   without requiring derivatives.
#
# > **Self-Check Question 1:** At a local extremum $f'(x_0) = 0$ (such as power
# > reflection near resonance, $y = (x - x_0)^2$ with $x = x_0 \pm \sigma$ input),
# > what does `ep.propagate` return, and what are the true mean and standard
# > deviation of $y$?
# >
# > *Answer:* Because the Jacobian $f'(x_0) = 0$ vanishes at a stationary point,
# > first-order linearisation returns $y = 0$ and $u_y = 0$. In reality,
# > $(x - x_0)/\sigma \sim \mathcal{N}(0, 1)$, so $y/\sigma^2 \sim \chi^2_1$,
# > giving a strictly positive mean $\langle y\rangle = \sigma^2$ and standard
# > deviation $\operatorname{std}(y) = \sqrt{2}\,\sigma^2$.
#
# > **Self-Check Question 2:** Why does the ratio $y = a/b$ with Gaussian
# > $b \sim \mathcal{N}(1.0, 0.3^2)$ lack a finite theoretical variance even
# > though $b = 1.0$ is more than three standard deviations away from zero?
# >
# > *Answer:* Every Gaussian density remains strictly positive at $b = 0$
# > $(p_B(0) > 0)$. Transforming $y = a/b$ near $b = 0$ yields tail decay
# > $p_Y(y) \propto y^{-2}$ as $|y| \to \infty$ (like a Cauchy distribution), so
# > $\int y^2 p_Y(y)\,\mathrm{d}y = \infty$ for *any* nonzero $\sigma_b$; only
# > when $\sigma_b \ll |b|$ is the $b \approx 0$ region improbable enough to go
# > unsampled in finite Monte Carlo runs.
#
# ## References
#
# * JCGM 100:2008, *Evaluation of measurement data — Guide to the expression of
#   uncertainty in measurement* (GUM), clause 5.2.
# * JCGM 101:2008, *Supplement 1 to the GUM: Propagation of distributions using
#   a Monte Carlo method*.
# * JCGM 102:2011, *Supplement 2 to the GUM: Extension to any number of output
#   quantities*.
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/12_solutions.ipynb)
#
# 1. **Shared balance calibration in mass sums and differences:** Two specimens
#    $(m_1 = 25.00\,\mathrm{g},\ m_2 = 15.00\,\mathrm{g})$ are weighed on the
#    same analytical balance, which has a common calibration offset uncertainty
#    $b_{\mathrm{sys}} = 0.030\,\mathrm{g}$ and independent reading repeatability
#    $s = 0.010\,\mathrm{g}$. Construct the $2\times 2$ covariance matrix
#    $\mathsf{C}_m$, compute the correlation $\rho$, and evaluate $u(m_1 + m_2)$
#    and $u(m_1 - m_2)$ both via `ep.propagate` and by explicit three-input
#    propagation $(m_1^{\mathrm{ind}}, m_2^{\mathrm{ind}}, \beta_{\mathrm{cal}})$.
# 2. **Second-order variance correction for a quadratic model:** Using the
#    Gaussian moments $\langle\delta x^2\rangle = u^2$, $\langle\delta x^3\rangle = 0$,
#    and $\langle\delta x^4\rangle = 3u^4$, prove that
#    $\operatorname{var}(f(x_0 + \delta x)) = [f'(x_0)]^2 u^2 + \frac{1}{2}[f''(x_0)]^2 u^4$
#    is *exact* for $f(x) = x^2$, and verify both the mean shift $u^2$ and
#    variance $4x_0^2 u^2 + 2u^4$ by Monte Carlo simulation $(M = 5\times 10^5)$
#    at $x_0 = 1.0$, $u = 0.3$.
# 3. **Relative humidity from a single thermometer — covariance cancellation:**
#    Relative humidity $\mathrm{RH} = 100\,p_{\mathrm{sat}}(T_d) / p_{\mathrm{sat}}(T_a)$
#    $(\%)$ is determined from dew-point temperature $T_d = 12.0\,^{\circ}\mathrm{C}$
#    and ambient air temperature $T_a = 20.0\,^{\circ}\mathrm{C}$ measured with
#    the *same* thermometer, using the Magnus saturation vapour-pressure law
#    $p_{\mathrm{sat}}(T) = 0.61094\exp[17.625\,T / (T + 243.04)]\,\mathrm{kPa}$.
#    The thermometer has a shared calibration offset uncertainty
#    $u_{\mathrm{cal}} = 0.50\,\mathrm{K}$ and an independent random reading
#    uncertainty $u_{\mathrm{rand}} = 0.10\,\mathrm{K}$. First explain from the
#    logarithmic derivative $\mathrm{d}\ln p_{\mathrm{sat}} / \mathrm{d}T$ why
#    the shared calibration error cancels nearly completely, then verify
#    quantitatively using both `ep.propagate` (comparing correlated versus
#    uncorrelated assumptions) and `ep.monte_carlo`.
# 4. **Bounded uniform versus unbounded Gaussian denominator in a ratio:**
#    Repeat the ratio propagation $y = a / b$ $(a = 1.00 \pm 0.05,\ b = 1.0 \pm 0.3)$
#    of Panel (c) replacing the Gaussian distribution of $b$
#    with a uniform distribution of identical standard deviation
#    (`dist=["normal", "uniform"]` in `ep.monte_carlo`). Determine the exact
#    lower bound of $b$, prove why all moments (mean and variance) of $y$ are
#    now finite, and verify variance stability across increasing sample sizes
#    $M \in \{10^4, 10^5, 10^6\}$.

# %% [markdown]
# ***
#
# **Previous:** [11. Fitting a straight line](11_fitting_a_straight_line.ipynb) &nbsp;·&nbsp; **Next:** [13. Fit parameters and their covariance](13_fit_parameter_covariance.ipynb)
