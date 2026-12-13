# %% [markdown]
# # 10. Monte Carlo methods
#
# **Track:** advanced &nbsp;·&nbsp; **Prerequisites:** Chapters 5 and 7
#
# **Reading:** Bevington & Robinson, ch. 5 · Rouaud, ch. III.D · JCGM 101:2008
# (GUM Supplement 1) · Press *et al.*, *Numerical Recipes*, ch. 7
#
# Monte Carlo simulation underpins modern metrology (JCGM 101:2008) and runs
# throughout this book: auditing analytical uncertainty formulas, checking
# finite-sample interval coverage, and propagating non-Gaussian or strongly
# nonlinear error distributions without Taylor truncation. This chapter looks
# inside the Monte Carlo engine itself — how random variates are generated,
# correlated, error-bounded, and variance-reduced.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
# * **Conceptual:** Explain deterministic pseudo-random seeding, inverse-CDF
#   and acceptance–rejection sampling (including spherical solid-angle
#   Jacobians), Cholesky correlation transforms, $M^{-1/2}$ error scaling for
#   moments and tail quantiles, and Latin hypercube stratification.
# * **Algorithmic:** Implement inverse-transform samplers, envelope-bounded
#   rejection samplers, Cholesky multivariate normal generators, and Latin
#   hypercube designs transparently in NumPy and SciPy before invoking
#   `ep.monte_carlo`.
# * **Verification:** Verify empirical moments and acceptance rates against
#   exact closed-form integrals, validate the quantile standard-error formula
#   $u(q_p) = \sqrt{p(1-p)/M}/f(q_p)$ across four decades of $M$, and measure
#   Latin hypercube sample-size savings.
#
# ## Physical Principles and Statistical Foundations
#
# In GUM Supplement 1 (JCGM 101:2008), a physical measurement model
# $Y = f(X_1, \dots, X_k)$ maps a joint input probability density
# $p_{\boldsymbol{X}}(\boldsymbol{x})$ onto an output probability density
# $p_Y(y)$ defined by the expectation integral
#
# $$ \langle g(Y) \rangle = \int_{\mathbb{R}^k} g\bigl(f(\boldsymbol{x})\bigr)\,p_{\boldsymbol{X}}(\boldsymbol{x})\,\mathrm{d}^k x . $$
#
# Drawing $M$ independent realisations $\boldsymbol{x}^{(m)} \sim p_{\boldsymbol{X}}$
# and evaluating $y^{(m)} = f(\boldsymbol{x}^{(m)})$ approximates any expectation
# $\langle g(Y)\rangle$ by the sample average $\frac{1}{M}\sum_{m=1}^M g(y^{(m)})$
# with statistical standard uncertainty $\operatorname{std}[g(Y)] / \sqrt{M}$,
# *independent of the input dimension $k$*.
#
# Three mathematical transformations turn uniform variates $u \sim \mathcal{U}(0, 1)$
# into physical input distributions:
#
# 1. **Inverse transform:** For a strictly increasing cumulative distribution
#    $F(x)$, setting $x = F^{-1}(u)$ satisfies $\mathbb{P}(x \le a) = \mathbb{P}(u \le F(a)) = F(a)$.
# 2. **Acceptance–rejection:** Given an unnormalised target density $q(x)$ and
#    a tractable proposal $g(x)$ with $q(x) \le M_{\mathrm{env}} g(x)$ everywhere,
#    accepting draws $x \sim g$ with probability $q(x) / [M_{\mathrm{env}} g(x)]$
#    yields exact samples from $p(x) = q(x) / \int q(x')\,\mathrm{d}x'$ with
#    acceptance efficiency $\eta = \int q(x)\,\mathrm{d}x / M_{\mathrm{env}}$.
# 3. **Cholesky correlation mapping:** Factoring a symmetric positive-definite
#    covariance matrix as $\mathsf{C} = \mathsf{L}\mathsf{L}^{\mathsf{T}}$ maps
#    independent standard normals $\boldsymbol{z} \sim \mathcal{N}(\boldsymbol{0}, \mathsf{I})$
#    to correlated inputs $\boldsymbol{x} = \boldsymbol{\mu} + \mathsf{L}\boldsymbol{z}$
#    with exact covariance $\langle\delta\boldsymbol{x}\,\delta\boldsymbol{x}^{\mathsf{T}}\rangle = \mathsf{L}\mathsf{I}\mathsf{L}^{\mathsf{T}} = \mathsf{C}$.
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $M$ | Number of Monte Carlo realisations | $-$ |
# | $u$ | Standard uniform pseudo-random variate on $[0, 1)$ | $-$ |
# | $\theta,\ \mathrm{d}\Omega$ | Polar scattering angle and spherical solid-angle element $2\pi\sin\theta\,\mathrm{d}\theta$ | $\mathrm{rad},\ \mathrm{sr}$ |
# | $\eta$ | Rejection-sampling acceptance efficiency | $-$ |
# | $\mathsf{C},\ \mathsf{L}$ | Input covariance matrix and lower-triangular Cholesky factor | $[x]^2,\ [x]$ |
# | $q_p,\ f(q_p)$ | Output quantile of order $p$ and probability density evaluated at $q_p$ | $[y],\ [y]^{-1}$ |
# | $\rho$ | Cylindrical specimen mass density $4m/(\pi d^2 h)$ | $\mathrm{kg\,m^{-3}}$ |

# %%
from scipy import stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(110)

# %% [markdown]
# ## 10.1 Pseudo-random numbers
#
# Computers generate *pseudo*-random numbers: deterministic sequences produced
# by integer state-transition algorithms that pass stringent statistical tests
# of equidistribution and independence. Two practical requirements govern
# scientific simulations:
#
# * **Generator quality.** Modern generators — NumPy's `default_rng` uses the
#   permuted congruential generator `PCG64` with period $2^{128}$ — show no
#   detectable hyperplane correlations in physical applications, unlike legacy
#   32-bit linear congruential generators whose triples fall onto a small number
#   of planes in $\mathbb{R}^3$.
# * **Reproducibility and seed stability.** Fixing the seed via
#   `np.random.default_rng(seed)` makes every table and figure bit-reproducible.
#   Conversely, any physical conclusion that shifts by more than its quoted
#   Monte Carlo standard error when re-run with a different seed was computed
#   with too small a sample count $M$.
#
# ## 10.2 Sampling from a distribution
#
# Uniform draws $u \in [0, 1)$ serve as the raw material for non-uniform
# distributions.
#
# **Inverse transform.** For an exponential decay density
# $p(x) = \lambda e^{-\lambda x}$ $(x \ge 0)$, $F(x) = 1 - e^{-\lambda x}$
# inverts to $x = -\ln(1 - u) / \lambda$. For a Lorentzian (Cauchy) resonance
# line shape of half-width $\Gamma/2$ around $x_0$,
# $x = x_0 + \frac{\Gamma}{2}\tan[\pi(u - \frac{1}{2})]$.
#
# **Rejection sampling with spherical geometry.** Unpolarised Rayleigh or
# Thomson dipole scattering radiates power per unit solid angle proportional to
# $\mathrm{d}P / \mathrm{d}\Omega \propto 1 + \cos^2\theta$. Because the
# azimuthal-integrated spherical solid-angle element on $\theta \in [0, \pi]$ is
# $\mathrm{d}\Omega = 2\pi\sin\theta\,\mathrm{d}\theta$, the polar-angle
# probability density is
#
# $$ p(\theta) \propto (1 + \cos^2\theta)\sin\theta, \qquad
#    p(\theta) = \frac{3}{8}(1 + \cos^2\theta)\sin\theta \quad (\theta \in [0, \pi]) , $$
#
# since $\int_0^\pi (1 + \cos^2\theta)\sin\theta\,\mathrm{d}\theta = \int_{-1}^{1}(1 + \mu^2)\,\mathrm{d}\mu = \frac{8}{3}$.
# Using a flat proposal on $[0, \pi]$ bounded by the envelope height $2 \ge (1 + \cos^2\theta)\sin\theta$,
# we draw $\theta \sim \mathcal{U}(0, \pi)$ and $v \sim \mathcal{U}(0, 2)$,
# accepting $\theta$ whenever $v < (1 + \cos^2\theta)\sin\theta$. The exact
# acceptance fraction is the ratio of areas $(8/3) / (2\pi) = 4 / (3\pi) \approx 0.4244$,
# and the second moment is $\langle\cos^2\theta\rangle = \frac{3}{8}\int_{-1}^{1}\mu^2(1 + \mu^2)\,\mathrm{d}\mu = \frac{2}{5} = 0.4000$.
#
# **Normal variables.** The Box–Muller transform maps two independent uniform
# numbers $(u_1, u_2)$ into two independent standard Gaussian variates:
# $z_1 = \sqrt{-2\ln(1 - u_1)}\cos(2\pi u_2)$ and
# $z_2 = \sqrt{-2\ln(1 - u_1)}\sin(2\pi u_2)$.

# %%
u = rng.random(200_000)
lam = 0.5
x_exp = -np.log1p(-u) / lam
x_cau = np.tan(np.pi * (u - 0.5))
assert abs(float(x_exp.mean()) - 1.0 / lam) < 0.02
assert abs(float(x_exp.std(ddof=1)) - 1.0 / lam) < 0.02
q25, q75 = np.quantile(x_cau, [0.25, 0.75])
assert abs(float(q25) + 1.0) < 0.02 and abs(float(q75) - 1.0) < 0.02
print(
    f"exponential by inverse transform: mean {x_exp.mean():.3f} (exact {1.0 / lam:.3f}), "
    f"std {x_exp.std(ddof=1):.3f} (exact {1.0 / lam:.3f})"
)
print(
    f"Cauchy by inverse transform: median {np.median(x_cau):+.4f}, "
    f"quartiles [{q25:+.3f}, {q75:+.3f}] (exact [-1.000, +1.000])"
)


def sample_dipole(n_target, gen):
    """Sample polar angle theta in [0, pi] with density (3/8)(1 + cos^2 theta) sin theta."""
    chunks = []
    n_have = 0
    tries = 0
    accepted = 0
    while n_have < n_target:
        batch = 2 * (n_target - n_have) + 1024
        th = gen.uniform(0.0, np.pi, batch)
        q_val = (1.0 + np.cos(th) ** 2) * np.sin(th)
        acc = gen.random(batch) * 2.0 < q_val  # flat box height 2 >= max q_val
        kept = th[acc]
        chunks.append(kept)
        n_have += kept.size
        tries += batch
        accepted += int(acc.sum())
    return np.concatenate(chunks)[:n_target], accepted / tries


theta, eff = sample_dipole(200_000, rng)
exact_eff = 4.0 / (3.0 * np.pi)
cos2_mean = float(np.mean(np.cos(theta) ** 2))
assert abs(eff - exact_eff) < 4e-3
assert abs(cos2_mean - 0.4) < 4e-3
print(
    f"dipole rejection sampler: acceptance {eff:.4f} (exact 4/(3 pi) = {exact_eff:.4f});  "
    f"<cos^2 theta> = {cos2_mean:.4f} (exact 0.4000)"
)

u1, u2 = rng.random(100_000), rng.random(100_000)
z1 = np.sqrt(-2.0 * np.log1p(-u1)) * np.cos(2.0 * np.pi * u2)
assert abs(float(z1.mean())) < 0.015 and abs(float(z1.std(ddof=1)) - 1.0) < 0.015
print(f"Box-Muller Gaussian: mean {z1.mean():+.4f}, std {z1.std(ddof=1):.4f}, excess kurtosis {stats.kurtosis(z1):+.3f}")

# %% [markdown]
# ## 10.3 Correlated inputs and Inside the Algorithm
#
# ## Inside the Algorithm
#
# To propagate correlated measurement inputs $\boldsymbol{x} \sim \mathcal{N}(\boldsymbol{\mu}, \mathsf{C})$
# (Chapter 12), we factor $\mathsf{C} = \mathsf{L}\mathsf{L}^{\mathsf{T}}$ by
# Cholesky decomposition and transform an $(M \times k)$ matrix $\mathsf{Z}$ of
# independent standard normal variates via $\mathsf{X} = \boldsymbol{\mu} + \mathsf{Z}\mathsf{L}^{\mathsf{T}}$,
# then evaluate the vectorised physical model $f$ across all $M$ rows at once.
# Below we implement this Cholesky Monte Carlo propagator transparently from
# scratch and verify consistency with `ep.monte_carlo(..., cov=C)`.
#
# > **Numerical Watch-Outs:**
# > * **Use `-np.log1p(-u)` rather than `-np.log(u)` on $[0, 1)$:** Because
# >   IEEE-754 uniform generators return $u \in [0, 1)$ *including* exact zero,
# >   `np.log(0.0)` triggers `-inf` and `RuntimeWarning`, whereas `1 - u` lies
# >   strictly in $(0, 1]$ and `log1p(-u)` preserves precision near $u = 0$.
# > * **Validate positive definiteness before Cholesky factorisation:** Empirical
# >   or rounded pairwise correlation matrices can possess small negative
# >   eigenvalues and raise `LinAlgError` in `np.linalg.cholesky`; check
# >   `np.linalg.eigvalsh(C).min() > 0` (as `ep.monte_carlo` does) before
# >   sampling.
# > * **Never apply i.i.d. $1/\sqrt{M}$ formulas to a single Latin hypercube
# >   run:** Stratification induces negative correlation among rows within one
# >   design; estimate LHS sampling uncertainty by repeating $R$ independent LHS
# >   designs with fresh seeds.

# %%
def cholesky_mc_scratch(model_fn, mu_vec, cov_mat, n_samples, gen):
    """Transparent Cholesky-factorised multivariate Gaussian Monte Carlo propagator."""
    mu_arr = np.asarray(mu_vec, dtype=float)
    L_chol = np.linalg.cholesky(cov_mat)
    Z_std = gen.normal(0.0, 1.0, size=(n_samples, mu_arr.size))
    X_corr = mu_arr + Z_std @ L_chol.T
    return X_corr, model_fn(*X_corr.T)


R_target = np.array([[1.0, 0.8, 0.2], [0.8, 1.0, 0.5], [0.2, 0.5, 1.0]])
u_vec = np.array([0.1, 0.2, 0.3])
C_in = R_target * np.outer(u_vec, u_vec)
mu_vec3 = np.array([1.0, 2.0, 3.0])
lin_comb = lambda x1, x2, x3: x1 + 2.0 * x2 - x3

xs_corr, y_chol = cholesky_mc_scratch(lin_comb, mu_vec3, C_in, 200_000, rng)
y_ep_mc = ep.monte_carlo(lin_comb, mu_vec3, cov=C_in, n=200_000, rng=rng)
_, u_exact_lin = ep.propagate(lin_comb, mu_vec3, cov=C_in)

R_emp = np.corrcoef(xs_corr.T)
assert np.allclose(R_emp, R_target, atol=8e-3)
assert np.isclose(float(y_chol.std(ddof=1)), u_exact_lin, rtol=8e-3)
assert np.isclose(float(y_ep_mc.std(ddof=1)), u_exact_lin, rtol=8e-3)

print("target correlation:\n", np.round(R_target, 3))
print("sample correlation:\n", np.round(R_emp, 3))
print(
    f"u(x1 + 2 x2 - x3): exact {u_exact_lin:.4f}, "
    f"scratch Cholesky MC {y_chol.std(ddof=1):.4f}, ep.monte_carlo {y_ep_mc.std(ddof=1):.4f}"
)

# %% [markdown]
# ## 10.4 How accurate is a Monte Carlo result?
#
# Every Monte Carlo summary computed from $M$ independent trials carries a
# sampling uncertainty proportional to $M^{-1/2}$, with a prefactor determined
# by the statistic being estimated. For an output with standard deviation
# $\sigma$ and density $f(y)$:
#
# * the **sample mean** has standard error $u(\bar{y}) = \sigma / \sqrt{M}$;
# * the **sample standard deviation** has standard error
#   $u(s) \approx \sigma / \sqrt{2M}$ for Gaussian outputs (Section 4.3), and
#   larger when fourth-moment kurtosis is positive;
# * an **empirical quantile** $\hat{q}_p$ of order $p$ (such as the $2.5\,\%$ and
#   $97.5\,\%$ endpoints of a $95\,\%$ coverage interval) has asymptotic
#   standard error
#
#   $$ u(\hat{q}_p) \approx \frac{1}{f(q_p)}\sqrt{\frac{p(1 - p)}{M}} . $$
#
# Because $f(q_p)$ is small in the distribution tails, extreme quantiles require
# far more trials than means or standard deviations. JCGM 101:2008 recommends
# $M \ge 10^6$ trials when reporting $95\,\%$ coverage intervals to two
# significant uncertainty digits.

# %%
M_values = np.array([100, 1_000, 10_000, 100_000])
n_rep = 400
print("    M     u(mean)    sigma/sqrt(M)    u(std)/std   1/sqrt(2M)    u(q97.5)   formula")
mc_acc = []
q975_exact = float(stats.norm.ppf(0.975))
f_q975 = float(stats.norm.pdf(q975_exact))
for M_cur in M_values:
    smp = rng.normal(0.0, 1.0, (n_rep, int(M_cur)))
    means = smp.mean(axis=1)
    sds = smp.std(axis=1, ddof=1)
    qs = np.quantile(smp, 0.975, axis=1)
    q_formula = float(np.sqrt(0.975 * 0.025 / M_cur) / f_q975)
    mc_acc.append((int(M_cur), float(means.std(ddof=1)), float(sds.std(ddof=1)), float(qs.std(ddof=1)), q_formula))
    print(
        f"{int(M_cur):7d}   {mc_acc[-1][1]:.5f}     {1.0 / np.sqrt(M_cur):.5f}         "
        f"{mc_acc[-1][2]:.4f}      {1.0 / np.sqrt(2.0 * M_cur):.4f}      "
        f"{mc_acc[-1][3]:.4f}    {q_formula:.4f}"
    )

# Verify quantile error exceeds mean error by ~2.67x on normal data and matches formula
for M_c, u_m, u_s, u_q, q_th in mc_acc:
    assert abs(u_m - 1.0 / np.sqrt(M_c)) / (1.0 / np.sqrt(M_c)) < 0.12
    assert abs(u_s - 1.0 / np.sqrt(2.0 * M_c)) / (1.0 / np.sqrt(2.0 * M_c)) < 0.12
    assert abs(u_q - q_th) / q_th < 0.14

# %% [markdown]
# At $M = 10^4$, the $97.5\,\%$ quantile still jitters by $0.027\,\sigma$ — nearly
# three times the uncertainty of the mean $(0.010\,\sigma)$ and four times that
# of the standard deviation $(0.007\,\sigma)$.
#
# ## 10.5 Variance reduction: stratified and Latin hypercube sampling
#
# Unstructured random draws cluster in some regions of the input domain and
# leave gaps in others. **Stratified sampling** partitions $[0, 1)$ into $M$
# equal-probability intervals $[(j - 1)/M, j/M)$ and draws one point uniformly
# inside each stratum. In $k$ dimensions, a full Cartesian grid of strata would
# require $M^k$ evaluations. **Latin hypercube sampling** (LHS; McKay, Beckman,
# and Conover, 1979) stratifies each of the $k$ marginals into $M$ strata and
# pairs them via independent random permutations, requiring only $M$ model
# evaluations while guaranteeing perfect 1-D projection uniformity.
#
# Below we test LHS against plain Monte Carlo on the cylindrical specimen
# density $\rho = 4m / (\pi d^2 h)$ $(\mathrm{kg\,m^{-3}})$ of Chapter 3, whose
# log-derivatives are nearly additive across the small input uncertainties.

# %%
def lhs_normal(n_pts, means, sds, gen):
    """Latin hypercube design mapped onto independent Gaussian marginals."""
    k_dim = len(means)
    out = np.empty((n_pts, k_dim), dtype=float)
    for j in range(k_dim):
        strata_u = (gen.permutation(n_pts) + gen.random(n_pts)) / n_pts
        out[:, j] = means[j] + sds[j] * stats.norm.ppf(strata_u)
    return out


density = lambda m, d, h: 4.0 * m / (np.pi * d**2 * h)
mu_in = np.array([23.45e-3, 9.98e-3, 35.10e-3])  # mass (kg), diameter (m), height (m)
sd_in = np.array([0.01e-3, 0.02e-3, 0.05e-3])
_, u_lin = ep.propagate(density, mu_in, sd_in)

print("    M     rel. spread of estimated u(rho): plain MC    Latin hypercube    gain in M")
lhs_rows = []
for M_lhs in (50, 200, 1000, 5000):
    est_mc, est_lhs = [], []
    for _ in range(300):
        X_plain = rng.normal(mu_in, sd_in, (M_lhs, 3))
        est_mc.append(float(density(*X_plain.T).std(ddof=1)))
        X_lhs = lhs_normal(M_lhs, mu_in, sd_in, rng)
        est_lhs.append(float(density(*X_lhs.T).std(ddof=1)))
    rel_mc = float(np.std(est_mc, ddof=1) / u_lin)
    rel_lhs = float(np.std(est_lhs, ddof=1) / u_lin)
    lhs_rows.append((M_lhs, rel_mc, rel_lhs))
    print(f"{M_lhs:6d}                    {rel_mc:.4f}              {rel_lhs:.4f}            {(rel_mc / rel_lhs) ** 2:5.1f}")

assert all(r_lhs < r_mc for _, r_mc, r_lhs in lhs_rows)
assert (lhs_rows[-1][1] / lhs_rows[-1][2]) ** 2 > 2.5

# %% [markdown]
# For this nearly additive physical model, Latin hypercube sampling reduces the
# scatter of the estimated standard uncertainty $u(\rho)$ by roughly a factor of
# two, equivalent to a $3.5\times$ to $4.5\times$ reduction in required model
# evaluations (for estimating the *mean* $\langle\rho\rangle$, the variance
# reduction factor exceeds $50\times$ in efficiency). Whenever each evaluation requires a
# costly PDE solve or molecular trajectory, LHS saves substantial compute time.

# %%
fig, axes = ep.figure(2, 2, height=7.2)

# (a) Exponential inverse-transform histogram vs exact PDF
ax = axes[0, 0]
bins_x = np.linspace(0.0, 10.0, 81)
ax.hist(x_exp, bins=bins_x, density=True, color=ep.COLORS["sky"], edgecolor="none", label="inverse transform")
ax.plot(bins_x, lam * np.exp(-lam * bins_x), color=ep.COLORS["indigo"], lw=1.6, label=r"$\lambda e^{-\lambda x}$")
ax.set_xlabel("$x$ (-)")
ax.set_ylabel("probability density (-)")
ax.legend(loc="upper right")
ep.panel_label(ax, "(a)", x=0.88, y=0.14)

# (b) Rejection sampling of dipole polar-angle distribution
ax = axes[0, 1]
tt = np.linspace(0.0, np.pi, 300)
ax.hist(theta, bins=60, density=True, color=ep.COLORS["peach"], edgecolor="none", label="accepted samples")
ax.plot(
    tt,
    0.375 * (1.0 + np.cos(tt) ** 2) * np.sin(tt),
    color=ep.COLORS["indigo"],
    lw=1.6,
    label=r"$\frac{3}{8}(1 + \cos^2\theta)\sin\theta$",
)
ax.axhline(2.0 * 0.375, color=ep.COLORS["crimson"], ls="--", lw=1.2, label="scaled flat envelope")
ax.set_xlabel(r"polar angle $\theta$ (rad)")
ax.set_ylabel(r"probability density ($\mathrm{rad}^{-1}$)")
ax.set_ylim(0.0, 1.15)
ax.legend(loc="upper right", fontsize=8.1)
ep.panel_label(ax, "(b)")

# (c) Monte Carlo standard-error scaling with M^(-1/2) slope triangle
ax = axes[1, 0]
Ms = np.array([r[0] for r in mc_acc], dtype=float)
ax.loglog(Ms, [r[1] for r in mc_acc], "o", color=ep.COLORS["cobalt"], label="mean")
ax.loglog(Ms, [r[2] for r in mc_acc], "s", color=ep.COLORS["cerulean"], label="standard deviation")
ax.loglog(Ms, [r[3] for r in mc_acc], "^", color=ep.COLORS["crimson"], label="97.5 % quantile")
ax.loglog(Ms, 1.0 / np.sqrt(Ms), "-", color=ep.COLORS["cobalt"], lw=1.1)
ax.loglog(Ms, 1.0 / np.sqrt(2.0 * Ms), "-", color=ep.COLORS["cerulean"], lw=1.1)
ax.loglog(Ms, [r[4] for r in mc_acc], "-", color=ep.COLORS["crimson"], lw=1.1)
ep.slope_triangle(ax, x0=1.2e3, y0=0.14, slope=-0.5, width_decades=0.6, label=r"$M^{-1/2}$", above=True)
ax.set_xlabel("number of samples $M$ (-)")
ax.set_ylabel(r"standard error (units of $\sigma$)")
ax.legend(loc="lower left", fontsize=8.2)
ep.panel_label(ax, "(c)", x=0.88)

# (d) Plain Monte Carlo vs Latin hypercube precision for u(rho)
ax = axes[1, 1]
Ml = np.array([r[0] for r in lhs_rows], dtype=float)
ax.loglog(Ml, [r[1] for r in lhs_rows], "o-", color=ep.COLORS["cobalt"], label="plain Monte Carlo")
ax.loglog(Ml, [r[2] for r in lhs_rows], "s-", color=ep.COLORS["crimson"], label="Latin hypercube")
ep.slope_triangle(ax, x0=300.0, y0=0.015, slope=-0.5, width_decades=0.55, label=r"$M^{-1/2}$", above=False)
ax.set_xlabel("number of samples $M$ (-)")
ax.set_ylabel(r"relative error of estimated $u(\rho)$ (-)")
ax.legend(loc="lower left", fontsize=8.3)
ep.panel_label(ax, "(d)", x=0.88)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a) — Tier 1 inverse-CDF verification:** Shaded histogram of
#   $2\times 10^5$ variates $x = -\ln(1 - u)/\lambda$ $(\lambda = 0.5)$ overlays
#   the exact analytical exponential density $\lambda e^{-\lambda x}$.
# * **Panel (b) — Tier 1 spherical rejection-sampling verification:** Shaded
#   histogram of $2\times 10^5$ accepted polar angles agrees pointwise with the
#   normalised solid-angle dipole density $\frac{3}{8}(1 + \cos^2\theta)\sin\theta$
#   $(\mathrm{rad}^{-1})$; the ratio of the area under the solid curve to the
#   area below the dashed flat envelope $(0.75\,\mathrm{rad}^{-1})$ equals the
#   acceptance efficiency $4/(3\pi) \approx 0.424$.
# * **Panel (c) — Tier 1 $M^{-1/2}$ convergence audit:** Markers show empirical
#   standard errors across $400$ independent Gaussian simulations for the mean,
#   standard deviation, and $97.5\,\%$ quantile; solid lines plot the exact
#   analytical prefactors $\sigma/\sqrt{M}$, $\sigma/\sqrt{2M}$, and
#   $\sqrt{p(1-p)/M}/f(q_p)$, all sharing the $-1/2$ log-log slope.
# * **Panel (d) — Tier 1 variance-reduction benchmark:** Curves compare the
#   relative standard deviation of $300$ independent estimates of cylinder-density
#   uncertainty $u(\rho)$ using plain Monte Carlo versus Latin hypercube
#   sampling, showing the parallel $M^{-1/2}$ decay with a vertical variance
#   offset favouring LHS.
#
# ## Summary and Self-Check Questions
#
# * Fix explicit seeds (`np.random.default_rng(seed)`) for reproducibility and
#   choose $M$ large enough that reported digits are invariant to seed changes.
# * Inverse-CDF transforms, envelope acceptance–rejection (including geometric
#   solid-angle Jacobians such as $\sin\theta$ factors), and Cholesky factorisations
#   $\mathsf{C} = \mathsf{L}\mathsf{L}^{\mathsf{T}}$ turn uniform draws into
#   arbitrary marginal and correlated Gaussian inputs.
# * All Monte Carlo statistical uncertainties decay as $M^{-1/2}$ regardless of
#   input dimension, but tail quantiles carry a $1/f(q_p)$ penalty that demands
#   $M \sim 10^5$ to $10^6$ for two-digit $95\,\%$ coverage intervals.
# * Latin hypercube sampling stratifies every input coordinate simultaneously
#   and cuts required sample counts on nearly additive expensive models;
#   evaluate its uncertainty by replicating independent LHS designs.
#
# > **Self-Check Question 1:** Why is the polar-angle probability density for
# > isotropic radiation on a sphere $p(\theta) = \frac{1}{2}\sin\theta$ on
# > $[0, \pi]$ rather than a flat uniform density $1/\pi$?
# >
# > *Answer:* Equal intervals $\mathrm{d}\theta$ near the poles (where $\theta \approx 0$
# > or $\theta \approx \pi$ rad) sweep out vanishingly thin rings of area
# > $\mathrm{d}\Omega = 2\pi\sin\theta\,\mathrm{d}\theta$, whereas equal
# > intervals near the equator $(\theta = \pi/2)$ sweep out maximal area.
# > Integrating uniform intensity per steradian over azimuth $\phi \in [0, 2\pi)$
# > multiplies by the spherical Jacobian $\sin\theta$.
#
# > **Self-Check Question 2:** Why does the Monte Carlo convergence rate
# > $O(M^{-1/2})$ outperform deterministic tensor-product quadrature once a
# > physical model has $k \gtrsim 6$ uncertain inputs?
# >
# > *Answer:* A deterministic rule with $n$ nodes per axis requires $M = n^k$
# > evaluations, so an $O(n^{-r})$ quadrature error scales with total work $M$
# > as $O(M^{-r/k})$, which degrades rapidly as $k$ grows (the curse of
# > dimensionality). Monte Carlo's $O(M^{-1/2})$ rate depends only on output
# > variance, never on $k$.
#
# ## References
#
# * JCGM 101:2008, *Evaluation of measurement data — Supplement 1 to the
#   "Guide to the expression of uncertainty in measurement": Propagation of
#   distributions using a Monte Carlo method*.
# * W. H. Press, S. A. Teukolsky, W. T. Vetterling and B. P. Flannery,
#   *Numerical Recipes*, 3rd ed. (Cambridge University Press, 2007), ch. 7.
# * M. D. McKay, R. J. Beckman and W. J. Conover, "A comparison of three
#   methods for selecting values of input variables in the analysis of output
#   from a computer code", *Technometrics* **21**, 239 (1979).
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/10_solutions.ipynb)
#
# 1. **Rayleigh inverse-transform sampler:** Derive the cumulative distribution
#    function $F(r)$ and its exact inverse $F^{-1}(u)$ for the Rayleigh
#    distribution $p(r) = (r/\sigma^2)e^{-r^2/(2\sigma^2)}$ $(r \ge 0)$, draw
#    $2\times 10^5$ samples for $\sigma = 1.5\,\mathrm{m}$, and verify both the
#    mean $\sigma\sqrt{\pi/2}$ and variance $(2 - \pi/2)\sigma^2$.
# 2. **Tightening the dipole rejection envelope:** Replace the flat proposal of
#    Section 10.2 with the isotropic solid-angle proposal
#    $g(\theta) = \frac{1}{2}\sin\theta$ on $[0, \pi]$, sampled analytically via
#    $\theta = \arccos(1 - 2u)$. Derive the tightest envelope constant
#    $M_{\mathrm{env}}$, prove that the exact acceptance efficiency rises from
#    $4/(3\pi) \approx 0.4244$ to $2/3 \approx 0.6667$, and verify both the
#    acceptance rate and $\langle\cos^2\theta\rangle = 2/5$ numerically.
# 3. **Inconsistent pairwise correlations and Cholesky failure:** Construct a
#    symmetric $3\times 3$ unit-diagonal matrix with pairwise correlations
#    $\rho_{12} = 0.80$, $\rho_{23} = 0.80$, and $\rho_{13} = -0.20$. Compute
#    its eigenvalues, demonstrate that `np.linalg.cholesky` raises `LinAlgError`,
#    and derive from $\operatorname{var}(Z_1 - Z_2 + Z_3) \ge 0$ (or the
#    determinant condition $1 - \rho_{12}^2 - \rho_{23}^2 - \rho_{13}^2 + 2\rho_{12}\rho_{23}\rho_{13} \ge 0$ directly)
#    the exact admissible interval for $\rho_{13}$ given $\rho_{12} = \rho_{23} = 0.80$.
# 4. **Sample count for an extreme $99.5\,\%$ tail quantile:** Using the
#    asymptotic quantile variance formula of Section 10.4, calculate the minimum
#    number of samples $M$ required to estimate the $99.5\,\%$ quantile of a
#    standard normal output with standard error $u(\hat{q}_{0.995}) \le 0.01\,\sigma$,
#    compare it with the sample count needed for the $97.5\,\%$ quantile, and
#    verify the predicted standard error at that $M$ by replicated Monte Carlo
#    trials.
# 5. **Latin hypercube sampling on a heavy-tailed nonlinear ratio:** Repeat the
#    plain-MC versus LHS precision comparison across $M \in \{200, 1000, 5000\}$
#    for the strongly nonlinear ratio $y = a / b$ with $a = 1.00 \pm 0.05$ and
#    $b = 1.0 \pm 0.3$ (compare the stability of both the median and the central
#    $68.27\,\%$ interval half-width, as well as the sample standard deviation),
#    and explain why LHS still improves quantile stability while the sample
#    standard deviation fails to converge under either method.

# %% [markdown]
# ***
#
# **Previous:** [9. Outliers and the rejection of data](09_outliers_and_data_rejection.ipynb) &nbsp;·&nbsp; **Next:** [11. Fitting a straight line](../part3_data_analysis/11_fitting_a_straight_line.ipynb)
