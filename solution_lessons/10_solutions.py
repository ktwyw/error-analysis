# %% [markdown]
# # Chapter 10 — Worked Solutions: Monte Carlo methods
#
# [← Back to Chapter 10](../notebooks/part2_probability_statistics/10_monte_carlo_methods.ipynb)
#
# Complete analytical derivations, executable verification code, quantitative
# `assert` checks, and diagnostic figures for all five exercises in Chapter 10.

# %%
from scipy import stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1010)

# %% [markdown]
# ## Exercise 10.1 — Rayleigh inverse-transform sampler
#
# **Problem.** Sample the Rayleigh distribution
# $p(r) = (r/\sigma^2)e^{-r^2/(2\sigma^2)}$ $(r \ge 0)$ by inverse transform for
# $\sigma = 1.5\,\mathrm{m}$ and verify its theoretical mean and variance.
#
# **Derivation.** Integrating $p(r)$ from $0$ to $r$ gives
# $F(r) = 1 - e^{-r^2/(2\sigma^2)}$. Setting $u = F(r)$ (or $1 - u$ identically)
# inverts cleanly to
#
# $$ r = F^{-1}(u) = \sigma\sqrt{-2\ln(1 - u)}, \qquad u \in [0, 1) , $$
#
# with exact moments $\langle r\rangle = \sigma\sqrt{\pi/2}$ and
# $\operatorname{var}(r) = (2 - \pi/2)\sigma^2$.

# %%
sig_ray = 1.5  # m
u_ray = rng.random(200_000)
r_samples = sig_ray * np.sqrt(-2.0 * np.log1p(-u_ray))

mean_ray_exact = float(sig_ray * np.sqrt(0.5 * np.pi))
var_ray_exact = float((2.0 - 0.5 * np.pi) * sig_ray**2)

print(f"Rayleigh mean: simulated {r_samples.mean():.4f} m, exact {mean_ray_exact:.4f} m")
print(f"Rayleigh var : simulated {r_samples.var(ddof=1):.4f} m^2, exact {var_ray_exact:.4f} m^2")

assert abs(float(r_samples.mean()) - mean_ray_exact) < 0.01
assert abs(float(r_samples.var(ddof=1)) - var_ray_exact) < 0.01

# %% [markdown]
# ## Exercise 10.2 — Tightening the dipole rejection envelope
#
# **Problem.** Sample $p(\theta) = \frac{3}{8}(1 + \cos^2\theta)\sin\theta$ on
# $[0, \pi]$ using the isotropic solid-angle proposal
# $g(\theta) = \frac{1}{2}\sin\theta$ via inverse transform, derive the tightest
# envelope constant $M_{\mathrm{env}}$, and compare acceptance rates.
#
# **Derivation.** For $g(\theta) = \frac{1}{2}\sin\theta$, the CDF is
# $G(\theta) = \frac{1}{2}(1 - \cos\theta) = u$, giving
# $\theta = \arccos(1 - 2u)$. The density ratio is
#
# $$ \frac{p(\theta)}{g(\theta)} = \frac{\frac{3}{8}(1 + \cos^2\theta)\sin\theta}{\frac{1}{2}\sin\theta}
#    = \frac{3}{4}(1 + \cos^2\theta) \le \frac{3}{4}(1 + 1) = \frac{3}{2} = M_{\mathrm{env}} . $$
#
# Accepting with probability $p(\theta) / [M_{\mathrm{env}} g(\theta)] = \frac{1}{2}(1 + \cos^2\theta)$
# yields exact acceptance efficiency $\eta = 1 / M_{\mathrm{env}} = 2/3 \approx 0.6667$,
# a $57\,\%$ gain over the flat envelope's $4/(3\pi) \approx 0.4244$.

# %%
def sample_dipole_sin_envelope(n_target, gen):
    """Dipole polar-angle sampler using g(theta) = (1/2) sin(theta) proposal."""
    chunks = []
    have = 0
    tries = 0
    acc_total = 0
    while have < n_target:
        batch = int(1.6 * (n_target - have)) + 1024
        mu_prop = 1.0 - 2.0 * gen.random(batch)  # cos(theta) ~ Uniform(-1, 1)
        acc = gen.random(batch) < 0.5 * (1.0 + mu_prop**2)
        chunks.append(np.arccos(mu_prop[acc]))
        have += int(acc.sum())
        tries += batch
        acc_total += int(acc.sum())
    return np.concatenate(chunks)[:n_target], acc_total / tries


th_sin, eff_sin = sample_dipole_sin_envelope(200_000, rng)
cos2_sin = float(np.mean(np.cos(th_sin) ** 2))

print(f"sin(theta) proposal acceptance: {eff_sin:.4f} (exact 2/3 = {2.0 / 3.0:.4f}, vs flat 0.4244)")
print(f"accepted <cos^2 theta>        : {cos2_sin:.4f} (exact 0.4000)")

assert abs(eff_sin - 2.0 / 3.0) < 4e-3
assert abs(cos2_sin - 0.4) < 4e-3

# %% [markdown]
# ## Exercise 10.3 — Inconsistent pairwise correlations and Cholesky failure
#
# **Problem.** Construct a $3\times 3$ correlation matrix with
# $\rho_{12} = \rho_{23} = 0.80$ and $\rho_{13} = -0.20$, show that Cholesky
# factorisation fails, and derive the exact admissible range of $\rho_{13}$.
#
# **Derivation.** Any genuine covariance/correlation matrix $\mathsf{R}$ must
# yield non-negative variance $\boldsymbol{w}^{\mathsf{T}}\mathsf{R}\boldsymbol{w} \ge 0$
# for every vector $\boldsymbol{w}$. For $\boldsymbol{w} = (1, -1, 1)^{\mathsf{T}}$
# on unit-variance variables,
# $\operatorname{var}(Z_1 - Z_2 + Z_3) = 3 - 2\rho_{12} - 2\rho_{23} + 2\rho_{13} = 3 - 3.2 + 2(-0.2) = -0.6 < 0$,
# which is impossible. More sharply, $\det\mathsf{R} = 1 - \rho_{12}^2 - \rho_{23}^2 - \rho_{13}^2 + 2\rho_{12}\rho_{23}\rho_{13} \ge 0$
# gives the tight bound
# $\rho_{12}\rho_{23} - \sqrt{(1 - \rho_{12}^2)(1 - \rho_{23}^2)} \le \rho_{13} \le \rho_{12}\rho_{23} + \sqrt{(1 - \rho_{12}^2)(1 - \rho_{23}^2)}$,
# or $0.64 - 0.36 = 0.28 \le \rho_{13} \le 1.00$: two variables each $80\,\%$
# correlated with $Z_2$ cannot be negatively correlated with each other.

# %%
R_bad = np.array([[1.0, 0.80, -0.20], [0.80, 1.0, 0.80], [-0.20, 0.80, 1.0]])
eigvals_bad = np.linalg.eigvalsh(R_bad)
cholesky_failed = False
try:
    np.linalg.cholesky(R_bad)
except np.linalg.LinAlgError:
    cholesky_failed = True

rho12 = rho23 = 0.80
rho13_min = rho12 * rho23 - np.sqrt((1.0 - rho12**2) * (1.0 - rho23**2))
rho13_max = rho12 * rho23 + np.sqrt((1.0 - rho12**2) * (1.0 - rho23**2))

print("Eigenvalues of inconsistent correlation matrix:", np.round(eigvals_bad, 4))
print(f"Cholesky raised LinAlgError: {cholesky_failed}")
print(f"Admissible interval for rho_13 when rho_12 = rho_23 = 0.80: [{rho13_min:.2f}, {rho13_max:.2f}]")

assert eigvals_bad.min() < -0.10
assert cholesky_failed
assert np.isclose(rho13_min, 0.28, atol=1e-12) and np.isclose(rho13_max, 1.00, atol=1e-12)

# %% [markdown]
# ## Exercise 10.4 — Sample count for an extreme $99.5\,\%$ tail quantile
#
# **Problem.** Find the sample count $M$ needed to estimate the $99.5\,\%$
# quantile of a normal output to $u(\hat{q}_{0.995}) \le 0.01\,\sigma$ and
# verify by replicated simulation.
#
# **Derivation.** Inverting $u(\hat{q}_p) = \sqrt{p(1 - p)/M} / f(q_p) \le \Delta$
# for $p = 0.995$, $q_{0.995} = \Phi^{-1}(0.995) = 2.5758$, and
# $f(q_{0.995}) = \phi(2.5758) = 0.01446$ gives
#
# $$ M \ge \frac{p(1 - p)}{[f(q_p)\,\Delta]^2}
#    = \frac{0.995 \times 0.005}{(0.01446 \times 0.01)^2} \approx 2.380 \times 10^5 , $$
#
# more than $3.3\times$ the $M_{0.975} \approx 7.12 \times 10^4$ needed for the
# $97.5\,\%$ quantile.

# %%
def required_M_quantile(p_level, target_se=0.01):
    q_z = float(stats.norm.ppf(p_level))
    f_z = float(stats.norm.pdf(q_z))
    return int(np.ceil(p_level * (1.0 - p_level) / ((f_z * target_se) ** 2)))


M_995 = required_M_quantile(0.995, 0.01)
M_975 = required_M_quantile(0.975, 0.01)

# Replicate 200 trials at M_995 to verify empirical SE == 0.01
q995_reps = np.array([np.quantile(rng.normal(0.0, 1.0, M_995), 0.995) for _ in range(200)])
se_emp_995 = float(q995_reps.std(ddof=1))

print(f"Required M for SE <= 0.01 sigma: p = 97.5 % -> {M_975:,d},  p = 99.5 % -> {M_995:,d}")
print(f"Empirical SE across 200 runs at M = {M_995:,d}: {se_emp_995:.4f} sigma")

assert 235_000 <= M_995 <= 240_000
assert M_995 > 3.2 * M_975
assert abs(se_emp_995 - 0.01) < 0.0018

# %% [markdown]
# ## Exercise 10.5 — Latin hypercube sampling on a heavy-tailed nonlinear ratio
#
# **Problem.** Compare plain Monte Carlo against Latin hypercube sampling across
# $M \in \{200, 1000, 5000\}$ for $y = a/b$ (with $a = 1.00 \pm 0.05$ and
# $b = 1.0 \pm 0.3$ inputs).
#
# **Derivation.** Because $b$ is Gaussian, $p_B(0) > 0$ makes $\operatorname{var}(a/b) = \infty$:
# the sample standard deviation is dominated by whichever draw lands closest to
# $b = 0$ and diverges erratically under *both* plain MC and LHS. By contrast,
# the median and central $68.27\,\%$ inter-quantile half-width depend smoothly on
# bulk quantiles away from $b = 0$, where $a/b$ is monotone in each variable;
# LHS stratifies $b$ cleanly and still reduces $68\,\%$ half-width variance by
# roughly $4\times$ to $6\times$.

# %%
def lhs_normal_2d(n_pts, means, sds, gen):
    out = np.empty((n_pts, 2), dtype=float)
    for j in range(2):
        u_s = (gen.permutation(n_pts) + gen.random(n_pts)) / n_pts
        out[:, j] = means[j] + sds[j] * stats.norm.ppf(u_s)
    return out


mu_ab = np.array([1.00, 1.00])
sd_ab = np.array([0.05, 0.30])
M_rat_grid = np.array([200, 1000, 5000])
se_hw_mc, se_hw_lhs = [], []
sd_of_std_mc, sd_of_std_lhs = [], []

print("    M    SE(68% half-width): plain MC    LHS    gain    |  spread of sample std (plain / LHS)")
for M_r in M_rat_grid:
    hw_m, hw_l, st_m, st_l = [], [], [], []
    for _ in range(250):
        Xm = rng.normal(mu_ab, sd_ab, (int(M_r), 2))
        ym = Xm[:, 0] / Xm[:, 1]
        Xl = lhs_normal_2d(int(M_r), mu_ab, sd_ab, rng)
        yl = Xl[:, 0] / Xl[:, 1]
        qm = np.quantile(ym, [0.15865, 0.84135])
        ql = np.quantile(yl, [0.15865, 0.84135])
        hw_m.append(0.5 * (qm[1] - qm[0]))
        hw_l.append(0.5 * (ql[1] - ql[0]))
        st_m.append(float(ym.std(ddof=1)))
        st_l.append(float(yl.std(ddof=1)))
    sm, sl = float(np.std(hw_m, ddof=1)), float(np.std(hw_l, ddof=1))
    se_hw_mc.append(sm)
    se_hw_lhs.append(sl)
    sd_of_std_mc.append(float(np.std(st_m, ddof=1)))
    sd_of_std_lhs.append(float(np.std(st_l, ddof=1)))
    print(
        f"{int(M_r):5d}                 {sm:.4f}       {sl:.4f}   {(sm / sl) ** 2:4.1f}x   |     "
        f"{sd_of_std_mc[-1]:6.1f} / {sd_of_std_lhs[-1]:6.1f}"
    )

assert all(sl < sm for sm, sl in zip(se_hw_mc, se_hw_lhs))
assert (se_hw_mc[-1] / se_hw_lhs[-1]) ** 2 > 2.5
assert sd_of_std_mc[-1] > 1.0  # non-convergent sample std explodes rather than shrinking as M^-1/2

# %%
fig, axes = ep.figure(1, 2)

# (a) Exercise 10.1 & 10.2: Rayleigh PDF and tightened sin(theta) dipole envelope
ax = axes[0]
rg = np.linspace(0.0, 6.0, 300)
ax.hist(r_samples, bins=70, range=(0.0, 6.0), density=True, color=ep.COLORS["sky"], edgecolor="none", label="inverse-CDF draws")
ax.plot(
    rg,
    (rg / sig_ray**2) * np.exp(-0.5 * (rg / sig_ray) ** 2),
    color=ep.COLORS["indigo"],
    lw=1.6,
    label=r"exact Rayleigh ($\sigma = 1.5$ m)",
)
ax.axvline(mean_ray_exact, color=ep.COLORS["crimson"], ls="--", lw=1.1, label=r"$\sigma\sqrt{\pi/2}$")
ax.set_xlabel("radial distance $r$ (m)")
ax.set_ylabel(r"probability density ($\mathrm{m}^{-1}$)")
ax.legend(loc="upper right", fontsize=8.1)
ep.panel_label(ax, "(a)")

# (b) Exercise 10.5: LHS vs plain MC convergence on 68% half-width of heavy-tailed ratio a/b
ax = axes[1]
ax.loglog(M_rat_grid, se_hw_mc, "o-", color=ep.COLORS["cobalt"], label="plain MC (68 % half-width)")
ax.loglog(M_rat_grid, se_hw_lhs, "s-", color=ep.COLORS["crimson"], label="Latin hypercube (68 % half-width)")
ep.slope_triangle(ax, x0=350.0, y0=0.0085, slope=-0.5, width_decades=0.55, label=r"$M^{-1/2}$", above=False)
ax.set_xticks([200, 500, 1000, 2000, 5000])
ax.set_xticklabels(["200", "500", "1000", "2000", "5000"])
ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_xlim(160, 6200)
ax.set_xlabel("number of samples $M$ (-)")
ax.set_ylabel("SE of 68 % half-width of $a/b$ (-)")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(b)", x=0.06, y=0.18)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (Exercise 10.1 Rayleigh inverse transform):** $2\times 10^5$
#   samples $r = \sigma\sqrt{-2\ln(1 - u)}$ reproduce the exact Rayleigh density
#   and analytical mean $\sigma\sqrt{\pi/2} = 1.880\,\mathrm{m}$ without tuning
#   or rejection overhead.
# * **Panel `(b)` (Exercise 10.5 LHS on heavy-tailed ratio $a/b$ values):** Although the
#   sample variance of $a/b$ is undefined, the central $68.3\,\%$ quantile
#   half-width converges cleanly as $M^{-1/2}$, with Latin hypercube sampling
#   saving roughly $4\times$ to $5\times$ in required evaluations.
#
# ***
#
# [← Chapter 09 Solutions](09_solutions.ipynb) &nbsp;·&nbsp; [Chapter 11 Solutions →](11_solutions.ipynb)
