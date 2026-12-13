# %% [markdown]
# # Chapter 5 — Worked Solutions: Probability distributions and the central limit theorem
#
# [← Back to Chapter 5](../notebooks/part2_probability_statistics/05_probability_distributions.ipynb)
#
# Complete analytical derivations, executable verification code and diagnostic
# figures for all five exercises in Chapter 5.

# %%
from scipy import optimize, stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1005)

# %% [markdown]
# ## Exercise 5.1 — Binomial detector efficiency vs naive Poisson formula
#
# **Problem.** A detector registers $k = 912$ of $n = 1000$ incident particles.
# Report the efficiency $\hat{\varepsilon}$ with its binomial uncertainty, and
# explain why $\sqrt{912} / 1000$ is wrong here.
#
# **Derivation.** Each of the $n = 1000$ known incident particles is a Bernoulli
# trial succeeding with probability $\varepsilon$. Thus $k \sim \text{Binomial}(n, \varepsilon)$
# with variance $n\varepsilon(1 - \varepsilon)$, so $\hat{\varepsilon} = k / n = 0.912$
# has standard uncertainty
#
# $$ u_{\hat{\varepsilon}} = \sqrt{\frac{\hat{\varepsilon}(1 - \hat{\varepsilon})}{n}} = \sqrt{\frac{0.912 \times 0.088}{1000}} \approx 0.008959 \implies \hat{\varepsilon} = 0.9120 \pm 0.0090 . $$
#
# The Poisson approximation requires $p \ll 1$ $(1 - p \approx 1)$. Here
# $p = 0.912$ is close to unity (since $k$ is strictly bounded above by $n = 1000$ trials),
# so the naive Poisson formula $\sqrt{k} / n = \sqrt{912} / 1000 \approx 0.03020$
# omits the $\sqrt{1 - \hat{\varepsilon}} = \sqrt{0.088} \approx 0.297$ factor
# and overstates the uncertainty by a factor of $3.37$ (allowing unphysical
# values $\hat{\varepsilon} + u > 1$ near high efficiency).

# %%
n_inc, k_det = 1000, 912
eps_hat = k_det / n_inc
u_binom = float(np.sqrt(eps_hat * (1.0 - eps_hat) / n_inc))
u_poiss_wrong = float(np.sqrt(k_det) / n_inc)

print("binomial efficiency :", ep.format_result(eps_hat, u_binom))
print(f"naive Poisson u     : {u_poiss_wrong:.5f}  (overestimates u by {u_poiss_wrong / u_binom:.2f}x)")

assert abs(u_poiss_wrong / u_binom - 1.0 / np.sqrt(1.0 - eps_hat)) < 1e-12
assert u_poiss_wrong > 3.3 * u_binom

# %% [markdown]
# ## Exercise 5.2 — Variance of the symmetric triangular distribution
#
# **Problem.** Prove that the symmetric triangular distribution of half-width
# $a$ has $\sigma = a / \sqrt{6}$, and verify by summing two independent uniform
# variables.
#
# **Derivation.** On $[-a, a]$, the normalised symmetric triangular density is
# $p(x) = (a - |x|) / a^2$ (because $\int_{-a}^a p(x)\,\mathrm{d}x = 2\int_0^a (a - x)/a^2\,\mathrm{d}x = 1$ holds).
# By odd symmetry $\mu = 0$, and the variance is
#
# $$ \sigma^2 = 2\int_0^a x^2\,\frac{a - x}{a^2}\,\mathrm{d}x = \frac{2}{a^2}\left(\frac{a^4}{3} - \frac{a^4}{4}\right) = \frac{a^2}{6} \implies \sigma = \frac{a}{\sqrt{6}} . $$
#
# Equivalently, let $U_1, U_2 \sim \text{Uniform}(-a/2, +a/2)$ be independent:
# each has half-width $a / 2$ and variance $(a/2)^2 / 3 = a^2 / 12$, so their
# convolution $X = U_1 + U_2$ spans $[-a, a]$ with triangular density and
# variance $a^2 / 12 + a^2 / 12 = a^2 / 6$.

# %%
a_tri = 3.0
u1_sim = rng.uniform(-0.5 * a_tri, 0.5 * a_tri, 400_000)
u2_sim = rng.uniform(-0.5 * a_tri, 0.5 * a_tri, 400_000)
tri_sum = u1_sim + u2_sim

sigma_tri_exact = float(a_tri / np.sqrt(6.0))
sigma_tri_sim = float(tri_sum.std(ddof=1))

print(f"exact a / sqrt(6)        : {sigma_tri_exact:.5f}")
print(f"simulated std(U_1 + U_2) : {sigma_tri_sim:.5f}")

assert abs(sigma_tri_sim - sigma_tri_exact) / sigma_tri_exact < 3e-3

# %% [markdown]
# ## Exercise 5.3 — Ratio $X / Y$ of two independent normal variables
#
# **Problem.** Simulate $Z = X / Y$ for independent $X \sim \mathcal{N}(0, 1)$
# and $Y \sim \mathcal{N}(\mu_Y, 1)$ at $\mu_Y = 0$, $\mu_Y = 1$ and
# $\mu_Y = 5$. Compare with the Cauchy and linearised Gaussian models.
#
# **Analysis.**
#
# * At $\mu_Y = 0$, transforming $(X, Y) = (R\sin\theta, R\cos\theta)$ in polar
#   coordinates gives $\theta \sim \text{Uniform}(-\pi, \pi)$ and
#   $Z = \tan\theta$, whose exact density is the standard Cauchy law
#   $p(z) = [\pi(1 + z^2)]^{-1}$ (interquartile range $2.0$, infinite variance).
# * At $\mu_Y = 1$, the denominator crosses zero at only $1\sigma$
#   $(P(Y \le 0) = 15.9\ %)$, so $Z$ still has $z^{-2}$ algebraic tails and
#   infinite variance; its empirical distribution remains close to a heavy-tailed
#   Cauchy-like law rather than Gaussian.
# * At $\mu_Y = 5$, zero lies $5\sigma$ away in the denominator
#   $(P(Y \le 0) = 2.9 \times 10^{-7})$, so first-order linearisation
#   $Z \approx X / 5 \sim \mathcal{N}(0, 0.20^2)$ accurately predicts the core
#   and central intervals $(\text{IQR} \approx 2 \times 0.6745 \times 0.20 = 0.270)$.

# %%
n_rat = 300_000
x_num = rng.normal(0.0, 1.0, n_rat)
z_mu0 = x_num / rng.normal(0.0, 1.0, n_rat)
z_mu1 = x_num / rng.normal(1.0, 1.0, n_rat)
z_mu5 = x_num / rng.normal(5.0, 1.0, n_rat)

ks_cauchy, _ = stats.kstest(z_mu0, "cauchy")
iqr_mu0 = float(np.subtract(*np.quantile(z_mu0, [0.75, 0.25])))
iqr_mu5 = float(np.subtract(*np.quantile(z_mu5, [0.75, 0.25])))
iqr_lin5 = float(2.0 * stats.norm.ppf(0.75) * 0.20)

print(f"mu_Y = 0: IQR = {iqr_mu0:.4f} (exact Cauchy 2.0000), KS vs Cauchy = {ks_cauchy:.4f}")
print(f"mu_Y = 1: empirical std = {z_mu1.std(ddof=1):.1f} (unstable, infinite population variance)")
print(f"mu_Y = 5: empirical std = {z_mu5.std(ddof=1):.4f} (linear 0.2000), IQR = {iqr_mu5:.4f} (Gaussian {iqr_lin5:.4f})")

assert ks_cauchy < 6e-3
assert abs(iqr_mu0 - 2.0) < 0.02
assert abs(iqr_mu5 - iqr_lin5) / iqr_lin5 < 0.03

# %% [markdown]
# ## Exercise 5.4 — CLT convergence rate for a skewness-6 lognormal parent
#
# **Problem.** For a lognormal distribution of skewness $\gamma_1 = 6$, find
# how large $N$ must be for the skewness of $\bar{X}$ to drop below $0.20$, and
# verify by Monte Carlo simulation.
#
# **Derivation.** Under the central limit theorem, cumulants of independent
# sums add, so the skewness of the mean of $N$ i.i.d. draws obeys the exact
# identity
#
# $$ \gamma_1(\bar{X}_N) = \frac{\gamma_1}{\sqrt{N}} . $$
#
# Setting $6 / \sqrt{N} < 0.20$ gives $\sqrt{N} > 30$, or **$N > 900$**. For a
# lognormal variable $X = \exp(\sigma_{\ln} Z)$ with $\omega = \exp(\sigma_{\ln}^2)$,
# $\gamma_1 = (\omega + 2)\sqrt{\omega - 1} = 6$ has unique root
# $u = \sqrt{\omega - 1}$ solving $u^3 + 3u - 6 = 0$, giving
# $\sigma_{\ln} \approx 0.98886$ (very close to $\sigma_{\ln} = 1$, where
# $\gamma_1 = 6.185$ slightly).

# %%
u_root = float(optimize.brentq(lambda u: u**3 + 3.0 * u - 6.0, 0.5, 2.0))
sigma_ln = float(np.sqrt(np.log(1.0 + u_root**2)))
N_thresh_exact = int(np.ceil((6.0 / 0.20) ** 2))

# Verify exact lognormal skewness formula
omega_ln = np.exp(sigma_ln**2)
skew_parent_exact = float((omega_ln + 2.0) * np.sqrt(omega_ln - 1.0))
assert abs(skew_parent_exact - 6.0) < 1e-12
assert N_thresh_exact == 900

# Simulate sample-mean skewness across N by batching to keep memory compact
Ns_ln = np.array([10, 30, 100, 300, 900, 1500])
skew_emp_ln = []
n_trials_ln = 60_000
for Nv in Ns_ln:
    # Draw Nv lognormal samples per trial in 6 chunks of 10 000 trials
    means_chunks = []
    for _ in range(6):
        draws = np.exp(rng.normal(0.0, sigma_ln, (10_000, int(Nv))))
        means_chunks.append(draws.mean(axis=1))
    m_all = np.concatenate(means_chunks)
    skew_emp_ln.append(float(stats.skew(m_all)))
skew_emp_ln = np.asarray(skew_emp_ln)
skew_th_ln = 6.0 / np.sqrt(Ns_ln)

for Nv, s_e, s_t in zip(Ns_ln, skew_emp_ln, skew_th_ln):
    print(f"N = {int(Nv):4d}: simulated skewness = {s_e:.3f},  exact 6 / sqrt(N) = {s_t:.3f}")

assert skew_emp_ln[-1] < 0.20
assert abs(skew_emp_ln[4] - 0.20) < 0.045

# %% [markdown]
# ## Exercise 5.5 — Exact $\chi^2$ confidence interval for $\sigma$ at $N = 5$
#
# **Problem.** Using $(N - 1)s^2 / \sigma^2 \sim \chi^2_{N-1}$, find the exact
# central $68.27\ \%$ confidence interval for $\sigma$ given $s = 1.00$ from
# $N = 5$ readings, and compare with $s \pm s / \sqrt{2(N - 1)}$.
#
# **Derivation.** With $\nu = N - 1 = 4$ and $1 - \alpha = 0.6827$
# $(\alpha / 2 = 0.15865)$, inverting
# $P\bigl(\chi^2_{\alpha/2,\,\nu} \le \nu s^2 / \sigma^2 \le \chi^2_{1-\alpha/2,\,\nu}\bigr) = 1 - \alpha$
# for $\sigma$ gives
#
# $$ \sigma_{\text{low}} = s\sqrt{\frac{\nu}{\chi^2_{1-\alpha/2,\,\nu}}}, \qquad \sigma_{\text{high}} = s\sqrt{\frac{\nu}{\chi^2_{\alpha/2,\,\nu}}} . $$
#
# Substituting $\nu = 4$, $\chi^2_{0.84135,\,4} = 6.5999$ and
# $\chi^2_{0.15865,\,4} = 1.4158$ gives $\sigma \in [0.7785, 1.6805]$, whereas
# the symmetric large $N$ formula $s \pm s / \sqrt{8}$ gives $[0.6464, 1.3536]$,
# missing the pronounced upper tail of the inverse-chi distribution.

# %%
s_obs, N_55 = 1.00, 5
nu_55 = N_55 - 1
cl_55 = 0.6827
alpha_55 = 1.0 - cl_55

q_lo = float(stats.chi2.ppf(0.5 * alpha_55, df=nu_55))
q_hi = float(stats.chi2.ppf(1.0 - 0.5 * alpha_55, df=nu_55))
sig_lo_exact = float(s_obs * np.sqrt(nu_55 / q_hi))
sig_hi_exact = float(s_obs * np.sqrt(nu_55 / q_lo))

half_asy = float(s_obs / np.sqrt(2.0 * nu_55))
sig_lo_asy, sig_hi_asy = s_obs - half_asy, s_obs + half_asy

print(f"exact chi-square 68.3 % interval : [{sig_lo_exact:.4f}, {sig_hi_exact:.4f}]  (width {sig_hi_exact - sig_lo_exact:.4f})")
print(f"asymptotic s +/- s/sqrt(2(N-1))  : [{sig_lo_asy:.4f}, {sig_hi_asy:.4f}]  (width {2 * half_asy:.4f})")

assert sig_hi_exact - s_obs > 2.0 * (s_obs - sig_lo_exact)
assert abs((stats.chi2.cdf(nu_55 * s_obs**2 / sig_lo_exact**2, nu_55) - stats.chi2.cdf(nu_55 * s_obs**2 / sig_hi_exact**2, nu_55)) - cl_55) < 1e-12

fig, axes = ep.figure(1, 2)

# (a) Exercise 5.3: Ratio distributions X / Y for mu_Y = 0 vs mu_Y = 5
ax = axes[0]
zz = np.linspace(-4.0, 4.0, 400)
edges_z = np.linspace(-4.0, 4.0, 81)
cnt_mu0, _ = np.histogram(z_mu0, bins=edges_z)
dens_mu0 = cnt_mu0 / (z_mu0.size * np.diff(edges_z))
ax.stairs(
    dens_mu0,
    edges_z,
    lw=1.4,
    color=ep.COLORS["crimson"],
    label=r"ratio $X/Y$, $\mu_Y = 0$",
)
ax.plot(zz, stats.cauchy.pdf(zz), "--", color="#222222", lw=1.2, label="exact Cauchy")
cnt_mu5, _ = np.histogram(z_mu5, bins=edges_z)
dens_mu5 = cnt_mu5 / (z_mu5.size * np.diff(edges_z))
ax.stairs(
    dens_mu5,
    edges_z,
    fill=True,
    color=ep.COLORS["cerulean"],
    alpha=0.45,
    label=r"ratio $X/Y$, $\mu_Y = 5$",
)
ax.plot(zz, stats.norm.pdf(zz, 0.0, 0.20), "-", color=ep.COLORS["cobalt"], lw=1.4, label=r"$\mathcal{N}(0, 0.2^2)$")
ax.set_xlabel(r"ratio $Z = X / Y$ (-)")
ax.set_ylabel("probability density (-)")
ax.set_xlim(-3.5, 3.5)
ax.set_ylim(0.0, 2.55)
ax.legend(loc="upper right")
ep.panel_label(ax, "(a)")

# (b) Exercise 5.4: Lognormal sample-mean skewness decay 6 / sqrt(N)
ax = axes[1]
N_dense = np.logspace(0.8, 3.3, 200)
ax.loglog(Ns_ln, skew_emp_ln, "o", color=ep.COLORS["cobalt"], label="simulated skewness")
ax.loglog(N_dense, 6.0 / np.sqrt(N_dense), "-", color=ep.COLORS["crimson"], lw=1.5, label=r"exact $6 / \sqrt{N}$")
ax.axhline(0.20, color="#222222", ls=":", lw=1.0, label="target skewness 0.20")
ax.axvline(900.0, color="#666666", ls="--", lw=0.9)
ep.slope_triangle(ax, x0=35.0, y0=0.48, slope=-0.5, width_decades=0.55, label=r"$N^{-1/2}$", above=False)
ax.set_xlabel(r"sample size $N$ (-)")
ax.set_ylabel(r"skewness of $\bar{X}_N$ (-)")
ax.set_ylim(0.11, 3.2)
ax.legend(loc="upper right", bbox_to_anchor=(0.82, 0.98), fontsize=8.0)
ep.panel_label(ax, "(b)", x=0.04, y=0.14)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# * **Panel `(a)` (Exercise 5.3 Gaussian ratio regimes):** When the denominator
#   is centred at zero (with $\mu_Y = 0$, crimson step histogram), $X / Y$ follows
#   the heavy-tailed Cauchy density (dashed black, displayed across $[-4, 4]$ range);
#   once the denominator lies $5\sigma$ from zero (with $\mu_Y = 5$, shaded
#   cerulean), $X / Y$ concentrates tightly onto the linearised Gaussian
#   $\mathcal{N}(0, 0.2^2)$ (solid cobalt).
# * **Panel `(b)` (Exercise 5.4 CLT skewness scaling):** Empirical skewness of
#   lognormal sample means (cobalt circles) tracks $\gamma_1 / \sqrt{N} = 6 / \sqrt{N}$
#   (solid crimson, of log slope $-1/2$ exact), requiring $N = 900$ readings (vertical
#   dashed line) before asymmetry drops below $0.20$ (dotted threshold).
#
# ***
#
# **Previous Solutions:** [Chapter 4 — Worked Solutions](04_solutions.ipynb) &nbsp;·&nbsp; **Next Solutions:** [Chapter 6 — Worked Solutions](06_solutions.ipynb)
