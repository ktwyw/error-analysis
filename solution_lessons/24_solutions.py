# %% [markdown]
# # Chapter 24 — Worked Solutions: Nuclear physics — a half-life from decay counts
#
# [← Back to Chapter 24](../notebooks/part5_examples/24_radioactive_decay_counts.ipynb)
#
# These worked solutions solve Exercises 1–5 of Chapter 24 using exact
# bin-integrated Poisson likelihoods, analytical Fisher information matrices,
# and Monte Carlo counting ensembles.
# %%
from scipy import optimize

T_half_true = 25.0
lam_true = np.log(2) / T_half_true
A0_true = 150.0
b_true = 12.0
t_bg_base = 100.0
edges_base = np.arange(0.0, 121.0)
t_mid_base = edges_base[:-1] + 0.5


def expected_bins(A, lam, b, edges=edges_base):
    return A / lam * (np.exp(-lam * edges[:-1]) - np.exp(-lam * edges[1:])) + b * np.diff(edges)


def fisher_cov_decay(A, lam, b, edges=edges_base, t_bg_val=t_bg_base):
    e0 = np.exp(-lam * edges[:-1])
    e1 = np.exp(-lam * edges[1:])
    dt_b = np.diff(edges)
    mu_d = A / lam * (e0 - e1)
    mu_all = np.r_[mu_d + b * dt_b, b * t_bg_val]
    J = np.zeros((mu_all.size, 3))
    J[:-1, 0] = (e0 - e1) / lam
    J[:-1, 1] = (A / lam) * (edges[1:] * e1 - edges[:-1] * e0) - mu_d / lam
    J[:-1, 2] = dt_b
    J[-1, 2] = t_bg_val
    return np.linalg.inv(J.T @ (J / mu_all[:, None]))


def fit_loglinear_cut(n_arr, n_bg_val, t_cut=None, t_bg_val=t_bg_base):
    b_hat = n_bg_val / t_bg_val
    net = n_arr - b_hat
    use = net > 0
    if t_cut is not None:
        use &= t_mid_base < t_cut
    f = ep.linear_fit(t_mid_base[use], np.log(net[use]), np.sqrt(n_arr[use]) / net[use])
    lam = -f.slope
    return float(np.log(2) / lam), float(np.log(2) / lam**2 * f.u_slope)


def fit_neyman_counts(n_arr, n_bg_val, t_bg_val=t_bg_base):
    b_hat = n_bg_val / t_bg_val
    f = ep.nonlinear_fit(
        lambda _t, A, lam: expected_bins(A, lam, b_hat),
        t_mid_base, n_arr, np.sqrt(np.maximum(n_arr, 1)), [max(n_arr[0] - b_hat, 10.0), 0.025],
    )
    lam, u_lam = float(f.params[1]), float(f.errors[1])
    return float(np.log(2) / lam), float(np.log(2) / lam**2 * u_lam)


def fit_poisson_fast(n_arr, n_bg_val, t_bg_val=t_bg_base):
    """Fast log-parametrised BFGS Poisson MLE with analytical gradient."""
    dt_b = np.diff(edges_base)
    t0, t1 = edges_base[:-1], edges_base[1:]

    def obj_and_grad(log_q):
        A, lam, b = np.exp(log_q)
        e0, e1 = np.exp(-lam * t0), np.exp(-lam * t1)
        mu_d = A / lam * (e0 - e1)
        mu = mu_d + b * dt_b
        mu_bg = b * t_bg_val
        val = float(np.sum(mu - n_arr * np.log(mu)) + mu_bg - n_bg_val * np.log(mu_bg))
        fac = 1.0 - n_arr / mu
        d_A = float(np.sum(fac * (e0 - e1) / lam) * A)
        d_lam = float(np.sum(fac * ((A / lam) * (t1 * e1 - t0 * e0) - mu_d / lam)) * lam)
        d_b = float((np.sum(fac * dt_b) + t_bg_val - n_bg_val / b) * b)
        return val, np.array([d_A, d_lam, d_b])

    b0 = max(n_bg_val / t_bg_val, 0.5)
    a0 = max(float(n_arr[:3].mean()) - b0, 10.0)
    sol = optimize.minimize(obj_and_grad, np.log([a0, 0.028, b0]), jac=True, method="BFGS")
    q = np.exp(sol.x)
    cov = fisher_cov_decay(*q, t_bg_val=t_bg_val)
    lam, u_lam = float(q[1]), float(np.sqrt(cov[1, 1]))
    return float(np.log(2) / lam), float(np.log(2) / lam**2 * u_lam)


# %% [markdown]
# ## Exercise 1: Optimal Cutoff Time for the Truncated Log-Linear Fit
#
# ### Mathematical Strategy
#
# Truncating the log-linear regression at $t_{\mathrm{cut}}$ trades variance
# against bias: small $t_{\mathrm{cut}}$ uses only high-count bins (small bias,
# short lever arm $\Rightarrow$ large variance), whereas large $t_{\mathrm{cut}}$
# extends into the background-dominated tail where observed-count weighting
# biases $\hat{T}_{1/2}$ upward. Minimising
# $\mathrm{RMSE}(t_{\mathrm{cut}}) = \sqrt{\mathrm{bias}^2 + \mathrm{sd}^2}$
# locates the best compromise, which still cannot match the Cramér–Rao variance
# of full-run Poisson maximum likelihood.
# %%
rng1 = np.random.default_rng(2401)
cuts = np.array([25, 35, 45, 55, 65, 80, 100, 120])
n_mc1 = 600
est_cuts = np.empty((n_mc1, cuts.size))
est_ml1 = np.empty(n_mc1)

mu_true_base = expected_bins(A0_true, lam_true, b_true)
for i in range(n_mc1):
    ni = rng1.poisson(mu_true_base)
    nbi = int(rng1.poisson(b_true * t_bg_base))
    for j, tc in enumerate(cuts):
        est_cuts[i, j] = fit_loglinear_cut(ni, nbi, t_cut=tc)[0]
    est_ml1[i] = fit_poisson_fast(ni, nbi)[0]

biases1 = est_cuts.mean(axis=0) - T_half_true
sds1 = est_cuts.std(axis=0, ddof=1)
rmses1 = np.sqrt(biases1**2 + sds1**2)
rmse_ml1 = float(np.sqrt((est_ml1.mean() - T_half_true) ** 2 + est_ml1.std(ddof=1) ** 2))
best_idx1 = int(np.argmin(rmses1))

print("t_cut (min)   bias (min)   scatter (min)   RMSE (min)")
for tc, bi, sd, rm in zip(cuts, biases1, sds1, rmses1):
    print(f"   {tc:4d}         {bi:+6.3f}        {sd:6.3f}         {rm:6.3f}")
print(f"\nBest log-linear cut: t_cut = {cuts[best_idx1]} min (RMSE = {rmses1[best_idx1]:.3f} min)")
print(f"Full-run Poisson ML: RMSE  = {rmse_ml1:.3f} min")

assert 45 <= cuts[best_idx1] <= 80
assert rmse_ml1 < rmses1[best_idx1]

# %% [markdown]
# ## Exercise 2: Optimal Allocation of Counting Time Between Source and Background
#
# ### Mathematical Strategy
#
# From the exact Fisher covariance $\mathbf{C} = \mathbf{F}(A_0, \lambda, b)^{-1}$,
# the asymptotic standard uncertainty of $T_{1/2}$ is
# $u(T_{1/2}) = (\ln 2 / \lambda^2)\sqrt{C_{22}}$. When $t_{\mathrm{decay}} = 120\ \mathrm{min}$
# is fixed and $t_{\mathrm{bg}}$ is shortened from $100\ \mathrm{min}$ to
# $20\ \mathrm{min}$, $u(T_{1/2})$ increases only modestly because the late tail
# of the $120\text{-min}$ decay curve [$\approx 5$ half-lives] already helps
# constrain $b$. Under a fixed $240\text{-min}$ $(4\ \mathrm{h})$ total budget
# $t_{\mathrm{decay}} + t_{\mathrm{bg}} = 240\ \mathrm{min}$, sweeping integer
# $t_{\mathrm{bg}} \in [5, 160]\ \mathrm{min}$ locates the Fisher-optimal split.
# %%
u_T_bg100 = float(np.log(2) / lam_true**2 * np.sqrt(fisher_cov_decay(A0_true, lam_true, b_true, edges_base, 100.0)[1, 1]))
u_T_bg20 = float(np.log(2) / lam_true**2 * np.sqrt(fisher_cov_decay(A0_true, lam_true, b_true, edges_base, 20.0)[1, 1]))

t_bg_grid = np.arange(5, 161, 1)
u_T_alloc = []
for tb in t_bg_grid:
    td = 240 - int(tb)
    ed_td = np.arange(0.0, float(td) + 1.0)
    cov_td = fisher_cov_decay(A0_true, lam_true, b_true, edges=ed_td, t_bg_val=float(tb))
    u_T_alloc.append(float(np.log(2) / lam_true**2 * np.sqrt(cov_td[1, 1])))
u_T_alloc = np.array(u_T_alloc)
opt_idx2 = int(np.argmin(u_T_alloc))
t_bg_opt = int(t_bg_grid[opt_idx2])

print(f"t_decay = 120 min, t_bg = 100 min : u(T1/2) = {u_T_bg100:.4f} min")
print(f"t_decay = 120 min, t_bg =  20 min : u(T1/2) = {u_T_bg20:.4f} min  (+{(u_T_bg20 / u_T_bg100 - 1):.1%})")
print(f"Optimal 4-hour split: t_decay = {240 - t_bg_opt} min, t_bg = {t_bg_opt} min -> min u(T1/2) = {u_T_alloc[opt_idx2]:.4f} min")

assert u_T_bg20 > u_T_bg100
assert u_T_alloc[opt_idx2] < u_T_bg100
assert 85 <= t_bg_opt <= 125

# %% [markdown]
# Once $t_{\mathrm{decay}}$ reaches $\approx 133\ \mathrm{min}$ (over five
# half-lives, where the residual source activity has fallen below a third of the
# background rate), keeping the weak source inside the counter yields less
# Fisher information on $b$ than removing the source and dedicating the
# remaining $t_{\mathrm{bg}} = 107\ \mathrm{min}$ to a clean empty-counter
# background measurement.
#
# ## Exercise 3: Two-Isotope Decay Mixture (After Bevington Example 8.1)
#
# ### Mathematical Strategy
#
# With two independent isotopes [$T_{1/2,\mathrm{slow}} = 25.0\ \mathrm{min}$,
# $A_{\mathrm{slow}} = 150\ \mathrm{min^{-1}}$; $T_{1/2,\mathrm{fast}} = 2.4\ \mathrm{min}$,
# $A_{\mathrm{fast}} = 75\ \mathrm{min^{-1}}$] plus background $b = 12\ \mathrm{min^{-1}}$,
# the exact bin expectation is
#
# $$ \mu_i = \frac{A_{\mathrm{s}}}{\lambda_{\mathrm{s}}}\bigl(e^{-\lambda_{\mathrm{s}} t_{i-1}} - e^{-\lambda_{\mathrm{s}} t_i}\bigr) + \frac{A_{\mathrm{f}}}{\lambda_{\mathrm{f}}}\bigl(e^{-\lambda_{\mathrm{f}} t_{i-1}} - e^{-\lambda_{\mathrm{f}} t_i}\bigr) + b\,\Delta t_i . $$
#
# A naive single-exponential log-linear fit fails completely because the curvature
# over the first $15\ \mathrm{min}$ pulls the slope steep. Fitting the two-component
# Poisson likelihood jointly over all $5$ parameters recovers both half-lives
# simultaneously with Fisher uncertainties.
# %%
rng3 = np.random.default_rng(2403)
T_fast_true = 2.4
lam_fast_true = np.log(2) / T_fast_true
A_fast_true = 75.0


def expected_two(As, ls, Af, lf, b):
    return (As / ls * (np.exp(-ls * edges_base[:-1]) - np.exp(-ls * edges_base[1:]))
            + Af / lf * (np.exp(-lf * edges_base[:-1]) - np.exp(-lf * edges_base[1:]))
            + b * np.diff(edges_base))


n_mix = rng3.poisson(expected_two(A0_true, lam_true, A_fast_true, lam_fast_true, b_true))
nb_mix = int(rng3.poisson(b_true * t_bg_base))


def nll_two(log_p):
    As, ls, Af, lf, b = np.exp(log_p)
    if lf <= ls:
        return 1e12 + (ls - lf) * 1e6
    mu = expected_two(As, ls, Af, lf, b)
    return float(np.sum(mu - n_mix * np.log(mu)) + b * t_bg_base - nb_mix * np.log(b * t_bg_base))


p0_log = np.log([140.0, np.log(2) / 24.0, 70.0, np.log(2) / 2.5, max(nb_mix / t_bg_base, 1.0)])
sol_two = optimize.minimize(nll_two, p0_log, method="BFGS")
As_hat, ls_hat, Af_hat, lf_hat, b_hat_two = np.exp(sol_two.x)

# Numerical Fisher matrix for the 5-parameter bi-exponential model
q5 = np.array([As_hat, ls_hat, Af_hat, lf_hat, b_hat_two])
mu5 = np.r_[expected_two(*q5), b_hat_two * t_bg_base]
J5 = np.zeros((mu5.size, 5))
for k in range(5):
    h = 1e-6 * q5[k]
    dq = np.zeros(5)
    dq[k] = h
    J5[:-1, k] = (expected_two(*(q5 + dq)) - expected_two(*(q5 - dq))) / (2 * h)
    J5[-1, k] = t_bg_base if k == 4 else 0.0
cov5 = np.linalg.inv(J5.T @ (J5 / mu5[:, None]))

Ts_ml = float(np.log(2) / ls_hat)
u_Ts_ml = float(np.log(2) / ls_hat**2 * np.sqrt(cov5[1, 1]))
Tf_ml = float(np.log(2) / lf_hat)
u_Tf_ml = float(np.log(2) / lf_hat**2 * np.sqrt(cov5[3, 3]))

T_single_ll, _ = fit_loglinear_cut(n_mix, nb_mix)

print(f"Naive single-exponential log-linear T1/2 : {T_single_ll:.2f} min  (severely distorted by fast component)")
print(f"5-parameter Poisson ML slow T1/2         : {Ts_ml:.2f} +/- {u_Ts_ml:.2f} min  (true {T_half_true:.1f} min)")
print(f"5-parameter Poisson ML fast T1/2         : {Tf_ml:.2f} +/- {u_Tf_ml:.2f} min  (true {T_fast_true:.1f} min)")

assert abs(Ts_ml - T_half_true) < 2.5 * u_Ts_ml
assert abs(Tf_ml - T_fast_true) < 2.5 * u_Tf_ml

# %% [markdown]
# ## Exercise 4: Low-Activity Regime $(A_0 = 40\ \mathrm{min^{-1}})$
#
# ### Mathematical Strategy
#
# Lowering $A_0$ from $150$ to $40\ \mathrm{min^{-1}}$ against the same
# $b = 12\ \mathrm{min^{-1}}$ background plunges the signal below background
# after fewer than two half-lives $(t \approx 43\ \mathrm{min})$. Both
# observed-weight methods suffer much stronger relative fluctuations, while
# Poisson maximum likelihood remains nearly unbiased and well calibrated.
# %%
rng4 = np.random.default_rng(2404)
A0_low = 40.0
mu_low = expected_bins(A0_low, lam_true, b_true)
n_mc4 = 600
res4 = {m: np.empty((n_mc4, 2)) for m in ("log-linear", "log-linear <50m", "Neyman chi2", "Poisson ML")}

for i in range(n_mc4):
    nl = rng4.poisson(mu_low)
    nbl = int(rng4.poisson(b_true * t_bg_base))
    res4["log-linear"][i] = fit_loglinear_cut(nl, nbl)
    res4["log-linear <50m"][i] = fit_loglinear_cut(nl, nbl, t_cut=50)
    res4["Neyman chi2"][i] = fit_neyman_counts(nl, nbl)
    res4["Poisson ML"][i] = fit_poisson_fast(nl, nbl)

print("Low activity (A0 = 40/min): 600 simulated experiments")
print("method              mean T1/2   bias (min)   scatter   mean u   68.3% coverage")
for m, arr in res4.items():
    est, u_e = arr[:, 0], arr[:, 1]
    cov4 = float(np.mean(np.abs(est - T_half_true) < u_e))
    print(f"{m:18s}   {est.mean():7.2f}      {est.mean() - T_half_true:+6.2f}      {est.std(ddof=1):6.2f}   {u_e.mean():6.2f}        {cov4:.2f}")

cov_ml4 = float(np.mean(np.abs(res4["Poisson ML"][:, 0] - T_half_true) < res4["Poisson ML"][:, 1]))
cov_ll4 = float(np.mean(np.abs(res4["log-linear"][:, 0] - T_half_true) < res4["log-linear"][:, 1]))
assert abs(res4["Poisson ML"][:, 0].mean() - T_half_true) < 0.35
assert 0.62 < cov_ml4 < 0.75
assert cov_ll4 < 0.30

# %% [markdown]
# ## Exercise 5: Iteratively Reweighted Log-Linear Fit and Bias Sign Reversal
#
# ### Mathematical Strategy
#
# In Step 1, observed weights $w_i = (n_i - \hat{b})^2 / n_i$ correlated
# positively with $n_i$, pulling the tail up [$\hat{T}_{1/2}$ biased *high*].
# When we replace $n_i$ in the weights by the smooth fitted expectation
# $\hat{\mu}_i = \hat{A} e^{-\hat{\lambda} t_i} + \hat{b}$ (iterated twice),
# the weights become deterministic and stop favouring upward fluctuations. Now
# the remaining nonlinear transformation acts alone: because $\ln(\cdot)$ is
# strictly concave, Jensen's inequality gives
#
# $$ \mathbb{E}\bigl[\ln(n_i - \hat{b})\;\big|\; n_i > \hat{b}\bigr] \approx \ln(\mu_i - b) - \frac{\mu_i}{2(\mu_i - b)^2} < \ln(\mu_i - b) . $$
#
# The downward concavity bias grows in the late-time tail where $\mu_i - b$ is
# small, pulling the tail *down*, steepening the negative slope $-\hat{\lambda}$,
# and biasing $\hat{T}_{1/2} = \ln 2 / \hat{\lambda}$ *short* (negative bias).
# %%
rng5 = np.random.default_rng(2405)


def fit_loglinear_iterated(n_arr, n_bg_val, n_iter=2):
    b_hat = n_bg_val / t_bg_base
    net = n_arr - b_hat
    use = net > 0
    sig = np.sqrt(n_arr[use]) / net[use]
    f = ep.linear_fit(t_mid_base[use], np.log(net[use]), sig)
    for _ in range(n_iter):
        net_model = np.exp(f.intercept + f.slope * t_mid_base[use])
        mu_model = net_model + b_hat
        sig_model = np.sqrt(mu_model) / net_model
        f = ep.linear_fit(t_mid_base[use], np.log(net[use]), sig_model)
    lam = -f.slope
    return float(np.log(2) / lam), float(np.log(2) / lam**2 * f.u_slope)


n_mc5 = 800
T_obs_w = np.empty(n_mc5)
T_mod_w = np.empty(n_mc5)
for i in range(n_mc5):
    ni = rng5.poisson(mu_true_base)
    nbi = int(rng5.poisson(b_true * t_bg_base))
    T_obs_w[i] = fit_loglinear_cut(ni, nbi)[0]
    T_mod_w[i] = fit_loglinear_iterated(ni, nbi)[0]

bias_obs = float(T_obs_w.mean() - T_half_true)
bias_mod = float(T_mod_w.mean() - T_half_true)
print(f"Observed-weight log-linear : mean T1/2 = {T_obs_w.mean():.3f} min, bias = {bias_obs:+.3f} min ({bias_obs / T_obs_w.std():+.2f} sigma)")
print(f"Iterated model-weight      : mean T1/2 = {T_mod_w.mean():.3f} min, bias = {bias_mod:+.3f} min ({bias_mod / T_mod_w.std():+.2f} sigma)")

assert bias_obs > +1.0
assert bias_mod < -0.3

# %%
fig, axes = ep.figure(1, 2)

ax = axes[0]
ax.plot(cuts, rmses1, "o-", color=ep.COLORS["cobalt"], label="truncated log-linear RMSE")
ax.plot(cuts, np.abs(biases1), "s--", color=ep.COLORS["coral"], label="$|$bias$|$")
ax.axhline(rmse_ml1, color=ep.COLORS["crimson"], ls=":", lw=1.4, label="full-run Poisson ML RMSE")
ax.set_xlim(20, 125)
ax.set_ylim(0, 2.5)
ax.set_xlabel(r"cutoff time $t_{\mathrm{cut}}$ (min)")
ax.set_ylabel(r"error in $\hat{T}_{1/2}$ (min)")
ax.legend(loc="upper right", fontsize=8.0)
ep.panel_label(ax, "(a)", x=0.88, y=0.22)

ax = axes[1]
ax.plot(t_bg_grid, u_T_alloc, "-", color=ep.COLORS["cobalt"], label=r"$u(T_{1/2})$ for $t_{\mathrm{tot}} = 240$ min")
ax.plot(t_bg_opt, u_T_alloc[opt_idx2], "o", color=ep.COLORS["crimson"],
        label=f"optimum $t_{{\\mathrm{{bg}}}} = {t_bg_opt}$ min")
ax.set_xlim(0, 165)
ax.set_ylim(0.55, 1.15)
ax.set_xlabel(r"background counting time $t_{\mathrm{bg}}$ (min)")
ax.set_ylabel(r"asymptotic $u(T_{1/2})$ (min)")
ax.legend(loc="upper left", fontsize=8.0)
ep.panel_label(ax, "(b)", x=0.88, y=0.14)
plt.show()

# %% [markdown]
# * **Panel (a)** illustrates Exercise 1: truncating the log-linear fit near
#   $t_{\mathrm{cut}} \approx 55\text{–}65\ \mathrm{min}$ balances short-window
#   variance against late-tail weighting bias, yet its minimum RMSE remains
#   substantially worse than full-run Poisson maximum likelihood (crimson
#   dotted line).
# * **Panel (b)** illustrates Exercise 2: under a fixed $4\text{-hour}$ counting
#   budget, allocating $107\ \mathrm{min}$ to clean background counting and
#   $133\ \mathrm{min}$ (about $5.3$ half-lives) to the decaying sample achieves
#   the minimum Fisher uncertainty on $T_{1/2}$.
#
# * * *
#
# [← Chapter 23 Solutions](23_solutions.ipynb) &nbsp;·&nbsp; [Chapter 25 Solutions →](25_solutions.ipynb)
