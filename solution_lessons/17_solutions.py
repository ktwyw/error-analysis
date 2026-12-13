# %% [markdown]
# # Chapter 17 — Worked Solutions: Correlated data and block averaging
#
# [← Back to Chapter 17](../notebooks/part4_advanced/17_correlated_data_and_block_averaging.ipynb)
#
# Complete analytical derivations and self-verifying computational solutions for
# Exercises 1 through 4 of Chapter 17.

# %%
from scipy.signal import lfilter

rng = np.random.default_rng(170)


def ar1(phi, n_pts, gen, burn=5000):
    xi = gen.normal(size=n_pts + burn) * np.sqrt(1.0 - phi**2)
    return lfilter([1.0], [1.0, -phi], xi)[burn:]


# %% [markdown]
# ## Exercise 1 — Blocking curves across correlation regimes $\phi \in \{0.5, 0.99, 0.999\}$
#
# **Mathematical analysis.** For a stationary unit-variance AR(1) series of
# length $N = 2^{16} = 65\,536$, $\tau_{\mathrm{int}} = \frac{1 + \phi}{2(1 - \phi)}$
# and $N_{\mathrm{eff}} = N / (2\tau_{\mathrm{int}})$:
# - $\phi = 0.5$: $\tau_{\mathrm{int}} = 1.5$ steps, $N_{\mathrm{eff}} \approx 21\,845$ $(u_\infty = 0.006766)$, plateau reached by $b \approx 16$.
# - $\phi = 0.99$: $\tau_{\mathrm{int}} = 99.5$ steps, $N_{\mathrm{eff}} \approx 329$ $(u_\infty = 0.05511)$, plateau reached around $b \ge 1024$.
# - $\phi = 0.999$: $\tau_{\mathrm{int}} = 999.5$ steps, $N_{\mathrm{eff}} \approx 32.8$ $(u_\infty = 0.17466)$; at `min_blocks = 16`, the largest permitted block size is $b_{\max} = 4096 \approx 4\tau_{\mathrm{c}}$, where the expected curve reaches only $\sqrt{1 - \frac{1000}{4096}(1 - e^{-4.096})} \approx 87\,\%$ of the plateau. Thus $u(b)$ climbs monotonically right up to termination without levelling off, diagnosing an insufficiently long run $(N \lesssim 65\,\tau_{\mathrm{int}})$.

# %%
N = 2**16
phis = (0.5, 0.99, 0.999)
curves_phi = {}
for idx_p, p_val in enumerate(phis):
    tau_ex = 0.5 * (1.0 + p_val) / (1.0 - p_val)
    u_ex = float(np.sqrt(2.0 * tau_ex / N))
    # Use burn >= 10 * tau_c so even phi = 0.999 starts in true stationarity
    s_ts = ar1(p_val, N, np.random.default_rng(300 + idx_p), burn=20_000)
    b_sz, b_sem, b_err = ep.blocking_curve(s_ts, min_blocks=16)
    curves_phi[p_val] = (s_ts, tau_ex, u_ex, b_sz, b_sem, b_err)
    print(
        f"phi = {p_val:<5g}: exact tau_int = {tau_ex:6.1f}, N/tau_int = {N / tau_ex:7.1f}, "
        f"exact SEM = {u_ex:.5f}, max-block SEM (b={b_sz[-1]}) = {b_sem[-1]:.5f} +/- {b_err[-1]:.5f}"
    )

# phi=0.5 plateaus early (ratio between b=4096 and b=64 close to 1); phi=0.999 keeps rising steeply
_, _, u05, _, sem05, _ = curves_phi[0.5]
_, _, u999, _, sem999, _ = curves_phi[0.999]
assert abs(sem05[-3] - u05) / u05 < 0.15
assert sem999[-1] > 2.0 * sem999[-5], "phi=0.999 blocking curve must still be climbing steeply across final 4 dyadic steps"

# %% [markdown]
# ## Exercise 2 — Stride-20 subsampling of the $\phi = 0.9$ trajectory
#
# **Mathematical derivation.** Keeping every $k = 20\text{th}$ state of an AR(1)
# series produces a subsampled AR(1) process $y_m = x_{20 m}$ of length
# $N_s = \lceil N / 20 \rceil = 3277$ with coupling $\phi_s = \phi^{20} = 0.9^{20} \approx 0.12158$.
# - Its integrated autocorrelation time in subsampled units is
#   $\tau_{\mathrm{int}, s} = \frac{1 + \phi^{20}}{2(1 - \phi^{20})} \approx 0.6384$
#   (nearly uncorrelated white noise, $\tau_{\mathrm{int}} = 0.5$ baseline).
# - Naive $s/\sqrt{N}$ increases by $\sqrt{20} \approx 4.472$ (from $0.00391$ to $0.01746$ level), nearly catching up with the true correlated error.
# - Exact correlated standard error changes from $\sqrt{19 / 65536} = 0.017027$ to $\sqrt{2\tau_{\mathrm{int}, s} / N_s} = 0.019739$ — a mere $15.9\,\%$ increase in uncertainty despite throwing away $95\,\%$ of the stored data, because stride $20 \approx 2\tau_{\mathrm{int}}$ discards mostly redundant correlated frames.

# %%
phi09 = 0.9
x_full = ar1(phi09, N, rng)
stride = 20
x_sub = x_full[::stride]

tau_full = 0.5 * (1.0 + phi09) / (1.0 - phi09)
phi_sub = phi09**stride
tau_sub = 0.5 * (1.0 + phi_sub) / (1.0 - phi_sub)

naive_full = ep.mean_sem(x_full)[2]
naive_sub = ep.mean_sem(x_sub)[2]
exact_full = float(np.sqrt(2.0 * tau_full / x_full.size))
exact_sub = float(np.sqrt(2.0 * tau_sub / x_sub.size))
est_sub = ep.sem_correlated(x_sub)

print(f"Full series (N = {x_full.size:5d}): naive SEM = {naive_full:.5f}, exact correlated SEM = {exact_full:.5f}")
print(f"Stride-20   (N = {x_sub.size:5d}): naive SEM = {naive_sub:.5f}, exact correlated SEM = {exact_sub:.5f} (estimated {est_sub:.5f})")
print(f"Precision cost of 20x storage reduction: {(exact_sub / exact_full - 1.0):+.1%}")

assert np.isclose(exact_sub / exact_full, np.sqrt(stride * tau_sub / tau_full), rtol=1e-3)
assert exact_sub / exact_full < 1.18
assert abs(naive_sub - exact_sub) / exact_sub < 0.15

# %% [markdown]
# ## Exercise 3 — Exact algebraic equivalence of jackknife and $s / \sqrt{n}$ for the linear mean
#
# **Mathematical proof.** Let $m_1, \dots, m_n$ be $n$ block values with mean
# $\bar{m} = \frac{1}{n}\sum_{j=1}^{n} m_j$. Leaving out block $k$ gives
#
# $$ \theta_{(k)} = \frac{1}{n - 1}\sum_{j \ne k} m_j = \frac{n\bar{m} - m_k}{n - 1} = \bar{m} - \frac{m_k - \bar{m}}{n - 1} . $$
#
# Averaging over $k = 1, \dots, n$ shows $\bar{\theta}_{(\cdot)} = \bar{m}$
# identically, so $\theta_{(k)} - \bar{\theta}_{(\cdot)} = -\frac{m_k - \bar{m}}{n - 1}$.
# Substituting into the jackknife variance formula gives
#
# $$ u_{\mathrm{jack}}^2 = \frac{n - 1}{n}\sum_{k=1}^{n}\left(-\frac{m_k - \bar{m}}{n - 1}\right)^2 = \frac{1}{n(n - 1)}\sum_{k=1}^{n}(m_k - \bar{m})^2 = \frac{s_m^2}{n} , $$
#
# so $u_{\mathrm{jack}} = s_m / \sqrt{n}$ identically for every finite sample.

# %%
blocks_32 = ep.block_means(x_full, N // 32)
est_j, se_j = ep.jackknife(blocks_32, np.mean)
est_m, _, se_m = ep.mean_sem(blocks_32)

print(f"Jackknife on 32 block means : {est_j:+.10f} +/- {se_j:.12f}")
print(f"Direct s_m / sqrt(32)       : {est_m:+.10f} +/- {se_m:.12f}")
assert np.isclose(est_j, est_m, rtol=1e-14, atol=1e-15)
assert np.isclose(se_j, se_m, rtol=1e-14, atol=1e-15)

# %% [markdown]
# ## Exercise 4 — Unrelaxed equilibration transient and burn-in removal
#
# Adding $3\,e^{-i / 2000}$ $(i = 0, \dots, N - 1)$ shifts the full-run average
# by $\frac{1}{N}\sum_{i=0}^{N-1} 3 e^{-i/2000} \approx \frac{3 \times 2000}{65536} \approx +0.0916$
# (exceeding $5$ true standard errors) and makes early blocks systematically higher than
# late blocks. As block size $b$ approaches 2000 to 4096, the between-block
# variance picks up that deterministic trend and hooks sharply upward instead of
# plateauing. Discarding the first $10\,000 = 5 \times 2000$ steps suppresses
# the transient amplitude below $3 e^{-5} \approx 0.020$, restoring both an
# unbiased sample mean and a flat Flyvbjerg–Petersen plateau.

# %%
idx_t = np.arange(N, dtype=float)
transient = 3.0 * np.exp(-idx_t / 2000.0)
x_raw_trans = x_full + transient
x_equil = x_raw_trans[10_000:]

sz_raw, sem_raw, err_raw = ep.blocking_curve(x_raw_trans, min_blocks=16)
sz_eq, sem_eq, err_eq = ep.blocking_curve(x_equil, min_blocks=16)
sem_eq_exact = float(np.sqrt(2.0 * tau_full / x_equil.size))

print(f"With transient (all {N} steps)      : mean = {x_raw_trans.mean():+.4f}, max-block SEM = {sem_raw[-1]:.5f}")
print(f"Discard 10 000 ({x_equil.size} steps): mean = {x_equil.mean():+.4f}, max-block SEM = {sem_eq[-1]:.5f} (exact {sem_eq_exact:.5f})")

assert x_raw_trans.mean() > 4.0 * exact_full, "Unrelaxed transient biases full-run mean by >4 sigma"
assert sem_raw[-1] > 1.8 * exact_full, "Transient causes large-block SEM to hook upward far above stationary plateau"
assert abs(x_equil.mean()) < 2.0 * sem_eq_exact
assert abs(sem_eq[-1] - sem_eq_exact) / sem_eq_exact < 0.22

# %%
pal3 = [ep.COLORS["cobalt"], ep.COLORS["coral"], ep.COLORS["carmine"]]

fig, axes = ep.figure(1, 2)

ax = axes[0]
for col, p_val in zip(pal3, phis):
    _, _, u_ex, b_sz, b_sem, b_err = curves_phi[p_val]
    ax.errorbar(
        b_sz,
        b_sem / u_ex,
        yerr=b_err / u_ex,
        fmt="o-",
        ms=3.6,
        color=col,
        lw=1.3,
        label=rf"$\phi = {p_val:g}$ ($N/\tau = {N / curves_phi[p_val][1]:.0f}$)",
    )
ax.axhline(1.0, color="#222222", ls="--", lw=1.1, label="exact plateau")
ax.set_xscale("log", base=2)
ax.set_xlabel("block size $b$ (steps)")
ax.set_ylabel(r"normalised error $u(b) / u_{\mathrm{exact}}$ (-)")
ax.set_ylim(0.0, 1.56)
ax.legend(loc="upper left", fontsize=8.0)
ep.panel_label(ax, "(a)", x=0.88, y=0.14)

ax = axes[1]
ax.errorbar(sz_raw, sem_raw, yerr=err_raw, fmt="s-", ms=3.8, color=ep.COLORS["crimson"], label="with transient (no burn-in)")
ax.errorbar(sz_eq, sem_eq, yerr=err_eq, fmt="o-", ms=3.8, color=ep.COLORS["cobalt"], label="first 10 000 steps discarded")
ax.axhline(sem_eq_exact, color="#222222", ls="--", lw=1.1, label="stationary plateau")
ax.set_xscale("log", base=2)
ax.set_xlabel("block size $b$ (steps)")
ax.set_ylabel("estimated standard error (-)")
ax.set_ylim(0.0, 0.055)
ax.legend(loc="upper left")
ep.panel_label(ax, "(b)", x=0.88, y=0.14)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# - **Panel (a) — Exercise 1 (Regime diagnosis on normalised blocking curves):** Dividing $u(b)$ by each process's exact $u_\infty = \sqrt{2\tau_{\mathrm{int}}/N}$ places all plateaus at $1$ (dashed black). Both $\phi = 0.5$ and $\phi = 0.99$ level off cleanly onto unity, whereas $\phi = 0.999$ $(N/\tau_{\mathrm{int}} \approx 66)$ rises continuously until $n_b = 16$ cuts off the curve below unity.
# - **Panel (b) — Exercise 4 (Transient contamination vs burn-in removal):** Retaining an initial relaxation $3 e^{-i/2000}$ forces $u(b)$ to hook sharply upward at $b \ge 512$ (crimson squares); discarding the first $10\,000$ equilibration steps restores a clean flat plateau at the stationary standard uncertainty (cobalt circles).
#
# * * *
#
# [← Chapter 16 Solutions](16_solutions.ipynb) &nbsp;·&nbsp; [Chapter 18 Solutions →](18_solutions.ipynb)
