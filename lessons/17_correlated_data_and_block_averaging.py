# %% [markdown]
# # 17. Correlated data and block averaging
#
# **Track:** advanced &nbsp;·&nbsp; **Prerequisites:** Chapters 4 and 12
#
# **Reading:** JCGM 100:2008 (GUM), clause 4.2.7 · Allen & Tildesley, *Computer Simulation of Liquids* · Frenkel & Smit, *Understanding Molecular Simulation* · Flyvbjerg & Petersen (1989) · Sokal (1997)
#
# The textbook standard error of the mean $s / \sqrt{N}$ rests on the assumption
# that all $N$ readings are statistically independent. Sequential time-series
# measurements rarely satisfy that assumption: successive configurations of a
# molecular dynamics or Markov-chain Monte Carlo trajectory, transducer signals
# sampled faster than their thermal or mechanical relaxation time, and
# environmental records subject to slow drift all exhibit positive serial
# correlation. Each sample repeats information already present in its
# predecessors, so $s / \sqrt{N}$ underestimates the true uncertainty of the
# sample mean—often by a factor of four to ten.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
# - **Conceptual:** Derive the variance of the sample mean of a stationary correlated series in terms of the integrated autocorrelation time $\tau_{\mathrm{int}}$ and effective sample size $N_{\mathrm{eff}} = N / (2\tau_{\mathrm{int}})$, and interpret blocking plateaus and equilibration transients.
# - **Algorithmic:** Implement zero-padded FFT autocorrelation, Sokal's self-consistent automatic windowing loop, Flyvbjerg–Petersen dyadic block averaging, and leave-one-block-out jackknife propagation transparently in NumPy before calling `ep.*` helpers.
# - **Verification:** Quantitatively verify estimated correlation times, blocking plateaus, and $68.3\,\%$ / $95.4\,\%$ frequentist coverage against the exact analytical solution of a stationary first-order autoregressive AR(1) benchmark.
#
# ## Physical Principles: Variance of a Correlated Time Series
#
# ### 17.1 Exact double-sum variance and integrated autocorrelation time
#
# Let $x_1, x_2, \dots, x_N$ be a wide-sense stationary series with expectation
# $\mu$, lag-zero variance $\sigma^2 = \langle (x_i - \mu)^2 \rangle$, and
# normalised **autocorrelation function** (ACF)
#
# $$ \rho(t) = \frac{\langle (x_i - \mu)(x_{i+t} - \mu) \rangle}{\sigma^2} , \qquad \rho(0) = 1 , $$
#
# depending only on the integer lag separation $t = |i - j|$. Applying covariance
# propagation (Section 12.1) to the arithmetic mean $\bar{x} = N^{-1}\sum_{i=1}^{N} x_i$
# yields
#
# $$ \operatorname{var}(\bar{x}) = \frac{1}{N^2}\sum_{i=1}^{N}\sum_{j=1}^{N} \langle (x_i - \mu)(x_j - \mu) \rangle = \frac{\sigma^2}{N^2}\sum_{i=1}^{N}\sum_{j=1}^{N} \rho(|i - j|) . $$
#
# Counting diagonals of the $N \times N$ covariance matrix—where $t = 0$ appears
# $N$ times and each lag $t \ge 1$ appears $2(N - t)$ times—gives the exact
# finite-sample identity
#
# $$ \operatorname{var}(\bar{x}) = \frac{\sigma^2}{N}\left[ 1 + 2\sum_{t=1}^{N-1}\left(1 - \frac{t}{N}\right)\rho(t) \right] . $$
#
# When correlations decay over a timescale much shorter than the run length $N$,
# the finite-size factor $(1 - t/N)$ approaches unity over the support of
# $\rho(t)$. Defining the **integrated autocorrelation time**
#
# $$ \tau_{\mathrm{int}} = \frac{1}{2} + \sum_{t=1}^{\infty} \rho(t) $$
#
# reduces the variance of the sample mean to
#
# $$ \operatorname{var}(\bar{x}) = \frac{\sigma^2}{N}\,2\tau_{\mathrm{int}} = \frac{\sigma^2}{N_{\mathrm{eff}}} , \qquad N_{\mathrm{eff}} = \frac{N}{2\tau_{\mathrm{int}}} . $$
#
# The correlated record carries the statistical weight of only $N_{\mathrm{eff}}$
# independent draws—one independent sample every $g = 2\tau_{\mathrm{int}}$ steps
# (where $g$ is the *statistical inefficiency*). Naive $s/\sqrt{N}$ understates
# the true standard uncertainty by $\sqrt{2\tau_{\mathrm{int}}}$. For uncorrelated
# white noise, $\rho(t \ge 1) = 0$, $\tau_{\mathrm{int}} = 1/2$, and
# $N_{\mathrm{eff}} = N$.
#
# ### 17.2 Exact analytical benchmark: the AR(1) process
#
# To verify correlation estimators against a closed-form ground truth, we use the
# discrete first-order autoregressive process
#
# $$ x_{i+1} = \phi\,x_i + \sqrt{1 - \phi^2}\,\xi_i , \qquad \xi_i \sim \mathcal{N}(0, 1) , \qquad |\phi| < 1 , $$
#
# which is the exact stroboscopic map of an overdamped Ornstein–Uhlenbeck
# particle in a harmonic trap. In stationarity it has $\mu = 0$, $\sigma^2 = 1$,
# exponential autocorrelation $\rho(t) = \phi^t = e^{-t / \tau_{\mathrm{c}}}$
# with decay constant $\tau_{\mathrm{c}} = -1/\ln\phi$ (for $\phi > 0$ coupling), and
# exact integrated autocorrelation time
#
# $$ \tau_{\mathrm{int}} = \frac{1}{2} + \sum_{t=1}^{\infty} \phi^t = \frac{1}{2} + \frac{\phi}{1 - \phi} = \frac{1 + \phi}{2(1 - \phi)} . $$
#
# At $\phi = 0.9$, $\tau_{\mathrm{int}} = 9.5$ steps and $2\tau_{\mathrm{int}} = 19$,
# so naive $s/\sqrt{N}$ is too small by $\sqrt{19} \approx 4.359$.
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $x_i, N$ | Stationary time-series observable and total number of saved steps | (-), steps |
# | $\rho(t)$ | Normalised lag $t$ autocorrelation function | (-) |
# | $\tau_{\mathrm{int}}, g$ | Integrated autocorrelation time and statistical inefficiency $2\tau_{\mathrm{int}}$ | steps, (-) |
# | $N_{\mathrm{eff}}$ | Effective number of independent samples $N / (2\tau_{\mathrm{int}})$ | (-) |
# | $\phi, \tau_{\mathrm{c}}$ | AR(1) coupling parameter and exponential decay time $-1/\ln\phi$ | (-), steps |
# | $M, c$ | Sokal truncation window and self-consistency multiplier $(c \approx 5)$ | steps, (-) |
# | $b, n_b$ | Block length and number of non-overlapping blocks $\lfloor N / b \rfloor$ | steps, (-) |

# %%
from scipy.signal import lfilter

rng = np.random.default_rng(12)


def ar1(phi, n, gen, n_series=None, burn=2000):
    """Generate stationary AR(1) series with zero mean and unit variance."""
    shape = (n + burn,) if n_series is None else (n_series, n + burn)
    xi = gen.normal(size=shape) * np.sqrt(1.0 - phi**2)
    return lfilter([1.0], [1.0, -phi], xi, axis=-1)[..., burn:]


phi = 0.9
tau_exact = 0.5 * (1.0 + phi) / (1.0 - phi)
N = 2**16
x = ar1(phi, N, rng)

sem_naive = ep.mean_sem(x)[2]
sem_exact = float(np.sqrt(2.0 * tau_exact / N))
print(f"N = {N},  exact tau_int = {tau_exact:.2f} steps")
print(f"mean of the series        : {x.mean():+.4f}   (true value 0)")
print(f"naive standard error      : {sem_naive:.4f}")
print(f"exact standard error      : {sem_exact:.4f}")
print(
    f"deviation of mean from 0  : {abs(x.mean()) / sem_naive:.1f} naive standard errors, "
    f"{abs(x.mean()) / sem_exact:.1f} exact standard errors"
)

assert np.isclose(tau_exact, 9.5)
assert np.isclose(sem_exact / sem_naive, np.sqrt(19.0), rtol=0.03)

# %% [markdown]
# Judged against the naive standard error $s / \sqrt{N}$, this stationary zero-mean
# trajectory appears to deviate from zero by nearly $3\sigma$ — a spurious
# discovery caused solely by ignoring serial correlation. Judged against the true
# standard uncertainty $\sqrt{2\tau_{\mathrm{int}}/N}$, the deviation is less
# than $0.7\sigma$.
#
# ## Inside the Algorithm: FFT Autocorrelation, Sokal Windowing and Dyadic Blocking
#
# Two complementary algorithms estimate $u(\bar{x})$ directly from an observed
# series without knowing $\phi$ in advance:
#
# 1. **Zero-padded FFT autocorrelation + Sokal's window (Remedy 1):**
#    Subtract the sample mean $\delta x_i = x_i - \bar{x}$, pad with zeros to a
#    power-of-two transform length $N_{\mathrm{FFT}} \ge 2N$ so circular
#    convolution cannot wrap the end of the trajectory onto its beginning, apply
#    the Wiener–Khinchin theorem via `rfft`/`irfft`, and divide every lag by $N$
#    (rather than $N - t$ denominator). Because each lag estimate $\hat{\rho}(t)$ carries $O(1/\sqrt{N})$
#    noise even after the true signal has decayed, summing to $t = N - 1$ causes
#    the variance of $\hat{\tau}_{\mathrm{int}}$ to diverge (in fact,
#    $\sum_{t=-(N-1)}^{N-1} \hat{\rho}(t) \equiv 0$ identically). Sokal (1997)
#    truncates $\hat{\tau}_{\mathrm{int}}(M) = \tfrac{1}{2} + \sum_{t=1}^{M} \hat{\rho}(t)$
#    at the smallest lag $M$ satisfying $M \ge c\,\hat{\tau}_{\mathrm{int}}(M)$
#    with $c \approx 5$.
# 2. **Flyvbjerg–Petersen dyadic block averaging (Remedy 2):**
#    Partition the series into $n_b = \lfloor N / b \rfloor$ non-overlapping
#    blocks of length $b = 1, 2, 4, 8, \dots$ while $n_b \ge 16$. At each stage,
#    evaluate the block means $m_k = b^{-1}\sum_{j=1}^{b} x_{(k-1)b + j}$, their
#    standard error $u(b) = s_m / \sqrt{n_b}$, and the uncertainty of that error
#    estimate $u[u(b)] \approx u(b)/\sqrt{2(n_b - 1)}$ (Section 4.3). Once
#    $b \gg \tau_{\mathrm{int}}$, adjacent blocks decouple and $u(b)$ reaches a
#    flat plateau equal to the true standard uncertainty of $\bar{x}$.
#
# > **Numerical Watch-Outs:**
# > - **FFT zero-padding requirement:** Computing `irfft(|rfft(dx)|^2)` of length $N$ without padding computes the *periodic* autocorrelation, folding $x_N$ against $x_1$ and corrupting lags when $N$ is not periodic. Always pad to $N_{\mathrm{FFT}} \ge 2N$.
# > - **Divide autocovariance by $N$, not $N - t$:** Dividing lag $t$ by $N - t$ seems unbiased lag-by-lag, yet it destroys positive semi-definiteness of the covariance sequence (allowing negative estimated variances) and amplifies noisy long-lag tails.
# > - **Minimum block count $(n_b \ge 16)$:** Never pick the global maximum of $u(b)$ at the far right where $n_b = 2$ or $4$; with $n_b = 4$, $u(b)$ itself fluctuates by $1/\sqrt{6} \approx 41\,\%$. If no clear plateau emerges while $n_b \ge 16$, the trajectory is shorter than $\approx 30\,\tau_{\mathrm{int}}$ and cannot determine its own error bar reliably.

# %%
def fft_acf_scratch(series, max_lag=None):
    dx = np.asarray(series, dtype=float) - np.mean(series)
    n = dx.size
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(dx, nfft)
    acov = np.fft.irfft(spec * np.conj(spec), nfft)[:n] / n
    rho = acov / acov[0]
    rho[0] = 1.0
    return rho if max_lag is None else rho[: max_lag + 1]


def sokal_tau_scratch(series, c=5.0):
    rho = fft_acf_scratch(series)
    tau_cum = 0.5 + np.cumsum(rho[1:])
    lags_m = np.arange(1, tau_cum.size + 1)
    valid = lags_m >= c * tau_cum
    idx = int(np.argmax(valid)) if np.any(valid) else tau_cum.size - 1
    return max(float(tau_cum[idx]), 0.5), int(lags_m[idx])


def dyadic_blocking_scratch(series, min_blocks=16):
    arr = np.asarray(series, dtype=float)
    sizes_out, sems_out, errs_out = [], [], []
    b = 1
    while arr.size // b >= min_blocks:
        nb = arr.size // b
        b_means = arr[: nb * b].reshape(nb, b).mean(axis=1)
        sem_val = float(b_means.std(ddof=1) / np.sqrt(nb))
        sizes_out.append(b)
        sems_out.append(sem_val)
        errs_out.append(float(sem_val / np.sqrt(2.0 * (nb - 1))))
        b *= 2
    return np.array(sizes_out), np.array(sems_out), np.array(errs_out)


# Verify 1-to-1 equivalence between our transparent implementations and errprop helpers
rho_scr = fft_acf_scratch(x, max_lag=80)
tau_scr, win_scr = sokal_tau_scratch(x, c=5.0)
sz_scr, sem_scr, err_scr = dyadic_blocking_scratch(x, min_blocks=16)

rho_hat = ep.autocorrelation(x, max_lag=80)
tau_hat, window = ep.integrated_autocorrelation_time(x, c=5.0)
sizes, sem_b, err_b = ep.blocking_curve(x, min_blocks=16)

assert np.allclose(rho_scr, rho_hat, rtol=1e-12, atol=1e-12)
assert np.isclose(tau_scr, tau_hat, rtol=1e-12) and win_scr == window
assert np.array_equal(sz_scr, sizes) and np.allclose(sem_scr, sem_b, rtol=1e-12)

print(f"estimated tau_int = {tau_hat:.2f} steps (Sokal window M = {window}),  exact {tau_exact:.2f} steps")
print(f"standard error from tau_int: {ep.sem_correlated(x):.4f},  exact {sem_exact:.4f}")
assert abs(tau_hat - tau_exact) / tau_exact < 0.15

# %% [markdown]
# ## 17.3 Blocking plateau and Monte Carlo coverage audit
#
# For an exponential correlation $\rho(t) = e^{-t / \tau_{\mathrm{c}}}$ with
# $\tau_{\mathrm{c}} = -1/\ln\phi$, summing the within-block covariances yields
# the theoretical approach to the blocking plateau:
#
# $$ u(b) \simeq u_\infty \sqrt{1 - \frac{\tau_{\mathrm{c}}}{b}\left(1 - e^{-b / \tau_{\mathrm{c}}}\right)} , $$
#
# which reaches $95\,\%$ of its asymptotic value $u_\infty = \sigma\sqrt{2\tau_{\mathrm{int}}/N}$
# once $b \gtrsim 10\,\tau_{\mathrm{c}}$.
#
# To verify frequentist coverage directly, we generate $1000$ independent AR(1)
# trajectories of length $N_{\mathrm{run}} = 2^{14} = 16\,384$ and evaluate
# three standard-error estimators on every trajectory: naive $s/\sqrt{N_{\mathrm{run}}}$,
# fixed block averaging with $b = 512$ (with $n_b = 32$ blocks), and Sokal-windowed
# `ep.sem_correlated`.

# %%
lags = np.arange(81)
n_series, n_len, block = 1000, 2**14, 512
X = ar1(phi, n_len, rng, n_series=n_series)
means = X.mean(axis=1)
naive = X.std(axis=1, ddof=1) / np.sqrt(n_len)
bm = X.reshape(n_series, n_len // block, block).mean(axis=2)
blocked = bm.std(axis=1, ddof=1) / np.sqrt(bm.shape[1])
from_tau = np.array([ep.sem_correlated(row) for row in X])
sem_true = float(np.sqrt(2.0 * tau_exact / n_len))

c_blue = ep.COLORS["cobalt"]
c_red = ep.COLORS["crimson"]
c_sky = ep.COLORS["cerulean"]

fig, axes = ep.figure(2, 2, height=7.2)

ax = axes[0, 0]
ax.plot(x[:600], color=c_blue, lw=0.9, label=r"correlated AR(1), $\phi = 0.9$")
ax.plot(rng.normal(size=600) - 6.0, color="#777777", lw=0.65, label="white noise (shifted -6)")
ax.set_xlabel("step index $i$ (steps)")
ax.set_ylabel("observable $x$ (-)")
ax.set_ylim(-10.5, 6.2)
ax.legend(loc="upper right")
ep.panel_label(ax, "(a)", x=0.05, y=0.14)

ax = axes[0, 1]
ax.plot(lags, rho_hat, "o", ms=3.0, color=c_blue, label=r"FFT estimate $\hat{\rho}(t)$")
ax.plot(lags, phi**lags, "-", color="#222222", lw=1.2, label=r"exact $\phi^{t}$")
ax.axvline(window, color=c_red, ls="--", lw=1.3, label=f"Sokal window $M = {window}$")
ax.axhline(0.0, color="#666666", lw=0.7)
ax.set_xlabel("lag $t$ (steps)")
ax.set_ylabel(r"autocorrelation $\rho(t)$ (-)")
ax.set_xlim(-3.0, 104.0)
ax.legend(loc="upper right", fontsize=8.1)
ep.panel_label(ax, "(b)", x=0.36, y=0.94)

ax = axes[1, 0]
ax.errorbar(sizes, sem_b, yerr=err_b, fmt="o", ms=4.2, color=c_blue, label="blocking estimate")
ax.axhline(sem_exact, color="#222222", lw=1.1, label="exact plateau")
ax.axhline(sem_naive, color="#777777", ls=":", lw=1.3, label=r"naive $s / \sqrt{N}$")
bb = np.logspace(0.0, np.log10(sizes[-1]), 200)
tc = -1.0 / np.log(phi)
ax.plot(
    bb,
    sem_exact * np.sqrt(1.0 - (tc / bb) * (1.0 - np.exp(-bb / tc))),
    "--",
    color=c_red,
    lw=1.3,
    label="theoretical approach",
)
ax.set_xscale("log", base=2)
ax.set_ylim(0.0, 0.034)
ax.set_xlabel("block size $b$ (steps)")
ax.set_ylabel("estimated standard error (-)")
ax.legend(loc="upper left")
ep.panel_label(ax, "(c)", x=0.88, y=0.94)

ax = axes[1, 1]
bins_pull = np.linspace(-6.0, 6.0, 49)
ax.hist(means / naive, bins=bins_pull, density=True, color="#999999", alpha=0.55, label="naive error bar")
ax.hist(means / blocked, bins=bins_pull, density=True, color=c_blue, alpha=0.60, label="block error bar")
g_grid = np.linspace(-6.0, 6.0, 300)
ax.plot(g_grid, np.exp(-(g_grid**2) / 2.0) / np.sqrt(2.0 * np.pi), "-", color="#222222", lw=1.3, label=r"$\mathcal{N}(0, 1)$")
ax.set_xlabel("standardised pull $(\\bar{x} - \\mu) / u_{\\bar{x}}$ (-)")
ax.set_ylabel("probability density (-)")
ax.legend(loc="upper right")
ep.panel_label(ax, "(d)", x=0.05, y=0.94)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# - **Panel (a) — Time-domain persistence:** First $600$ steps of the unit-variance AR(1) trajectory (with $\phi = 0.9$, top) compared against independent unit-variance Gaussian white noise displaced by $-6$ (bottom); correlated excursions persist on one side of the mean for dozens of steps.
# - **Panel (b) — Empirical vs analytical ACF:** Zero-padded FFT autocorrelation $\hat{\rho}(t)$ (circles) overlaid on the exact exponential $\phi^t$ (solid black) together with Sokal's self-consistent truncation cutoff $M$ (vertical dashed crimson line), beyond which $\hat{\rho}(t)$ fluctuates around zero as sampling noise.
# - **Panel (c) — Flyvbjerg–Petersen blocking curve:** Block standard-error estimates $u(b) \pm u(b)/\sqrt{2(n_b - 1)}$ across dyadic block lengths $b = 1, 2, \dots, 4096$. The curve rises monotonically from naive $s/\sqrt{N}$ (dotted grey) along the analytical relaxation curve (dashed crimson) and levels onto the exact standard error $\sqrt{2\tau_{\mathrm{int}}/N}$ (solid black) for $b \ge 128$.
# - **Panel (d) — Pull-distribution coverage verification:** Histograms of $(\bar{x} - 0)/u_{\bar{x}}$ across $1000$ independent runs of length $2^{14}$. Naive pulls spread more than four times wider than $\mathcal{N}(0, 1)$, whereas block-averaged pulls collapse onto the unit normal curve.

# %%
def emp_coverage(err_arr, k_mult):
    return float(np.mean(np.abs(means) < k_mult * err_arr))


print(f"true standard error of the mean (exact)      : {sem_true:.5f}")
print(f"standard deviation of the 1000 sample means  : {means.std(ddof=1):.5f}\n")
print("estimator                 typical value    within 1 u    within 2 u")
for name, err_arr in (
    ("naive s/sqrt(N)", naive),
    (f"blocks of {block}", blocked),
    ("tau_int, auto window", from_tau),
):
    print(f"{name:<24}  {np.median(err_arr):.5f}         {emp_coverage(err_arr, 1):.3f}         {emp_coverage(err_arr, 2):.3f}")
print("expected for normal reference                   0.683         0.954")

assert emp_coverage(naive, 1) < 0.25, "Naive error bar must severely under-cover correlated means"
assert 0.63 <= emp_coverage(blocked, 1) <= 0.72, "Block error bar (32 blocks) must restore ~68% coverage"
assert 0.64 <= emp_coverage(from_tau, 1) <= 0.73, "Sokal tau_int error bar must restore ~68% coverage"

# %% [markdown]
# With naive $s / \sqrt{N}$, fewer than $20\,\%$ of nominal $1\sigma$ intervals
# contain the true mean. Both Sokal-windowed ACF integration and dyadic block
# averaging restore nominal coverage (with $n_b = 32$ blocks showing the slight
# Student $t_{31}$ tail widening expected from Section 4.4).
#
# ### Method comparison
#
# | Feature | Autocorrelation integration | Dyadic block averaging |
# |---|---|---|
# | Direct estimate of $\tau_{\mathrm{int}}$ | Yes (`ep.integrated_autocorrelation_time`) | Indirectly via $2\hat{\tau}_{\mathrm{int}} = [u_{\mathrm{plateau}} / u(1)]^2$ |
# | Visual convergence diagnostic | Decay of $\hat{\rho}(t)$ inside window $M$ | Emergence of flat plateau on $u(b)$ before $n_b < 16$ |
# | Extension to nonlinear derived observables | Requires cross-correlation matrices | Straightforward via leave-one-block-out jackknife |
#
# ## 17.4 Nonlinear derived quantities: leave-one-block-out jackknife
#
# Thermodynamic response functions and transport ratios—such as isochoric heat
# capacity $C_V \propto \langle E^2 \rangle - \langle E \rangle^2$, isothermal
# compressibility, or free-energy perturbation $-k_{\mathrm{B}}T\ln\langle e^{-\beta\Delta U}\rangle$ — are
# nonlinear functions $\theta(\langle\mathbf{A}\rangle)$ of ensemble averages.
# Evaluating $\theta$ inside each short block individually introduces $O(1/b)$
# nonlinearity bias (Section 12.3).
#
# The **block jackknife** (`ep.jackknife`) eliminates short-block bias by
# forming $n_b$ leave-one-block-out estimates $\theta_{(k)}$, each evaluated on
# all $n_b - 1$ remaining blocks combined, and scaling their variance by
# $(n_b - 1)$:
#
# $$ u_{\mathrm{jack}}^2(\hat{\theta}) = \frac{n_b - 1}{n_b}\sum_{k=1}^{n_b}\bigl(\theta_{(k)} - \bar{\theta}_{(\cdot)}\bigr)^2 . $$
#
# When $\theta$ is a linear sample mean, $u_{\mathrm{jack}}$ reduces
# algebraically to $s_b / \sqrt{n_b}$ (Exercise 3). Below we test the block
# jackknife on the variance observable $\theta = \langle x^2 \rangle - \langle x \rangle^2$
# (exact value 1) of our correlated AR(1) trajectory.

# %%
def variance_from_blocks(block_mat):
    """Variance estimator <x^2> - <x>^2 from block means of (x, x^2)."""
    m = block_mat.mean(axis=0)
    return float(m[1] - m[0] ** 2)


n_blocks = 32
b_jack = N // n_blocks
blocks_2col = np.column_stack([ep.block_means(x, b_jack), ep.block_means(x**2, b_jack)])
var_hat, u_var = ep.jackknife(blocks_2col, variance_from_blocks)
print("jackknife variance of x:", ep.format_result(var_hat, u_var), "  (true value 1)")

V_ens = ar1(phi, N, rng, n_series=300)
spread_true = float(V_ens.var(axis=1).std(ddof=1))
u_var_naive = float(np.sqrt(2.0 / N) * var_hat)
print(f"empirical spread over 300 independent runs : {spread_true:.4f}")
print(f"naive white-noise variance error bar       : {u_var_naive:.4f}")

assert abs(u_var - spread_true) / spread_true < 0.25
assert u_var > 2.4 * u_var_naive

# %% [markdown]
# ## 17.5 Two metrological warnings: equilibration and unsampled slow modes
#
# 1. **Initial equilibration transient:** Stationarity fails during the initial
#    relaxation from a non-equilibrium starting state. Retaining an unrelaxed
#    transient both biases $\bar{x}$ by $O(\tau_{\mathrm{eq}} / N)$ and prevents
#    the blocking curve from plateauing (Exercise 4); always discard the
#    equilibration segment before statistical analysis.
# 2. **Ergodicity barriers and unsampled slow modes:** A clean blocking plateau
#    certifies only that modes *faster than the run duration* have been captured.
#    If a system possesses a metastable barrier whose crossing time exceeds the
#    entire trajectory length, a single run appears stationary while exploring
#    only one basin. Comparing multiple independent runs initialised in distinct
#    states is the only safeguard against broken ergodicity.
#
# ## Summary and Self-Check Questions
#
# - Positive serial correlation inflates the variance of the sample mean to $\operatorname{var}(\bar{x}) = 2\tau_{\mathrm{int}}\sigma^2 / N$, reducing $N$ correlated steps to $N_{\mathrm{eff}} = N / (2\tau_{\mathrm{int}})$ independent observations.
# - Integrated autocorrelation analysis requires zero-padded FFT estimation and Sokal's self-consistent truncation window $M \ge c\,\hat{\tau}_{\mathrm{int}}(M)$ to suppress long-lag variance blow-up.
# - Flyvbjerg–Petersen dyadic block averaging reads $u(\bar{x})$ directly from the high $b$ plateau of $u(b)$; absence of a plateau while $n_b \ge 16$ signals an insufficiently long run.
# - Nonlinear functions of correlated averages (fluctuation formulas, ratios, free energies) should be propagated with the leave-one-block-out jackknife over long blocks.
#
# > **Self-Check Question 1:** Why does summing the sample autocorrelation $\hat{\rho}(t)$ all the way to $t = N - 1$ fail completely as an estimator of $\tau_{\mathrm{int}}$?
# > *Answer:* Because $\hat{\rho}(t)$ is normalised around the *sample* mean $\bar{x}$, the algebraic identity $\sum_{i,j=1}^N (x_i - \bar{x})(x_j - \bar{x}) = (\sum_i (x_i - \bar{x}))^2 = 0$ forces $\tfrac{1}{2} + \sum_{t=1}^{N-1} \hat{\rho}(t) = 0$ identically, while truncating at an arbitrary large $M \sim N/2$ accumulates $O(M/N)$ white-noise variance from the zero-signal tail.
#
# > **Self-Check Question 2:** Why is evaluating a nonlinear fluctuation quantity such as $C_V \propto \langle E^2 \rangle - \langle E \rangle^2$ via leave-one-block-out jackknife superior to computing $C_V$ separately inside each block and taking the standard error of those $n_b$ block values?
# > *Answer:* The sample variance inside a block of length $b$ underestimates the true variance of a correlated series by $O(\tau_{\mathrm{int}}/b)$ because within-block states remain partially correlated. Each leave-one-block-out jackknife replicate pools $(n_b - 1)$ blocks of total length $\approx N$, reducing finite-length nonlinearity bias by a factor of $n_b - 1$.
#
# ## References
#
# * M. P. Allen and D. J. Tildesley, *Computer Simulation of Liquids*, 2nd ed. (Oxford University Press, 2017).
# * H. Flyvbjerg and H. G. Petersen, "Error estimates on averages of correlated data", *J. Chem. Phys.* **91**, 461 (1989).
# * D. Frenkel and B. Smit, *Understanding Molecular Simulation*, 2nd ed. (Academic Press, 2002), Appendix D.
# * JCGM 100:2008, *Evaluation of measurement data — Guide to the expression of uncertainty in measurement* (GUM), clause 4.2.7.
# * A. D. Sokal, "Monte Carlo methods in statistical mechanics: foundations and new algorithms", in *Functional Integration: Basics and Applications*, edited by C. DeWitt-Morette, P. Cartier and A. Folacci (Plenum, New York, 1997).
#
# ## Exercises
#
# 1. Generate stationary AR(1) trajectories of length $N = 2^{16}$ with
#    $\phi \in \{0.5, 0.99, 0.999\}$. Compute and plot the Flyvbjerg–Petersen
#    blocking curve for each alongside its exact theoretical plateau. Identify
#    which series is too short to establish its uncertainty and state the
#    quantitative ratio $N / \tau_{\mathrm{int}}$ at which the plateau vanishes.
# 2. Subsample the $\phi = 0.9$ trajectory by keeping only every $20\text{th}$
#    step $(x_{0}, x_{20}, x_{40}, \dots)$. Compute both the naive standard error
#    and the exact correlated standard error of the subsampled mean, compare
#    them with the full-trajectory values, and explain why $20\times$ storage
#    reduction loses very little statistical precision.
# 3. Prove algebraically that for the linear sample mean $\theta = n_b^{-1}\sum_{k=1}^{n_b} m_k$
#    of $n_b$ block averages, the leave-one-out jackknife variance
#    $\frac{n_b - 1}{n_b}\sum_{k=1}^{n_b}(\theta_{(k)} - \bar{\theta}_{(\cdot)})^2$
#    equals $s_m^2 / n_b$ identically, and verify to machine precision with
#    `ep.jackknife`.
# 4. Superpose an unrelaxed exponential transient $3\,e^{-i / 2000}$ onto the
#    stationary $\phi = 0.9$ series of length $2^{16}$ and run the blocking
#    analysis. Explain the resulting upward hook at large block sizes, then
#    discard the first $10\,000$ equilibration steps and verify restoration of
#    both the zero mean and the flat blocking plateau.
#
# [Worked Solutions →](../../solutions/17_solutions.ipynb)

# %% [markdown]
# * * *
#
# **Previous:** [16. Rules of thumb, tested](../part3_data_analysis/16_rules_of_thumb_tested.ipynb) &nbsp;·&nbsp; **Next:** [18. Sensitivity analysis and uncertainty budgets](18_sensitivity_analysis_and_budgets.ipynb)
