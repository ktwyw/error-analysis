# %% [markdown]
# # 6. Counting statistics
#
# **Track:** core &nbsp;·&nbsp; **Prerequisites:** Chapters 3 and 5
#
# **Reading:** Taylor, ch. 3.2 and 11 · Bevington & Robinson, ch. 2.2 ·
# Fornasini, ch. 1.5 and 6.4 · Rouaud, ch. III.A · Knoll, *Radiation Detection
# and Measurement*, ch. 3
#
# Many experiments record discrete integer counts: nuclear decays in a
# detector, single photons arriving at a CCD pixel, biological cells inside a
# haemocytometer grid, or threshold crossings in a time window. Counting holds
# a distinctive status in metrology because its random uncertainty follows
# directly from the stochastic arrival process: under Poisson conditions, even
# a *single* observed count $N$ carries a known standard uncertainty
# $\sqrt{N}$.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
#
# * **Conceptual:** Identify the physical hypotheses behind the $\sqrt{N}$
#   Poisson rule, test over- and under-dispersion with the $\chi^2$ index of
#   dispersion, optimise source-versus-background counting times, and model
#   non-paralysable detector dead time.
# * **Algorithmic:** Construct exact Garwood central Poisson confidence
#   intervals from $\chi^2$ quantiles in NumPy/SciPy — handling the $N = 0$
#   boundary cleanly — before calling `ep.poisson_interval`.
# * **Verification:** Audit frequentist coverage of $N \pm \sqrt{N}$ versus
#   exact Garwood intervals across $\mu \in [0.2, 30]$, and verify sub-Poissonian
#   dead-time variance compression $(1 - m\tau)^2$ against continuous-time
#   renewal simulations.

# %%
from scipy import stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(118)

# %% [markdown]
# ## Physical Principles of Counting Statistics
#
# When point events occur **independently** at a **stationary** mean rate $R$,
# the count $N$ accumulated over an accurately known duration $t$ obeys the
# Poisson law $P(N; \mu) = \mu^N e^{-\mu} / \Gamma(N + 1)$ with expectation
# $\mu = R t$ and variance $\sigma_N^2 = \mu$ (Section 5.2).
#
# ### Notation and Units
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $N, \mu$ | Observed integer count $N$ and true expected count $\mu = R t$ | dimensionless (-) |
# | $t, T$ | Single counting interval $t$ and total allocated budget $T = t_g + t_b$ | s |
# | $R = N / t$ | Estimated count rate | s$^{-1}$ |
# | $D = (n - 1)s^2 / \bar{N}$ | Fisher index of dispersion across $n$ equal intervals | dimensionless (-) |
# | $G, B$ | Gross count (source + background) and background-only count | dimensionless (-) |
# | $t_g, t_b$ | Counting durations allocated to gross and background runs | s |
# | $R_g, R_b, R_s$ | Gross rate, background rate and net source rate $R_s = R_g - R_b$ | s$^{-1}$ |
# | $\mu_{\text{low}}, \mu_{\text{up}}$ | Exact Garwood central confidence bounds at level $1 - \alpha$ | dimensionless (-) |
# | $n_{\text{rate}}, m, \tau$ | True arrival rate, recorded rate and detector dead time | s$^{-1}$, s$^{-1}$, s |
#
# ### 6.1 The square-root rule and the index-of-dispersion test
#
# Replacing the unknown mean $\mu$ by its unbiased single-measurement estimate
# $N$ gives the standard counting uncertainty and count-rate uncertainty (assuming
# negligible timing uncertainty $u_t \approx 0$ throughout):
#
# $$ u_N = \sqrt{\mu} \approx \sqrt{N}, \qquad \frac{u_N}{N} = \frac{1}{\sqrt{N}}, \qquad R = \frac{N}{t}, \qquad u_R = \frac{\sqrt{N}}{t} . $$
#
# Relative precision depends *solely on the total accumulated count*: $100$
# counts yield $10\ \%$, and $10\,000$ counts yield $1\ \%$, regardless of
# whether collection took a millisecond or a week.
#
# **Testing the Poisson hypothesis.** Source drift, electronics gain wander or
# correlated event bursts add extra variance (giving $\sigma^2 > \mu$,
# *over-dispersion*), whereas detector dead time spaces recorded pulses more
# evenly (giving $\sigma^2 < \mu$, *under-dispersion*). Recording $n$ counts
# $N_1, \dots, N_n$ in equal time windows tests stationarity and independence
# via Fisher's **index of dispersion**:
#
# $$ D = \frac{(n - 1)\,s^2}{\bar{N}} = \frac{1}{\bar{N}}\sum_{i=1}^{n} (N_i - \bar{N})^2 , $$
#
# which follows $\chi^2_{n-1}$ to high accuracy once $\bar{N} \gtrsim 5$.

# %%
def dispersion_test(counts: np.ndarray) -> tuple[float, float]:
    """Return (variance-to-mean ratio, upper-tail chi-square p-value) for equal-window counts."""
    arr = np.asarray(counts, dtype=float)
    n_win = arr.size
    D_stat = (n_win - 1) * arr.var(ddof=1) / arr.mean()
    return float(D_stat / (n_win - 1)), float(stats.chi2.sf(D_stat, n_win - 1))


steady = rng.poisson(50.0, 40)
drifting = rng.poisson(50.0 * (1.0 + 0.15 * rng.normal(size=40)))

ratio_steady, p_steady = dispersion_test(steady)
ratio_drift, p_drift = dispersion_test(drifting)
assert 0.5 < ratio_steady < 1.6 and p_steady > 0.05
assert ratio_drift > 1.8 and p_drift < 1e-3

for name, c_arr, ratio, p_val in (
    ("steady source", steady, ratio_steady, p_steady),
    ("fluctuating source", drifting, ratio_drift, p_drift),
):
    print(
        f"{name:20s}: mean {c_arr.mean():5.1f}, variance {c_arr.var(ddof=1):6.1f}, "
        f"s^2/mean = {ratio:.2f}, p = {p_val:.4f}"
    )

# %% [markdown]
# For the steady source $s^2 / \bar{N} \approx 1$ is consistent with pure
# Poisson shot noise. For the source with $15\ \%$ rate fluctuations, total
# variance follows the law of total variance
# $\sigma_N^2 = \mu + (0.15\,\mu)^2 = 50 + 56.25 \approx 106$, nearly more than
# doubling $s^2 / \bar{N}$ and rejecting the Poisson model $(p < 10^{-3})$.
# Whenever a source fails the dispersion test, $\sqrt{N}$ understates the true
# uncertainty and the empirical Type A standard error across repeated windows
# (Chapter 4) must be used instead.
#
# ### 6.2 Background subtraction and optimal time allocation
#
# Weak signals sit atop ambient background (cosmic rays, dark current, natural
# radioisotopes). Counting $G$ gross events in time $t_g$ (source present, at mean
# rate $R_g = R_s + R_b$ total) and $B$ background events in time $t_b$ (source
# removed, at mean rate $R_b$ alone) yields the net source rate and propagated variance:
#
# $$ R_s = \frac{G}{t_g} - \frac{B}{t_b}, \qquad u_{R_s}^2 = \frac{G}{t_g^2} + \frac{B}{t_b^2} \approx \frac{R_g}{t_g} + \frac{R_b}{t_b} . $$
#
# Given a fixed total experimental time $T = t_g + t_b$, differentiating
# $u_{R_s}^2(t_g) = R_g / t_g + R_b / (T - t_g)$ with respect to $t_g$ and
# setting the derivative to zero gives $-R_g / t_g^2 + R_b / t_b^2 = 0$, or the
# optimal allocation rule
#
# $$ \frac{t_g}{t_b} = \sqrt{\frac{R_g}{R_b}} . $$

# %%
R_s_true, R_b = 2.0, 8.0   # s^-1: weak source atop a fourfold larger background
R_g = R_s_true + R_b
T_tot = 3600.0             # s (1 hour total budget)
f_grid = np.linspace(0.05, 0.95, 181)
u_net = np.sqrt(R_g / (f_grid * T_tot) + R_b / ((1.0 - f_grid) * T_tot))
f_opt = 1.0 / (1.0 + np.sqrt(R_b / R_g))
u_opt = float(np.sqrt(R_g / (f_opt * T_tot) + R_b / ((1.0 - f_opt) * T_tot)))
u_eq = float(np.sqrt(R_g / (0.5 * T_tot) + R_b / (0.5 * T_tot)))
u_90 = float(np.sqrt(R_g / (0.9 * T_tot) + R_b / (0.1 * T_tot)))

print(f"optimal gross time fraction: {f_opt:.3f}  (t_g / t_b = sqrt(R_g / R_b) = {np.sqrt(R_g / R_b):.3f})")
print(f"u(R_s): optimal {u_opt:.4f} /s,  50/50 split {u_eq:.4f} /s,  90/10 split {u_90:.4f} /s")

# Verify against 100 000 synthetic 1-hour experiments at the optimal split
t_g_opt, t_b_opt = f_opt * T_tot, (1.0 - f_opt) * T_tot
G_sim = rng.poisson(R_g * t_g_opt, 100_000)
B_sim = rng.poisson(R_b * t_b_opt, 100_000)
net_sim = G_sim / t_g_opt - B_sim / t_b_opt
print(f"Monte Carlo: mean net rate {net_sim.mean():.4f} /s (true {R_s_true:.4f}), std {net_sim.std(ddof=1):.4f} /s")
assert abs(net_sim.mean() - R_s_true) < 1e-3
assert abs(net_sim.std(ddof=1) - u_opt) / u_opt < 5e-3
assert u_opt < u_eq < u_90

# %% [markdown]
# ## Inside the Algorithm
#
# ### 6.3 Small counts and exact Garwood confidence intervals
#
# When $N$ is small, the Gaussian interval $N \pm \sqrt{N}$ breaks down completely:
# at $N = 0$ it collapses to $[0, 0]$, even though a source of true expectation
# $\mu = 2.30$ produces $N = 0$ in $e^{-2.30} = 10\ \%$ of experiments.
#
# Garwood (1936) constructed an exact frequentist confidence interval
# $[\mu_{\text{low}}, \mu_{\text{up}}]$ at confidence level $1 - \alpha$ by
# inverting the exact Poisson tail sums:
#
# $$ \sum_{k = N}^{\infty} \frac{\mu_{\text{low}}^k e^{-\mu_{\text{low}}}}{\Gamma(k + 1)} = \frac{\alpha}{2} \quad (N \ge 1), \qquad \sum_{k = 0}^{N} \frac{\mu_{\text{up}}^k e^{-\mu_{\text{up}}}}{\Gamma(k + 1)} = \frac{\alpha}{2} . $$
#
# Repeated integration by parts of the incomplete gamma integral links cumulative
# Poisson sums directly to the chi-square cumulative distribution with even
# degrees of freedom:
#
# $$ \sum_{k = 0}^{N} \frac{\mu^k e^{-\mu}}{\Gamma(k + 1)} = P\bigl(\chi^2_{2(N + 1)} > 2\mu\bigr) . $$
#
# Inverting both tail equations expresses the Garwood bounds in closed form via
# the chi-square percentage-point function `scipy.stats.chi2.ppf`:
#
# $$ \mu_{\text{low}}(N) = \begin{cases} 0, & N = 0, \\ \tfrac{1}{2}\,\chi^2_{\alpha / 2}(2N), & N \ge 1, \end{cases} \qquad \mu_{\text{up}}(N) = \tfrac{1}{2}\,\chi^2_{1 - \alpha / 2}(2N + 2) . $$
#
# > **Numerical Watch-Outs:**
# > * **Zero-degree-of-freedom singularity at $N = 0$:** Calling
# >   `stats.chi2.ppf(alpha / 2, 2 * N)` directly at $N = 0$ passes `df = 0`,
# >   for which SciPy returns `nan`. Always branch on `N > 0` and enforce the
# >   exact physical boundary $\mu_{\text{low}}(0) = 0$.
# > * **Discrete conservatism (over-coverage):** Because $N$ takes only integer
# >   values, the coverage probability $\sum_{N : \mu \in [\mu_{\text{low}}(N), \mu_{\text{up}}(N)]} P(N; \mu)$
# >   is a piecewise-smooth sawtooth function of $\mu$ whose *minimum* equals
# >   $1 - \alpha$ (never under-covering, at the cost of covering $> 85\ \%$
# >   at small $\mu$ values).
# > * **Weighted-least-squares bias on low-count histograms:** Assigning error
# >   bars $\sigma_i = \sqrt{N_i}$ in a $\chi^2$ histogram fit crashes on empty
# >   bins $(N_i = 0)$ and systematically underestimates peak areas because
# >   downward Poisson fluctuations receive artificially large weights
# >   $w_i = 1 / N_i$; always fit low-count histograms by Poisson maximum
# >   likelihood (Chapter 15).

# %%
def poisson_interval_scratch(n, cl: float = 0.6827):
    """Exact Garwood central Poisson confidence interval matching ep.poisson_interval."""
    is_scalar = np.ndim(n) == 0
    n_arr = np.asarray(n, dtype=float)
    alpha = 1.0 - float(cl)
    lower = np.zeros_like(n_arr, dtype=float)
    pos = n_arr > 0.0
    if np.any(pos):
        lower[pos] = 0.5 * stats.chi2.ppf(0.5 * alpha, 2.0 * n_arr[pos])
    upper = np.asarray(0.5 * stats.chi2.ppf(1.0 - 0.5 * alpha, 2.0 * (n_arr + 1.0)), dtype=float)
    if is_scalar:
        return float(lower), float(upper)
    return lower, upper


for N_obs in (0, 1, 3, 10, 100):
    lo_s, hi_s = poisson_interval_scratch(N_obs)
    lo_p, hi_p = ep.poisson_interval(N_obs)
    assert np.allclose([lo_s, hi_s], [lo_p, hi_p], rtol=1e-14, atol=1e-15)
    print(
        f"N = {N_obs:3d}:  N +/- sqrt(N) [{N_obs - np.sqrt(N_obs):6.2f}, {N_obs + np.sqrt(N_obs):6.2f}]"
        f"   exact Garwood 68.3 % [{lo_p:6.2f}, {hi_p:6.2f}]"
    )

# Verify exact tail probabilities at N = 3 and N = 0
lo3, hi3 = ep.poisson_interval(3, cl=0.6827)
assert abs((1.0 - stats.poisson.cdf(2, lo3)) - 0.5 * (1.0 - 0.6827)) < 1e-12
assert abs(stats.poisson.cdf(3, hi3) - 0.5 * (1.0 - 0.6827)) < 1e-12
print(f"N = 0 one-sided 90 % upper limit: {-np.log(0.10):.3f}")

mu_grid = np.linspace(0.2, 30.0, 300)
kk = np.arange(0, 120)
lo_k, hi_k = ep.poisson_interval(kk)
cov_sqrt = np.array([stats.poisson.pmf(kk, m)[np.abs(kk - m) <= np.sqrt(kk)].sum() for m in mu_grid])
cov_exact = np.array([stats.poisson.pmf(kk, m)[(lo_k <= m) & (m <= hi_k)].sum() for m in mu_grid])

assert float(cov_exact.min()) >= 0.6827 - 1e-9
assert float(cov_sqrt[mu_grid < 3.0].min()) < 0.50

print(
    f"coverage of N +/- sqrt(N): [{cov_sqrt[mu_grid < 3].min():.2f}, {cov_sqrt[mu_grid < 3].max():.2f}] for mu < 3; "
    f"[{cov_sqrt[mu_grid > 20].min():.2f}, {cov_sqrt[mu_grid > 20].max():.2f}] for mu > 20"
)
print(f"minimum coverage of Garwood interval across all mu: {cov_exact.min():.4f}")

# %% [markdown]
# ### 6.4 Detector dead time and sub-Poissonian statistics
#
# After registering an event, real radiation and photon counters remain
# insensitive for a recovery interval — the **dead time** $\tau$. In a
# **non-paralysable** counter, arrivals during a dead interval are ignored
# without extending $\tau$. At true arrival rate $n_{\text{rate}}$ and recorded
# rate $m$, the detector is insensitive for a fraction $m\tau$ of unit time, so
# $m = n_{\text{rate}}(1 - m\tau)$, inverted as (Knoll, ch. 3):
#
# $$ n_{\text{rate}} = \frac{m}{1 - m\tau} . $$
#
# Propagating the counting uncertainty $u_m = \sqrt{M} / t$ (for $M = m t$
# recorded counts) alongside the systematic dead-time calibration uncertainty
# $u_\tau$ via Chapter 3 gives sensitivity coefficients
# $\partial n_{\text{rate}} / \partial m = (1 - m\tau)^{-2}$ and
# $\partial n_{\text{rate}} / \partial \tau = m^2 (1 - m\tau)^{-2}$. Moreover,
# dead time suppresses short inter-arrival intervals, compressing the asymptotic
# variance-to-mean ratio (Fano factor) of recorded counts to
# $\operatorname{var}(M) / \langle M \rangle \to (1 - m\tau)^2 < 1$.

# %%
def nonpar_rate(m_val: float, tau_val: float) -> float:
    """True event rate corrected for non-paralysable dead time tau_val."""
    return m_val / (1.0 - m_val * tau_val)


tau_dead, u_tau = 2.0e-6, 0.2e-6  # 2.0 +/- 0.2 microseconds
t_count = 10.0
for n_true in (1.0e3, 3.0e4, 1.5e5):
    m_exp = n_true / (1.0 + n_true * tau_dead)
    M_rec = int(rng.poisson(m_exp * t_count))
    m_obs = M_rec / t_count
    # Note: counting variance of M_rec itself is compressed by (1 - m*tau)^2,
    # though even with naive sqrt(M_rec)/t_count, u_tau dominates completely at high rate:
    u_m_eff = (1.0 - m_obs * tau_dead) * np.sqrt(M_rec) / t_count
    n_hat, u_tot = ep.propagate(nonpar_rate, [m_obs, tau_dead], [u_m_eff, u_tau])
    _, u_cnt = ep.propagate(nonpar_rate, [m_obs, tau_dead], [u_m_eff, 0.0])
    u_sys = float(np.sqrt(max(0.0, u_tot**2 - u_cnt**2)))
    print(
        f"true {n_true:8.0f}/s: recorded {m_obs:9.0f}/s (loss {1.0 - m_exp / n_true:5.1%}), "
        f"corrected {ep.format_result(n_hat, u_tot)} /s  [counting {u_cnt:.0f}, dead-time {u_sys:.0f}]"
    )
assert u_sys > 10.0 * u_cnt  # at 1.5e5 /s, systematic dead-time uncertainty dominates counting noise

# Renewal-process verification of sub-Poissonian Fano factor (1 - m*tau)^2
n_ren, t_win = 1.5e5, 1.0e-3
arrivals = np.cumsum(rng.exponential(1.0 / n_ren, 1_500_000))
# Vectorised / fast C-loop-equivalent renewal thinning
kept_list = [float(arrivals[0])]
last_t = float(arrivals[0])
for t_ev in arrivals[1:]:
    t_f = float(t_ev)
    if t_f - last_t >= tau_dead:
        kept_list.append(t_f)
        last_t = t_f
kept = np.asarray(kept_list)
edges = np.arange(0.0, kept[-1], t_win)
counts_dead = np.histogram(kept, edges)[0]
counts_true = np.histogram(arrivals, edges)[0]

fano_true = float(counts_true.var(ddof=1) / counts_true.mean())
fano_dead = float(counts_dead.var(ddof=1) / counts_dead.mean())
fano_theory = float((1.0 - (counts_dead.mean() / t_win) * tau_dead) ** 2)
print(
    f"variance/mean in 1 ms windows: unthinned {fano_true:.3f} (exact 1.000), "
    f"dead-time thinned {fano_dead:.3f} (asymptotic (1 - m*tau)^2 = {fano_theory:.3f})"
)
assert abs(fano_true - 1.0) < 0.05
assert abs(fano_dead - fano_theory) < 0.03

# %%
fig, axes = ep.figure(2, 2, height=6.8)

# (a) Steady vs fluctuating count series against Poisson +/- sqrt(mu) band
ax = axes[0, 0]
idx_win = np.arange(1, steady.size + 1)
ax.fill_between(
    [0, 41],
    50.0 - np.sqrt(50.0),
    50.0 + np.sqrt(50.0),
    color=ep.COLORS["ice"],
    label=r"$\mu \pm \sqrt{\mu}$",
)
ax.plot(idx_win, steady, "o", color=ep.COLORS["cobalt"], ms=4.0, label="steady source")
ax.plot(idx_win, drifting, "s", color=ep.COLORS["crimson"], ms=4.0, label="fluctuating source")
ax.set_xlim(0, 41)
ax.set_ylim(12.0, 112.0)
ax.set_xlabel("interval index (-)")
ax.set_ylabel("counts per interval (-)")
ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0.12, 0.99), columnspacing=0.8)
ep.panel_label(ax, "(a)")

# (b) Frequentist coverage of N +/- sqrt(N) vs exact Garwood interval
ax = axes[0, 1]
ax.plot(mu_grid, cov_sqrt, color=ep.COLORS["crimson"], lw=1.2, label=r"$N \pm \sqrt{N}$")
ax.plot(mu_grid, cov_exact, color=ep.COLORS["cobalt"], lw=1.3, label="exact (Garwood)")
ax.axhline(0.6827, color="#222222", ls=":", lw=1.0, label="nominal 68.3 %")
ax.set_xlabel(r"true mean count $\mu$ (-)")
ax.set_ylabel("coverage probability (-)")
ax.set_xlim(0.0, 30.0)
ax.set_ylim(0.30, 1.04)
ax.legend(loc="lower right")
ep.panel_label(ax, "(b)", x=0.96, y=0.95, ha="right")

# (c) Net-rate uncertainty vs time fraction spent on gross measurement
ax = axes[1, 0]
ax.plot(f_grid, 1e3 * u_net, color=ep.COLORS["cobalt"], lw=1.6, label=r"$u_{R_s}(t_g / T)$")
ax.axvline(f_opt, color=ep.COLORS["crimson"], ls="--", lw=1.2, label=r"optimal $t_g / T$")
ax.annotate(
    r"$t_g / t_b = \sqrt{R_g / R_b}$",
    xy=(f_opt, 1e3 * u_opt),
    xytext=(f_opt + 0.08, 1e3 * u_opt * 1.75),
    fontsize=8.5,
    color=ep.COLORS["crimson"],
    arrowprops={"arrowstyle": "->", "lw": 0.85, "color": ep.COLORS["crimson"]},
)
ax.set_xlabel(r"gross-count time fraction $t_g / T$ (-)")
ax.set_ylabel(r"net-rate uncertainty $u_{R_s}$ ($10^{-3}$ s$^{-1}$)")
ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0, 3.1 * 1e3 * u_opt)
ax.legend(loc="upper right")
ep.panel_label(ax, "(c)")

# (d) Fraction of events lost to non-paralysable dead time
ax = axes[1, 1]
rr = np.logspace(2.0, 5.5, 200)
mm_nom = rr / (1.0 + rr * tau_dead)
ax.semilogx(rr, 100.0 * (1.0 - mm_nom / rr), color=ep.COLORS["cobalt"], lw=1.6, label=r"$\tau = 2.0\ \mu\mathrm{s}$")
for idx_t, tau_bnd in enumerate((1.8e-6, 2.2e-6)):
    mm_b = rr / (1.0 + rr * tau_bnd)
    ax.semilogx(
        rr,
        100.0 * (1.0 - mm_b / rr),
        ":",
        color=ep.COLORS["crimson"],
        lw=1.2,
        label=r"$\tau \pm 0.2\ \mu\mathrm{s}$" if idx_t == 0 else None,
    )
ax.set_xlabel(r"true event rate $n$ (s$^{-1}$)")
ax.set_ylabel("events lost to dead time (%)")
ax.set_ylim(0.0, 45.0)
ax.legend(loc="upper left", bbox_to_anchor=(0.01, 0.88))
ep.panel_label(ax, "(d)")
plt.show()

# %% [markdown]
# ### How to Read Figure 6.1
#
# * **Panel `(a)` (synthetic dispersion diagnostic):** Counts across $40$ equal
#   windows from a stationary Poisson source (with $\mu = 50$, cobalt circles) stay
#   centred inside the $\mu \pm \sqrt{\mu}$ one-sigma band (shaded ice), whereas
#   a source with $15\ \%$ rate jitter (crimson squares) scatters far outside.
# * **Panel `(b)` (exact discrete coverage audit):** True frequentist coverage
#   probability versus $\mu$. The Gaussian rule $N \pm \sqrt{N}$ (crimson)
#   drops below $40\ \%$ at small $\mu$ and oscillates around $0.683$ at large
#   $\mu$; the Garwood interval (cobalt) stays at or above $0.6827$ everywhere.
# * **Panel `(c)` (analytical experimental-design curve):** Standard
#   uncertainty of net source rate $R_s$ versus gross time share $t_g / T$ for
#   $R_s = 2\ \text{s}^{-1}$, $R_b = 8\ \text{s}^{-1}$ and $T = 3600\ \text{s}$,
#   attaining its broad minimum at $t_g / T = 1 / (1 + \sqrt{8 / 10}) = 0.528$
#   (dashed crimson).
# * **Panel `(d)` (analytical non-paralysable dead-time loss):** Percentage of
#   true arrivals missed, $100\,n\tau / (1 + n\tau)$, for
#   $\tau = 2.0 \pm 0.2\ \mu\text{s}$, illustrating how uncertainty in $\tau$
#   dominates rate corrections above $n \sim 3 \times 10^4\ \text{s}^{-1}$.
#
# ## Summary and Self-Check Questions
#
# * **Poisson square-root rule:** Stationary independent arrivals satisfy
#   $u_N = \sqrt{N}$ and $u_R = \sqrt{N} / t$; verify Poisson behaviour across
#   equal sub-intervals with Fisher's dispersion statistic $D \sim \chi^2_{n-1}$.
# * **Background subtraction:** Uncertainties of gross and background rates add
#   in quadrature, $u_{R_s} = \sqrt{G / t_g^2 + B / t_b^2}$, minimised at fixed
#   $T = t_g + t_b$ when $t_g / t_b = \sqrt{R_g / R_b}$.
# * **Small-count intervals:** Replace $N \pm \sqrt{N}$ for $N \lesssim 20$ by
#   exact Garwood intervals (`ep.poisson_interval`); an observation $N = 0$
#   constrains $\mu < 2.30$ at $90\ \%$ one-sided confidence.
# * **Dead-time correction:** Non-paralysable recovery time $\tau$ yields
#   $n = m / (1 - m\tau)$, amplifies systematic uncertainty in $\tau$ at high
#   rates, and compresses count variance by $(1 - m\tau)^2$.
#
# > **Self-Check Question 1:** You count $N = 400$ photons in $10\ \text{s}$ and
# > want to reduce the relative uncertainty of the photon flux from $5\ \%$ to
# > $1\ \%$. How many total counts and how much counting time are needed?
# >
# > *Answer:* Because $u_R / R = 1 / \sqrt{N}$, achieving $1\ \%$ relative
# > uncertainty requires $N = (0.01)^{-2} = 10\,000$ counts — twenty-five times
# > more counts, taking $25 \times 10\ \text{s} = 250\ \text{s}$.
#
# > **Self-Check Question 2:** Why does a counting experiment with $N = 0$
# > observed events in $1\ \text{hour}$ *not* imply $R = 0 \pm 0\ \text{h}^{-1}$?
# >
# > *Answer:* The approximation $u_N \approx \sqrt{N}$ replaces the unknown
# > parameter $\mu$ by $N$, which fails at the boundary $N = 0$: any true mean
# > $\mu \in (0, 2.30]$ has at least a $10\ \%$ probability $(e^{-\mu} \ge 0.10)$
# > of yielding zero counts. Garwood's exact central $68.3\ \%$ interval gives
# > $\mu \in [0, 1.84]$.
#
# > **Self-Check Question 3:** You run Fisher's dispersion test on $50$
# > consecutive $1\ \text{ms}$ bins from a fast photomultiplier and find
# > $s^2 / \bar{N} = 0.58$ $(p_{\text{lower}} < 10^{-3})$. What physical
# > mechanism produces $s^2 < \bar{N}$?
# >
# > *Answer:* Detector or discriminator dead time: because each registered pulse
# > vetoes arrivals for a duration $\tau$, pulses cannot cluster closely,
# > compressing the variance-to-mean ratio to $(1 - m\tau)^2 \approx 0.58$
# > (corresponding to $m\tau \approx 0.24$, or $24\ \%$ dead-time loss).
#
# ## References
#
# * G. F. Knoll, *Radiation Detection and Measurement*, 4th ed. (Wiley, 2010),
#   ch. 3.
# * F. Garwood, "Fiducial limits for the Poisson distribution", *Biometrika*
#   **28**, 437 (1936).
# * G. J. Feldman and R. D. Cousins, "Unified approach to the classical
#   statistical analysis of small signals", *Phys. Rev. D* **57**, 3873 (1998).
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/06_solutions.ipynb)
#
# 1. A Geiger–Müller counter records $G = 412$ counts in $t_g = 5\ \text{min}$
#    with a sample present and $B = 125$ counts in $t_b = 5\ \text{min}$ with
#    the sample removed. Report the net source rate and its standard
#    uncertainty in $\text{min}^{-1}$ and $\text{s}^{-1}$, and determine how an
#    additional $10\ \text{min}$ of counting time should be split between
#    gross and background runs to minimise the final combined uncertainty.
# 2. Prove analytically by constrained minimisation of
#    $u_{R_s}^2 = R_g / t_g + R_b / t_b$ at fixed $T = t_g + t_b$ that the
#    variance-minimising allocation satisfies $t_g / t_b = \sqrt{R_g / R_b}$
#    and attains minimum standard uncertainty
#    $u_{R_s,\min} = (\sqrt{R_g} + \sqrt{R_b}) / \sqrt{T}$.
# 3. How many counts are required for a $1.0\ \%$ relative-uncertainty
#    determination of a pure Poisson rate (zero background)? How long does that
#    measurement take at a true rate of $3.0\ \text{s}^{-1}$, and how does the
#    required duration change if an independently known background of
#    $1.0\ \text{s}^{-1}$ is also present during the run?
# 4. Evaluate the exact frequentist coverage probability of the shifted
#    interval $N \pm \sqrt{N + 1}$ across $\mu \in [0.2, 30]$, compare it
#    quantitatively and graphically against $N \pm \sqrt{N}$ and the exact
#    Garwood interval (`ep.poisson_interval`), and assess when it is a useful
#    quick approximation.
# 5. For a **paralysable** counter (where every arrival, recorded or not, restarts
#    the dead-time window $\tau$ anew), the recorded rate obeys
#    $m = n\,e^{-n\tau}$. Find the true rate $n^{\ast}$ and maximum achievable
#    recorded rate $m_{\max}$, explain why any observed $m < m_{\max}$ admits
#    two distinct physical roots $n_{\text{low}} < n^{\ast} < n_{\text{high}}$,
#    and write a root-finding solver for both branches.

# %% [markdown]
# ***
#
# **Previous:** [5. Probability distributions and the central limit theorem](05_probability_distributions.ipynb) &nbsp;·&nbsp; **Next:** [7. Estimators and maximum likelihood](07_estimators_and_maximum_likelihood.ipynb)
