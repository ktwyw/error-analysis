# %% [markdown]
# # 9. Outliers and the rejection of data
#
# **Track:** core &nbsp;·&nbsp; **Prerequisites:** Chapters 4 and 5
#
# **Reading:** Taylor, ch. 6 · Fornasini, ch. 9.3 · Huber and Ronchetti,
# *Robust Statistics*, ch. 1
#
# Sooner or later every experimenter encounters an observation that stands far
# apart from the rest of a series without an obvious recorded malfunction. Is
# it a transcription or apparatus blunder that ought to be removed, a rare
# tail event from a heavy-tailed noise process, or genuine physical behaviour?
# Statistics alone cannot supply the physical cause, yet it quantifies how
# improbable the reading is under a Gaussian baseline, reveals the bias and
# undercoverage caused by ad-hoc pruning, and provides influence-bounded
# estimators that resist gross errors without deleting observations.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
# * **Conceptual:** Formulate Chauvenet's rejection criterion and Bonferroni
#   outlier thresholds, explain why sequential data pruning biases sample
#   variances downwards, and contrast hard rejection with bounded-influence
#   robust estimation.
# * **Algorithmic:** Implement the Gaussian-consistent median absolute
#   deviation (MAD), iteratively reweighted least squares (IRLS) for Huber's
#   M-estimator, and Efron's nonparametric bootstrap standard error from
#   scratch in NumPy before calling `ep.mad`, `ep.huber_location`, and
#   `ep.bootstrap`.
# * **Verification:** Quantify false-rejection rates and confidence-interval
#   undercoverage on clean Gaussian ensembles, and benchmark location-estimator
#   root-mean-square error across gross-error contamination fractions
#   $\varepsilon \in [0, 0.20]$.
#
# ## Physical Principles and Statistical Foundations
#
# Repeated physical measurements with occasional gross blunders are naturally
# represented by Tukey's contaminated Gaussian mixture with fraction $\varepsilon$:
#
# $$ p(x) = (1 - \varepsilon)\,\mathcal{N}(\mu, \sigma^2) + \varepsilon\,\mathcal{N}(\mu, \sigma_{\mathrm{bad}}^2),
#    \qquad \sigma_{\mathrm{bad}} \gg \sigma , $$
#
# where $1 - \varepsilon$ of readings reflect normal instrument repeatability
# $\sigma$ and a small fraction $\varepsilon$ suffer gross disturbances of
# scale $\sigma_{\mathrm{bad}}$.
#
# **Chauvenet's criterion** flags the most discrepant reading $x_{\mathrm{sus}}$
# via its studentised deviation $t = |x_{\mathrm{sus}} - \bar{x}| / s$ and
# rejects it whenever the expected number of readings at least that extreme in
# $N$ Gaussian draws falls below one half:
#
# $$ n = 2N\bigl[1 - \Phi(t)\bigr] < \frac{1}{2}
#    \iff t > t_{\mathrm{C}}(N) = \Phi^{-1}\!\left(1 - \frac{1}{4N}\right) . $$
#
# **Huber's M-estimator** replaces the unbounded quadratic loss $\frac{1}{2}r^2$
# of the sample mean with a hybrid quadratic–linear loss $\rho_c(r)$ applied to
# residuals $r_i = (x_i - \hat{\mu}) / \hat{\sigma}_{\mathrm{MAD}}$ scaled by
# the consistent median absolute deviation
#
# $$ \hat{\sigma}_{\mathrm{MAD}} = \frac{\operatorname{median}_i \lvert x_i - \operatorname{median}(x) \rvert}{\Phi^{-1}(3/4)}
#    \approx 1.4826\,\operatorname{MAD}(x) . $$
#
# Differentiating $\sum_i \rho_c(r_i)$ yields the weighted stationarity
# condition $\sum_i w(r_i)(x_i - \hat{\mu}) = 0$ with bounded influence weights
# $w(r) = \min(1, c / |r|)$. At $c = 1.345$, Huber's estimator retains $95\,\%$
# asymptotic variance efficiency on pure Gaussian data while bounding the pull
# of arbitrarily distant outliers.
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $x_i,\ N$ | Individual measurement reading and sample size | $[x],\ -$ |
# | $\varepsilon$ | Gross-error blunder contamination probability | $-$ |
# | $t_{\mathrm{C}}(N)$ | Chauvenet normal-tail rejection threshold $\Phi^{-1}(1 - 1/(4N))$ | $-$ |
# | $\hat{\sigma}_{\mathrm{MAD}}$ | Gaussian-consistent MAD scale estimator $1.4826\,\mathrm{MAD}$ | $[x]$ |
# | $c$ | Huber tuning threshold separating quadratic and linear loss | $-$ |
# | $w_i$ | Huber IRLS observation weight $\min(1, c / \lvert r_i \rvert)$ | $-$ |

# %%
from scipy import stats

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(109)

# %% [markdown]
# ## 9.1 Chauvenet's criterion
#
# From $N$ readings compute $\bar{x}$ and $s$. For the suspect reading
# $x_{\mathrm{sus}}$ compute $t = |x_{\mathrm{sus}} - \bar{x}| / s$ and the
# two-sided Gaussian tail probability $P(|z| > t) = 2[1 - \Phi(t)]$. The
# expected number of readings at least that distant among $N$ observations is
# $n = N\,P(|z| > t)$, and Chauvenet's criterion rejects $x_{\mathrm{sus}}$
# whenever $n < 1/2$ (Taylor, ch. 6). Because larger datasets naturally sample
# further into the Gaussian tails, $t_{\mathrm{C}}(N)$ increases logarithmically
# with $N$.

# %%
def chauvenet_threshold(n_obs):
    """Two-sided Gaussian threshold t_C(N) where N * 2 * P(Z > t_C) = 1/2."""
    return stats.norm.isf(0.25 / np.asarray(n_obs, dtype=float))


for N_val in (5, 10, 20, 50, 100, 1000):
    print(f"N = {N_val:5d}: reject beyond {float(chauvenet_threshold(N_val)):.2f} standard deviations")

# Taylor's ten length measurements (mm)
x10 = np.array([46, 48, 44, 38, 45, 47, 58, 44, 45, 43], dtype=float)
m10, s10 = float(x10.mean()), float(x10.std(ddof=1))
t10 = abs(58.0 - m10) / s10
n_exp10 = float(x10.size * 2.0 * stats.norm.sf(t10))
assert t10 > float(chauvenet_threshold(x10.size)) and n_exp10 < 0.5
print(
    f"\nten lengths (mm): mean = {m10:.1f} mm, s = {s10:.2f} mm; reading 58 mm lies {t10:.2f} s "
    f"from mean, n = {n_exp10:.2f} -> {'reject' if n_exp10 < 0.5 else 'keep'}"
)

# %% [markdown]
# Taylor notes that Chauvenet's rule is a heuristic compromise. Two structural
# defects warrant direct numerical testing. First, setting the cutoff at half an
# expected tail reading per sample guarantees that clean Gaussian datasets will
# lose legitimate readings at a substantial rate. Second, $\bar{x}$ and $s$ are
# evaluated *including* the suspect value, which masks multiple outliers when
# blunders are present yet truncates the tails of $s$ when data are clean.
#
# ## 9.2 Chauvenet's criterion on clean data
#
# Below we apply Chauvenet's criterion to $2\times 10^4$ clean Gaussian samples
# of size $N \in \{5, 10, 20, 50\}$: first in a single pass (testing only the
# single most deviant reading, as Taylor prescribes), and second iteratively
# until no further readings fall outside the recomputed threshold (a frequent
# misapplication in student laboratories).

# %%
def chauvenet_once(x_arr):
    """Single-pass Chauvenet filter testing only the furthest reading from the mean."""
    m_val, s_val = float(x_arr.mean()), float(x_arr.std(ddof=1))
    idx = int(np.argmax(np.abs(x_arr - m_val)))
    if x_arr.size * 2.0 * stats.norm.sf(abs(x_arr[idx] - m_val) / s_val) < 0.5:
        return np.delete(x_arr, idx)
    return x_arr


def chauvenet_repeated(x_arr):
    """Iterative Chauvenet pruning (illustrating sequential variance shrinkage)."""
    cur = x_arr
    while True:
        nxt = chauvenet_once(cur)
        if nxt.size == cur.size or nxt.size < 3:
            return nxt
        cur = nxt


n_sets = 20_000
rows = []
for N_clean in (5, 10, 20, 50):
    X_clean = rng.normal(0.0, 1.0, (n_sets, N_clean))
    once = [chauvenet_once(row) for row in X_clean]
    rep = [chauvenet_repeated(row) for row in X_clean]
    frac_once = float(np.mean([y_kept.size < N_clean for y_kept in once]))
    lost_rep = float(np.mean([N_clean - y_kept.size for y_kept in rep]))
    cov_all = float(np.mean(np.abs(X_clean.mean(axis=1)) < X_clean.std(axis=1, ddof=1) / np.sqrt(N_clean)))
    cov_once = float(np.mean([abs(y_kept.mean()) < y_kept.std(ddof=1) / np.sqrt(y_kept.size) for y_kept in once]))
    cov_rep = float(np.mean([abs(y_kept.mean()) < y_kept.std(ddof=1) / np.sqrt(y_kept.size) for y_kept in rep]))
    rows.append((N_clean, frac_once, lost_rep, cov_all, cov_once, cov_rep))

print("  N   sets losing a good reading (once)   good readings lost (repeated)   coverage: all   once   repeated")
for N_c, f1, lr, ca, c1, cr in rows:
    assert cr <= c1 < ca  # at N=4 max |x_i - xbar|/s = 1.50 < t_C(4) = 1.534, so cr == c1 at N=5 and cr < c1 for N>=10
    if N_c >= 10:
        assert cr < c1
    print(
        f"{N_c:3d}               {f1:.3f}                          {lr:.2f}                   "
        f"{ca:.3f}   {c1:.3f}   {cr:.3f}"
    )

# %% [markdown]
# Even a single pass discards a valid Gaussian observation in roughly $25\,\%$ to $35\,\%$
# of clean datasets (when $N \ge 10$ readings). Iterative pruning compounds the damage:
# each deleted tail point shrinks $s$, causing the next outermost reading to
# look discrepant in turn. Because the widest readings are selectively excised,
# the surviving sample standard deviation underestimates $\sigma$, and the
# nominal $1\sigma$ interval $\bar{x} \pm s/\sqrt{N}$ covers the true value
# noticeably less often than an unpruned sample.
#
# ## Inside the Algorithm
#
# Before calling `ep.mad`, `ep.huber_location`, and `ep.bootstrap`, we build all
# three building blocks transparently in NumPy:
#
# 1. **Gaussian-consistent MAD scale:** compute the sample median $m_0 = \operatorname{median}(\boldsymbol{x})$,
#    then $\hat{\sigma}_{\mathrm{MAD}} = \operatorname{median}(|\boldsymbol{x} - m_0|) / \Phi^{-1}(3/4)$,
#    where $1 / \Phi^{-1}(3/4) = 1.4826022185\dots$ makes $\hat{\sigma}_{\mathrm{MAD}}$
#    asymptotically unbiased for $\sigma$ on normal data.
# 2. **Huber IRLS loop:** hold $s = \hat{\sigma}_{\mathrm{MAD}}$ fixed, initialise
#    $\mu^{(0)} = m_0$, and iterate
#    $$ r_i^{(k)} = \frac{x_i - \mu^{(k)}}{s}, \qquad
#       w_i^{(k)} = \min\!\left(1,\; \frac{c}{\lvert r_i^{(k)} \rvert}\right), \qquad
#       \mu^{(k+1)} = \frac{\sum_i w_i^{(k)} x_i}{\sum_i w_i^{(k)}} $$
#    until $|\mu^{(k+1)} - \mu^{(k)}| < \mathrm{tol}\cdot s$.
# 3. **Nonparametric bootstrap standard error:** draw $B$ resamples of size $N$
#    with replacement from $\boldsymbol{x}$ itself, evaluate the estimator on
#    each resample, and take the sample standard deviation across the $B$
#    bootstrap replicates.
#
# > **Numerical Watch-Outs:**
# > * **Freeze the robust scale $s$ outside the IRLS loop:** Updating $s$ from
# >   weighted squared residuals inside the loop removes the $50\,\%$ breakdown
# >   point of the MAD and allows clusters of points to collapse $s \to 0$.
# > * **Guard against zero MAD on quantised digital instruments:** If more than
# >   half of the readings share the exact same least-count digit, $\mathrm{MAD} = 0$;
# >   return `np.median(x)` immediately instead of dividing by $s = 0$.
# > * **Avoid `0 / 0` when an observation equals $\mu^{(k)}$:** Floor $|r_i|$ at
# >   `1e-300` inside $c / |r_i|$ so exact zero residuals cleanly receive weight
# >   $\min(1, \infty) = 1$.

# %%
def mad_scratch(x_arr):
    """Gaussian-consistent median absolute deviation from scratch."""
    arr = np.asarray(x_arr, dtype=float)
    med = float(np.median(arr))
    factor = float(1.0 / stats.norm.ppf(0.75))  # 1.482602218505602
    return float(np.median(np.abs(arr - med)) * factor)


def huber_irls_scratch(x_arr, c=1.345, tol=1e-10, max_iter=200):
    """Huber M-estimator of location via IRLS with fixed MAD scale."""
    arr = np.asarray(x_arr, dtype=float)
    s_mad = mad_scratch(arr)
    if s_mad == 0.0:
        return float(np.median(arr))
    mu_val = float(np.median(arr))
    for _ in range(max_iter):
        r_std = (arr - mu_val) / s_mad
        w_obs = np.minimum(1.0, c / np.maximum(np.abs(r_std), 1e-300))
        mu_next = float(np.sum(w_obs * arr) / np.sum(w_obs))
        if abs(mu_next - mu_val) < tol * s_mad:
            return mu_next
        mu_val = mu_next
    return mu_val


def bootstrap_se_scratch(x_arr, stat_fn, n_boot=2000, seed=1090):
    """Nonparametric bootstrap estimate and standard error from scratch."""
    arr = np.asarray(x_arr, dtype=float)
    b_rng = np.random.default_rng(seed)
    idx = b_rng.integers(0, arr.size, size=(n_boot, arr.size))
    reps = np.array([stat_fn(row) for row in arr[idx]], dtype=float)
    return float(stat_fn(arr)), float(reps.std(ddof=1))


# Verify 1-to-1 equivalence between our from-scratch implementations and errprop
assert np.isclose(mad_scratch(x10), ep.mad(x10), rtol=1e-12)
assert np.isclose(huber_irls_scratch(x10), ep.huber_location(x10), rtol=1e-10)
est_sc, se_sc = bootstrap_se_scratch(x10, huber_irls_scratch, n_boot=2000, seed=42)
est_ep, se_ep, _ = ep.bootstrap(x10, ep.huber_location, n_boot=2000, rng=42)
assert np.isclose(est_sc, float(est_ep), rtol=1e-10)
assert np.isclose(se_sc, float(se_ep), rtol=1e-10)
print(
    f"Taylor 10 lengths (mm): MAD = {mad_scratch(x10):.3f} mm, "
    f"Huber = {ep.format_result(est_sc, se_sc, 'mm')}"
)

# %% [markdown]
# ## 9.3 Data with real blunders
#
# We now simulate $5000$ datasets of $N = 20$ readings from the contaminated
# model $(1 - \varepsilon)\mathcal{N}(0, 1) + \varepsilon\mathcal{N}(0, 10^2)$
# across blunder fractions $\varepsilon \in \{0, 0.02, 0.05, 0.10, 0.20\}$ and
# compare five location estimators by their root-mean-square error:
#
# * the arithmetic **mean** of all readings;
# * the mean after **one pass of Chauvenet's criterion**;
# * the sample **median**;
# * the **$10\,\%$ trimmed mean** (discarding the two lowest and two highest of
#   $20$ sorted readings);
# * **Huber's M-estimator** (`ep.huber_location` with $c = 1.345$ cutoff).

# %%
def trimmed_mean(x_arr, frac=0.10):
    return float(stats.trim_mean(x_arr, frac))


estimators = {
    "mean": np.mean,
    "Chauvenet, then mean": lambda x_in: chauvenet_once(x_in).mean(),
    "median": np.median,
    "10 % trimmed mean": trimmed_mean,
    "Huber M-estimate": ep.huber_location,
}
eps_values = np.array([0.0, 0.02, 0.05, 0.10, 0.20])
N_sim, n_sets_b = 20, 5000
rmse = {k: [] for k in estimators}
for eps in eps_values:
    X_mix = rng.normal(0.0, 1.0, (n_sets_b, N_sim))
    bad_mask = rng.random((n_sets_b, N_sim)) < eps
    X_mix[bad_mask] = rng.normal(0.0, 10.0, int(bad_mask.sum()))
    for name, fn in estimators.items():
        est_vals = np.array([fn(row) for row in X_mix], dtype=float)
        rmse[name].append(float(np.sqrt(np.mean(est_vals**2))))

print("contamination:       " + "  ".join(f"{e:5.0%}" for e in eps_values))
for name in estimators:
    print(f"{name:21s}" + "  ".join(f"{v:5.3f}" for v in rmse[name]))
print(f"\nCramer-Rao bound on clean data: 1/sqrt(20) = {1.0 / np.sqrt(N_sim):.3f}")

# Verify clean optimality of mean and heavy-contamination superiority of Huber over mean & Chauvenet
assert rmse["mean"][0] <= rmse["Huber M-estimate"][0] < rmse["median"][0]
assert rmse["Huber M-estimate"][0] / rmse["mean"][0] < 1.05
assert rmse["Huber M-estimate"][-1] < 0.45 * rmse["mean"][-1]
assert rmse["Huber M-estimate"][-1] < 0.55 * rmse["Chauvenet, then mean"][-1]

# %% [markdown]
# Three quantitative lessons emerge from the simulation table:
#
# * **Clean Gaussian baseline $(\varepsilon = 0)$:** The sample mean achieves the
#   Cramér–Rao bound $1/\sqrt{20} = 0.224$. The median pays roughly a $23\,\%$
#   precision penalty $(\approx \sqrt{\pi/2} - 1)$, whereas Huber's M-estimator
#   and the $10\,\%$ trimmed mean lose less than $3\,\%$.
# * **Vulnerability of the mean and single-pass rejection:** Even $2\,\%$
#   blunders raise the RMSE of the mean by more than $70\,\%$. A single pass of
#   Chauvenet's criterion fails whenever two blunders occur in the same sample:
#   both blunders inflate $s$, masking each other, and at most one is removed.
# * **Uniform stability of Huber's M-estimator:** Across the entire range
#   $\varepsilon \in [0, 0.20]$, Huber's M-estimator remains close to the clean
#   bound without discarding a single data point.
#
# Pairing `ep.huber_location` with `ep.bootstrap` (Efron, 1979) furnishes a
# self-contained standard uncertainty even when multiple asymmetric blunders
# occur on the same side of the true value, as illustrated below for twenty
# voltage readings $(\mathrm{V})$ around $10.0\,\mathrm{V}$ containing two high
# blunders.

# %%
x_volt = rng.normal(10.0, 0.5, 20)
x_volt[[3, 11]] = [14.2, 12.9]  # two asymmetric positive blunders (V)
boot_summary = {}
for name, fn in (("mean", np.mean), ("median", np.median), ("Huber", ep.huber_location)):
    est_v, se_v, _ = ep.bootstrap(x_volt, fn, n_boot=4000, rng=rng)
    boot_summary[name] = (float(est_v), float(se_v))
    print(f"{name:7s}: {ep.format_result(est_v, se_v, 'V')}")
print(f"true voltage 10.00 V; clean-sample SEM = {0.5 / np.sqrt(20):.2f} V")
assert abs(boot_summary["Huber"][0] - 10.0) < abs(boot_summary["mean"][0] - 10.0)

# %%
fig, axes = ep.figure(2, 2, height=7.4)

# (a) Chauvenet vs Bonferroni family-wise 5% rejection thresholds
ax = axes[0, 0]
NN = np.arange(3, 201)
ax.plot(NN, chauvenet_threshold(NN), color=ep.COLORS["cobalt"], label="Chauvenet ($n < 1/2$)")
ax.plot(
    NN,
    stats.norm.isf(0.025 / NN),
    "--",
    color=ep.COLORS["crimson"],
    lw=1.3,
    label="Bonferroni (5 % per dataset)",
)
ax.set_xscale("log")
ax.set_xlabel("number of readings $N$ (-)")
ax.set_ylabel(r"rejection threshold (units of $\sigma$)")
ax.legend(loc="upper left")
ep.panel_label(ax, "(a)", x=0.88, y=0.14)

# (b) Coverage degradation on clean Gaussian data after Chauvenet pruning
ax = axes[0, 1]
Ns_cov = [r[0] for r in rows]
ax.plot(Ns_cov, [r[3] for r in rows], "o-", color="0.2", label="no rejection")
ax.plot(Ns_cov, [r[4] for r in rows], "s-", color=ep.COLORS["cobalt"], label="Chauvenet, once")
ax.plot(Ns_cov, [r[5] for r in rows], "^-", color=ep.COLORS["crimson"], label="Chauvenet, repeated")
ax.axhline(0.6827, color="0.3", ls=":", lw=1.0)
ax.set_xscale("log")
ax.set_xlabel("number of readings $N$ (-)")
ax.set_ylabel(r"coverage of $\bar{x} \pm s/\sqrt{N}$ (-)")
ax.set_xticks([5, 10, 20, 50])
ax.set_xticklabels(["5", "10", "20", "50"])
ax.minorticks_off()
ax.set_ylim(0.55, 0.72)
ax.legend(loc="lower right")
ep.panel_label(ax, "(b)", x=0.05)

# (c) Location-estimator RMSE vs blunder contamination fraction (zero legend overlap)
ax = axes[1, 0]
pal5 = ep.palette(5)
for ((name, vals), mk, col) in zip(rmse.items(), "osD^v", pal5):
    ax.plot(100.0 * eps_values, vals, marker=mk, color=col, label=name)
ax.axhline(1.0 / np.sqrt(N_sim), color="0.25", ls=":", lw=1.0)
ax.set_xlabel("blunder contamination fraction (%)")
ax.set_ylabel("root-mean-square error (-)")
ax.set_ylim(0.0, 1.48)
ax.legend(loc="upper left", ncol=2, fontsize=7.7, columnspacing=0.9, handletextpad=0.4)
ep.panel_label(ax, "(c)", x=0.88, y=0.14)

# (d) Twenty voltage readings with two positive blunders
ax = axes[1, 1]
ax.plot(np.arange(x_volt.size), x_volt, "o", color=ep.COLORS["cobalt"])
for val, col, lab in (
    (float(x_volt.mean()), ep.COLORS["crimson"], "mean"),
    (float(np.median(x_volt)), ep.COLORS["cerulean"], "median"),
    (float(ep.huber_location(x_volt)), ep.COLORS["indigo"], "Huber"),
):
    ax.axhline(val, color=col, lw=1.3, label=f"{lab}: {val:.2f} V")
ax.axhline(10.0, color="0.25", ls=":", lw=1.0, label="true: 10.00 V")
ax.set_xlabel("reading index (-)")
ax.set_ylabel("measured voltage (V)")
ax.set_ylim(8.8, 15.6)
ax.legend(loc="upper right", ncol=2, fontsize=7.8, columnspacing=0.9)
ep.panel_label(ax, "(d)", x=0.05, y=0.95)
plt.show()

# %% [markdown]
# ### How to Read the Figures
#
# * **Panel (a) — Analytical outlier cutoffs:** Curves compare Chauvenet's
#   threshold $\Phi^{-1}(1 - 1/(4N))$ against the Bonferroni 5 % family-wise
#   threshold $\Phi^{-1}(1 - 0.025/N)$, showing that Chauvenet sits roughly
#   $0.7\,\sigma$ lower and therefore rejects legitimate Gaussian extremes far
#   more frequently.
# * **Panel (b) — Tier 1 coverage audit on clean data:** Markers show empirical
#   coverage of $\bar{x} \pm s/\sqrt{N}$ across $2\times 10^4$ Gaussian samples;
#   even unpruned samples sit slightly below $0.6827$ at small $N$ due to
#   Student $t$ broadening, while single and repeated Chauvenet pruning erode
#   coverage further by truncating $s$.
# * **Panel (c) — Tier 1 contamination benchmark $(N = 20)$:** Curves track the
#   root-mean-square error of five estimators as $\mathcal{N}(0, 10^2)$
#   blunders replace clean $\mathcal{N}(0, 1)$ readings; the dotted baseline
#   marks the clean Cramér–Rao bound $1/\sqrt{20} = 0.224$.
# * **Panel (d) — Tier 2 asymmetric blunder recovery:** Circles show $20$
#   synthetic voltage measurements $(\sigma = 0.5\,\mathrm{V})$ with two
#   positive blunders at indices $3$ and $11$; horizontal lines compare the
#   pulled arithmetic mean against the median and Huber M-estimator.
#
# ## 9.4 A policy for suspect data
#
# 1. **Investigate physical causes first.** Inspect the laboratory notebook,
#    wiring, environmental logs, and calibration records. Any reading linked to
#    a verified physical fault (a power transient, a dropped mass, a mistyped
#    digit) is excluded on physical grounds regardless of its statistical score.
# 2. **Never reject silently.** Document every excluded observation, state the
#    criterion used, and report the estimate both with and without the suspect
#    point so readers can audit sensitivity.
# 3. **Prefer bounded-influence robust estimators to hard pruning** when
#    occasional unidentifiable blunders occur; Huber's M-estimator with MAD
#    scale retains all data and achieves near-Gaussian efficiency when clean.
# 4. **Pre-commit to analysis rules.** Scrutinising only readings that conflict
#    with a preferred theoretical value introduces confirmation bias.
# 5. **Respect anomalous physics.** Genuine discoveries — from argon's density
#    anomaly to unexpected spectral lines — first appear as stubborn outliers.
#
# When a formal single-outlier hypothesis test with a calibrated family-wise
# Type I rate $\alpha$ is specifically required, **Grubbs' test** (Grubbs, 1969),
# which accounts for the exact studentised distribution of
# $\max_i |x_i - \bar{x}| / s$, should replace Chauvenet's fixed $n < 1/2$ rule.
#
# ## Summary and Self-Check Questions
#
# * Chauvenet's criterion rejects an observation when fewer than $1/2$ such
#   deviations are expected in $N$ Gaussian draws $(t_{\mathrm{C}} = \Phi^{-1}(1 - 1/(4N)))$.
# * Applied to clean Gaussian data, Chauvenet's rule discards valid readings in
#   roughly a quarter to a third of datasets and biases $s$ downwards, causing
#   confidence intervals to undercover; iterative application worsens both
#   defects.
# * Bounded-influence estimators — the median, trimmed mean, and Huber's
#   M-estimator (`ep.huber_location` scaled by `ep.mad`) — resist multiple
#   blunders without data deletion, and `ep.bootstrap` supplies their standard
#   uncertainties.
# * Transparent reporting requires physical investigation, full disclosure of
#   any excluded values, and sensitivity comparison with all observations kept.
#
# > **Self-Check Question 1:** Why does a single pass of Chauvenet's criterion
# > perform poorly when two gross blunders occur in a sample of $N = 20$
# > readings?
# >
# > *Answer:* Two mechanisms compound: first, a single pass removes at most one
# > observation, leaving the second blunder inside the mean; second, both
# > blunders enter the initial sample standard deviation $s$, inflating the
# > denominator of $|x_i - \bar{x}|/s$ so that even the larger blunder can
# > remain below $t_{\mathrm{C}}(20)$ (*masking*).
#
# > **Self-Check Question 2:** Why does `ep.huber_location` compute scale via
# > `ep.mad` rather than using the sample standard deviation $s$?
# >
# > *Answer:* The sample standard deviation has a breakdown point of $0\,\%$: a
# > single arbitrarily large blunder makes $s \to \infty$, which shrinks all
# > standardized residuals $|x_i - \mu|/s$ below $c = 1.345$, sets every weight
# > $w_i = 1$, and collapses Huber's estimator back to the non-robust arithmetic
# > mean. The MAD has a $50\,\%$ breakdown point and stays anchored to the clean
# > bulk of the data.
#
# ## References
#
# * P. J. Huber and E. M. Ronchetti, *Robust Statistics*, 2nd ed. (Wiley,
#   2009).
# * B. Efron, "Bootstrap methods: another look at the jackknife", *Ann.
#   Statist.* **7**, 1 (1979).
# * B. Efron and R. J. Tibshirani, *An Introduction to the Bootstrap*
#   (Chapman & Hall, 1993).
# * F. E. Grubbs, "Procedures for detecting outlying observations in
#   samples", *Technometrics* **11**, 1 (1969).
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/09_solutions.ipynb)
#
# 1. **Sequential Chauvenet pruning on Taylor's lengths:** Apply Chauvenet's
#    criterion a second time to Taylor's ten length measurements (`x10`) after
#    removing $58\,\mathrm{mm}$. Determine which reading is tested next, its
#    new studentised deviation and expected count $n$, how much the estimated
#    standard error shrinks across passes, and why Taylor warns against
#    iterating the rule.
# 2. **Exact quantile identity for Chauvenet's threshold:** Prove algebraically
#    from $2N[1 - \Phi(t_{\mathrm{C}})] = 1/2$ that $t_{\mathrm{C}}(N)$ equals
#    the $1 - 1/(4N)$ quantile of the standard normal distribution, verify
#    agreement between `stats.norm.ppf(1 - 1 / (4 * N))` and
#    `stats.norm.isf(0.25 / N)` for $N \le 10^6$, and demonstrate at what huge
#    $N$ the `1 - 1/(4N)` subtraction loses floating-point precision compared
#    with `isf(0.25 / N)`.
# 3. **One-sided asymmetric blunders:** Repeat the $N = 20$ contamination
#    benchmark of Section 9.3 when blunders are systematically positive
#    (drawn from $\mathcal{N}(+5, 1)$ instead of $\mathcal{N}(0, 10^2)$ symmetric noise) across
#    $\varepsilon \in \{0, 0.02, 0.05, 0.10, 0.20\}$. Quantify both the **bias**
#    and the **RMSE** of all five estimators and explain why asymmetric
#    contamination biases even robust location estimators slightly.
# 4. **Asymptotic efficiency of the sample median:** Verify by Monte Carlo
#    simulation with $N = 101$ normal readings (over $10^5$ replicates) that the
#    variance efficiency $\operatorname{var}(\bar{x}) / \operatorname{var}(\operatorname{median}(x))$
#    approaches the theoretical limit $2/\pi \approx 0.6366$, and compare with
#    the exact finite-sample order-statistic integral.
# 5. **Tuning Huber's constant $c$ for $90\,\%$ Gaussian efficiency:** Using the
#    exact asymptotic efficiency of Huber's M-estimator on standard normal data,
#    $e(c) = [\mathbb{P}(|Z| \le c)]^2 / \mathbb{E}[\min(|Z|, c)^2]$, solve
#    numerically for $c_{90}$ giving $e(c_{90}) = 0.90$, verify its finite-sample
#    efficiency at $N = 100$ by simulation, and compare its RMSE against
#    $c = 1.345$ (at $95\,\%$ efficiency) at $\varepsilon = 10\,\%$ symmetric
#    blunder contamination.

# %% [markdown]
# ***
#
# **Previous:** [8. Hypothesis tests and goodness of fit](08_hypothesis_tests.ipynb) &nbsp;·&nbsp; **Next:** [10. Monte Carlo methods](10_monte_carlo_methods.ipynb)
