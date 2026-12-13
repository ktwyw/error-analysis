# %% [markdown]
# # Chapter 16 — Worked Solutions: Rules of thumb, tested
#
# [← Back to Chapter 16](../notebooks/part3_data_analysis/16_rules_of_thumb_tested.ipynb)
#
# Complete analytical derivations and self-verifying computational solutions for
# Exercises 1 through 5 of Chapter 16.

# %%
from scipy import stats

rng = np.random.default_rng(160)

# %% [markdown]
# ## Exercise 1 — Why true worst-case bounds can never be narrower than quadrature
#
# **Mathematical proof.** For any linearised excursion $\Delta_{\mathrm{WC}} = \sum_{i=1}^{k} |c_i|\,u_i$
# and quadrature combination $u_c = \sqrt{\sum_{i=1}^{k} c_i^2 u_i^2}$ with
# non-negative terms $|c_i| u_i \ge 0$, squaring both expressions yields
#
# $$ \Delta_{\mathrm{WC}}^2 - u_c^2 = 2\sum_{1 \le i < j \le k} |c_i||c_j|\,u_i u_j \ge 0 , $$
#
# with strict inequality whenever at least two inputs have nonzero $|c_i| u_i$.
# For the capacitance model $C(\kappa, D, d) = \kappa D^2 / d$ with relative
# uncertainties $(u_\kappa, u_D, u_d) = (0.10, 0.02, 0.05)$ around $(1, 1, 1)$,
# quadrature gives $u_c = \sqrt{0.10^2 + (2\times 0.02)^2 + 0.05^2} = \sqrt{0.0141} \approx 0.1187$,
# while true worst-case signs $(+1, +1, -1)$ give $+0.1939 / -0.1597$. An
# interval narrower than $0.1187$ arises only if one mistakenly pushes $d$ in
# the *same* direction $(+1, +1, +1)$ as $\kappa$ and $D$, partially cancelling
# numerator and denominator perturbations $(1.10\times 1.02^2 / 1.05 - 1 = +0.0899)$.

# %%
cap = lambda kappa, D, d: kappa * D**2 / d
x_nom = np.array([1.0, 1.0, 1.0])
u_rel = np.array([0.10, 0.02, 0.05])
_, u_quad = ep.propagate(cap, x_nom, u_rel)

signs_true = np.array([1.0, 1.0, -1.0])
up_true = float(cap(*(x_nom + signs_true * u_rel)) - 1.0)
dn_true = float(1.0 - cap(*(x_nom - signs_true * u_rel)))

signs_wrong = np.array([1.0, 1.0, 1.0])  # wrong sign on denominator gap d
up_wrong = float(cap(*(x_nom + signs_wrong * u_rel)) - 1.0)
dn_wrong = float(1.0 - cap(*(x_nom - signs_wrong * u_rel)))

print(f"Quadrature u_c               : +/- {u_quad:.4f}")
print(f"True worst-case (+, +, -)    : +{up_true:.4f} / -{dn_true:.4f}")
print(f"Wrong-sign excursion (+, +, +): +{up_wrong:.4f} / -{dn_wrong:.4f}  (artificially < u_c)")

assert up_true > u_quad and dn_true > u_quad
assert up_wrong < u_quad and dn_wrong < u_quad

# %% [markdown]
# ## Exercise 2 — Compatibility test of two laboratory $g$ measurements
#
# Given $g_1 = 9.807 \pm 0.004\text{ m s}^{-2}$ and $g_2 = 9.817 \pm 0.004\text{ m s}^{-2}$:
# - Their $\pm 1u$ intervals $[9.803, 9.811]$ and $[9.813, 9.821]\text{ m s}^{-2}$ do **not** overlap (gap $0.002\text{ m s}^{-2}$ units), whereas their $\pm 2u$ intervals $[9.799, 9.815]$ and $[9.809, 9.825]\text{ m s}^{-2}$ **do** overlap.
# - The difference $\Delta g = 0.010\text{ m s}^{-2}$ has standard uncertainty $u(\Delta g) = \sqrt{0.004^2 + 0.004^2} = 0.004\sqrt{2} \approx 0.005657\text{ m s}^{-2}$, giving $z = 0.010 / (0.004\sqrt{2}) \approx 1.768$ and two-sided Gaussian $p = 2[1 - \Phi(z)] \approx 0.0771$ (with $7.7\,\%$, not statistically discrepant at the $5\,\%$ level).

# %%
g1, u1 = 9.807, 0.004
g2, u2 = 9.817, 0.004
overlap_1u = (g1 + u1) >= (g2 - u2)
overlap_2u = (g1 + 2.0 * u1) >= (g2 - 2.0 * u2)
u_diff = float(np.hypot(u1, u2))
z_score = abs(g2 - g1) / u_diff
p_two_sided = float(2.0 * stats.norm.sf(z_score))

print(f"1-sigma bars overlap: {overlap_1u};  2-sigma bars overlap: {overlap_2u}")
print(f"Difference = {g2 - g1:.3f} +/- {u_diff:.4f} m/s^2  ->  z = {z_score:.3f}, two-sided p = {p_two_sided:.4f}")

assert not overlap_1u and overlap_2u
assert np.isclose(z_score, 10.0 / (4.0 * np.sqrt(2.0)))
assert 0.07 < p_two_sided < 0.085

# %% [markdown]
# ## Exercise 3 — Direct-operand ID guard versus full ancestor lineage tracking
#
# Guarding `self is other` catches `x * x` and `x - x`, yet fails immediately on
# `y = 2 * x; z = x + y` because `y` is a distinct Python object whose dependence
# on `x` was discarded when `2 * x` returned a fresh instance. True automatic
# uncertainty propagation stores a dictionary of first-order partial derivatives
# with respect to independent root inputs (`TrackedVar` below).

# %%
class GuardedNaive:
    """Raises ValueError only when identical object instances meet in one binary call."""

    def __init__(self, v, u):
        self.v, self.u = float(v), float(u)

    def _check(self, o):
        if self is o:
            raise ValueError("Same GuardedNaive instance used as both operands")
        return o if isinstance(o, GuardedNaive) else GuardedNaive(o, 0.0)

    def __add__(self, o):
        o = self._check(o)
        return GuardedNaive(self.v + o.v, float(np.hypot(self.u, o.u)))

    def __mul__(self, o):
        o = self._check(o)
        v = self.v * o.v
        return GuardedNaive(v, float(abs(v) * np.hypot(self.u / self.v, o.u / o.v if o.v else 0.0)))

    __rmul__ = __mul__


class TrackedVar:
    """First-order computational-graph variable tracking partials wrt independent roots."""

    _next_id = 0

    def __init__(self, v, u=0.0, grads=None):
        self.v = float(v)
        if grads is None:
            uid = TrackedVar._next_id
            TrackedVar._next_id += 1
            self.grads = {uid: (1.0, float(u))}
        else:
            self.grads = grads

    @property
    def u(self):
        return float(np.sqrt(sum((df * ux) ** 2 for df, ux in self.grads.values())))

    @staticmethod
    def _combine(a, b, da, db, new_v):
        keys = set(a.grads) | set(b.grads)
        merged = {}
        for k in keys:
            ga, ua = a.grads.get(k, (0.0, 0.0))
            gb, ub = b.grads.get(k, (0.0, 0.0))
            merged[k] = (da * ga + db * gb, max(ua, ub))
        return TrackedVar(new_v, grads=merged)

    def __add__(self, o):
        o = o if isinstance(o, TrackedVar) else TrackedVar(o, 0.0)
        return TrackedVar._combine(self, o, 1.0, 1.0, self.v + o.v)

    def __mul__(self, o):
        o = o if isinstance(o, TrackedVar) else TrackedVar(o, 0.0)
        return TrackedVar._combine(self, o, o.v, self.v, self.v * o.v)

    __rmul__ = __mul__


xg = GuardedNaive(3.0, 0.1)
caught_direct = False
try:
    _ = xg * xg
except ValueError:
    caught_direct = True
assert caught_direct

yg = 2.0 * xg
zg_wrong = xg + yg  # escapes direct-ID check, giving sqrt(0.1^2 + 0.2^2) = 0.2236 instead of 0.3

xt = TrackedVar(3.0, 0.1)
zt_right = xt + 2.0 * xt
print(f"GuardedNaive on x + (2*x): {zg_wrong.v:.2f} +/- {zg_wrong.u:.4f} (wrong)")
print(f"TrackedVar   on x + (2*x): {zt_right.v:.2f} +/- {zt_right.u:.4f} (exact 3 * 0.1 = 0.3000)")
assert np.isclose(zg_wrong.u, np.hypot(0.1, 0.2))
assert np.isclose(zt_right.u, 0.3)

# %% [markdown]
# ## Exercise 4 — Weighing 20 coins together versus weighing 1 coin
#
# Let $M_{20} = 115.0\text{ g}$ so single-coin nominal mass is $m_1 = 5.75\text{ g}$.
# With balance calibration uncertainty $u_{\mathrm{cal}}(M) = 0.002\,M$ and
# display resolution $0.1\text{ g}$:
# - Under standard rectangular digital-display convention (Chapter 2), a single reading has resolution standard uncertainty $u_{\mathrm{res}} = 0.1 / \sqrt{12} \approx 0.0289\text{ g}$ (or $0.1 / \sqrt{6} \approx 0.0408\text{ g}$ if tared; under the simpler lab-guide convention $u_{\mathrm{read}} = 0.1\text{ g}$ resolution). We evaluate both so the scaling is transparent: dividing by $N = 20$ divides the reading/resolution component by $20$, whereas the $0.2\,\%$ calibration uncertainty (with $0.0115\text{ g}$ per coin) is completely unchanged and dominates the 20-coin measurement.

# %%
N_coins = 20
M_tot = 115.0
m_one = M_tot / N_coins

for label, u_read in (
    ("quoted +/- 0.1 g reading u", 0.1),
    ("rectangular 0.1/sqrt(12) g", 0.1 / np.sqrt(12.0)),
):
    u_single_coin = float(np.hypot(u_read, 0.002 * m_one))
    u_stack_coin = float(np.hypot(u_read / N_coins, 0.002 * m_one))
    print(f"{label:28s}: 1 coin alone = {m_one:.3f} +/- {u_single_coin:.4f} g;  20-coin stack/20 = {m_one:.3f} +/- {u_stack_coin:.4f} g")
    assert u_stack_coin < 0.45 * u_single_coin
    assert np.isclose(u_stack_coin, np.hypot(u_read / 20.0, 0.0115))

# %% [markdown]
# ## Exercise 5 — Nonlinearity criterion for $f(x) = \ln x$
#
# **Mathematical derivation.** At $x_0 = 1$, $f(x_0) = \ln 1 = 0$, so the output
# relative uncertainty $u_f / |f| = (u_x / x_0) / |\ln x_0| \to \infty$ even for
# infinitesimal $u_x$, and shifting units $x \mapsto c x$ shifts $\ln x \mapsto \ln x + \ln c$
# while leaving the shape of the distribution of $\ln x$ strictly invariant.
# Expanding $\ln(x_0 + \delta x) = \ln x_0 + (\delta x / x_0) - \tfrac{1}{2}(\delta x / x_0)^2 + \cdots$
# shows that nonlinearity of $\ln x$ depends solely on the **absolute standard
# uncertainty of $\ln x$**, $u_{\ln x} = u_x / x_0$ (in nepers): at the
# $\pm 1\sigma$ quantiles $\delta x / x_0 = \pm u_{\ln x}$, the upper and lower
# excursions are $\ln(1 + u_{\ln x})$ and $-\ln(1 - u_{\ln x})$, giving exact
# asymmetry ratio
#
# $$ \frac{\Delta_+}{\Delta_-} = \frac{-\ln(1 - u_{\ln x})}{\ln(1 + u_{\ln x})} \quad \text{(lower tail longer)} \quad \text{or} \quad \frac{\Delta_-}{\Delta_+} = \frac{|\ln(1 - u_{\ln x})|}{\ln(1 + u_{\ln x})} \approx 1 + u_{\ln x} . $$
#
# Hence the $10\,\%$ half-interval asymmetry threshold holds whenever
# $u_{\ln x} = u_x / x_0 \lesssim 0.10$, regardless of whether $x_0 = 1$ or $x_0 = 10^6$.

# %%
u_rel_grid = np.linspace(0.02, 0.35, 15)
asym_mc_x1, asym_mc_x50, asym_exact = [], [], []
for ur in u_rel_grid:
    for x0_test, store in ((1.0, asym_mc_x1), (50.0, asym_mc_x50)):
        draws = rng.normal(x0_test, ur * x0_test, 300_000)
        draws = draws[draws > 1e-12]
        y_ln = np.log(draws)
        lo, med, hi = np.quantile(y_ln, [0.158655, 0.5, 0.841345])
        store.append(float((med - lo) / (hi - med)))
    asym_exact.append(float(-np.log(1.0 - ur) / np.log(1.0 + ur)))

asym_mc_x1 = np.array(asym_mc_x1)
asym_mc_x50 = np.array(asym_mc_x50)
asym_exact = np.array(asym_exact)

j10 = int(np.argmin(np.abs(u_rel_grid - 0.10)))
print(
    f"At u_ln_x = {u_rel_grid[j10]:.3f}: exact lower/upper ratio = {asym_exact[j10]:.3f}, "
    f"MC (x0=1) = {asym_mc_x1[j10]:.3f}, MC (x0=50) = {asym_mc_x50[j10]:.3f}"
)
assert np.allclose(asym_mc_x1, asym_exact, rtol=0.015)
assert np.allclose(asym_mc_x50, asym_exact, rtol=0.015)

# %%
c_blue = ep.COLORS["cobalt"]
c_red = ep.COLORS["crimson"]
c_coral = ep.COLORS["coral"]

fig, axes = ep.figure(1, 2)

ax = axes[0]
n_stack = np.arange(1, 41)
u_tot_stack = np.hypot(0.1 / n_stack, 0.002 * m_one)
ax.plot(n_stack, u_tot_stack * 1e3, "o-", ms=3.2, color=c_blue, label="combined $u(m_1)$")
ax.plot(n_stack, (0.1 / n_stack) * 1e3, "--", color=c_coral, lw=1.3, label=r"reading term $0.1\ \mathrm{g} / N$")
ax.axhline(0.002 * m_one * 1e3, color=c_red, ls=":", lw=1.4, label="0.2 % scale calibration floor")
ax.set_xlabel("number of coins weighed together $N$ (-)")
ax.set_ylabel("single-coin uncertainty $u(m_1)$ (mg)")
ax.set_ylim(0.0, 110.0)
ax.legend(loc="upper right")
ep.panel_label(ax, "(a)", x=0.88, y=0.22)

ax = axes[1]
ax.plot(u_rel_grid * 100.0, asym_exact, "-", color="#222222", lw=1.6, label=r"exact $-\ln(1-u)/\ln(1+u)$")
ax.plot(u_rel_grid * 100.0, asym_mc_x1, "o", ms=4.5, color=c_blue, label=r"Monte Carlo ($x_0 = 1$)")
ax.plot(u_rel_grid * 100.0, asym_mc_x50, "s", ms=4.0, fillstyle="none", color=c_red, label=r"Monte Carlo ($x_0 = 50$)")
ax.axvline(10.0, color="#666666", ls="--", lw=1.0, label=r"$u_{\ln x} = 0.10$ threshold")
ax.set_ylim(0.99, 1.49)
ax.set_xlabel(r"input relative uncertainty $u_x / x_0 = u_{\ln x}$ (%)")
ax.set_ylabel("lower / upper half-interval ratio (-)")
ax.legend(loc="upper left", bbox_to_anchor=(0.27, 0.98), fontsize=7.9)
ep.panel_label(ax, "(b)", x=0.05, y=0.94)
plt.show()

# %% [markdown]
# ### How to Read the Figure
#
# - **Panel (a) — Exercise 4 (Stack-weighing diminishing returns):** Single-coin standard uncertainty (in mg) versus stack size $N$. Dividing the $0.1\text{ g}$ reading error by $N$ rapidly lowers $u(m_1)$ until $N \approx 15$ – $20$, beyond which the $0.2\,\%$ proportional scale-calibration floor (with $11.5\text{ mg}$ fixed) dominates.
# - **Panel (b) — Exercise 5, scale-invariant linearity rule for $\ln x$:** Exact quantile asymmetry $-\ln(1 - u_{\ln x})/\ln(1 + u_{\ln x})$ overlaid with Monte Carlo simulations at $x_0 = 1$ (where $\ln x_0 = 0$ baseline) and $x_0 = 50$, confirming complete invariance to $x_0$ and $\approx 10\,\%$ asymmetry at $u_{\ln x} = 0.10$.
#
# * * *
#
# [← Chapter 15 Solutions](15_solutions.ipynb) &nbsp;·&nbsp; [Chapter 17 Solutions →](17_solutions.ipynb)
