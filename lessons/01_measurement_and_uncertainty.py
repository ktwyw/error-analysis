# %% [markdown]
# # 1. Measurements, errors and how to report a result
#
# **Track:** core &nbsp;·&nbsp; **Prerequisites:** school algebra, a first look at Python
#
# **Reading:** Taylor, ch. 1–2 · Bevington & Robinson, ch. 1 · Fornasini, ch.
# 1 and 4 · Rouaud, ch. I.A–C and I.I · JCGM 100:2008 (GUM), clauses 2–4
#
# No measurement returns the true value of a quantity. A ruler has a finite
# scale, a stopwatch is started a little late, a balance drifts with
# temperature, and a simulation runs for a finite time. A number without a
# statement of how far it can be trusted is therefore only half a result. The
# other half is the *uncertainty*, and the purpose of this book is to learn
# how to obtain it, how to carry it through a calculation, and how to state it
# honestly.
#
# ## Learning Objectives
#
# By the end of this chapter, you will be able to:
#
# * **Conceptual:** Distinguish measurement error from standard uncertainty,
#   random scatter (precision) from systematic bias (accuracy), and Type A
#   statistical evaluations from Type B non-statistical evaluations.
# * **Algorithmic:** Implement the GUM two-significant-figure rounding rule
#   from scratch in Python, handling decade-boundary carry-over cleanly before
#   calling `ep.round_to_uncertainty` and `ep.format_result`.
# * **Verification:** Verify analytical Type B variances and quadrature
#   combination $(u_c = \sqrt{u_1^2 + u_2^2})$ against synthetic Monte Carlo
#   experiments, and test consistency between independent measurements via the
#   normalised discrepancy $z$.

# %%
import math

if (_ip := sys.modules.get("IPython")) is not None and (_sh := _ip.get_ipython()) is not None:
    _sh.run_line_magic("matplotlib", "inline")
    ep.use_style()

rng = np.random.default_rng(1)

# %% [markdown]
# ## Physical Principles of Measurement and Uncertainty
#
# Every quantitative measurement models an underlying physical measurand
# $x_{\text{true}}$ by an observed reading $x_{\text{measured}}$ subject to
# random fluctuations and systematic offsets:
#
# $$ x_{\text{measured}} = x_{\text{true}} + b + \varepsilon , $$
#
# where $b$ is a fixed (or slowly drifting) systematic offset and
# $\varepsilon$ is a zero-mean random perturbation that varies from one
# repetition to the next.
#
# ### Notation and Units
#
# | Symbol | Meaning | Units |
# |---|---|---|
# | $x_{\text{true}}$ | True value of the physical measurand | unit of $x$ |
# | $x_{\text{measured}}, x$ | Best estimate or observed reading | unit of $x$ |
# | $e = x_{\text{measured}} - x_{\text{true}}$ | Measurement error (signed, unknown in practice) | unit of $x$ |
# | $b$ | Systematic bias (constant offset across repetitions) | unit of $x$ |
# | $u$ | Standard uncertainty (one-standard-deviation dispersion) | unit of $x$ |
# | $u_c$ | Combined standard uncertainty, $\sqrt{\sum_i u_i^2}$ | unit of $x$ |
# | $a, \delta$ | Symmetric Type B half-width $a$ and digital step size $\delta$ | unit of $x$ |
# | $U = k\,u$ | Expanded uncertainty with dimensionless coverage factor $k$ | unit of $x$ |
# | $u / \lvert x \rvert$ | Relative standard uncertainty | dimensionless (-) |
# | $z$ | Normalised discrepancy between two independent results | dimensionless (-) |
#
# ### 1.1 Error and uncertainty
#
# The **error** of a measurement is the difference between the measured value
# and the true value,
#
# $$ \text{error} = x_{\text{measured}} - x_{\text{true}} . $$
#
# It is a single number with a sign, and in a real experiment we never know
# it, because we do not know $x_{\text{true}}$. (If we did, we would not need
# to measure.)
#
# The **uncertainty** $u$ is what we *can* state: a positive number that
# measures the width of the range of values that could reasonably be
# attributed to the quantity, given everything we know about the measurement.
# Throughout this book we use the **standard uncertainty**, which is an
# estimate of the standard deviation of that distribution of plausible values.
# Writing
#
# $$ L = 12.34 \pm 0.05\ \text{mm} $$
#
# means that our best estimate is $12.34\ \text{mm}$, and the standard
# deviation describing our incomplete knowledge of $L$ is $0.05\ \text{mm}$.
# When the underlying distribution is close to normal, the true value lies
# within $\pm u$ of the estimate with a probability of about 68 %, and within
# $\pm 2u$ with about 95 %.
#
# The word "error" survives in traditional expressions (error bar, error
# analysis, error propagation, standard error). In all of them it is the
# uncertainty that is meant. An error in this sense is not a blunder: a
# carefully executed measurement still has a non-zero uncertainty.

# %% [markdown]
# ### 1.2 Random and systematic effects
#
# Repeat a measurement and the readings scatter. This is the **random** part
# of the error: it changes sign and magnitude unpredictably from one reading
# to the next, and its sample average approaches zero as more independent
# readings are collected.
#
# A **systematic** error is the part that stays the same when the measurement
# is repeated under the same conditions: a ruler whose zero end is worn, a
# thermometer that reads $0.4\ \text{K}$ high, or a molecular-simulation box
# that is too small. Averaging repeated readings does nothing to reduce it.
#
# The two effects correspond to two terms that are often confused:
#
# * **precision** means small random scatter;
# * **accuracy** means closeness to the true value, requiring both small
#   random scatter *and* small systematic error.
#
# Figure 1.1 simulates four instruments measuring the same dimensionless
# reference quantity of true value $x_{\text{true}} = 10$. Each panel displays
# $N = 30$ independent readings.

# %%
true_value = 10.0
cases = [
    ("precise and accurate", 0.0, 0.05),
    ("precise, not accurate", 0.4, 0.05),
    ("accurate on average, not precise", 0.0, 0.30),
    ("neither precise nor accurate", 0.4, 0.30),
]

fig, axes = ep.figure(2, 2, height=6.4, sharex=True, sharey=True)
sample_means = {}
for ax, (title, bias, sd), lab in zip(axes.flat, cases, "abcd"):
    x = true_value + bias + rng.normal(0.0, sd, 30)
    sample_means[lab] = float(x.mean())
    ax.plot(
        np.arange(1, x.size + 1),
        x,
        "o",
        ms=4.2,
        color=ep.COLORS["cobalt"],
        label="individual readings" if lab == "a" else None,
    )
    ax.axhline(true_value, color="#222222", lw=1.0, label="true value" if lab == "a" else None)
    ax.axhline(
        x.mean(),
        color=ep.COLORS["crimson"],
        ls="--",
        lw=1.3,
        label="mean of readings" if lab == "a" else None,
    )
    ax.set_xlim(0, 31)
    ax.set_ylim(9.05, 11.30)
    ep.panel_label(ax, f"({lab}) {title}")

axes[0, 0].legend(loc="lower right")
for ax in axes[1]:
    ax.set_xlabel("reading index (-)")
for ax in axes[:, 0]:
    ax.set_ylabel("reading (-)")
plt.show()

assert abs(sample_means["a"] - true_value) < 0.05
assert abs(sample_means["b"] - (true_value + 0.4)) < 0.05

# %% [markdown]
# ### How to Read Figure 1.1
#
# * **Markers and horizontal reference lines:** In every panel `(a)`–`(d)`,
#   cobalt circles show $30$ synthetic readings drawn from
#   $x_i = x_{\text{true}} + b + \varepsilon_i$ with
#   $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$, the solid dark line marks
#   the exact generating value $x_{\text{true}} = 10$, and the dashed crimson
#   line marks the empirical sample mean $\bar{x}$ of the $30$ readings.
# * **Panel `(a)` vs Panel `(b)`:** Both have tight random scatter
#   $(\sigma = 0.05)$, but Panel `(b)` includes a systematic bias $b = +0.4$.
#   From the data points alone, Panel `(b)` looks just as consistent as Panel
#   `(a)`: a constant systematic error is invisible in internal scatter and
#   must be identified by physical reasoning, calibration against a known
#   standard, or an independent measurement method.
# * **Panel `(c)` vs Panel `(d)`:** Both exhibit wide random scatter
#   $(\sigma = 0.30)$. In Panel `(c)` $(b = 0)$ the sample mean stays close to
#   $x_{\text{true}}$, whereas Panel `(d)` $(b = +0.4)$ suffers from both wide
#   scatter and systematic offset. Once a systematic offset is quantified by
#   calibration, we subtract the correction; what remains is the standard
#   uncertainty of that correction, which enters the uncertainty budget on the
#   same footing as any other contribution.

# %% [markdown]
# ### 1.3 Two ways to evaluate an uncertainty
#
# The international *Guide to the Expression of Uncertainty in Measurement*
# (GUM, JCGM 100:2008) classifies uncertainties by how they are evaluated, not
# by where they originate.
#
# **Type A: from the statistical analysis of repeated readings.** Take $N$
# independent readings under repeatable conditions, compute their sample
# standard deviation $s$, and evaluate the standard uncertainty of the mean
# $s / \sqrt{N}$. Chapter 4 treats Type A evaluation in detail.
#
# **Type B: by means other than statistical analysis of the current series.**
# Examples include the digital resolution of a display, a manufacturer's
# tolerance specification, a calibration certificate, a reference handbook
# value, or physical bounds on environmental drift. Here we translate prior
# knowledge such as "the error lies within $\pm a$" into an equivalent
# standard deviation.
#
# #### The rectangular distribution
#
# Suppose all we know is that an error $x$ lies between $-a$ and $+a$ around
# the reading, with no physical reason to favour any sub-interval. Modelling
# our state of knowledge by a uniform (rectangular) probability density
# $p(x) = 1 / (2a)$ for $|x| \le a$ gives the variance
#
# $$ u^2 = \int_{-a}^{a} x^2 \,\frac{1}{2a}\,\mathrm{d}x
#        = \frac{1}{2a}\cdot\frac{2a^3}{3} = \frac{a^2}{3},
#  \qquad\text{so}\qquad u = \frac{a}{\sqrt{3}} . $$
#
# A ubiquitous example is a steady digital display whose least significant
# digit steps by $\delta$. Rounding a continuous input to the nearest multiple
# of $\delta$ confines the quantization error to $[-\delta/2, +\delta/2]$.
# Setting $a = \delta / 2$ yields
#
# $$ u_{\text{resolution}} = \frac{\delta}{2\sqrt{3}} = \frac{\delta}{\sqrt{12}} \approx 0.289\,\delta . $$
#
# We verify this analytical relation below by rounding $200\,000$ continuous
# values drawn uniformly across many display steps.

# %%
delta = 0.01  # display step, e.g. 0.01 g
values = rng.uniform(5.0, 6.0, 200_000)
displayed = np.round(values / delta) * delta
rounding_error = displayed - values

u_res_mc = float(rounding_error.std(ddof=1))
u_res_exact = float(delta / np.sqrt(12.0))
print(f"simulated standard deviation of rounding error : {u_res_mc:.5f} g")
print(f"analytical delta / sqrt(12)                    : {u_res_exact:.5f} g")
assert abs(u_res_mc - u_res_exact) / u_res_exact < 5e-3

# %% [markdown]
# Other standard Type B models and their conversion factors are summarised
# below:
#
# | Prior knowledge statement | Assumed distribution | Standard uncertainty $u$ |
# |---|---|---|
# | Bounded within $\pm a$, all values equally plausible | rectangular | $a / \sqrt{3}$ |
# | Bounded within $\pm a$, values near centre more likely | symmetric triangular | $a / \sqrt{6}$ |
# | Calibration certificate quotes expanded uncertainty $U$ at coverage factor $k$ | normal | $U / k$ |
# | Certificate quotes a 95 % confidence half-width $\pm U$ | normal | $U / 1.96$ |
#
# A Type B evaluation requires physical judgement. That is a strength rather
# than a flaw, provided the assumed bounds and distribution are stated
# explicitly so another metrologist can audit or refine them.

# %% [markdown]
# ### 1.4 Independent contributions add in quadrature
#
# A real measurement is affected by several error mechanisms simultaneously,
# such as random reading scatter $\varepsilon_1$ and finite display resolution
# $\varepsilon_2$. When $\varepsilon_1$ and $\varepsilon_2$ are statistically
# **independent** with zero means and standard deviations $u_1$ and $u_2$, the
# variance of their sum is
#
# $$ \langle(\varepsilon_1 + \varepsilon_2)^2\rangle
#  = \langle\varepsilon_1^2\rangle + 2\langle\varepsilon_1\varepsilon_2\rangle + \langle\varepsilon_2^2\rangle
#  = u_1^2 + u_2^2 , $$
#
# because independence makes the cross-expectation vanish
# $(\langle\varepsilon_1\varepsilon_2\rangle = \langle\varepsilon_1\rangle\langle\varepsilon_2\rangle = 0)$:
# independent perturbations cancel just as often as they reinforce. The
# combined standard uncertainty is therefore
#
# $$ u_c = \sqrt{u_1^2 + u_2^2} , $$
#
# which is strictly smaller than the linear worst-case bound $u_1 + u_2$
# whenever both terms are non-zero.

# %%
u1, u2 = 0.30, 0.40
e1 = rng.normal(0.0, u1, 500_000)
e2 = rng.uniform(-u2 * np.sqrt(3.0), u2 * np.sqrt(3.0), 500_000)

uc_mc = float((e1 + e2).std(ddof=1))
uc_exact = float(np.hypot(u1, u2))
print(f"simulated standard deviation of e1 + e2 : {uc_mc:.4f}")
print(f"quadrature sum sqrt(u1^2 + u2^2)        : {uc_exact:.4f}")
print(f"linear worst-case sum u1 + u2           : {u1 + u2:.4f}")
assert abs(uc_mc - uc_exact) / uc_exact < 3e-3

# %% [markdown]
# Notice that quadrature addition does not depend on the functional shapes of
# the constituent distributions — here $\varepsilon_1$ is Gaussian while
# $\varepsilon_2$ is rectangular — only on their variances and independence.
# This distribution-free additivity of variance is why standard uncertainty is
# the universal currency of error analysis.
#
# A practical corollary is that **the largest contribution dominates**. If
# $u_1 = 1.0$ and $u_2 = 0.3$, then $u_c = \sqrt{1.09} \approx 1.044$;
# reducing $u_2$ all the way to zero lowers $u_c$ by barely 4 %. Experimental
# upgrades should target the largest variance contributor first.

# %% [markdown]
# ## Inside the Algorithm
#
# ### 1.5 GUM rounding and reporting a result
#
# A measurement result is reported in physical units as
#
# $$ \text{quantity} = (\text{best estimate} \pm \text{standard uncertainty})\ \text{unit} . $$
#
# Because an empirical standard uncertainty is itself uncertain (often by
# 15–30 %, as quantified in Chapter 4), GUM clause 7.2.6 recommends rounding
# $u$ to **one or two significant figures** and then rounding the best
# estimate $x$ to the **exact same decimal place**. Keeping two significant
# figures throughout prevents coarse quantization jumps when the leading digit
# of $u$ is $1$ or $2$.
#
# Let us write out the exact decimal-place arithmetic before calling the
# package helper:
#
# 1. Given $u > 0$ and $s \in \{1, 2, \dots\}$ significant digits, locate the
#    order of magnitude $e = \lfloor \log_{10} u \rfloor$.
# 2. The target decimal position is $d = s - 1 - e$ digits after the decimal
#    point (negative $d$ rounds to tens, hundreds, and so on).
# 3. Round $u_r = \operatorname{round}(u, d)$. If rounding pushes $u_r$ across
#    a power-of-ten boundary — for example $u = 0.0996$ with $s = 2$ has
#    $e = -2, d = 3$, and rounding to $3$ decimals gives $u_r = 0.100$, whose
#    new order of magnitude is $\lfloor \log_{10} u_r \rfloor = -1 \ne e$ —
#    increment $e \leftarrow e + 1$, recompute $d = s - 1 - e$, and re-round
#    so that $u_r$ retains $s$ true significant figures (yielding `0.10` rather than `0.100`).
# 4. Finally, round the best estimate to the identical decimal index,
#    $x_r = \operatorname{round}(x, d)$, normalising signed IEEE `-0.0` to
#    `0.0`.
#
# > **Numerical Watch-Outs:**
# > * **Decade rollover (`0.0996 -> 0.10`):** Naive string formatting of `u`
# >   with `f"{u:.2g}"` followed by counting characters fails near $10^k$,
# >   producing a mismatch between the last printed digit of $x$ and $u$ (such
# >   as `1.235 ± 0.10`). Always detect when `floor(log10(u_r)) != exponent`
# >   and recompute `decimals` before rounding `value`.
# > * **Signed negative zero (`-0.0`):** In IEEE 754 floating-point
# >   arithmetic, `round(-0.0001, 2)` returns `-0.0`, which prints an
# >   unphysical minus sign (`-0.00 ± 0.02`). Normalise `0.0` explicitly after
# >   rounding.
# > * **Round-only-at-the-end rule:** Never feed rounded intermediate strings
# >   into subsequent calculations; propagate full double-precision numbers
# >   and apply `ep.round_to_uncertainty` / `ep.format_result` only when
# >   formatting final human-readable outputs.

# %%
def round_to_uncertainty_scratch(value: float, u: float, sig: int = 2) -> tuple[float, float, int]:
    """Transparent reference implementation of GUM significant-figure rounding."""
    exponent = math.floor(math.log10(u))
    decimals = sig - 1 - exponent
    u_r = round(u, decimals)
    if math.floor(math.log10(u_r)) != exponent:
        exponent += 1
        decimals = sig - 1 - exponent
        u_r = round(u, decimals)
    v_r = round(value, decimals)
    if v_r == 0.0:
        v_r = 0.0
    return float(v_r), float(u_r), int(decimals)


# Verify 1-to-1 correspondence against ep.round_to_uncertainty, including decade rollover and -0.0
test_pairs = [
    (9.81234, 0.0234),
    (8540.3, 36.4),
    (1.34561e-4, 2.1e-6),
    (1.2349, 0.0996),   # decade rollover: 0.0996 -> 0.10 (decimals = 2, not 3)
    (-0.0004, 0.021),   # signed -0.0 guard
]
for val, unc in test_pairs:
    ref = round_to_uncertainty_scratch(val, unc, sig=2)
    pkg = ep.round_to_uncertainty(val, unc, sig=2)
    assert ref == pkg, f"Mismatch for ({val}, {unc}): {ref} vs {pkg}"

assert ep.round_to_uncertainty(1.2349, 0.0996, sig=2) == (1.23, 0.1, 2)
assert not math.copysign(1.0, ep.round_to_uncertainty(-0.0004, 0.021, sig=2)[0]) < 0.0

print(ep.format_result(9.81234, 0.0234, "m/s^2"))
print(ep.format_result(8540.3, 36.4, "kg/m^3"))
print(ep.format_result(1.34561e-4, 2.1e-6, "1/s"))
print(ep.format_result(1.2349, 0.0996, "V"), "  (decade rollover u = 0.0996 V)")
print(ep.format_concise(9.81234, 0.0234, "m/s^2"), "  (concise parenthetical notation)")

# %% [markdown]
# The formatted outputs match the standard reporting conventions:
#
# | Raw numerical calculation | GUM two-digit report | Concise form |
# |---|---|---|
# | $9.81234 \pm 0.0234\ \text{m s}^{-2}$ | $9.812 \pm 0.023\ \text{m s}^{-2}$ | $9.812(23)\ \text{m s}^{-2}$ |
# | $8540.3 \pm 36.4\ \text{kg m}^{-3}$ | $8540 \pm 36\ \text{kg m}^{-3}$ | $8540 \pm 36\ \text{kg m}^{-3}$ |
# | $0.000134561 \pm 0.0000021\ \text{s}^{-1}$ | $(1.346 \pm 0.021)\times 10^{-4}\ \text{s}^{-1}$ | $1.346(21)\times 10^{-4}\ \text{s}^{-1}$ |
#
# In concise parenthetical notation, the digits inside parentheses give the
# standard uncertainty in units of the least significant quoted digit.
#
# **Relative uncertainty.** The dimensionless ratio $u / |x|$, often expressed
# in per cent, characterises precision independently of physical units:
# $9.812 \pm 0.023\ \text{m s}^{-2}$ has a relative standard uncertainty of
# $0.23\ \%$.
#
# **Expanded uncertainty.** Calibration laboratories and engineering standards
# frequently report $U = k\,u$ with a coverage factor $k = 2$, corresponding
# to an approximate 95 % coverage interval under a normal distribution. Either
# $u$ or $U$ is sound practice, provided the report explicitly states what the
# number following $\pm$ represents.

# %% [markdown]
# ### 1.6 Do two results agree?
#
# Two independent measurements $x_1 \pm u_1$ and $x_2 \pm u_2$ of the same
# quantity differ by $\Delta = x_1 - x_2$. By Section 1.4, the variance of
# $\Delta$ is $u_1^2 + u_2^2$ (note that variances *add* even when quantities
# are subtracted). The dimensionless discrepancy in units of its combined
# standard uncertainty is
#
# $$ z = \frac{|x_1 - x_2|}{\sqrt{u_1^2 + u_2^2}} . $$
#
# Under purely Gaussian errors, $z < 1$ occurs in 68.3 % of comparisons and
# $z < 2$ in 95.4 %. As an operational benchmark, $z \lesssim 2$ indicates
# statistical compatibility, $2 < z < 3$ warrants closer inspection, and
# $z \gtrsim 3$ signals an unresolved systematic discrepancy or underestimated
# uncertainty. Comparing an experimental value against a reference handbook
# entry uses the same formula with $u_2$ equal to the reference uncertainty.

# %%
def discrepancy(x1: float, u1: float, x2: float, u2: float = 0.0) -> float:
    """Normalised absolute difference between two independent results."""
    return float(abs(x1 - x2) / np.hypot(u1, u2))


# Two student groups measure the density of the same brass cylinder (kg/m^3)
z_ab = discrepancy(8540.0, 36.0, 8478.0, 41.0)
# Group A compared against a reference handbook value for nominal cartridge brass
z_ref = discrepancy(8540.0, 36.0, 8730.0, 10.0)

print(f"group A vs group B : z = {z_ab:.2f}")
print(f"group A vs handbook: z = {z_ref:.2f}")
assert z_ab < 1.5
assert z_ref > 5.0

# %% [markdown]
# Group A and Group B agree within their combined uncertainty — giving $z = 1.14$ —, yet both disagree strongly with the handbook value — giving $z = 5.09$. Mutual agreement between two measurements sharing the same
# specimen or protocol does not establish accuracy: here the brass cylinder
# may contain an internal void or belong to a different alloy grade.
#
# ## Summary and Self-Check Questions
#
# * **Error vs uncertainty:** Error $x_{\text{measured}} - x_{\text{true}}$ is
#   unknowable; standard uncertainty $u$ is the positive one-sigma width of
#   values consistent with our measurement knowledge.
# * **Random vs systematic:** Random scatter decreases upon averaging;
#   systematic bias shifts every reading together and requires calibration or
#   physical modelling to correct.
# * **Type A and Type B:** Type A evaluates $u$ from sample statistics; Type B
#   converts prior bounds such as $\pm a$ into standard deviations (namely $a/\sqrt{3}$
#   for a rectangular distribution and $\delta/\sqrt{12}$ for digital rounding).
# * **Quadrature and dominance:** Independent contributions satisfy
#   $u_c = \sqrt{u_1^2 + u_2^2 + \dots}$, dominated by the largest term.
# * **Reporting and comparison:** Round $u$ to two significant figures, match
#   the decimal place of the estimate, attach units, and compare independent
#   results via $z = |x_1 - x_2| / \sqrt{u_1^2 + u_2^2}$.
#
# > **Self-Check Question 1:** Two independent instruments measure a voltage:
# > one has random noise $u_1 = 0.10\ \text{mV}$ and zero bias, while a
# > steady digital display introduces quantization half-width
# > $a = 0.05\ \text{mV}$ from a step $\delta = 0.10\ \text{mV}$. Why do we not
# > report $u_c = 0.10 + 0.05 = 0.15\ \text{mV}$?
# >
# > *Answer:* First, a half-width $a = 0.05\ \text{mV}$ is a worst-case bound,
# > not a standard deviation; its rectangular standard uncertainty is
# > $u_2 = 0.05 / \sqrt{3} \approx 0.0289\ \text{mV}$. Second, independent
# > zero-mean errors combine in variance $(u_c^2 = u_1^2 + u_2^2)$, yielding
# > $u_c = \sqrt{0.10^2 + 0.0289^2} \approx 0.104\ \text{mV}$, because random
# > and rounding perturbations oppose each other half the time.
#
# > **Self-Check Question 2:** If you average $N = 10\,000$ readings from the
# > biased instrument in Panel `(b)` of Figure 1.1 $(b = +0.4, \sigma = 0.05)$,
# > what happens to the sample standard error $s / \sqrt{N}$ and to the true
# > error $\bar{x} - x_{\text{true}}$?
# >
# > *Answer:* The sample standard error shrinks by a factor of $100$ to
# > $0.05 / 100 = 0.0005$, making the mean highly precise, while the true
# > error converges to $+0.4000$ — eight hundred times larger than the naive
# > Type A standard error.
#
# > **Self-Check Question 3:** Why must `round_to_uncertainty` re-check
# > $\lfloor \log_{10} u_r \rfloor$ after rounding $u = 0.0996$ to two
# > significant figures?
# >
# > *Answer:* Because $\lfloor \log_{10}(0.0996) \rfloor = -2$ initially sets
# > $d = 3$ decimal places, rounding $0.0996$ to $0.100$ (three significant
# > figures instead of two). Detecting the decade jump from $10^{-2}$ to
# > $10^{-1}$ reduces $d$ to $2$, yielding $u_r = 0.10$ and aligning the value
# > to hundredths rather than thousandths.
#
# ## Exercises
#
# [Worked Solutions →](../../solutions/01_solutions.ipynb)
#
# 1. A digital thermometer shows $23.4\ ^\circ\text{C}$ and the last digit
#    never flickers. The manufacturer states an accuracy limit of
#    $\pm 0.5\ ^\circ\text{C}$. Give the standard uncertainty from the display
#    resolution, from the accuracy specification (assuming a rectangular
#    distribution), and combined in quadrature. Which contribution dominates?
# 2. Round and report to two significant figures in the uncertainty:
#    $1.23456 \pm 0.0789\ \text{V}$;
#    $299\,792.458 \pm 1.2\ \text{km s}^{-1}$; and
#    $6.0221\times 10^{23} \pm 3.1\times 10^{20}\ \text{mol}^{-1}$. Verify
#    each case with `ep.format_result` and `ep.format_concise`.
# 3. Three independent uncertainty contributions in the same unit are $0.50$,
#    $0.20$ and $0.10$. Compute the combined standard uncertainty $u_c$, and
#    find by how much $u_c$ decreases if the smallest contribution $(0.10)$ is
#    eliminated completely.
# 4. Modify the simulation of Section 1.2 so that the instrument has a zero
#    point that *drifts* linearly in time across $N = 30$ readings,
#    $b_k = \alpha\,(k - 1)$ with $\alpha = 0.02$ per reading and random
#    scatter $\sigma = 0.05$. Classify linear drift as random or systematic,
#    show why the sample standard deviation $s$ misrepresents it, and test a
#    diagnostic based on sequential differences or linear regression against
#    reading index.

# %% [markdown]
# ***
#
# **Next:** [2. Measuring instruments](02_measuring_instruments.ipynb)
