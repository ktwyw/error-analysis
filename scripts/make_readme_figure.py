"""Draw the four-panel overview figure shown in README.md (docs/images/overview.png).

Four results from the book, recomputed from scratch:
(a) Chapter 15: bias of Neyman and Pearson chi-square vs Poisson likelihood
(b) Chapter 25: probability of detection for Currie threshold vs 3s rule
(c) Chapter 17: Flyvbjerg-Petersen block averaging on correlated AR(1) data
(d) Chapter 26: worst-case, RSS and Monte Carlo tolerance stack-up

Run from anywhere:  python scripts/make_readme_figure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from scipy.signal import lfilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import errprop as ep


def main() -> None:
    ep.use_style()
    rng = np.random.default_rng(2026)
    fig, axes = ep.figure(2, 2, width=9.2, height=7.2)

    # (a) Chapter 15: a constant level fitted to a histogram of 20 bins
    ax = axes[0, 0]
    mus = np.array([2, 3, 5, 10, 20, 50, 100])
    neyman, pearson, likelihood = [], [], []
    for mu in mus:
        n = rng.poisson(mu, (20000, 20))
        neyman.append(np.mean(20.0 / np.sum(1.0 / np.maximum(n, 1), axis=1)) - mu)
        pearson.append(np.mean(np.sqrt(np.mean(n**2, axis=1))) - mu)
        likelihood.append(np.mean(n.mean(axis=1)) - mu)
    ax.semilogx(mus, neyman, "o-", color=ep.COLORS["crimson"], label=r"$\chi^2$, weights from data")
    ax.semilogx(mus, pearson, "s-", color=ep.COLORS["coral"], label=r"$\chi^2$, weights from model")
    ax.semilogx(mus, likelihood, "^-", color=ep.COLORS["cobalt"], label="Poisson likelihood")
    ax.axhline(0.0, color="0.55", lw=0.8)
    ax.set_xlabel("true counts per bin (-)")
    ax.set_ylabel("bias of fitted level (counts per bin)")
    ax.set_ylim(-1.45, 1.55)
    ax.legend(loc="upper right", fontsize=8.5)
    ax.set_title("Fitting a histogram", fontsize=10)
    ep.panel_label(ax, "(a)", x=0.04, y=0.94)

    # (b) Chapter 25: probability of detection near the detection limit
    ax = axes[0, 1]
    a, b, sigma, m = 2.0, 1.5, 0.8, 3
    xs = np.repeat([0.0, 1, 2, 4, 6, 8, 10], 3)
    N, nu, xbar = xs.size, xs.size - 2, xs.mean()
    Sxx = np.sum((xs - xbar) ** 2)
    k0 = np.sqrt(1.0 / m + 1.0 / N + xbar**2 / Sxx)
    t95 = stats.t.ppf(0.95, nu)
    levels = np.linspace(0.0, 3.0, 13)
    p_currie, p_rule = [], []
    for x_conc in levels:
        Y = a + b * xs + rng.normal(0.0, sigma, (20000, N))
        slope = ((xs - xbar) * (Y - Y.mean(axis=1, keepdims=True))).sum(axis=1) / Sxx
        icpt = Y.mean(axis=1) - slope * xbar
        s_res = np.sqrt(((Y - icpt[:, None] - slope[:, None] * xs) ** 2).sum(axis=1) / nu)
        x0 = (a + b * x_conc + rng.normal(0.0, sigma / np.sqrt(m), slope.size) - icpt) / slope
        p_currie.append(np.mean(x0 > t95 * s_res / slope * k0))
        p_rule.append(np.mean(x0 > 3.0 * s_res / slope))
    ax.plot(levels, p_currie, "o-", color=ep.COLORS["cobalt"], label="Currie decision threshold")
    ax.plot(levels, p_rule, "s-", color=ep.COLORS["crimson"], label='"3s" rule of thumb')
    ax.axvline(3.0 * sigma / b, color=ep.COLORS["crimson"], ls=":", lw=1.1)
    ax.axhline(0.95, color="0.55", lw=0.8)
    ax.set_xlabel("true concentration (µg/L)")
    ax.set_ylabel("probability of detection (-)")
    ax.set_ylim(0.0, 1.12)
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title("A detection limit", fontsize=10)
    ep.panel_label(ax, "(b)", x=0.04, y=0.82)

    # (c) Chapter 17: standard error of a correlated time series
    ax = axes[1, 0]
    phi, n_steps = 0.95, 2**16
    series = lfilter([1.0], [1.0, -phi], rng.normal(0.0, 1.0, n_steps + 2000))[2000:]
    sizes = 2 ** np.arange(0, 12)
    sem = [ep.block_means(series, int(bs)).std(ddof=1) / np.sqrt(n_steps // bs) for bs in sizes]
    sem_true = np.sqrt((1.0 + phi) / (1.0 - phi) / (1.0 - phi**2) / n_steps)
    ax.semilogx(sizes, sem, "o-", color=ep.COLORS["cobalt"], label="block-averaged estimate")
    ax.axhline(sem[0], color=ep.COLORS["crimson"], ls="--", label=r"naive $s/\sqrt{N}$")
    ax.axhline(sem_true, color="#222222", ls=":", label="true standard error")
    ax.set_xlabel("block size (steps)")
    ax.set_ylabel("standard error of the mean (-)")
    ax.set_ylim(0.0, 1.28 * max(max(sem), sem_true))
    ax.legend(loc="center right", fontsize=8.5)
    ax.set_title("Correlated simulation data", fontsize=10)
    ep.panel_label(ax, "(c)", x=0.04, y=0.94)

    # (d) Chapter 26: tolerance stack-up of a six-part assembly
    ax = axes[1, 1]
    tol = np.array([0.10, 0.04, 0.05, 0.05, 0.04, 0.03])
    sign = np.array([1, -1, -1, -1, -1, -1])
    g0, wc, rss = 0.30, tol.sum(), np.sqrt(np.sum(tol**2))
    bins = np.linspace(-0.05, 0.65, 141)
    ax.hist(
        g0 + rng.normal(0.0, tol / 3.0, (400000, 6)) @ sign,
        bins,
        density=True,
        histtype="step",
        lw=1.5,
        color=ep.COLORS["cobalt"],
        label="normal, centred",
    )
    ax.hist(
        g0 + rng.uniform(-tol, tol, (400000, 6)) @ sign,
        bins,
        density=True,
        histtype="step",
        lw=1.5,
        color=ep.COLORS["coral"],
        label="uniform in tolerance",
    )
    ax.axvspan(0.10, 0.50, color=ep.COLORS["ice"], alpha=0.65, zorder=0)
    ax.hlines(10.5, g0 - wc, g0 + wc, color="#222222", lw=3.8)
    ax.text(g0 + wc + 0.012, 10.5, "worst case", fontsize=8.2, va="center", color="#222222")
    ax.hlines(9.65, g0 - rss, g0 + rss, color=ep.COLORS["cobalt"], lw=3.8)
    ax.text(g0 + rss + 0.012, 9.65, "RSS", fontsize=8.2, va="center", color=ep.COLORS["cobalt"])
    ax.set_xlabel("assembly gap (mm)")
    ax.set_ylabel("probability density (1/mm)")
    ax.set_xlim(-0.05, 0.80)
    ax.set_ylim(0.0, 11.6)
    ax.legend(loc="center right", fontsize=8.5)
    ax.set_title("A tolerance stack-up", fontsize=10)
    ep.panel_label(ax, "(d)", x=0.04, y=0.80)

    out_path = ROOT / "docs" / "images" / "overview.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"wrote {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
