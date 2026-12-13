"""Animation at the top of README.md: do error bars cover the truth as often as they claim?

An experiment (the mean of 25 readings, reported as mean ± standard error) is repeated
2000 times. Left: the latest 30 experiments, with error bars missing the true value in
crimson. Right: empirical distribution of means against the standard-error Gaussian.
(Note: for N = 25 with sample s, exact Student t_24 1-SE coverage is 67.3 % ~ 68 %.)

Run from anywhere:  python scripts/make_readme_animation.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import errprop as ep


def main() -> None:
    ep.use_style()
    rng = np.random.default_rng(68)
    truth, sigma, n_read, n_exp, n_show = 9.81, 0.25, 25, 2000, 30
    data = rng.normal(truth, sigma, (n_exp, n_read))
    mean = data.mean(axis=1)
    sem = data.std(axis=1, ddof=1) / np.sqrt(n_read)
    hit = np.abs(mean - truth) < sem
    sem_true = sigma / np.sqrt(n_read)

    counts = np.unique(np.round(np.r_[np.arange(1, n_show + 1), np.geomspace(n_show, n_exp, 46)]).astype(int))
    bins = np.linspace(truth - 4.5 * sem_true, truth + 4.5 * sem_true, 45)
    xg = np.linspace(bins[0], bins[-1], 300)
    gauss = np.exp(-0.5 * ((xg - truth) / sem_true) ** 2) / (sem_true * np.sqrt(2 * np.pi))

    frames = []
    for n in counts:
        fig, (a1, a2) = ep.figure(1, 2, width=9.2, height=3.9)
        idx = np.arange(max(0, n - n_show), n)
        for row, i in enumerate(idx):
            c = ep.COLORS["cobalt"] if hit[i] else ep.COLORS["crimson"]
            a1.errorbar(mean[i], row, xerr=sem[i], fmt="o", ms=3.5, color=c, lw=1.3, capsize=2.5)
        a1.axvline(truth, color="#222222", ls=":", lw=1.0)
        a1.set_xlim(bins[0], bins[-1])
        a1.set_ylim(-1.5, n_show + 0.5)
        a1.set_yticks([])
        a1.set_xlabel(r"result of one experiment, $\bar x \pm s/\sqrt{N}$ (m/s$^2$)")
        a1.set_ylabel(f"latest {n_show} experiments")
        a1.set_title(f"experiment {n} of {n_exp}", fontsize=10)

        a2.hist(mean[:n], bins, density=True, color=ep.COLORS["cerulean"], alpha=0.55)
        a2.plot(xg, gauss, color="#222222", lw=1.3, label="standard-error Gaussian")
        a2.axvline(truth, color="#222222", ls=":", lw=1.0)
        a2.set_xlim(bins[0], bins[-1])
        a2.set_ylim(0.0, 1.50 * gauss.max())
        a2.set_xlabel("sample mean (m/s$^2$)")
        a2.set_ylabel("probability density (s$^2$/m)")
        a2.legend(loc="upper left", fontsize=8.0)
        a2.set_title(f"error bars containing true value: {100 * hit[:n].mean():.1f} %  (nominal: 68 %)", fontsize=10)

        buf = io.BytesIO()
        fig.savefig(buf, dpi=95)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))

    frames += [frames[-1]] * 25
    pal = frames[-1].quantize(colors=64)
    q_frames = [f.quantize(colors=64, palette=pal, dither=Image.Dither.NONE) for f in frames]
    out_path = ROOT / "docs" / "images" / "coverage.gif"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    q_frames[0].save(out_path, save_all=True, append_images=q_frames[1:], duration=110, loop=0, optimize=True)
    print(f"wrote {out_path.relative_to(ROOT)}, {len(q_frames)} frames, {out_path.stat().st_size / 1e6:.2f} MB; final coverage {hit.mean():.3f}")


if __name__ == "__main__":
    main()
