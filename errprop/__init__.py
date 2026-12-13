"""errprop: small, readable tools for error analysis and uncertainty propagation.

The package accompanies the 26-chapter open textbook and 26 worked-solution
notebooks of ``error-analysis``. Core numerical modules require only NumPy and
SciPy; Matplotlib styling in :mod:`errprop.plotting` is lazy-loaded on demand.
"""

from __future__ import annotations

import importlib

from .datasets import data_path, load_lj_md
from .extra import (
    NonlinearFit,
    huber_location,
    mad,
    nonlinear_fit,
    observed_order,
    poisson_interval,
    richardson,
)
from .fitting import LineFit, general_linear_fit, linear_fit
from .propagation import (
    budget,
    format_budget,
    jacobian,
    monte_carlo,
    propagate,
    summarize,
)
from .reporting import format_concise, format_result, round_to_uncertainty
from .sensitivity import elasticities, ishigami, ishigami_exact, sobol_indices
from .stats import (
    autocorrelation,
    block_means,
    block_sem,
    blocking_curve,
    bootstrap,
    integrated_autocorrelation_time,
    jackknife,
    mean_sem,
    sem_correlated,
    weighted_mean,
)

__version__ = "1.0.0"

_PLOTTING_ATTRS = frozenset(
    {
        "COLORS",
        "JOSEY_CMAP",
        "JOSEY_COLORS",
        "JOSEY_RGB",
        "LINE_CYCLE",
        "figure",
        "palette",
        "panel_label",
        "slope_triangle",
        "use_style",
    }
)

__all__ = [
    "COLORS",
    "JOSEY_CMAP",
    "JOSEY_COLORS",
    "JOSEY_RGB",
    "LINE_CYCLE",
    "LineFit",
    "NonlinearFit",
    "__version__",
    "autocorrelation",
    "block_means",
    "block_sem",
    "blocking_curve",
    "bootstrap",
    "budget",
    "data_path",
    "elasticities",
    "figure",
    "format_budget",
    "format_concise",
    "format_result",
    "general_linear_fit",
    "huber_location",
    "integrated_autocorrelation_time",
    "ishigami",
    "ishigami_exact",
    "jackknife",
    "jacobian",
    "linear_fit",
    "load_lj_md",
    "mad",
    "mean_sem",
    "monte_carlo",
    "nonlinear_fit",
    "observed_order",
    "palette",
    "panel_label",
    "plotting",
    "poisson_interval",
    "propagate",
    "richardson",
    "round_to_uncertainty",
    "sem_correlated",
    "slope_triangle",
    "sobol_indices",
    "summarize",
    "use_style",
    "weighted_mean",
]


def __getattr__(name: str):
    if name == "plotting":
        return importlib.import_module(".plotting", __name__)
    if name in _PLOTTING_ATTRS:
        mod = importlib.import_module(".plotting", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
