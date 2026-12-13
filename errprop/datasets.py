"""Bundled dataset loader for the Lennard-Jones molecular-dynamics benchmark (Chapter 23)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

__all__ = ["data_path", "load_lj_md"]


def data_path(filename: str) -> Path:
    """Resolve a bundled dataset file from package data or the repository ``data/`` folder."""
    pkg_candidate = Path(__file__).resolve().parent / "data" / filename
    if pkg_candidate.is_file():
        return pkg_candidate
    repo_candidate = Path(__file__).resolve().parents[1] / "data" / filename
    if repo_candidate.is_file():
        return repo_candidate
    raise FileNotFoundError(f"Bundled dataset file not found: {filename!r}")


def load_lj_md() -> dict[str, object]:
    """Load the truncated-and-shifted Lennard-Jones NVE molecular-dynamics dataset.

    Returns a dictionary containing ``params`` (dict), ``time``, ``U_per_N``,
    ``E_per_N``, ``T``, ``P``, ``lag_time``, and ``msd_blocks`` (shape ``(201, 10)``).
    """
    params = json.loads(data_path("lj_md_parameters.json").read_text(encoding="utf-8"))
    ts = np.loadtxt(data_path("lj_md_timeseries.csv"), delimiter=",", skiprows=1)
    msd_raw = np.loadtxt(data_path("lj_md_msd_blocks.csv"), delimiter=",", skiprows=1)
    return {
        "params": params,
        "time": ts[:, 0],
        "U_per_N": ts[:, 1],
        "E_per_N": ts[:, 2],
        "T": ts[:, 3],
        "P": ts[:, 4],
        "lag_time": msd_raw[:, 0],
        "msd_blocks": msd_raw[:, 1:],
    }
