"""Summary figures drawn from the report numbers: heatmaps of global and per-axis agreement."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

from lkif_rank_causal_bench.plotting.style import (
    BLUE,
    FIG_W,
    INK,
    MUTED,
    ORANGE,
    SURFACE,
    save,
)

Numbers = dict[str, Any]

# rows of the overview heatmaps: (report key, label)
ROWS = (
    ("gc_conditional", "GC, conditional"),
    ("gc_bivariate", "GC, bivariate"),
    ("te_kraskov", "TE (Kraskov)"),
    ("ccc", "CCC"),
    ("pcmci", "PCMCI"),
    ("ccm", "CCM"),
)
# columns: (dataset key, label)
SETUPS = (
    ("wide_short", "Wide\nshort"),
    ("wide_long", "Wide\nlong"),
    ("box", "Narrow"),
    ("stationary", "Stationary"),
    ("outside", "Outside\nbox"),
)
# diverging: orange = opposite order to LKIF, grey = no agreement, blue = same order
TAU_CMAP = LinearSegmentedColormap.from_list("tau", [ORANGE, "#f6c9b3", "#f1f0ec", "#b9d2f1", BLUE])
# sequential, neutral: how often the null direction wins
ERR_CMAP = LinearSegmentedColormap.from_list("err", ["#f4f3ef", "#b9b7af", "#52514e"])


def _value(nums: Numbers, setup: str, row: str, field: str, index: int | None = None) -> float:
    """One number from report_numbers, NaN when that estimator or run is missing."""
    entry = (nums["datasets"].get(setup) or {}).get(row)
    if entry is None or entry.get(field) is None:
        return np.nan
    v = entry[field] if index is None else entry[field][index]
    return np.nan if v is None else float(v)


def _annotated_heatmap(
    ax: Axes,
    values: np.ndarray,
    cmap: LinearSegmentedColormap,
    vmin: float,
    vmax: float,
    fmt: str,
    xlabels: Sequence[str],
    ylabels: Sequence[str],
) -> None:
    """Grid of coloured cells with each value written in it; missing cells are marked n/a."""
    n_rows, n_cols = values.shape
    ax.pcolormesh(np.ma.masked_invalid(values), cmap=cmap, vmin=vmin, vmax=vmax, edgecolors=SURFACE, linewidth=2.5)
    for (i, j), v in np.ndenumerate(values):
        if np.isnan(v):
            ax.text(j + 0.5, i + 0.5, "n/a", ha="center", va="center", fontsize=7, color=MUTED)
            continue
        shade = (v - vmin) / (vmax - vmin)
        dark = shade > 0.9 or (cmap is TAU_CMAP and shade < 0.1)
        ax.text(
            j + 0.5, i + 0.5, format(v, fmt), ha="center", va="center", fontsize=7.5, color=SURFACE if dark else INK
        )
    ax.set_xlim(0, n_cols)
    ax.set_ylim(n_rows, 0)
    ax.set_xticks(np.arange(n_cols) + 0.5, list(xlabels), fontsize=7.5)
    ax.set_yticks(np.arange(n_rows) + 0.5, list(ylabels), fontsize=8)
    ax.tick_params(length=0)
    for side in ax.spines.values():
        side.set_visible(False)


def overview_figure(nums: Numbers, path: Path) -> None:
    """Global Kendall tau and the share of points where reverse > forward, every estimator on every grid."""
    tau = np.array([[_value(nums, s, r, "kendall") for s, _ in SETUPS] for r, _ in ROWS])
    err = np.array([[_value(nums, s, r, "rev_gt_fwd") for s, _ in SETUPS] for r, _ in ROWS]) * 100
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(FIG_W, 2.8), dpi=200, gridspec_kw={"wspace": 0.06})
    _annotated_heatmap(a1, tau, TAU_CMAP, -1.0, 1.0, "+.2f", [name for _, name in SETUPS], [name for _, name in ROWS])
    a1.set_title("Kendall $\\tau$ against LKIF\n(higher is better)", fontsize=8.5, color=INK, pad=6)
    _annotated_heatmap(a2, err, ERR_CMAP, 0.0, 100.0, ".0f", [name for _, name in SETUPS], [""] * len(ROWS))
    a2.set_title("% of points where reverse > forward\n(lower is better)", fontsize=8.5, color=INK, pad=6)
    save(fig, path)


def axis_overview_figure(nums: Numbers, path: Path) -> None:
    """Mean per-axis Kendall tau (along beta, K, mu) for every estimator and grid."""
    fig, axes = plt.subplots(1, len(SETUPS), figsize=(FIG_W, 2.5), dpi=200, gridspec_kw={"wspace": 0.05})
    for k, (ax, (setup, label)) in enumerate(zip(axes, SETUPS, strict=True)):
        vals = np.array([[_value(nums, setup, r, "axis_mean", i) for i in range(3)] for r, _ in ROWS])
        _annotated_heatmap(
            ax,
            vals,
            TAU_CMAP,
            -1.0,
            1.0,
            "+.2f",
            ["$\\beta$", "$K$", "$\\mu$"],
            [name for _, name in ROWS] if k == 0 else [""] * len(ROWS),
        )
        ax.set_title(label.replace("\n", " "), fontsize=8, color=INK, pad=5)
    save(fig, path)
