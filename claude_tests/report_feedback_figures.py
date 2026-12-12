"""Redraw only the figures whose labels changed for the feedback edit: overview, overview_axes, significance.

Uses stored results only (report_numbers reads the .npz files); nothing is recomputed.

    python claude_tests/report_feedback_figures.py
"""

from pathlib import Path

from lkif_rank_causal_bench.analysis.report_numbers import report_numbers
from lkif_rank_causal_bench.plotting.overview_figures import axis_overview_figure, overview_figure, significance_figure

nums = report_numbers(Path("results"))
for name, fn in (("overview", overview_figure), ("overview_axes", axis_overview_figure), ("significance", significance_figure)):
    fn(nums, Path("docs/figures") / f"{name}.png")
    print("wrote", name)
