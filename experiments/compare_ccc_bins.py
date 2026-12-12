"""EWB vs EFB CCC per experiment: Kendall tau with LKIF and reverse > forward, plus a check of GPU EWB vs stored CPU."""

import sys
from pathlib import Path

import numpy as np

from lkif_rank_causal_bench.analysis.report_numbers import scores
from lkif_rank_causal_bench.results import load_results

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results_ccc_bins")  # GPU grids, EWB + EFB
SWEEPS = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "claude_tests/ccc_gpu/results")  # GPU sweeps
STORED = ROOT / "results_no_demean"  # truth and the stored CPU EWB values
GRIDS = ["default_grid", "benchmark_ccc_long", "benchmark_ccc", "exp_stationary", "exp_outside_box"]


def row(name: str, truth: np.ndarray, d: dict, stored: dict | None) -> str:
    """One table row: tau and reverse > forward for EWB and EFB, and the largest |GPU - CPU| EWB point mean."""
    ewb, efb = scores(truth, d["ccc"], d["ccc_reverse"]), scores(truth, d["ccc_rank"], d["ccc_rank_reverse"])
    diff = np.abs(d["ccc"] - stored["ccc"]).max() if stored is not None and "ccc" in stored else np.nan
    return (
        f"{name:22s} {ewb['kendall']:+7.3f} {efb['kendall']:+7.3f} "
        f"{ewb['rev_gt_fwd']:7.1%} {efb['rev_gt_fwd']:7.1%} {diff:10.1e}"
    )


def main() -> None:
    """Print the grid table, the realisation-count table and the two sweep tables."""
    head = f"{'experiment':22s} {'tau EWB':>7s} {'tau EFB':>7s} {'rev EWB':>7s} {'rev EFB':>7s} {'|GPU-CPU|':>10s}"
    print("Grids (rev = share of points where reverse > forward, i.e. direction errors)\n" + head)
    for g in GRIDS:
        if not (NEW / f"{g}.npz").exists():
            print(f"{g:22s} missing")
            continue
        d, s = load_results(NEW / f"{g}.npz"), load_results(STORED / f"{g}.npz")
        print(row(g, d["truth"], d, s))
    d = load_results(NEW / "default_grid.npz")
    print("\nNarrow grid, first R realisations\n" + head)
    for r in (10, 20, 40):
        sub = {k: d[f"{k}_per_realisation"][:, :r].mean(1).reshape(d["truth"].shape) for k in
               ("ccc", "ccc_reverse", "ccc_rank", "ccc_rank_reverse")}
        print(row(f"R = {r}", d["truth"], sub, None))
    base = load_results(STORED / "default_grid.npz")
    for sweep in ("noise", "dt"):
        ewb, efb = load_results(SWEEPS / f"exp_{sweep}_ccc.npz"), load_results(SWEEPS / f"exp_{sweep}_ccc_rank.npz")
        truths = load_results(STORED / f"exp_{sweep}.npz")
        print(f"\n{sweep} sweep\n" + head.replace("experiment", sweep + " value"))
        for lab in sorted({k.split("/")[0] for k in ewb if "/" in k}, key=float):
            truth = base["truth"] if f"{lab}/truth" not in truths else truths[f"{lab}/truth"]
            pair = {"ccc": ewb[f"{lab}/ccc"], "ccc_reverse": ewb[f"{lab}/ccc_reverse"],
                    "ccc_rank": efb[f"{lab}/ccc"], "ccc_rank_reverse": efb[f"{lab}/ccc_reverse"]}
            print(row(lab, truth, pair, None))


if __name__ == "__main__":
    main()
