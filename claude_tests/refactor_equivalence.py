"""Does the refactored package reproduce the stored results bit for bit?

Recomputes, with lkif_rank_causal_bench only, one grid point (or the smallest
stored equivalent) and compares with results/ written by the pre-refactor code:

  samples   default grid, all points (float32)       results/default_grid_samples.npy
  truth     default grid and stationary grid          default_grid.npz, exp_stationary.npz
  GC        R = 10 (realisation sweep) and R = 40     exp_realisations.npz, default_grid.npz
  TE        R = 10, both directions                   exp_realisations.npz
  CCC       R = 10 per realisation, both directions   default_grid.npz
  PCMCI/CCM R = 40 (only stored at 40)                exp_other_estimators.npz
  exact GC  and GC at lags 2 and 8                    exp_gc_lag_statespace.npz
  bootstrap first 20 CCC replicates (same generator)  exp_bootstrap.npz
  report    docs/report_numbers.json, text-identical

GC is evaluated in the 4-point chunk that contains the point, because GC's
batching changes results at the 1e-16 level (logs/batch_size_bitwise.log).

The main guard matters: PCMCI and CCM use spawned worker processes, which
re-import this script, and they run with single-threaded XLA, which changes
JAX floating-point results (samples by ~2e-6).
"""
import json
import pathlib
import tempfile

import numpy as np

from lkif_rank_causal_bench.analysis.report_numbers import write_report_numbers
from lkif_rank_causal_bench.causal_algorithms import CCC, CCM, PCMCI, GrangerCausality, KraskovTE
from lkif_rank_causal_bench.causal_algorithms.granger_exact import exact_gc_grid
from lkif_rank_causal_bench.config import load_run_config, with_simulation
from lkif_rank_causal_bench.experiments.bootstrap import tau_profile
from lkif_rank_causal_bench.lkif.truth import lkif_truth
from lkif_rank_causal_bench.oscillator.model import TRUTH_ENTRY
from lkif_rank_causal_bench.oscillator.sampler import sample_grid
from lkif_rank_causal_bench.results import load_results

REPO = pathlib.Path(__file__).resolve().parents[1]
RES = REPO / "results"
CFG = REPO / "configs"
POINTS = (0, 107)
SRC, TGT = TRUTH_ENTRY
failures = []


def check(name, new, old):
    """Print and record whether two arrays are bitwise identical."""
    new, old = np.asarray(new), np.asarray(old)
    same = new.shape == old.shape and np.array_equal(new, old)
    diff = np.abs(new.astype(float) - old.astype(float)).max() if new.shape == old.shape else float("nan")
    print(f"  {'OK  ' if same else 'FAIL'} {name:46s} max |diff| {diff:.1e}")
    if not same:
        failures.append(name)



def main():
    """Run every comparison and print a verdict."""
    default = load_run_config(CFG / "default_grid.yaml").system
    d = load_results(RES / "default_grid.npz")

    print("samples and truth")
    X32 = sample_grid(default.grid, with_simulation(default, sample_dtype="float32").simulation)
    check("default-grid samples (all points)", X32, np.load(RES / "default_grid_samples.npy"))
    truth = lkif_truth(default)
    for k in ("truth", "truth_null", "truth_raw", "lkif_full", "lkif_raw_full"):
        check(f"default-grid {k}", truth[k], d[k])
    st = load_run_config(CFG / "stationary.yaml").system
    check("stationary truth", lkif_truth(st)["truth"], load_results(RES / "exp_stationary.npz")["truth"])

    print("GC, TE, CCC at one point")
    gc, gc_biv = GrangerCausality(lag=2), GrangerCausality(lag=2, conditional=False)
    te = KraskovTE()
    ccc = CCC(n_realisations=10)
    X64 = sample_grid(default.grid, default.simulation)  # float64, as the stored default-grid GC
    for g in POINTS:
        c0 = (g // 4) * 4
        check(f"GC R=40 float64, point {g}", gc.estimate(X64[c0:c0 + 4], SRC, TGT, np.arange(c0, c0 + 4)).values[g - c0],
              d["gc_conditional"].ravel()[g])
    del X64  # three full sample sets do not fit under the 4 GB limit together
    real = load_results(RES / "exp_realisations.npz")
    rs = load_run_config(CFG / "realisations.yaml").system
    Xr = sample_grid(rs.grid, rs.simulation)
    for g in POINTS:
        c0 = (g // 4) * 4
        chunk = np.arange(c0, c0 + 4)
        Xc = Xr[c0:c0 + 4, :10]
        check(f"GC R=10, point {g}", gc.estimate(Xc, SRC, TGT, chunk).values[g - c0], real["10/gc_conditional"].ravel()[g])
        check(f"GC reverse R=10, point {g}", gc.estimate(Xc, TGT, SRC, chunk).values[g - c0], real["10/gc_reverse"].ravel()[g])
        check(f"GC bivariate R=10, point {g}", gc_biv.estimate(Xc, SRC, TGT, chunk).values[g - c0],
              real["10/gc_bivariate"].ravel()[g])
        idx = np.array([g])
        check(f"TE R=10, point {g}", te.estimate(Xr[g:g + 1, :10], SRC, TGT, idx).values[0],
              real["10/te_conditional"].ravel()[g])
        check(f"TE reverse R=10, point {g}", te.estimate(Xr[g:g + 1, :10], TGT, SRC, idx).values[0],
              real["10/te_conditional_reverse"].ravel()[g])
        fwd, rev = ccc.estimate_both(X32[g:g + 1], SRC, TGT, idx)
        check(f"CCC per realisation R=10, point {g}", fwd.per_realisation[0], d["ccc_per_realisation"][g, :10])
        check(f"CCC reverse per realisation R=10, point {g}", rev.per_realisation[0],
              d["ccc_reverse_per_realisation"][g, :10])
    del Xr

    print("PCMCI and CCM at one point (stored at R = 40)")
    other = load_results(RES / "exp_other_estimators.npz")
    pf, pr = PCMCI(workers=1).estimate_both(X32[POINTS[1]:POINTS[1] + 1], SRC, TGT, np.array([POINTS[1]]))
    cf, cr = CCM(workers=1).estimate_both(X32[POINTS[1]:POINTS[1] + 1], SRC, TGT, np.array([POINTS[1]]))
    for name, new, key in (("PCMCI", pf.values, "pcmci"), ("PCMCI p", pf.p_values, "pcmci_p"),
                           ("PCMCI reverse", pr.values, "pcmci_reverse"), ("CCM", cf.values, "ccm"),
                           ("CCM reverse", cr.values, "ccm_reverse")):
        check(f"{name}, point {POINTS[1]}", new[0], other[key].ravel()[POINTS[1]])

    print("exact GC and lag order")
    lag = load_results(RES / "exp_gc_lag_statespace.npz")
    check("exact GC, whole grid", exact_gc_grid(default, SRC, TGT, p=2), lag["pop_cond"])
    g = POINTS[1]
    c0 = (g // 4) * 4
    for p in (2, 8):
        check(f"GC lag {p}, point {g}",
              GrangerCausality(lag=p).estimate(X32[c0:c0 + 4], SRC, TGT, np.arange(c0, c0 + 4)).values[g - c0],
              lag[f"gc_p{p}"].ravel()[g])

    print("bootstrap generator order")
    boot = load_results(RES / "exp_bootstrap.npz")
    rng = np.random.default_rng(0)
    fwd, R = d["ccc_per_realisation"], d["ccc_per_realisation"].shape[1]
    taus = [tau_profile(d["truth"], fwd[:, rng.integers(0, R, R)].mean(1).reshape(d["truth"].shape)) for _ in range(20)]
    check("first 20 CCC bootstrap replicates", np.array(taus), boot["ccc_taus"][:20])

    print("report numbers")
    with tempfile.TemporaryDirectory(dir=REPO / "results") as tmp:
        out = write_report_numbers(out=pathlib.Path(tmp) / "numbers.json")
        same = json.loads(out.read_text()) == json.loads((REPO / "docs" / "report_numbers.json").read_text())
        print(f"  {'OK  ' if same else 'FAIL'} docs/report_numbers.json identical")
        if not same:
            failures.append("report numbers")

    print(f"\n{'ALL BITWISE IDENTICAL' if not failures else 'DIFFERENCES: ' + ', '.join(failures)}")


if __name__ == "__main__":
    main()
