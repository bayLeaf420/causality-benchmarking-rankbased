"""Check that the no-demeaning configs regenerate exactly the samples the stored runs (and their CCC) used.

For each grid it regenerates the samples from configs/no_demean/<name>.yaml (or loads the stored
samples the config names in options.samples_from) and recomputes
conditional GC with demeaning at a few points; these must equal the stored GC values, which
were computed on the samples CCC used. It also checks that the first R realisations of a
larger draw equal a smaller draw with the same seed (the realisation sweep relies on it).

    python claude_tests/check_same_samples.py --make claude_tests/same_samples_reference.npz   # here, from results/
    python claude_tests/check_same_samples.py claude_tests/same_samples_reference.npz          # on the server
"""

import sys
from dataclasses import replace

import numpy as np

from lkif_rank_causal_bench.causal_algorithms.granger import GrangerCausality
from lkif_rank_causal_bench.config import load_run_config
from lkif_rank_causal_bench.oscillator.model import TRUTH_ENTRY
from lkif_rank_causal_bench.oscillator.sampler import sample_grid
from lkif_rank_causal_bench.results import load_results

STORED = {
    "wide_short": "results/benchmark_ccc.npz",
    "wide_long": "results/benchmark_ccc_long.npz",
    "default_grid": "results/default_grid.npz",
    "stationary": "results/exp_stationary.npz",
    "outside_box": "results/exp_outside_box.npz",
}


def gc_at(name: str, idx: np.ndarray) -> np.ndarray:
    """Conditional GC (lag 2, demeaned, as stored) at the given points of a freshly sampled grid."""
    cfg = load_run_config(f"configs/no_demean/{name}.yaml")
    if "samples_from" in cfg.options:  # stored samples are used as they are
        X = np.load(cfg.options["samples_from"], mmap_mode="r")
    else:
        X = sample_grid(cfg.system.grid, cfg.system.simulation)
    src, tgt = TRUTH_ENTRY
    out = GrangerCausality(lag=2, demean=True).estimate(np.asarray(X[idx]), src, tgt, idx).values
    del X
    return out


def prefix_ok() -> bool:
    """First 40 of 80 realisations equal a 40-realisation draw (narrow grid, seed 0, short record)."""
    system = load_run_config("configs/no_demean/realisations.yaml").system
    short = replace(system.simulation, tau=(0.0, 3.0, 31))
    a = sample_grid(system.grid, replace(short, n_realisations=80))
    b = sample_grid(system.grid, replace(short, n_realisations=40))
    return bool(np.array_equal(a[:, :40], b))


def main() -> None:
    """Make the reference file, or verify against it."""
    if sys.argv[1] == "--make":
        ref = {}
        for name, path in STORED.items():
            stored = np.asarray(load_results(path)["gc_conditional"]).ravel()
            idx = np.unique(np.linspace(0, stored.size - 1, 5).astype(int))
            ref[f"{name}/idx"], ref[f"{name}/gc"] = idx, stored[idx]
        np.savez(sys.argv[2], **ref)
        path = sys.argv[2]
    else:
        path = sys.argv[1]
    ref = np.load(path)
    ok = prefix_ok()
    print(f"realisation prefix (first 40 of 80 = 40-realisation draw): {'OK' if ok else 'MISMATCH'}", flush=True)
    for name in STORED:
        idx, want = ref[f"{name}/idx"], ref[f"{name}/gc"]
        got = gc_at(name, idx)
        same = np.allclose(got, want, rtol=1e-6, atol=1e-12)
        ok &= same
        print(
            f"{name:12s} points {idx.tolist()}: max rel diff {np.max(np.abs(got / want - 1)):.1e}  "
            f"{'OK' if same else 'MISMATCH'}",
            flush=True,
        )
    if not ok:
        sys.exit("samples differ from the stored runs: stop and report this")
    print("all samples match the stored runs")


if __name__ == "__main__":
    main()
