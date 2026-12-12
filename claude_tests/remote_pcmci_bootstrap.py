"""PCMCI bootstrap over realisations on a many-core machine; needs only numpy, scipy and tigramite.

Standalone copy of the PCMCI step of configs/bootstrap_pcmci.yaml for a server
without the package's Python 3.12 / JAX stack. It draws the same replicate
indices as experiments/bootstrap.py (default_rng(seed).integers(0, R, R) per
replicate) and saves the raw forward and reverse PCMCI values; the Kendall tau
of each replicate is computed locally by claude_tests/remote_pcmci_import.py.

    python remote_pcmci_bootstrap.py --check            # reproduce 6 stored values first
    python remote_pcmci_bootstrap.py --workers 100      # full run, writes pcmci_bootstrap_raw.npz
"""

import os

# one BLAS thread per worker, set before numpy is imported
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402  (after the thread settings above)
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

SOURCE, TARGET = 2, 1  # x2 -> v1 in the state order (x1, v1, x2, v2)
_X = None  # samples, memory-mapped once per worker


def demean(X):
    """Remove the across-realisation mean at each time point (as in causal_algorithms/pcmci.py)."""
    X = np.asarray(X, dtype=np.float64)
    return X - X.mean(axis=0, keepdims=True)


def pcmci_link(X, source, target, tau_max=2, pc_alpha=0.05):
    """Verbatim copy of causal_algorithms/pcmci.py: (fwd value, fwd p, rev value, rev p)."""
    import tigramite.pcmci as tigramite_pcmci
    from tigramite.data_processing import DataFrame
    from tigramite.independence_tests.parcorr import ParCorr

    data = np.transpose(demean(X), (0, 2, 1))  # (R, T, N)
    df = DataFrame(data, analysis_mode="multiple")
    runner = tigramite_pcmci.PCMCI(dataframe=df, cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    res = runner.run_pcmci(tau_min=1, tau_max=tau_max, pc_alpha=pc_alpha)
    val, pv = res["val_matrix"], res["p_matrix"]
    lags = slice(1, tau_max + 1)
    return (
        float(np.abs(val[source, target, lags]).max()),
        float(pv[source, target, lags].min()),
        float(np.abs(val[target, source, lags]).max()),
        float(pv[target, source, lags].min()),
    )


def _init(samples_path):
    """Worker start-up: memory-map the samples instead of pickling them per task."""
    global _X
    _X = np.load(samples_path, mmap_mode="r")


def _task(task):
    """One (replicate, grid point) fit; idx is the resampled realisation list."""
    b, g, idx = task
    f, _, r, _ = pcmci_link(np.asarray(_X[g][idx]), SOURCE, TARGET)
    return b, g, f, r


def main():
    """Parse arguments, then run the check or the full bootstrap."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", default="default_grid_samples.npy")
    ap.add_argument("--stored", default="exp_other_estimators.npz")
    ap.add_argument("--out", default="pcmci_bootstrap_raw.npz")
    ap.add_argument("--B", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--check", action="store_true", help="reproduce 6 stored values and exit")
    ap.add_argument("--points", type=int, default=None, help="only the first N grid points (smoke test)")
    a = ap.parse_args()

    X = np.load(a.samples, mmap_mode="r")
    n_grid, R = X.shape[:2]
    n_grid = a.points or n_grid
    if a.check:
        stored = np.load(a.stored)
        _init(a.samples)
        for g in (0, 43, 100, 151, 200, 215):
            _, _, f, r = _task((0, g, np.arange(R)))
            ok = np.isclose(f, stored["pcmci"].ravel()[g], rtol=1e-9) and np.isclose(
                r, stored["pcmci_reverse"].ravel()[g], rtol=1e-9
            )
            print(f"point {g:3d}: fwd {f:.12f}  rev {r:.12f}  {'OK' if ok else 'MISMATCH'}", flush=True)
        return

    rng = np.random.default_rng(a.seed)
    idx = np.array([rng.integers(0, R, R) for _ in range(a.B)])  # same draws as experiments/bootstrap.py
    tasks = [(b, g, idx[b]) for b in range(a.B) for g in range(n_grid)]
    fwd, rev = np.full((a.B, n_grid), np.nan), np.full((a.B, n_grid), np.nan)
    t0 = time.time()
    with mp.get_context("fork").Pool(a.workers, initializer=_init, initargs=(a.samples,)) as pool:
        for n, (b, g, f, r) in enumerate(pool.imap_unordered(_task, tasks, chunksize=4), 1):
            fwd[b, g], rev[b, g] = f, r
            if n % n_grid == 0:
                print(f"{n}/{len(tasks)} fits, {time.time() - t0:.0f} s", flush=True)
    np.savez(a.out, fwd=fwd, rev=rev, idx=idx, seed=a.seed, workers=a.workers, seconds=time.time() - t0)
    print(f"saved {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
