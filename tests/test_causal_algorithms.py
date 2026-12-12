"""Causal algorithms: GC maths, the shared interface, TE vs GC, exact GC, the CCC adapter."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from conftest import POINT, one_point
from lkif_rank_causal_bench.causal_algorithms import CCC, CCM, PCMCI, REGISTRY, GrangerCausality, KraskovTE
from lkif_rank_causal_bench.causal_algorithms.base import CausalAlgorithm
from lkif_rank_causal_bench.causal_algorithms.ccc import rank_transform
from lkif_rank_causal_bench.causal_algorithms.granger import (
    design_matrix,
    gc_from_trials,
    residual_variance,
    var_order_bic,
)
from lkif_rank_causal_bench.causal_algorithms.granger_exact import population_gc
from lkif_rank_causal_bench.config import ParameterGrid, SimulationConfig
from lkif_rank_causal_bench.oscillator.model import TRUTH_ENTRY, make_system_matrix, noise_covariance
from lkif_rank_causal_bench.oscillator.sampler import propagator

SRC, TGT = TRUTH_ENTRY
IDX4 = np.arange(4)


def ar_pair(coupling: float, seed: int, n: int = 120_000) -> jax.Array:
    """y_t = 0.6 y_{t-1} + coupling x_{t-1} + noise with white x; returns (1, 2, n) as (y, x)."""
    rng = np.random.default_rng(seed)
    x, e = rng.normal(size=n), rng.normal(size=n)
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.6 * y[t - 1] + coupling * x[t - 1] + e[t]
    return jnp.asarray(np.stack([y, x])[None])


def test_design_matrix_lag_alignment() -> None:
    """Row t of the design holds lags 1..p of each chosen variable, realisations stacked."""
    R, V, T, p = 2, 3, 9, 2
    X = jnp.arange(R * V * T, dtype=jnp.float64).reshape(R, V, T)
    Z, Xn = np.asarray(design_matrix(X, [0, 2], p)), np.asarray(X)
    assert Z.shape == (R * (T - p), 2 * p)
    assert np.allclose(Z[0], [Xn[0, 0, 1], Xn[0, 0, 0], Xn[0, 2, 1], Xn[0, 2, 0]])
    assert np.allclose(Z[-1], [Xn[1, 0, T - 2], Xn[1, 0, T - 3], Xn[1, 2, T - 2], Xn[1, 2, T - 3]])


@pytest.mark.parametrize("coupling, expected", [(1.0, np.log(2.0)), (0.0, 0.0)])
def test_gc_matches_analytic_value(coupling: float, expected: float) -> None:
    """Bivariate GC of a driven AR(1) equals ln((c^2 sx^2 + sy^2) / sy^2), and 0 when uncoupled."""
    gc = float(
        gc_from_trials(ar_pair(coupling, seed=int(coupling)), target=0, source=1, p=1, cond=(), ensemble_demean=False)
    )
    assert abs(gc - expected) < 0.03


def test_full_model_residual_variance_is_Q() -> None:
    """Regressing a forced variable on the full lag-1 state leaves exactly the one-step noise Q."""
    G = noise_covariance(0.1, 0.1)
    x = jnp.asarray(np.transpose(one_point(80, (0.0, 40.0, 400), key=0, G=G), (0, 2, 1)))  # (R, 4, T)
    Xc = x - jnp.mean(x, axis=0, keepdims=True)
    _, Q = propagator(make_system_matrix(*POINT), G, 40.0 / 399)
    Z = design_matrix(Xc, [0, 1, 2, 3], 1)
    for v in (1, 3):
        var = float(residual_variance(Z, Xc[:, v, 1:].reshape(-1), 1e-10, True))
        assert np.isclose(var, float(Q[v, v]), rtol=0.05)


def test_gc_direction_coupling_and_arguments(coupling_ladder: np.ndarray) -> None:
    """GC > 0 forward, ~0 reverse, rises with coupling, conditional and bivariate finite; bad args raise."""
    gc = GrangerCausality(lag=2)
    fwd = gc.estimate(coupling_ladder, SRC, TGT, IDX4).values
    rev = gc.estimate(coupling_ladder, TGT, SRC, IDX4).values
    biv = GrangerCausality(lag=2, conditional=False).estimate(coupling_ladder, SRC, TGT, IDX4).values
    assert np.all(fwd > 0.01) and np.all(rev < 0.05) and np.all(fwd > 5 * rev)
    assert np.all(np.diff(fwd) > 0) and np.all(biv > 0)
    single = float(gc_from_trials(jnp.asarray(coupling_ladder[2]), TGT, SRC, 2))
    assert np.isclose(fwd[2], single, rtol=1e-6)
    X0 = jnp.asarray(coupling_ladder[0])
    with pytest.raises(ValueError, match="n_realisations > 1"):
        gc_from_trials(X0[:1], TGT, SRC, 2)
    with pytest.raises(ValueError, match="lag order"):
        gc_from_trials(X0, TGT, SRC, 0)
    with pytest.raises(ValueError, match="must differ"):
        gc_from_trials(X0, 1, 1, 2)
    assert var_order_bic(X0, max_p=4)[0] == 1  # the data are an exact VAR(1)


def test_gaussian_te_is_half_gc_and_kraskov_tracks_it(coupling_ladder: np.ndarray) -> None:
    """The derived Gaussian TE is GC/2; Kraskov TE orders the coupling ladder the same way."""
    gc = GrangerCausality(lag=2, gaussian_te_key="te_gaussian")
    est = gc.estimate(coupling_ladder, SRC, TGT, IDX4)
    assert np.allclose(gc.derived(est)["te_gaussian"], est.values / 2)
    te = KraskovTE(threads=1).estimate(coupling_ladder, SRC, TGT, IDX4).values
    assert np.all(np.diff(te) > 0) and np.all(te > 0)


@pytest.mark.parametrize(
    "algorithm, resolves_direction",
    [
        (GrangerCausality(), True),
        (KraskovTE(threads=1), True),
        (CCC(past=200, present=20, jump=50), True),
        (PCMCI(workers=1), True),
        # CCM cross-maps well both ways under strong forcing (generalised synchrony),
        # and its reverse skill is the larger one here, as on the benchmark grids
        (CCM(workers=1), False),
    ],
    ids=lambda a: getattr(a, "name", ""),
)
def test_shared_interface_and_direction(
    algorithm: CausalAlgorithm, resolves_direction: bool, coupling_ladder: np.ndarray
) -> None:
    """estimate_both gives one finite value per point and direction; forward wins where the method can tell."""
    fwd, rev = algorithm.estimate_both(coupling_ladder[-1:], SRC, TGT, np.array([3]))
    assert rev is not None and fwd.values.shape == (1,) and rev.values.shape == (1,)
    assert np.all(np.isfinite(fwd.values)) and np.all(np.isfinite(rev.values))
    assert (fwd.values[0] > rev.values[0]) == resolves_direction
    assert REGISTRY[algorithm.name] is type(algorithm)


def test_ccc_adapter_chunking_subsets_and_per_realisation(coupling_ladder: np.ndarray) -> None:
    """CCC averages its per-realisation values, ignores the chunk size and honours n_realisations."""
    X = coupling_ladder[:, :4]
    a, _ = CCC(past=200, present=20, jump=50, chunk=2).estimate_both(X, SRC, TGT, IDX4)
    b, _ = CCC(past=200, present=20, jump=50, chunk=12).estimate_both(X, SRC, TGT, IDX4)
    assert a.per_realisation is not None and b.per_realisation is not None and a.per_realisation.shape == (4, 4)
    assert np.array_equal(a.per_realisation, b.per_realisation)
    assert np.allclose(a.values, a.per_realisation.mean(axis=1))
    sub, _ = CCC(past=200, present=20, jump=50, n_realisations=2).estimate_both(X, SRC, TGT, IDX4)
    assert sub.per_realisation is not None and sub.per_realisation.shape == (4, 2)


def test_rank_transform_gives_equal_frequency_ccc_bins() -> None:
    """Ranked series fill CCC's own equal-width bins evenly, keep shape and dtype, and ignore monotone maps."""
    from algorithms.ccc.ETC_helpers import bin_timeseries

    x = np.random.default_rng(0).lognormal(sigma=1.5, size=(2, 2, 800)).astype(np.float32)
    r = rank_transform(x)
    assert r.shape == x.shape and r.dtype == np.float32 and 0 < r.min() and r.max() == 1
    raw = np.bincount(np.asarray(bin_timeseries(jnp.asarray(x[0, 0]), 800, 8)), minlength=8)
    ranked = np.bincount(np.asarray(bin_timeseries(jnp.asarray(r[0, 0]), 800, 8)), minlength=8)
    assert raw.max() > 400 and ranked.max() - ranked.min() <= 2
    assert np.array_equal(rank_transform(np.log(x)), r)
    ties = rank_transform(np.array([[[1.0, 1.0, 2.0, 3.0]]], dtype=np.float32))
    assert np.allclose(ties, [[[0.375, 0.375, 0.75, 1.0]]])


@pytest.mark.parametrize("rank", [False, True])
def test_ccc_device_path_matches_in_process(coupling_ladder: np.ndarray, rank: bool) -> None:
    """gpu_batch > 0 gives the in-process values in both directions, also when padding the last batch."""
    X = coupling_ladder[:, :3]
    kw = dict(past=200, present=20, jump=50, rank=rank)
    a, ar = CCC(**kw).estimate_both(X, SRC, TGT, IDX4)
    b, br = CCC(**kw, gpu_batch=5).estimate_both(X, SRC, TGT, IDX4)  # 4 x 3 = 12 pairs: batches of 5, 5, 2
    assert a.per_realisation is not None and b.per_realisation is not None and ar is not None and br is not None
    assert b.per_realisation.shape == (4, 3)
    assert np.array_equal(a.per_realisation, b.per_realisation)
    assert np.array_equal(ar.per_realisation, br.per_realisation)


@pytest.mark.parametrize(
    "grid, sim, ccc, expected",
    [
        ({}, {"tau": (0.0, 150.0, 1500)}, {"past": 90, "present": 90, "jump": 90}, "not much smaller"),
        ({}, {}, {"bins": 32}, "joint symbols"),
        ({"K": (0.4, 2.2, 5)}, {}, {}, "K_min"),
        ({"mu": (0.25, 2.25, 5)}, {}, {}, "mu_min"),
        (
            {"K": (1.0, 2.2, 5)},
            {"tau": (0.0, 60.0, 600)},
            {"past": 50, "present": 20, "jump": 50},
            "periods of the slowest",
        ),
        ({}, {"tau": (0.0, 10.0, 100)}, {"past": 200, "present": 20}, "exceeds n_time"),
        ({}, {"tau": (0.0, 30.0, 300)}, {"past": 200, "present": 20, "jump": 50}, "window(s) fit"),
        ({}, {}, {}, None),
    ],
)
def test_ccc_window_warnings(
    grid: dict[str, tuple[float, float, int]], sim: dict[str, object], ccc: dict[str, int], expected: str | None
) -> None:
    """Each bad CCC geometry or grid region gets its warning; the default configuration gets none."""
    msgs = " ".join(CCC(**ccc).window_warnings(ParameterGrid(**grid), SimulationConfig(**sim)))  # type: ignore[arg-type]
    assert (expected in msgs) if expected else msgs == ""


def test_exact_gc_reverse_is_zero_and_forward_positive() -> None:
    """The model's exact GC is positive forward and zero (to rounding) in the uncoupled direction."""
    A, G = make_system_matrix(*POINT), noise_covariance(0.1, 0.1)
    P, Q = (np.asarray(m) for m in propagator(A, G, 0.1))
    S0 = np.diag(np.full(4, 0.25**2))
    assert population_gc(P, Q, S0, SRC, TGT, 300) > 0
    assert abs(population_gc(P, Q, S0, TGT, SRC, 300)) < 1e-10


def test_ccm_per_realisation_values(coupling_ladder: np.ndarray) -> None:
    """CCM keeps one skill per realisation in each direction, and its value is their mean."""
    fwd, rev = CCM(workers=1).estimate_both(coupling_ladder[:2, :5], SRC, TGT, np.arange(2))
    assert rev is not None and fwd.per_realisation is not None and rev.per_realisation is not None
    assert fwd.per_realisation.shape == (2, 5) and rev.per_realisation.shape == (2, 5)
    assert np.allclose(fwd.values, fwd.per_realisation.mean(axis=1))
    assert np.allclose(rev.values, rev.per_realisation.mean(axis=1))
