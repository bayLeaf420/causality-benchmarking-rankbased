"""The LKIF ground truth: flow formulas, moment-ODE integration, stationary route, truth arrays."""

from typing import Any

import diffrax
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from conftest import NONZERO_ENTRIES, POINT
from lkif_rank_causal_bench.config import ParameterGrid, SimulationConfig, SystemConfig
from lkif_rank_causal_bench.lkif.flow import normalise_flow, raw_flow
from lkif_rank_causal_bench.lkif.stationary import stationary_covariance, stationary_point
from lkif_rank_causal_bench.lkif.transient import check_precision, integrate_point, lkif_integral_grid, time_average
from lkif_rank_causal_bench.lkif.truth import lkif_truth
from lkif_rank_causal_bench.oscillator.grid import params_tensor_from_ranges
from lkif_rank_causal_bench.oscillator.model import NULL_ENTRY, TRUTH_ENTRY, make_system_matrix, noise_covariance
from lkif_rank_causal_bench.oscillator.sampler import propagator

TAU = (0.0, 1.0, 6)
SIGMA = (1.0, 1.0, 1.0, 1.0)
SPAN = TAU[1] - TAU[0]
A0 = make_system_matrix(0.5, 1.0, 0.4)


def test_raw_flow_diagonal_pattern_and_zero_variance_guard() -> None:
    """Diagonal of T equals diag(A); only the six structural entries are nonzero; Sigma[j,j] = 0 is safe."""
    Sigma = jnp.full((4, 4), 0.5) + jnp.eye(4)
    flow = np.asarray(raw_flow(A0, Sigma))
    assert np.allclose(np.diagonal(flow), np.diagonal(np.asarray(A0)))
    assert all((flow[i, j] != 0.0) == ((i, j) in NONZERO_ENTRIES) for i in range(4) for j in range(4))
    assert np.all(np.isfinite(np.asarray(raw_flow(A0, jnp.diag(jnp.array([1.0, 1.0, 0.0, 1.0]))))))


def test_normalised_flow_bounds_columns_noise_and_guards() -> None:
    """Entries in [0, 1], nonempty columns sum to 1, noise only lowers the flow, empty columns stay 0."""
    Sigma = jnp.full((4, 4), 0.4) + jnp.eye(4)
    flow = raw_flow(make_system_matrix(0.5, 1.3, 0.4), Sigma)
    n = np.asarray(normalise_flow(flow))
    assert np.all(n >= -1e-12) and np.all(n <= 1 + 1e-9)
    assert all(np.isclose(s, 1.0) for s in n.sum(axis=0) if s != 0.0)
    noisy = np.asarray(normalise_flow(flow, Sigma, noise_covariance(0.3, 0.3)))
    assert np.all(noisy <= n + 1e-12) and noisy[2, 1] < n[2, 1]
    single = np.asarray(normalise_flow(jnp.zeros((4, 4)).at[0, 0].set(3.0)))
    assert np.allclose(single[:, 1:], 0.0) and np.isclose(single[0, 0], 1.0)
    with pytest.raises(ValueError):
        normalise_flow(jnp.zeros((4, 4)), G=jnp.eye(4))


@pytest.mark.parametrize("q1, q2", [(0.0, 0.0), (0.2, 0.4)])
def test_covariance_ode_matches_closed_form(q1: float, q2: float) -> None:
    """dSigma/dt = A Sigma + Sigma A' + G integrates to P S0 P' + Q (G = 0: e^{At} S0 e^{A't})."""
    A = make_system_matrix(0.5, 1.3, 0.4)
    G = noise_covariance(q1, q2)

    def vf(t: Any, y: jax.Array, args: tuple[jax.Array, jax.Array]) -> jax.Array:
        """Covariance ODE."""
        return args[0] @ y + y @ args[0].T + args[1]

    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(vf),
        diffrax.Tsit5(),
        t0=0.0,
        t1=2.0,
        dt0=0.01,
        y0=jnp.diag(jnp.asarray(SIGMA) ** 2),
        args=(A, G),
        saveat=diffrax.SaveAt(t1=True),
        stepsize_controller=diffrax.PIDController(rtol=1e-10, atol=1e-12),
    )
    assert sol.ys is not None
    P, Q = (np.asarray(m) for m in propagator(A, G, 2.0))
    assert np.allclose(np.asarray(sol.ys[-1]), P @ np.diag(np.asarray(SIGMA) ** 2) @ P.T + Q, atol=1e-8)
    assert np.allclose(P, expm(np.asarray(A) * 2.0), atol=1e-10)


def test_point_integral_shape_pattern_and_zero_window() -> None:
    """One-point integral is finite 4x4, zero off the structural entries, and zero over an empty window."""
    params = jnp.array([0.5, 1.0, 0.4])
    out = np.asarray(integrate_point(params, TAU, SIGMA))
    assert out.shape == (4, 4) and np.all(np.isfinite(out))
    assert all(np.isclose(out[i, j], 0.0) for i in range(4) for j in range(4) if (i, j) not in NONZERO_ENTRIES)
    assert np.allclose(np.asarray(integrate_point(params, (0.0, 0.0, 2), SIGMA)), 0.0)


@pytest.mark.parametrize(
    "kwargs", [{}, {"G": noise_covariance(0.1, 0.1)}, {"beta2": 0.3}, {"G": noise_covariance(0.1, 0.1), "beta2": 0.3}]
)
def test_grid_integral_properties(small_grid_params: jax.Array, kwargs: dict[str, Any]) -> None:
    """Grid integral: finite, bounded by the window, matches one point, position columns saturate, null 0."""
    n = np.asarray(lkif_integral_grid(small_grid_params, TAU, SIGMA, **kwargs))
    assert n.shape == (2, 2, 2, 4, 4) and np.all(np.isfinite(n))
    assert np.all(n >= -1e-12) and np.all(n <= SPAN + 1e-6)
    corner = np.asarray(integrate_point(small_grid_params[0, 0, 0], TAU, SIGMA, **kwargs))
    assert np.allclose(n[0, 0, 0], corner, atol=1e-6)
    # a position column has one term (dx = v dt) and no noise, so it always saturates
    assert np.allclose(n[..., 1, 0], SPAN, atol=1e-6) and np.allclose(n[..., 3, 2], SPAN, atol=1e-6)
    assert np.allclose(n[..., NULL_ENTRY[0], NULL_ENTRY[1]], 0.0, atol=1e-12)
    truth = n[..., TRUTH_ENTRY[0], TRUTH_ENTRY[1]]
    assert np.all(truth > 0.0) and np.all(truth < SPAN) and np.ptp(truth) > 1e-3
    mean = np.asarray(time_average(jnp.asarray(n), TAU))
    assert np.all(mean >= -1e-12) and np.all(mean <= 1 + 1e-9)


def test_zero_noise_and_driver_column() -> None:
    """G = 0 equals no G; the driver column saturates only without noise and without driver damping."""
    p = params_tensor_from_ranges({"beta": (0.5, 0.5, 1), "K": (1.3, 1.3, 1), "mu": (0.8, 0.8, 1)})
    free = np.asarray(lkif_integral_grid(p, TAU, SIGMA))
    assert np.allclose(free, np.asarray(lkif_integral_grid(p, TAU, SIGMA, G=jnp.zeros((4, 4)))), atol=1e-12)
    assert np.isclose(free[0, 0, 0, 2, 3], SPAN, atol=1e-6)
    for kwargs in ({"G": noise_covariance(0.1, 0.1)}, {"beta2": 0.3}):
        assert np.asarray(lkif_integral_grid(p, TAU, SIGMA, **kwargs))[0, 0, 0, 2, 3] < SPAN - 1e-3  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "axis, ranges, sign",
    [
        (2, {"beta": (0.5, 0.5, 1), "K": (1.3, 1.3, 1), "mu": (0.1, 2.0, 6)}, 1),  # rises with coupling
        (0, {"beta": (0.1, 3.0, 6), "K": (1.3, 1.3, 1), "mu": (0.5, 0.5, 1)}, -1),  # falls with damping
    ],
)
def test_truth_trends(axis: int, ranges: dict[str, tuple[float, float, int]], sign: int) -> None:
    """Noise-free truth increases with mu and decreases with beta (unit initial variances)."""
    n = np.asarray(lkif_integral_grid(params_tensor_from_ranges(ranges), (0.0, 10.0, 2), SIGMA))
    truth = np.moveaxis(n[..., TRUTH_ENTRY[0], TRUTH_ENTRY[1]], axis, 0).ravel()
    assert np.all(sign * np.diff(truth) > 0), truth


def test_stationary_route() -> None:
    """Undamped driver has no stationary covariance; with damping it solves Lyapunov and gives a bounded flow."""
    with pytest.raises(ValueError, match="not strictly stable"):
        stationary_covariance(make_system_matrix(*POINT, beta2=0.0), noise_covariance(0.1, 0.1))
    A, G = make_system_matrix(*POINT, beta2=0.3), noise_covariance(0.1, 0.2)
    S = stationary_covariance(A, G)
    assert np.allclose(np.asarray(A) @ S + S @ np.asarray(A).T + np.asarray(G), 0.0, atol=1e-10)
    assert np.min(np.linalg.eigvalsh(S)) > 0
    n, _ = stationary_point(*POINT, G=np.asarray(G), beta2=0.3)
    assert np.all(n >= -1e-12) and np.all(n <= 1 + 1e-9)
    assert n[TRUTH_ENTRY] > 0.0 and np.isclose(n[NULL_ENTRY], 0.0)


@pytest.mark.parametrize("stationary", [False, True])
def test_truth_arrays(stationary: bool) -> None:
    """lkif_truth returns grid-shaped truth in (0, 1), an exactly-zero null, and full matrices."""
    sim = SimulationConfig(tau=(0.0, 30.0, 240), beta2=0.3 if stationary else 0.0, stationary=stationary)
    t = lkif_truth(SystemConfig(ParameterGrid(beta=(0.3, 1.5, 2), K=(0.8, 1.8, 2), mu=(0.3, 1.8, 2)), sim))
    assert t["truth"].shape == (2, 2, 2) and t["lkif_full"].shape == (2, 2, 2, 4, 4)
    assert np.all(t["truth"] > 0) and np.all(t["truth"] < 1) and np.ptp(t["truth"]) > 0.01
    assert np.allclose(t["truth_null"], 0.0, atol=1e-12)


def test_float32_tolerance_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tolerances below float32 epsilon raise in single precision instead of exhausting max_steps."""
    monkeypatch.setattr(jax.config, "read", lambda name: False)
    with pytest.raises(RuntimeError, match="below float32 epsilon"):
        check_precision(1e-6, 1e-9)
    check_precision(1e-3, 1e-5)
