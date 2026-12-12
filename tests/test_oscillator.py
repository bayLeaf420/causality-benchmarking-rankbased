"""Model matrices, parameter grid and the exact VAR(1) sampler."""

# The regression these guard: an earlier sampler drew an independent Gaussian per
# time point, so trajectories had no lag structure (fluctuation lag-1 rho ~ 0.02).

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.linalg import expm

from conftest import MEAN_INIT, POINT, SIGMA_INIT, SMALL_GRID, one_point
from lkif_rank_causal_bench.config import ParameterGrid, SimulationConfig
from lkif_rank_causal_bench.lkif.stationary import stationary_covariance
from lkif_rank_causal_bench.oscillator.grid import flatten_grid, params_tensor_from_ranges
from lkif_rank_causal_bench.oscillator.model import make_system_matrix, noise_covariance
from lkif_rank_causal_bench.oscillator.sampler import (
    propagator,
    psd_sqrt,
    sample_grid,
    sample_oscillator_tensor,
    to_estimator_layout,
)

TAU = (0.0, 10.0, 200)
DT = (TAU[1] - TAU[0]) / (TAU[2] - 1)


def test_system_matrix_structure() -> None:
    """A carries damping, coupling -mu K^2 and the driver's restoring force in the right slots."""
    A = make_system_matrix(0.5, 1.0, 0.4)
    assert A.shape == (4, 4)
    assert jnp.isclose(A[1, 2], -0.4) and jnp.isclose(A[1, 1], -0.5) and jnp.isclose(A[3, 2], -1.0)
    assert jnp.allclose(A[0], jnp.array([0.0, 1.0, 0.0, 0.0]))
    assert jnp.allclose(A[2], jnp.array([0.0, 0.0, 0.0, 1.0]))


def test_params_tensor_order_and_flatten(small_grid_params: jax.Array) -> None:
    """Tensor uses ij indexing (p[i,j,k] = beta_i, K_j, mu_k) and flattens in C order."""
    p = small_grid_params
    assert p.shape == (2, 2, 2, 3)
    for axis, name in enumerate(("beta", "K", "mu")):
        idx = [0, 0, 0]
        idx[axis] = slice(None)  # type: ignore[call-overload]
        assert jnp.allclose(p[tuple(idx) + (axis,)], jnp.linspace(*SMALL_GRID[name]))
    flat = flatten_grid(p)
    assert flat.shape == (8, 3) and jnp.allclose(flat[1], p[0, 0, 1]) and jnp.allclose(flat[2], p[0, 1, 0])


@pytest.mark.parametrize("q1, q2", [(0.1, 0.1), (0.3, 0.7), (0.0, 0.0)])
def test_propagator_matches_expm_and_quadrature(q1: float, q2: float) -> None:
    """P = exp(A dt); Q equals the integral of e^{As} G e^{A's}, symmetric and PSD (0 when G = 0)."""
    A = np.asarray(make_system_matrix(*POINT))
    G = np.asarray(noise_covariance(q1, q2))
    P, Q = (np.asarray(m) for m in propagator(jnp.asarray(A), jnp.asarray(G), 0.05))
    assert np.allclose(P, expm(A * 0.05), atol=1e-12)
    s = np.linspace(0.0, 0.05, 2001)
    Q_quad = np.trapezoid(np.stack([expm(A * si) @ G @ expm(A.T * si) for si in s]), s, axis=0)
    assert np.allclose(Q, Q_quad, rtol=1e-6, atol=1e-18)
    assert np.allclose(Q, Q.T, atol=1e-14) and np.min(np.linalg.eigvalsh(Q)) > -1e-14


def test_Q_is_full_rank_and_psd_sqrt_reconstructs() -> None:
    """Velocity noise diffuses into position (Q[0,0] ~ q1 dt^3/3), and psd_sqrt(Q) squares back to Q."""
    A = make_system_matrix(*POINT)
    _, Q = propagator(A, noise_covariance(0.1, 0.1), 0.1)
    Qn = np.asarray(Q)
    assert np.linalg.matrix_rank(Qn) == 4 and np.isclose(Qn[0, 0], 0.1 * 0.1**3 / 3, rtol=0.05)
    for G in (noise_covariance(0.1, 0.1), jnp.zeros((4, 4)), noise_covariance(0.0, 1.0)):
        _, Q = propagator(A, G, 0.025)
        L = psd_sqrt(Q)
        assert np.all(np.isfinite(np.asarray(L))) and np.allclose(np.asarray(L @ L.T), np.asarray(Q), atol=1e-18)


def test_sampler_shape_reproducibility_independence_and_layout(small_grid_params: jax.Array) -> None:
    """Shape and finiteness, identical draws for one key, distinct realisations, layout indexing."""
    p, G = small_grid_params, noise_covariance(0.1, 0.1)
    a = sample_oscillator_tensor(4, p, TAU, MEAN_INIT, SIGMA_INIT, jax.random.key(42), G=G)
    b = sample_oscillator_tensor(4, p, TAU, MEAN_INIT, SIGMA_INIT, jax.random.key(42), G=G, burn_in=0)
    assert a.shape == (4, 2, 2, 2, TAU[2], 4) and bool(jnp.all(jnp.isfinite(a)))
    assert jnp.array_equal(a, b)
    assert all(not jnp.allclose(a[0], a[r]) for r in range(1, 4))
    X = to_estimator_layout(a)
    assert X.shape == (8, 4, 4, TAU[2])
    assert jnp.allclose(X[0, 1, 2], a[1, 0, 0, 0, :, 2]) and jnp.allclose(X[2, 0, 3], a[0, 0, 1, 0, :, 3])


def test_block_size_only_changes_rounding(small_grid_params: jax.Array) -> None:
    """Realisations drawn in blocks equal one call (same keys) up to float rounding."""
    G = noise_covariance(0.1, 0.1)
    args = (20, small_grid_params, (0, 30, 300), MEAN_INIT, SIGMA_INIT, jax.random.key(3))
    a = np.asarray(sample_oscillator_tensor(*args, G=G, realisation_block=100))
    b = np.asarray(sample_oscillator_tensor(*args, G=G, realisation_block=6))
    assert np.allclose(a, b, rtol=0, atol=1e-12)


def test_sample_grid_matches_explicit_sampler() -> None:
    """The config-driven sampler gives the same values as the explicit-tensor sampler."""
    grid, sim = ParameterGrid(**SMALL_GRID), SimulationConfig(tau=TAU, n_realisations=3, sample_dtype="float64")
    X = sample_grid(grid, sim)
    ref = to_estimator_layout(
        sample_oscillator_tensor(
            3,
            params_tensor_from_ranges(SMALL_GRID),
            TAU,
            sim.mean_init,
            sim.sigma_init,
            jax.random.key(0),
            G=noise_covariance(sim.q1, sim.q2),
        )
    )
    assert np.array_equal(X, np.asarray(ref))


def test_trajectories_follow_the_propagator_exactly() -> None:
    """With G = 0 every realisation obeys x_{k+1} = P x_k (the old sampler failed this)."""
    x = one_point(4, TAU, key=1)
    P = np.asarray(propagator(make_system_matrix(*POINT), jnp.zeros((4, 4)), DT)[0])
    assert np.allclose(np.einsum("ij,rtj->rti", P, x[:, :-1]), x[:, 1:], atol=1e-9)


def test_fluctuations_are_autocorrelated_and_residuals_white() -> None:
    """Fluctuation about the ensemble mean keeps its lag structure; x_{k+1} - P x_k is white with cov Q."""
    x = one_point(64, TAU, key=3, G=noise_covariance(0.05, 0.05))
    r = x[0] - x.mean(axis=0)
    assert all(np.corrcoef(r[:-1, v], r[1:, v])[0, 1] > 0.5 for v in range(4))
    G = noise_covariance(0.2, 0.3)
    x = one_point(80, TAU, key=11, G=G)
    P, Q = (np.asarray(m) for m in propagator(make_system_matrix(*POINT), G, DT))
    resid = x[:, 1:] - np.einsum("ij,rtj->rti", P, x[:, :-1])
    emp = np.cov(resid.reshape(-1, 4), rowvar=False)
    for v in (1, 3):
        assert np.isclose(emp[v, v], Q[v, v], rtol=0.1)
        assert abs(np.corrcoef(resid[:, :-1, v].ravel(), resid[:, 1:, v].ravel())[0, 1]) < 0.05


@pytest.mark.parametrize("q", [0.1, 0.0])
def test_ensemble_covariance_matches_moments(q: float) -> None:
    """Sampler marginals equal P S0 P' + Q, the covariance the LKIF truth is built on."""
    tau = (0.0, 4.0, 60)
    G = noise_covariance(q, q)
    x = one_point(6000, tau, key=5, G=G)
    P, Q = (np.asarray(m) for m in propagator(make_system_matrix(*POINT), G, tau[1]))
    analytic = P @ np.diag(np.asarray(SIGMA_INIT) ** 2) @ P.T + Q
    assert np.allclose(np.cov(x[:, -1], rowvar=False), analytic, atol=0.12 * np.max(np.abs(analytic)))


def test_stationary_sampling_and_burn_in_reach_the_lyapunov_covariance(small_grid_params: jax.Array) -> None:
    """stationary_init starts at Sigma_inf (needs beta2 > 0); a long burn-in reaches it too."""
    G = noise_covariance(0.2, 0.2)
    with pytest.raises(ValueError, match="stationary_init requires beta2"):
        sample_oscillator_tensor(
            2, small_grid_params, TAU, MEAN_INIT, SIGMA_INIT, jax.random.key(0), G=G, stationary_init=True
        )
    S_inf = stationary_covariance(make_system_matrix(*POINT, 0.3), G)
    scale = np.max(np.abs(S_inf))
    x = one_point(6000, (0.0, 10.0, 50), key=17, G=G, beta2=0.3, stationary_init=True)
    for t in (0, -1):
        assert np.allclose(np.cov(x[:, t], rowvar=False), S_inf, atol=0.12 * scale)
    assert np.allclose(x[:, 0].mean(axis=0), 0.0, atol=0.1 * np.sqrt(scale))
    x = one_point(800, (0.0, 10.0, 50), key=19, G=G, beta2=0.3, burn_in=500)
    assert np.allclose(np.cov(x[:, 0], rowvar=False), S_inf, atol=0.2 * scale)
