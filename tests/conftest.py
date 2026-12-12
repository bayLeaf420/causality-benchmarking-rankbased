"""Shared constants and fixtures for the test suite."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lkif_rank_causal_bench.oscillator.grid import params_tensor_from_ranges
from lkif_rank_causal_bench.oscillator.model import noise_covariance
from lkif_rank_causal_bench.oscillator.sampler import sample_oscillator_tensor, to_estimator_layout

MEAN_INIT = (1.0, 0.0, -1.3, 0.0)
SIGMA_INIT = (0.25, 0.25, 0.25, 0.25)
POINT = (0.5, 1.3, 0.4)  # (beta, K, mu) used for single-point checks
SMALL_GRID = {"beta": (0.3, 0.6, 2), "K": (0.8, 1.2, 2), "mu": (0.4, 0.7, 2)}
# structurally nonzero T(i -> j): exactly where A[j, i] != 0
NONZERO_ENTRIES = {(1, 0), (0, 1), (1, 1), (2, 1), (3, 2), (2, 3)}


def one_point(n_realisations: int, tau: tuple[float, float, int], key: int, **kw: object) -> np.ndarray:
    """Trajectories at POINT, shape (R, T, 4)."""
    p = jnp.asarray(POINT).reshape(1, 1, 1, 3)
    out = sample_oscillator_tensor(n_realisations, p, tau, MEAN_INIT, SIGMA_INIT, jax.random.key(key), **kw)  # type: ignore[arg-type]
    return np.asarray(out[:, 0, 0, 0])


@pytest.fixture(scope="session")
def coupling_ladder() -> np.ndarray:
    """40 realisations at four coupling strengths (beta 0.5, K 1.3), shape (4, 40, 4, 400)."""
    params = params_tensor_from_ranges({"beta": (0.5, 0.5, 1), "K": (1.3, 1.3, 1), "mu": (0.2, 2.0, 4)})
    out = sample_oscillator_tensor(
        40, params, (0.0, 40.0, 400), MEAN_INIT, SIGMA_INIT, jax.random.key(4), G=noise_covariance(0.1, 0.1)
    )
    return np.asarray(to_estimator_layout(out))


@pytest.fixture(scope="session")
def small_grid_params() -> jax.Array:
    """The 2 x 2 x 2 params tensor of SMALL_GRID."""
    return params_tensor_from_ranges(SMALL_GRID)
