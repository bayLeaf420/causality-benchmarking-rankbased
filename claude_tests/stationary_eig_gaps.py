"""Why the stationary grid's samples differ between machines: near-equal eigenvalues of the stationary covariance.

psd_sqrt takes the eigendecomposition of the stationary covariance S to draw the initial state; where two
eigenvalues (nearly) coincide the eigenvectors are not unique, so another CPU/LAPACK may return a rotated
basis: a different but equally valid initial state. Prints the smallest relative eigenvalue gap per point.

    python claude_tests/stationary_eig_gaps.py
"""

import jax.numpy as jnp
import numpy as np

from lkif_rank_causal_bench.config import load_run_config
from lkif_rank_causal_bench.oscillator.grid import params_tensor
from lkif_rank_causal_bench.oscillator.model import make_system_matrix, noise_covariance
from lkif_rank_causal_bench.oscillator.sampler import discrete_lyapunov, propagator

system = load_run_config("configs/no_demean/stationary.yaml").system
sim = system.simulation
dt = (sim.tau[1] - sim.tau[0]) / (sim.tau[2] - 1)
G = jnp.asarray(noise_covariance(sim.q1, sim.q2))
P = np.asarray(params_tensor(system.grid)).reshape(-1, 3)
gaps = []
for b, K, mu in P:
    Pm, Q = propagator(make_system_matrix(b, K, mu, sim.beta2), G, dt)
    w = np.sort(np.linalg.eigvalsh(np.asarray(discrete_lyapunov(Pm, Q))))
    gaps.append(np.min(np.diff(w) / w[1:]))
gaps = np.array(gaps)
print(f"smallest relative eigenvalue gap: min {gaps.min():.1e}, median {np.median(gaps):.1e}")
print(f"points with gap < 1e-3: {np.sum(gaps < 1e-3)} of {gaps.size}; < 1e-6: {np.sum(gaps < 1e-6)}")
for i in (0, 53, 107, 161, 215):
    print(f"point {i:3d} (beta, K, mu) = {np.round(P[i], 2)}: gap {gaps[i]:.1e}")
