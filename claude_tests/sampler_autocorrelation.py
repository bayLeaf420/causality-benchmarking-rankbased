"""Does the sampler produce series with the correct lag structure?

History: the original sampler drew an independent Gaussian from
N(m(t), Sigma(t)) at every time point. The *raw* series then looked strongly
autocorrelated (lag-1 ~ 0.95) purely because the deterministic mean trajectory
m(t) is smooth, while the fluctuation about that mean had lag-1 ~ 0.02, i.e. it
was white noise. That is the diagnostic that caught the bug: separating the raw
autocorrelation from the fluctuation's.

This version checks the fixed sampler, which propagates one initial draw
through the exact discrete process x_{k+1} = P x_k + eps. The fluctuation's
lag-1 autocorrelation now has a prediction to meet:

    E[dx_{k+1} dx_k^T] = P Sigma_k   =>   rho_i = (P Sigma_k)_ii
                                                  / sqrt(Sigma_{k+1,ii} Sigma_{k,ii})

The original script imported `sampling._lambdify_oscillator`, which no longer
exists -- it was part of the sympy-based sampler that was replaced.
"""
import sys, pathlib
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from lkif_rank_causal_bench.oscillator.model import make_system_matrix, noise_covariance
from lkif_rank_causal_bench.oscillator.sampler import propagator, sample_oscillator_tensor

TAU = (0.0, 40.0, 400)
MEAN = (1.0, 0.0, -1.3, 0.0)
SIG = (0.25, 0.25, 0.25, 0.25)
POINT = (0.5, 1.3, 0.8)
R = 4000
NAMES = ("x1", "v1", "x2", "v2")

G = noise_covariance(0.1, 0.1)
params = jnp.asarray(POINT).reshape(1, 1, 1, 3)
out = sample_oscillator_tensor(R, params, TAU, MEAN, SIG, jax.random.key(0), G=G)
x = np.asarray(out[:, 0, 0, 0])                  # (R, T, 4)
print(f"sampled {x.shape[0]} realisations x {x.shape[1]} steps at {POINT}")

dt = (TAU[1] - TAU[0]) / (TAU[2] - 1)
A = make_system_matrix(*POINT)
P, Q = propagator(A, G, dt)
P_np, Q_np = np.asarray(P), np.asarray(Q)

# single realisation, autocorrelation of the raw series vs of the fluctuation
one = x[0]
mean_traj = x.mean(axis=0)
fluct = one - mean_traj

print("\nlag-1 autocorrelation, one realisation:")
print(f"{'var':>5}{'raw series':>13}{'fluctuation':>14}{'predicted':>12}")
k = x.shape[1] // 2                              # mid-window reference step
Sigma_k = np.cov(x[:, k, :], rowvar=False)
Sigma_k1 = np.cov(x[:, k + 1, :], rowvar=False)
cross = P_np @ Sigma_k
for i in range(4):
    raw = np.corrcoef(one[:-1, i], one[1:, i])[0, 1]
    flu = np.corrcoef(fluct[:-1, i], fluct[1:, i])[0, 1]
    pred = cross[i, i] / np.sqrt(Sigma_k1[i, i] * Sigma_k[i, i])
    print(f"{NAMES[i]:>5}{raw:>+13.3f}{flu:>+14.3f}{pred:>+12.3f}")

# the ensemble version of the same quantity, which is what the prediction is for
print("\nlag-1 autocorrelation from the ensemble at the mid-window step:")
print(f"{'var':>5}{'empirical':>12}{'predicted':>12}")
centred_k = x[:, k, :] - x[:, k, :].mean(axis=0)
centred_k1 = x[:, k + 1, :] - x[:, k + 1, :].mean(axis=0)
for i in range(4):
    emp = np.mean(centred_k1[:, i] * centred_k[:, i]) / np.sqrt(
        np.var(centred_k1[:, i]) * np.var(centred_k[:, i]))
    pred = cross[i, i] / np.sqrt(Sigma_k1[i, i] * Sigma_k[i, i])
    print(f"{NAMES[i]:>5}{emp:>+12.4f}{pred:>+12.4f}")

# the exactness check: every realisation must obey the propagator
resid = x[:, 1:, :] - np.einsum("ij,rtj->rti", P_np, x[:, :-1, :])
print(f"\nresidual x_(k+1) - P x_k:")
print(f"   max |residual| over all realisations and steps: "
      f"{np.max(np.abs(resid)):.4f}")
print(f"   empirical residual cov diag: "
      f"{np.array2string(np.cov(resid.reshape(-1, 4), rowvar=False).diagonal(), precision=6)}")
print(f"   Q diag (analytic)          : "
      f"{np.array2string(Q_np.diagonal(), precision=6)}")
print("\nFor reference, the old per-timepoint sampler gave fluctuation lag-1 of")
print("+0.022 / +0.036 / +0.026 / -0.011 for the four variables: white noise.")
