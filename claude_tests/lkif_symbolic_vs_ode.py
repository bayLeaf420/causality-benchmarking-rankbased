import sys, time, pathlib, pickle
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import numpy as np
import sympy as sp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from scipy.linalg import expm
from lkif_rank_causal_bench.oscillator.model import make_system_matrix
from lkif_rank_causal_bench.lkif.flow import raw_flow, normalise_flow

SIG = (0.25, 0.25, 0.25, 0.25)
beta_v, K_v, mu_v, tau_v = 0.5, 1.3, 0.4, 0.5

# --- ODE/closed-form route (what lkif.py does) ---
A = np.asarray(make_system_matrix(beta_v, K_v, mu_v))
S0 = np.diag(np.asarray(SIG) ** 2)
E = expm(A * tau_v)
S = E @ S0 @ E.T
flow_num = np.asarray(raw_flow(jnp.asarray(A), jnp.asarray(S)))
norm_num = np.asarray(normalise_flow(jnp.asarray(flow_num)))

# --- symbolic route ---
info, sig_sym, mean, syms, msyms = pickle.load(
    open(REPO / 'results/symbolic_flow_cache.pkl', 'rb'))
tau, tau_0, beta, K, mu, s11, s22, s33, s44 = syms
subs = {tau_0: 0.0, s11: SIG[0], s22: SIG[1], s33: SIG[2], s44: SIG[3]}
t0 = time.time()
flow_sym = np.zeros((4, 4))
for i in range(4):
    for j in range(4):
        e = info[i, j].subs(subs)
        f = sp.lambdify((tau, beta, K, mu), e, modules='numpy', cse=True)
        flow_sym[i, j] = float(f(tau_v, beta_v, K_v, mu_v))
print(f"symbolic lambdify+eval of all 16 entries: {time.time()-t0:.1f}s", flush=True)

np.set_printoptions(precision=6, suppress=True)
print("raw flow, ODE route:\n", flow_num)
print("raw flow, symbolic route:\n", flow_sym)
print("max abs diff:", np.max(np.abs(flow_num - flow_sym)))
print("normalised (ODE route):\n", norm_num)
