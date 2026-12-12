import sys, time, pathlib
import sys, time, pickle
REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
import sympy as sp

info, sig, mean, syms, msyms = pickle.load(
    open(REPO / 'results/symbolic_flow_cache.pkl', 'rb'))
tau, tau_0, beta, K, mu, s11, s22, s33, s44 = syms
subs = {tau_0: 0.0, s11: 0.25, s22: 0.25, s33: 0.25, s44: 0.25}
for (i, j) in [(3, 2), (2, 1)]:
    e = info[i, j].subs(subs)
    t0 = time.time()
    f = sp.lambdify((tau, beta, K, mu), e, modules='numpy', cse=True)
    t1 = time.time()
    print(f"({i},{j}) len={len(str(info[i,j]))} lambdify={t1-t0:.1f}s val={f(0.5,0.5,1.3,0.4)}", flush=True)
