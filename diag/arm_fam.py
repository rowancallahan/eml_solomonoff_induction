"""One set of the auditor's family block (open development seeds 810,000-810,999 only), one arm.   usage: GAUDIT= python diag/arm_fam.py NAME CODEDIR SEED F
false = non-linear roots (or an exp output) whose set of inputs is not that of any mild term of the truth; errors relative to the variance of the noiseless target, capped at 1."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, numpy as np
name, code, s, F = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4]); assert 810_000 <= s < 811_000; sys.path[0] = code; import bench_unified as U, model as M, infer as I; assert all(m.__file__.startswith(code + "/") for m in (U, M, I)); sys.path.append(os.environ["GAUDIT"] + "/audit"); import family as FA
D = FA.draw(s); T = D["meta"]["terms"]; t = time.time(); d = U.fit(D["X"], D["y"], "normal", budget=.92 * 120 * F, seed=s, max_gb=8)[1]; secs = time.time() - t; st = d["st"]
xv = lambda e: {e[1]} if e[0] == "x" else set().union(*map(xv, M.kids(e))); mild = [set(q["inputs"]) for q in T if q["kind"] != "lin"]; sym = [e for e in st.trees if e[0] != "x"]; false = sum(xv(e) not in mild for e in sym) + st.top
def err(X, f): mu = U.pred(st, X); return float(min(1, np.mean((mu - f) ** 2) / f.var())) if np.isfinite(mu).all() else 1.
print(json.dumps(dict(seed=s, arm=name, secs=round(secs / F, 1), F=F, p=D["meta"]["p"], N=D["meta"]["N"], noise=D["meta"]["noise"], cell=D["meta"]["cell"], lp=d["st0"].lp, key=U.key(st), n_sym=len(sym), false=false, lin_true=len({j for e in st.trees if e[0] == "x" for j in [e[1]]} & {q["inputs"][0] for q in T if q["kind"] == "lin"}), mse_in=err(D["Xt"], D["ft"]), mse_ex=err(D["Xe"], D["fe"])), default=lambda o: o.item()), flush=True)
