# python seeds.py CODE problem seed  -> one row (chain seed varied, data fixed)
import sys, os, json, time
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
code, name, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.chdir(os.environ["SRB"]); sys.path[:0] = [code, os.getcwd()]
import srbench as S, sympy as sp, bench_unified as U, bench_suites as BS
X, y, Xt, yt, ft, truth, s = S.load(name, 0.0, 0); t = time.time(); _, d = U.fit(X, y, "normal", seed=seed); st = d["st"]
model = sp.sympify(BS.equation(st, X.shape[1]), locals={f"x{j + 1}": v for j, v in enumerate(s)})
print(json.dumps(dict(code=code.split("/")[-1], problem=name, seed=seed, secs=round(time.time() - t, 1), lp=round(st.lp, 2), bits=round(float(U.G.bits(st.trees, X.shape[1], U.G.SHARE)), 1), solved=bool(S.solved(truth, model)[0]), acc=bool(S.r2(yt, U.pred(st, Xt)) > .999), key=U.key(st)[:90])), flush=True)
