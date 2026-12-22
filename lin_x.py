"""linreg on x only: boom, susier_Lp, lasso_x with full equation and held-out error. usage: python lin_x.py  (4 processes, 120 s per fit)
equation = the single model (boom / susieR: PIP > .5, posterior-mean coefficients, intercept by mean residual, as bl_grid.m_lin); rel_mae(_ex) = its MAE against the noise-free target / that of median(y_train),
on grid_mae.data's in-range and extrapolation points. rel_mae_avg(_ex) = the package's default prediction (boom: posterior mean over draws; susieR: coef(fit); LassoCV: predict)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, shutil, tempfile, threading, signal, subprocess, multiprocessing.pool, numpy as np
import bl_ref, grid_mae as GM, lin_grid as L
def rfit(m, X, y):  # bl_ref's R call, plus the intercept and every coefficient of the same fit
    d = tempfile.mkdtemp(); X.ravel(order="F").tofile(f"{d}/X"); y.tofile(f"{d}/y"); N, K = X.shape
    a0 = dict(boom="mean(f$beta[-(1:500), 1])", susier_Lp="coef(f)[1]")[m]
    code = f'N<-{N}; K<-{K}; X<-matrix(readBin("{d}/X","double",N*K),N,K); y<-readBin("{d}/y","double",N); {bl_ref.R[m]}; writeLines(sprintf("%.17g", c({a0}, b)), "{d}/b"); writeLines(as.character(s-1), "{d}/s")'
    subprocess.run([bl_ref.RS, "-e", code], check=True); w = np.loadtxt(f"{d}/b"); S = np.array(open(f"{d}/s").read().split(), int); assert len(w) == K + 1
    c = np.zeros(K); c[S] = w[1:][S]; return float(np.mean(y - X @ c)), c, float(w[0]), w[1:]
def one(case, seed, m):
    X, y, pts = GM.data("linreg", case, int(seed)); kill = lambda: (print("TIMEOUT", flush=True), os.killpg(0, signal.SIGKILL)); w = threading.Timer(120, kill); w.daemon = True; w.start(); t = time.time()
    if m == "lasso_x": from sklearn.linear_model import LassoCV; f = LassoCV(cv=5, n_jobs=1, random_state=int(seed)).fit(X, y); c = f.coef_; a = float(f.intercept_); a0, b = a, c
    else: a, c, a0, b = rfit(m, X, y)
    secs = round(time.time() - t, 1); w.cancel(); med = np.median(y); S = np.flatnonzero(c); xs = L.B.F.SYM(X.shape[1])
    err = lambda a, c: [float(np.abs(a + Z @ c - f).mean() / np.abs(med - f).mean()) for Z, f in pts]; e, ea = err(a, c), err(a0, b)
    info = L.data("linreg", case, int(seed))[2]
    return dict(suite="linreg", case=case, seed=int(seed), method=m, budget=120, secs=secs, exact=int({xs[j] for j in S} == info["true"]), maxerr=float(np.abs(a + info["Xt"] @ c - info["ft"]).max() / np.abs(info["ft"]).max()),
                expr=" + ".join([repr(a)] + [f"{float(c[j])!r}*x{j + 1}" for j in S]), status="ok" if len(S) else "empty", nfeat=len(S), rel_mae=e[0], rel_mae_ex=e[1], rel_mae_avg=ea[0], rel_mae_avg_ex=ea[1])
def go(j):
    d = tempfile.mkdtemp(); r = subprocess.run(["timeout", "-s", "KILL", "300", sys.executable, "lin_x.py", *map(str, j)], capture_output=True, text=True, env=os.environ | dict(TMPDIR=d)); shutil.rmtree(d)
    if r.returncode == 0: return json.loads(r.stdout.strip().split("\n")[-1])
    assert "TIMEOUT" in r.stdout, (j, r.stderr[-2000:]); case, seed, m = j
    return dict(suite="linreg", case=case, seed=seed, method=m, budget=120, secs=120, exact=0, maxerr=None, expr="", status="timeout", rel_mae=1., rel_mae_ex=1., rel_mae_avg=1., rel_mae_avg_ex=1.)  # grid_mae: a failure scores 1
if __name__ == "__main__":
    if len(sys.argv) > 1: print(json.dumps(one(*sys.argv[1:]))); sys.exit()
    J = [(c, s, m) for c, s in L.keys("linreg") for m in ("boom", "susier_Lp", "lasso_x")]
    with multiprocessing.pool.ThreadPool(4) as P: R = P.map(go, J, chunksize=1)
    for pkg, ms in (("boom", ["boom"]), ("susier", ["susier_Lp"]), ("lasso", ["lasso_x"])):
        fn = f"results/grid_{pkg}_linreg.jsonl"; old = [json.loads(l) for l in open(fn)]; keep = [r for r in old if r["method"] not in ms]; new = [r for r in R if r["method"] in ms]
        for m in ms: x = [r for r in new if r["method"] == m]; o = [r for r in old if r["method"] == m]; print(m, "exact", sum(r["exact"] for r in x), "/", len(x), "old", sum(r["exact"] for r in o), "/", len(o), "status", {s: sum(r["status"] == s for r in x) for s in ("ok", "empty", "timeout")}, "median rel_mae", np.median([r["rel_mae"] for r in x]), "avg", np.median([r["rel_mae_avg"] for r in x]))
        open(fn, "w").write("".join(json.dumps(r) + "\n" for r in keep + new))
