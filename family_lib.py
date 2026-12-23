"""Term library for the linear packages on the family blocks (audit/family.py, notes/family_plan.md). Development seeds only.
usage: HOST_FACTOR=f python family_lib.py run FIRST N OUT.jsonl (resumes) | one SEED METHOD(lasso|susie|boom) ARM(x|lib) SECONDS
Arms: x = the inputs alone. lib = x, x^2, x^3, sin(w x), cos(w x) (w = .5, 1, .. 4) for all inputs; log x, 1/x for inputs positive in the training data;
products x_i x_j (i < j) and ratios x_i / x_j (i != j, x_j positive) among 30 inputs: taken alternately from (a) nonzero |coef| of LassoCV on standardized x and (b) |corr(x_j, y)|, (a) first, no repeats. No truth is used.
lasso: LassoCV(cv=5) on standardized columns, min and one-SE alpha, equation = least squares on the selected terms. susie: susie(X, y) defaults (L = 10). boom: lm.spike(y ~ X, niter=3000), default prior, 500 burn-in.
susie / boom: terms with inclusion > .5; equation = their posterior means, intercept by mean residual; equation_ls = least squares on them.
Time (screening and library building included): 120 reference s x HOST_FACTOR, 1 thread, 8 GB address space. 4 processes (boom: 2, memory)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, signal, shutil, tempfile, threading, resource, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit")); import family
RS, WS, MEM = os.path.expanduser("~/miniconda/envs/ref/bin/Rscript"), np.arange(1, 9) / 2, 8 * 2 ** 30
R = dict(susie="library(susieR); f <- susie(X, y); p <- f$pip; b <- coef(f)[-1]",
         boom="library(BoomSpikeSlab); f <- lm.spike(y ~ X, niter=3000, ping=0, seed=1); B <- f$beta[-(1:500), -1, drop=FALSE]; p <- colMeans(B != 0); b <- colMeans(B)")

def col(t, X):  # term = (kind, j, k, w)
    k, i, j, w = t; a = X[:, i]
    return {"x": lambda: a, "sq": lambda: a ** 2, "cube": lambda: a ** 3, "log": lambda: np.log(a), "inv": lambda: 1 / a, "sin": lambda: np.sin(w * a), "cos": lambda: np.cos(w * a), "mul": lambda: a * X[:, j], "div": lambda: a / X[:, j]}[k]()
def text(t): k, i, j, w = t; a, b = f"x{i + 1}", f"x{j + 1}"; return dict(x=a, sq=f"{a}**2", cube=f"{a}**3", log=f"log({a})", inv=f"1/{a}", sin=f"sin({w!r}*{a})", cos=f"cos({w!r}*{a})", mul=f"{a}*{b}", div=f"{a}/{b}")[k]
def design(T, X): return np.stack([col(t, X) for t in T], 1) if T else np.empty((len(X), 0))
def std(A): m, s = A.mean(0), A.std(0); assert (s > 0).all(); return (A - m) / s

def top30(X, y):
    from sklearn.linear_model import LassoCV
    Z = std(X); c = np.abs(LassoCV(cv=5, max_iter=10000, random_state=0).fit(Z, y).coef_); r = np.abs(Z.T @ (y - y.mean())); L = [int(j) for j in np.argsort(-c, kind="stable") if c[j] > 0]; M = [int(j) for j in np.argsort(-r, kind="stable")]; out = []
    for q in range(len(M)): out += [j for j in (L[q:q + 1] + M[q:q + 1]) if j not in out]
    return out[:30]
def library(X, y, arm):
    p = X.shape[1]; T = [("x", j, 0, None) for j in range(p)]
    if arm == "x": return T, []
    pos = (X > 0).all(0); T += [(k, j, 0, None) for k in ("sq", "cube") for j in range(p)] + [(k, j, 0, None) for k in ("log", "inv") for j in range(p) if pos[j]] + [(k, j, 0, float(w)) for k in ("sin", "cos") for w in WS for j in range(p)]
    S = top30(X, y); T += [("mul", i, j, None) for i in S for j in S if i < j] + [("div", i, j, None) for i in S for j in S if i != j and pos[j]]; return T, S

def rfit(m, A, y):
    d = tempfile.mkdtemp(); A.ravel(order="F").tofile(f"{d}/X"); y.tofile(f"{d}/y"); N, K = A.shape
    subprocess.run([RS, "-e", f'N<-{N}; K<-{K}; X<-matrix(readBin("{d}/X","double",N*K),N,K); y<-readBin("{d}/y","double",N); {R[m]}; s <- which(p > .5); writeLines(sprintf("%d %.17g", s - 1, b[s]), "{d}/out")'], check=True)
    o = [l.split() for l in open(f"{d}/out")]; return [int(a) for a, _ in o], np.array([float(b) for _, b in o])
def lasso(A, y):  # -> {rule: selected columns}
    from sklearn.linear_model import LassoCV, Lasso
    Z = std(A); f = LassoCV(cv=5, max_iter=10000, random_state=0).fit(Z, y); mse = f.mse_path_.mean(1); i = mse.argmin(); se = f.mse_path_[i].std(ddof=1) / np.sqrt(5); a = f.alphas_[mse <= mse[i] + se].max()
    return {"lasso_min": np.flatnonzero(f.coef_), "lasso_1se": np.flatnonzero(Lasso(alpha=a, max_iter=10000).fit(Z, y).coef_)}

def one(seed, m, arm, B):
    D = family.draw(seed); X, y = D["X"], D["y"]; resource.setrlimit(resource.RLIMIT_AS, (MEM, resource.getrlimit(resource.RLIMIT_AS)[1]))
    def kill(): print("TIMEOUT", flush=True); os.killpg(0, signal.SIGKILL)  # group of the outer `timeout`: python and Rscript
    w = threading.Timer(B, kill); w.daemon = True; w.start(); t = time.time(); T, S = library(X, y, arm)
    keep = [t_ for t_, v in zip(T, design(T, X).std(0)) if v > 0]; A = design(keep, X); assert np.isfinite(A).all()
    sel = lasso(A, y) if m == "lasso" else {m: rfit(m, A, y)}; secs = time.time() - t; w.cancel(); rows = []
    for name, s in sel.items():
        idx, coef = (s, None) if m == "lasso" else s; U = [keep[i] for i in idx]; M = np.c_[np.ones(len(y)), design(U, X)]; ls = np.linalg.lstsq(M, y, rcond=None)[0]
        v = ls if coef is None else np.r_[np.mean(y - M[:, 1:] @ coef), coef]
        eq = lambda v: " + ".join([repr(float(v[0]))] + [f"{float(b)!r}*{text(u)}" for b, u in zip(v[1:], U)])
        err = lambda v, Z, f: float(np.mean((v[0] + design(U, Z) @ v[1:] - f) ** 2))
        rows.append(dict(seed=seed, method=f"{name}_{arm}", equation=eq(v), equation_ls=eq(ls), n_terms=len(U), mse_in=err(v, D["Xt"], D["ft"]), mse_ex=err(v, D["Xe"], D["fe"]),
                         mse_mean_in=float(np.mean((y.mean() - D["ft"]) ** 2)), mse_mean_ex=float(np.mean((y.mean() - D["fe"]) ** 2)), ncol=len(keep), top30=[j + 1 for j in S], secs_raw=round(secs, 1), status="ok"))
    for r in rows: print("ROW " + json.dumps(r), flush=True)

def job(a):
    seed, m, arm, F = a; B = 120 * F; d = tempfile.mkdtemp(); t = time.time()
    p = subprocess.run(["timeout", "-s", "KILL", str(round(B + 180)), sys.executable, os.path.abspath(__file__), "one", str(seed), m, arm, str(B)], capture_output=True, text=True, env=os.environ | dict(TMPDIR=d)); shutil.rmtree(d)
    rows = [json.loads(l[4:]) for l in p.stdout.splitlines() if l.startswith("ROW ")]
    if not rows:
        oom = any(s in p.stderr for s in ("MemoryError", "Unable to allocate", "cannot allocate"))
        st = "timeout" if "TIMEOUT" in p.stdout else "oom" if oom else f"crash {p.returncode}: {p.stderr[-300:]}"
        rows = [dict(seed=seed, method=f"{n}_{arm}", equation="", status=st, secs_raw=round(time.time() - t, 1)) for n in (("lasso_min", "lasso_1se") if m == "lasso" else (m,))]
    return [r | dict(secs=round(r["secs_raw"] / F, 1), host_factor=F) for r in rows]
def run(first, n, out):
    F = float(os.environ["HOST_FACTOR"]); seeds = range(int(first), int(first) + int(n)); assert all(s in family.DEV for s in seeds)
    done = {(r["seed"], r["method"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    for methods, procs in ((("lasso", "susie"), 4), (("boom",), 2)):
        J = [(s, m, a, F) for s in seeds for m in methods for a in ("x", "lib") if (s, f"{'lasso_min' if m == 'lasso' else m}_{a}") not in done]
        with ThreadPool(procs) as P, open(out, "a") as f:
            for rows in P.imap_unordered(job, J):
                f.write("".join(json.dumps(r) + "\n" for r in rows)); f.flush(); print(rows[0]["seed"], rows[0]["method"], rows[0]["status"][:60], rows[0]["secs"], flush=True)
    print("DONE", flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "one": one(int(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5]))
    else: run(*sys.argv[2:])
