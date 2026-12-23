"""Term library for the linear packages on the family blocks (audit/family.py, notes/family_plan.md). Drivers see X and y only; errors are computed by the auditor.
usage: HOST_FACTOR=f python family_lib.py run FILE.npz OUT.jsonl (resumes)      FILE from audit/family_block.py export: SEED_X, SEED_y
Writes OUT.jsonl and OUT_own.npz (the _own models, format of audit/family_block.py). The runner measures the host factor before and after each file (over 20%: repeat the file).
Arms: x = the inputs alone. lib = x, x^2, x^3, sin(w x), cos(w x) (w = .5, 1, .. 4) for all inputs; log x for inputs positive in the training data;
products x_i x_j (i < j) and ratios x_i / x_j (i != j, x_j positive) among 30 distinct inputs: taken alternately from (a) nonzero |coef| of LassoCV on standardized x and (b) |corr(x_j, y)|, (a) first. No truth is used.
1/x is left out on these blocks (never true there; keep inv=True for real data).
Two picks per package. Equation pick (expr): least squares on the selected terms. Prediction pick (arm ends in _own, errors only): the package's own coefficients on all columns.
Settings chosen by mean mse_in on the development seeds (earlier commits ran susie L 10 and 50, boom size 1 and 5).
lasso: LassoCV(cv=5) on standardized columns; selected = nonzero at the min and one-SE alpha; own = lasso_min. susie: L = 50 on x, 10 on lib; selected = highest-PIP term of each 95% credible set (none: intercept only); own = coef(f).
boom: lm.spike, niter 3000, 500 burn-in, expected model size 5; selected = inclusion > .5; own = mean beta. boom on lib only: the 1000 columns with the largest |corr(column, y)|, screened inside the time.
susie on lib, equation pick (_lin): per credible set the linear term if it holds one, else the highest PIP; least squares.
Time: 120 reference s x HOST_FACTOR (library building included), 1 thread, 8 GB address space, 4 processes."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, signal, shutil, tempfile, threading, resource, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit")); from family_block import KINDS
RS, WS, MEM = os.path.expanduser("~/miniconda/envs/ref/bin/Rscript"), np.arange(1, 9) / 2, 8 * 2 ** 30
R = dict(susie="library(susieR); f <- susie(X, y, L={a}); b <- coef(f); top <- function(i) i[which.max(f$pip[i])]; s <- unlist(lapply(f$sets$cs, top)); s2 <- unlist(lapply(f$sets$cs, function(i) {{ l <- i[i <= nlin]; top(if (length(l)) l else i) }}))",
         boom="library(BoomSpikeSlab); f <- lm.spike(y ~ X, niter=3000, ping=0, seed=1, expected.model.size={a}); B <- f$beta[-(1:500), , drop=FALSE]; b <- colMeans(B); s <- which(colMeans(B[, -1, drop=FALSE] != 0) > .5)")
METHODS = (("lasso", "x"), ("lasso", "lib"), ("susie50", "x"), ("susie10", "lib"), ("boom5", "x"), ("boom5", "lib"))  # settings chosen on 810,000-810,099, frozen with the test
def arms(m, a):
    if m == "lasso": return [f"lasso_min_{a}", f"lasso_1se_{a}", f"lasso_min_{a}_own"]
    return [f"{m}_{a}" + "_lin" * (m.startswith("susie") and a == "lib"), f"{m}_{a}_own"]
def col(t, X):  # term = (kind, j, k, w)
    k, i, j, w = t; a = X[:, i]
    return {"x": lambda: a, "sq": lambda: a ** 2, "cube": lambda: a ** 3, "log": lambda: np.log(a), "inv": lambda: 1 / a, "sin": lambda: np.sin(w * a), "cos": lambda: np.cos(w * a), "mul": lambda: a * X[:, j], "div": lambda: a / X[:, j]}[k]()
def text(t): k, i, j, w = t; a, b = f"x{i + 1}", f"x{j + 1}"; return dict(x=a, sq=f"{a}**2", cube=f"{a}**3", log=f"log({a})", inv=f"1/{a}", sin=f"sin({w!r}*{a})", cos=f"cos({w!r}*{a})", mul=f"{a}*{b}", div=f"{a}/{b}")[k]
def design(T, X): return np.stack([col(t, X) for t in T], 1) if T else np.empty((len(X), 0))
def std(A): m, s = A.mean(0), A.std(0); assert (s > 0).all(); return (A - m) / s

def top30(X, y):
    from sklearn.linear_model import LassoCV
    Z = std(X); c = np.abs(LassoCV(cv=5, max_iter=10000, random_state=0).fit(Z, y).coef_); r = np.abs(Z.T @ (y - y.mean())); L = [int(j) for j in np.argsort(-c, kind="stable") if c[j] > 0]; M = [int(j) for j in np.argsort(-r, kind="stable")]; out = []
    for q in range(len(M)):
        for j in L[q:q + 1] + M[q:q + 1]:
            if j not in out: out.append(j)
    assert len(set(out)) == len(out) == X.shape[1]; return out[:30]
def library(X, y, arm, inv=False):
    p = X.shape[1]; T = [("x", j, 0, None) for j in range(p)]
    if arm == "x": return T, []
    pos = (X > 0).all(0); T += [(k, j, 0, None) for k in ("sq", "cube") for j in range(p)] + [(k, j, 0, None) for k in ("log",) + ("inv",) * inv for j in range(p) if pos[j]] + [(k, j, 0, float(w)) for k in ("sin", "cos") for w in WS for j in range(p)]
    S = top30(X, y); T += [("mul", i, j, None) for i in S for j in S if i < j] + [("div", i, j, None) for i in S for j in S if i != j and pos[j]]; assert len(set(T)) == len(T); return T, S

def rfit(m, A, y, nlin):  # -> selected columns, [intercept] + coefficients on all columns, susie: selection preferring the first nlin (linear) columns
    d = tempfile.mkdtemp(); A.ravel(order="F").tofile(f"{d}/X"); y.tofile(f"{d}/y"); N, K = A.shape; code = R[m.rstrip("0123456789")].format(a=int(m.lstrip("boomsusie")))
    subprocess.run([RS, "-e", f'N<-{N}; K<-{K}; nlin<-{nlin}; X<-matrix(readBin("{d}/X","double",N*K),N,K); y<-readBin("{d}/y","double",N); {code}; writeLines(c(paste(s - 1, collapse=" "), paste(sprintf("%.17g", b), collapse=" "), if (exists("s2")) paste(s2 - 1, collapse=" ")), "{d}/out")'], check=True)
    s, b, *s2 = [l.split() for l in open(f"{d}/out").read().split("\n")[:-1]]; b = np.array(b, float); assert len(b) == K + 1; return [int(q) for q in s], b, [[int(q) for q in v] for v in s2]
def lasso(A, y):  # -> {rule: selected columns}, [intercept] + lasso_min coefficients
    from sklearn.linear_model import LassoCV, Lasso
    Z = std(A); f = LassoCV(cv=5, max_iter=10000, random_state=0).fit(Z, y); mse = f.mse_path_.mean(1); i = mse.argmin(); se = f.mse_path_[i].std(ddof=1) / np.sqrt(5); a = f.alphas_[mse <= mse[i] + se].max()
    b = f.coef_ / A.std(0); return {"lasso_min": np.flatnonzero(f.coef_), "lasso_1se": np.flatnonzero(Lasso(alpha=a, max_iter=10000).fit(Z, y).coef_)}, np.r_[f.intercept_ - A.mean(0) @ b, b]

def one(path, seed, m, arm, B, part):
    with np.load(path) as f: X, y = f[f"{seed}_X"], f[f"{seed}_y"]
    resource.setrlimit(resource.RLIMIT_AS, (MEM, resource.getrlimit(resource.RLIMIT_AS)[1]))
    def kill(): print("TIMEOUT", flush=True); os.killpg(0, signal.SIGKILL)  # group of the outer `timeout`: python and Rscript
    w = threading.Timer(B, kill); w.daemon = True; w.start(); t = time.time(); T, S = library(X, y, arm)
    keep = [q for q, v in zip(T, design(T, X).std(0)) if v > 0]; A = design(keep, X); assert np.isfinite(A).all(); ncol = len(keep)
    if m.startswith("boom") and arm == "lib" and ncol > 1000:
        J = np.argsort(-np.abs(std(A).T @ (y - y.mean())), kind="stable")[:1000]; keep, A = [keep[j] for j in J], A[:, J]
    if m == "lasso": sel, own = lasso(A, y)
    else:
        nlin = sum(q[0] == "x" for q in keep); assert m.startswith("boom") or all(q[0] == "x" for q in keep[:nlin]); s, own, s2 = rfit(m, A, y, nlin); sel = {m: s}; assert len(s2) == m.startswith("susie")
    secs = time.time() - t; w.cancel(); base = dict(seed=seed, status="ok", secs_raw=round(secs, 1), ncol=ncol, ncol_used=len(keep), top30=[j + 1 for j in S])
    rows = []
    picks = [(m, "_lin", s2[0])] if arms(m, arm)[0].endswith("_lin") else [(n, "", s) for n, s in sel.items()]
    for name, suf, s in picks:
        U = [keep[i] for i in s]; v = np.linalg.lstsq(np.c_[np.ones(len(y)), design(U, X)], y, rcond=None)[0]
        rows.append(base | dict(arm=f"{name}_{arm}{suf}", n_terms=len(U), expr=" + ".join([repr(float(v[0]))] + [f"{float(b)!r}*{text(u)}" for b, u in zip(v[1:], U)])))
    nz = np.flatnonzero(own[1:]); U = [keep[i] for i in nz]; a = arms(m, arm)[-1]; k, i, j, q = zip(*U) if U else ((), (), (), ())
    Z = dict(c=np.float64(own[0]), coef=own[1 + nz], kind=np.array([KINDS.index(v) for v in k], np.uint8), i=np.array(i, np.uint16), j=np.array(j, np.uint16), w=np.array([v or 0 for v in q], np.float32))
    assert np.isfinite(np.r_[Z["c"], Z["coef"]]).all(); np.savez(part, **{f"{seed}|{a}|{n}": v for n, v in Z.items()})
    rows.append(base | dict(arm=a)); assert [r["arm"] for r in rows] == arms(m, arm)
    for r in rows: print("ROW " + json.dumps(r), flush=True)

def job(a):
    path, seed, m, arm, F, part = a; B = 120 * F; d = tempfile.mkdtemp(); t = time.time()
    p = subprocess.run(["timeout", "-s", "KILL", str(round(B + 180)), sys.executable, os.path.abspath(__file__), "one", path, str(seed), m, arm, str(B), part], capture_output=True, text=True, env=os.environ | dict(TMPDIR=d)); shutil.rmtree(d)
    rows = [json.loads(l[4:]) for l in p.stdout.splitlines() if l.startswith("ROW ")]
    if not rows:
        oom = any(s in p.stderr for s in ("MemoryError", "Unable to allocate", "cannot allocate"))
        st = "timeout" if "TIMEOUT" in p.stdout else "oom" if oom else f"crash {p.returncode}: {p.stderr[-300:]}"
        rows = [dict(seed=seed, arm=n, expr="", status=st, secs_raw=round(time.time() - t, 1)) for n in arms(m, arm)]
    return [r | dict(secs=round(r["secs_raw"] / F, 1), host_factor=F) for r in rows]
def run(path, out):
    F = float(os.environ["HOST_FACTOR"]); assert out.endswith(".jsonl"); own = out[:-6] + "_own.npz"; parts = out + ".parts"; os.makedirs(parts, exist_ok=True)
    with np.load(path) as f: seeds = sorted(int(k[:-2]) for k in f.files if k.endswith("_X"))
    part = lambda s, m, a: f"{parts}/{s}_{m}_{a}.npz"
    done = {(r["seed"], r["arm"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    J = [(path, s, m, a, F, part(s, m, a)) for s in seeds for m, a in METHODS if (s, arms(m, a)[0]) not in done]
    with ThreadPool(4) as P, open(out, "a") as f:
        for rows in P.imap(job, J):
            for r in rows:
                if r["arm"].endswith("_own") and r["status"] == "ok": r.pop("expr", None); r["own"] = dict(file=os.path.basename(own))
            f.write("".join(json.dumps(r) + "\n" for r in rows)); f.flush(); print(rows[0]["seed"], rows[0]["arm"], rows[0]["status"][:200], rows[0]["secs"], flush=True)
    Z = {}; R_ = [json.loads(l) for l in open(out)]; assert len(R_) == len({(r["seed"], r["arm"]) for r in R_}) == len(seeds) * sum(len(arms(m, a)) for m, a in METHODS)
    for s in seeds:
        for m, a in METHODS:
            if any(r["seed"] == s and r["arm"] == arms(m, a)[-1] and r["status"] == "ok" for r in R_):
                with np.load(part(s, m, a)) as f: Z |= {k: f[k] for k in f.files}
    np.savez_compressed(own, **Z); print("DONE", flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5], float(sys.argv[6]), sys.argv[7])
    else: run(*sys.argv[2:])
