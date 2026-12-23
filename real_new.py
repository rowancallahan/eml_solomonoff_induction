"""real_cv.py on the DEVELOPMENT half of the new real sets (names in data/real_sets/dev.txt, drawn by the auditor; nothing else can be loaded here). usage: as real_cv.py: run "METHODS" "SETS or k/n" -> results/real_new/HOST.jsonl
More methods: susier (susieR, L = 10, PIP > .5) and boom (BoomSpikeSlab lm.spike, expected size 5, inclusion > .5), each as posterior-mean coefficients of the selected inputs; susier_all, boom_all: posterior mean over all inputs. env RSCRIPT_susier, RSCRIPT_boom.
A name sim:N:p is random data, 5 true linear terms, to measure memory and time without touching a real set."""
import os, sys, json, tempfile, subprocess, numpy as np, real_cv as C
MIN = 25
def dev(): return open("data/real_sets/dev.txt").read().split()
def data(n):
    if n[:4] == "sim:": N, p = map(int, n.split(":")[1:]); r = np.random.default_rng(0); X = r.standard_normal((N, p)); return X, X[:, :5].sum(1) + r.standard_normal(N)
    import real_sets as S; assert n in dev(), n; e = next(e for e in json.load(open("data/real_sets/list.json")) if e["name"] == n); d, m = S.raw(e); assert m["sha256"] == e["sha256"] and m.get("csv_sha256") == e.get("csv_sha256")
    y, X, _ = S.clean(d, d.columns[0] if e["src"] == "R" else e["target"], e["drop"].split(",")); X = X.values; assert X.shape == (e["N"], e["p"]); i = np.random.default_rng(0).permutation(len(y))[:1500]; X, y = X[i], y[i]; return X[:, X.std(0) > 0], y
def split(n, s):  # as real_cv.split, for N from 40
    X, y = data(n); N, k = len(y), int(s[1:])
    if s[0] == "f": tr = np.random.default_rng(1).permutation(N) % 5 != k
    else:
        c = np.abs(((X - X.mean(0)) / X.std(0)).T @ (y - y.mean())); x = X[:, np.argsort(-c, kind="stable")[k]]; v = np.unique(x); q = np.array([(x <= u).mean() for u in v]); tr = x <= v[np.argmin(np.where(q < 1, abs(q - .7), 9))]
    use = X[tr].std(0) > 0; assert tr.sum() >= MIN and (~tr).sum() >= 3, (n, s, tr.sum()); return X[tr][:, use], y[tr], X[~tr][:, use], y[~tr]
RC = dict(susier='library(susieR); f <- susie(X, y, L=min(10, K)); b <- coef(f)[-1]; p <- f$pip', boom='library(BoomSpikeSlab); set.seed(0); f <- lm.spike(y ~ X, niter=3000, expected.model.size=min(5, K/2), ping=0); B <- f$beta[-(1:500), -1, drop=FALSE]; p <- colMeans(B != 0); b <- colMeans(B)')
def rfit(m, X, y):
    d = tempfile.mkdtemp(); mu, sd = X.mean(0), X.std(0); Z = (X - mu) / sd; N, K = X.shape; Z.ravel(order="F").tofile(f"{d}/X"); y.tofile(f"{d}/y")
    subprocess.run([os.environ["RSCRIPT_" + m], "-e", f'N<-{N}; K<-{K}; X<-matrix(readBin("{d}/X","double",N*K),N,K); y<-readBin("{d}/y","double",N); {RC[m]}; writeBin(as.double(c(b,p)),"{d}/o")'], check=True, capture_output=True)
    o = np.fromfile(f"{d}/o"); assert len(o) == 2 * K and np.isfinite(o).all(); b, k = o[:K], o[K:] > .5; return {m + t: ((lambda A, c=c: y.mean() + (A - mu) / sd @ c), dict(size=int((c != 0).sum()))) for t, c in (("", b * k), ("_all", b))}
C.susier = lambda X, y, B: rfit("susier", X, y); C.boom = lambda X, y, B: rfit("boom", X, y)
C.data, C.split, C.__file__ = data, split, os.path.abspath(__file__)  # the runner and its workers use these
def run(M, S):
    from multiprocessing.pool import ThreadPool
    k = [int(v) for v in S.split("/")] if "/" in S else None; N = dev()[k[0]::k[1]] if k else S.split(); f = f"results/real_new/{os.environ['HOST']}.jsonl"; os.makedirs("results/real_new", exist_ok=True); done = {(r["dataset"], r["split"], r["method"]) for r in map(json.loads, open(f))} if os.path.exists(f) else set()
    J = [(n, s, m) for s in C.SPLITS for n in N for m in M.split() if (n, s, m) not in done]; assert subprocess.run(["git", "diff", "--quiet", os.environ.get("CODE", "a331ec8"), "--", "model.py", "infer.py", "icept.py", "bench_unified.py", "graph_eml.py"]).returncode == 0
    with ThreadPool(int(os.environ.get("NPROC", 4))) as P, open(f, "a") as o:
        F = C.cal(P); print("host factor", round(F, 3), len(J), "fits", flush=True)
        for r in P.imap_unordered(C.go, [(*j, F) for j in J]): o.write(json.dumps(r) + "\n"); o.flush(); print(r["dataset"], r["split"], r["method"], r["secs_raw"], r["status"], r.get("err", "")[-200:], flush=True)
        print("host factor after", round(C.cal(P), 3), flush=True)
if __name__ == "__main__": C.one(*sys.argv[2:5], float(sys.argv[5])) if sys.argv[1] == "one" else run(*sys.argv[2:])
