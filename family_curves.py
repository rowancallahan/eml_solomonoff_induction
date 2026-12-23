"""More settings of the linear packages on development sets, for curves; library, design and R fits are family_lib.py's (frozen, imported unchanged).
usage: HOST_FACTOR=f python family_curves.py run OUT.jsonl (resumes; all x jobs first) | one SEED KIND ARM SECONDS
lasso: 12 penalties, alpha / alpha_max log-spaced .003 to .7, standardized columns, warm-started from the largest down in one process; equation = least squares on the selected terms; secs of a row = time up to its penalty, library included.
boom: expected model size 2, 10, 20, 40 (above the column count: half the columns, stored in size_used); equation and _own picks as in family_lib.py; lib screened to 1000 columns.
Each job: 120 reference s x HOST_FACTOR, 1 thread, 8 GB, 4 processes."""
import sys, os, json, time, signal, shutil, tempfile, threading, resource, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
import family_lib as L; import family
RATIOS, SIZES, SEEDS = [float(f"{r:.3g}") for r in np.geomspace(.003, .7, 12)], (2, 10, 20, 40), range(810_000, 810_100)
def names(kind, arm): return [f"lasso_r{r:g}_{arm}" for r in RATIOS[::-1]] if kind == "lasso" else [f"{kind}_{arm}", f"{kind}_{arm}_own"]

def one(seed, kind, arm, B):
    from sklearn.linear_model import Lasso
    D = family.draw(seed); X, y = D["X"], D["y"]; resource.setrlimit(resource.RLIMIT_AS, (L.MEM, resource.getrlimit(resource.RLIMIT_AS)[1]))
    def kill(): print("TIMEOUT", flush=True); os.killpg(0, signal.SIGKILL)
    w = threading.Timer(B, kill); w.daemon = True; w.start(); t = time.time(); T, _ = L.library(X, y, arm)
    keep = [q for q, v in zip(T, L.design(T, X).std(0)) if v > 0]; A = L.design(keep, X); assert np.isfinite(A).all(); ncol = len(keep)
    def row(name, s, **k):
        U = [keep[i] for i in s]; v = np.linalg.lstsq(np.c_[np.ones(len(y)), L.design(U, X)], y, rcond=None)[0]; secs = time.time() - t
        expr = " + ".join([repr(float(v[0]))] + [f"{float(b)!r}*{L.text(u)}" for b, u in zip(v[1:], U)])
        print("ROW " + json.dumps(dict(seed=seed, arm=name, status="ok", secs_raw=round(secs, 1), ncol=ncol, ncol_used=len(keep), n_terms=len(U), expr=expr) | k), flush=True)
    if kind == "lasso":
        Z = L.std(A); top = np.abs(Z.T @ (y - y.mean())).max() / len(y); f = Lasso(max_iter=10000, warm_start=True)
        for r, name in zip(RATIOS[::-1], names(kind, arm)): row(name, np.flatnonzero(f.set_params(alpha=r * top).fit(Z, y).coef_))
        return
    if arm == "lib" and ncol > 1000:
        J = np.argsort(-np.abs(L.std(A).T @ (y - y.mean())), kind="stable")[:1000]; keep, A = [keep[j] for j in J], A[:, J]
    size = int(kind[4:]); size = size if size <= len(keep) else len(keep) // 2
    s, own, _ = L.rfit(f"boom{size}", A, y, 0); secs = time.time() - t; w.cancel(); row(f"{kind}_{arm}", s, size_used=size)
    nz = np.flatnonzero(own[1:]); U = [keep[i] for i in nz]
    def err(Z, f): e = float(np.mean((own[0] + L.design(U, Z) @ own[1 + nz] - f) ** 2) / f.var()); assert np.isfinite(e); return e
    print("ROW " + json.dumps(dict(seed=seed, arm=f"{kind}_{arm}_own", status="ok", secs_raw=round(secs, 1), ncol=ncol, ncol_used=len(keep), size_used=size, own=dict(mse_in=err(D["Xt"], D["ft"]), mse_ex=err(D["Xe"], D["fe"])))), flush=True)

def job(a):
    seed, kind, arm, F = a; B = 120 * F; d = tempfile.mkdtemp(); t = time.time()
    p = subprocess.run(["timeout", "-s", "KILL", str(round(B + 180)), sys.executable, os.path.abspath(__file__), "one", str(seed), kind, arm, str(B)], capture_output=True, text=True, env=os.environ | dict(TMPDIR=d)); shutil.rmtree(d)
    rows = [json.loads(l[4:]) for l in p.stdout.splitlines() if l.startswith("ROW ")]; miss = [n for n in names(kind, arm) if n not in {r["arm"] for r in rows}]
    if miss:
        st = "timeout" if "TIMEOUT" in p.stdout else "oom" if any(s in p.stderr for s in ("MemoryError", "Unable to allocate", "cannot allocate")) else f"crash {p.returncode}: {p.stderr[-300:]}"
        rows += [dict(seed=seed, arm=n, expr="", status=st, secs_raw=round(time.time() - t, 1)) for n in miss]
    assert [r["arm"] for r in rows] == names(kind, arm); return [r | dict(secs=round(r["secs_raw"] / F, 1), host_factor=F) for r in rows]
def run(out):
    F = float(os.environ["HOST_FACTOR"]); done = {(r["seed"], r["arm"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    J = [(s, k, a, F) for a in ("x", "lib") for s in SEEDS for k in ("lasso",) + tuple(f"boom{q}" for q in SIZES) if (s, names(k, a)[0]) not in done]
    with ThreadPool(4) as P, open(out, "a") as f:
        for rows in P.imap(job, J):
            f.write("".join(json.dumps(r) + "\n" for r in rows)); f.flush(); bad = [r["arm"] + " " + r["status"][:100] for r in rows if r["status"] != "ok"]; print(rows[0]["seed"], rows[0]["arm"], rows[-1]["secs"], bad, flush=True)
    print("DONE", flush=True)
if __name__ == "__main__":
    if sys.argv[1] == "one": one(int(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5]))
    else: run(sys.argv[2])
