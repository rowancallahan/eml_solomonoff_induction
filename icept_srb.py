"""The intercept test, unchanged, on stored SRBench answers (no search): the reported structure is refitted on the training data with and without intercept (Model.icept).
usage: WT=dir python icept_srb.py FILE.jsonl ...  (cwd of the workers = WT/ic: branch grid-mae + this branch's graph_eml.py, bench_unified.py; data/srbench_raw) -> results/icept_srb.jsonl
free = the stored structure refitted by this branch's model under the stored noise family (start: the stored constants when the row has them, else the model's own starts); repro = its r2_clean equals the stored one to 1e-6.
Per arm: check = bench_unified.check (refit to the noiseless target matches to 1e-6; with the intercept dropped it must match without one), solved = srbench.solved (official, 3 decimals), MSE / MAE in range and in
extrapolation relative to the median predictor (grid_mae.data)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed  # its workers may start children (srbench.solved does)
ROOT = os.path.dirname(os.path.abspath(__file__)); OUT = f"{ROOT}/results/icept_srb.jsonl"
def one(a):
    f, r = a; sys.path[:0] = [os.getcwd(), os.getcwd() + "/audit"]; import sympy as sp, graph_eml as G, bench_unified as U, bench_suites as BS, grid_mae as GM, srbench as S, audit_cells as A
    out = dict(file=f, problem=r["problem"], noise=r["noise"], stored_solved=r.get("solved", r.get("strict")), rule_noise=r.get("rule_noise"))
    if r["status"] != "ok" or " | " in r["key"]: return out | dict(status="skipped")
    X, y, Xt, yt, ft, truth, s = S.load(r["problem"], r["noise"], 0); _, _, pts = GM.data("srbench1" if r["noise"] else "srbench0", r["problem"], 0); med = np.median(y)
    top, R = A.tree(r["key"]); top = int(top); assert U.key(type("S", (), dict(top=top, trees=R, fix=()))) == r["key"]; trees = tuple(sorted(R, key=repr)); K = len(trees); m = G.Model(X, y, r["rule_noise"]); free = m.state(top, [(e, ()) for e in trees])
    if "constants" in r and len(r["constants"]) == len(free.v) if free.v is not None else False:
        lev, v, _ = m.fit(top, trees, np.array(r["constants"][1 + K:], float)); free = G.State(top, trees, lev, free.lpr, v) if lev > free.lev else free
    if free.v is None or free.lev == -G.INF: return out | dict(status="no fit")
    r2 = lambda q: float(S.r2(ft, np.nan_to_num(np.asarray(U.pred(q, Xt), float), nan=0, posinf=0, neginf=0))); out |= dict(status="ok", top=top, repro=bool(abs(r2(free) - r["r2_clean"]) < 1e-6), r2_stored=r["r2_clean"], truth=str(truth))
    for arm, q in (("free", free), ("test", m.icept(free))):
        eq = BS.equation(q, X.shape[1]); model = sp.sympify(eq, locals={f"x{j + 1}": v for j, v in enumerate(s)}); so = S.solved(truth, model)
        out[arm] = dict(icept=0 not in dict(q.fix), a=float(q.v[0]), model=str(model), check=bool(U.check(dict(st=q, m=m), Xt, ft, 1e-6)[0]), solved=so[0], solved_clean=so[1], r2_clean=r2(q))
        for n, (Z, g) in zip(("in", "ex"), pts): pr = U.pred(q, Z); bad = not np.isfinite(pr).all(); out[arm] |= {"mse_" + n: 1. if bad else float(((pr - g) ** 2).mean() / ((med - g) ** 2).mean()), "mae_" + n: 1. if bad else float(np.abs(pr - g).mean() / np.abs(med - g).mean())}
    return out
if __name__ == "__main__":
    done = {(r["file"], r["problem"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set(); J = [(os.path.basename(f), r) for f in sys.argv[1:] for r in map(json.loads, open(f)) if (os.path.basename(f), r["problem"]) not in done]; os.chdir(f"{os.environ['WT']}/ic")
    with ProcessPoolExecutor(4) as P, open(OUT, "a") as o:
        for r in (q.result() for q in as_completed([P.submit(one, j) for j in J])): o.write(json.dumps(r) + "\n"); o.flush(); print(r["file"][:24], r["problem"], r["status"], r.get("repro"), flush=True)
