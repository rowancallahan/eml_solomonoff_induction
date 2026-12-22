"""Final pick on the stored fronts (operon_pick.py, branch grid-audit 745e735: MDL at the noise sd of the best front member). No refit. usage: python apply_pick.py (rewrites results/grid_operon_*.jsonl; safe to rerun)
exact / solved = that pick; side columns: *_bic (BIC), *_mdl1 (pyoperon default, sd = 1), *_length (N log mse + length log N), front_exact."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import json, numpy as np, sympy as sp, pyoperon as op
from multiprocessing import Pool
from multiprocessing.pool import ThreadPool
import grid_v2 as GV, grid_operon as G, operon_pick as OP, srbench as S
def old(r):
    X, y = GV.data(r["suite"], r["case"], r["seed"])[:2]; F = r["front"]; k = OP.pick(X, y, F)
    if "exact_bic" not in r: r |= dict(exact_bic=r["exact"], maxerr_bic=r["maxerr"], model_bic=r.pop("model"), expr_bic=r.pop("expr"))
    m = F[k["mdl"]]; assert min(F, key=lambda q: q["bic"])["exact"] == r["exact_bic"]
    r.pop("parse_err", None); r.pop("maxerr_refit", None)
    return r | dict(exact=m["exact"], maxerr=m["maxerr"], model=m["expr"], exact_refit=m["exact_refit"], criterion="mdl_at_front_sd", sd=k["sd"],
                    exact_mdl1=min(F, key=lambda q: q["mdl"])["exact"], exact_length=F[k["length"]]["exact"])
def srb(r):
    X, y, Xt, yt, ft, truth, syms = S.load(r["problem"], r["noise"], r["seed"]); F = r["front"]; k = OP.pick(X, y, F); names = OP.problem(X, y)[2]
    if "solved_mdl1" not in r: r |= dict(solved_mdl1=r["solved"], solved_clean_mdl1=r["solved_clean"], acc_mdl1=r["acc"], model_mdl1=r["model"], expr_mdl1=r.pop("expr"), check_failed_mdl1=r.pop("check_failed"))
    loc = {f"X{j + 1}": v for j, v in enumerate(syms)}; ds = op.Dataset(np.asfortranarray(Xt))
    def judge(i):
        s = F[i]["expr"]; e = sp.sympify(s.replace("^", "**"), locals=loc); e = e.xreplace({a: sp.Float(round(float(a), 6)) for a in e.atoms(sp.Float)})  # srbench prints 6 decimals
        mu = np.nan_to_num(np.asarray(op.Evaluate(op.DispatchTable(), OP.parse(s, names), ds, op.Range(0, ds.Rows)), float), nan=0, posinf=0, neginf=0)
        a, b = G.solved(truth, e); return dict(solved=a, solved_clean=b, check_failed=a is None, r2_test=float(S.r2(yt, mu)), r2_clean=float(S.r2(ft, mu)), acc=bool(S.r2(yt, mu) > .999), expr=str(e))
    p = judge(k["mdl"]); q = {n: judge(k[n]) if n == "length" else judge(min(range(len(F)), key=lambda i: F[i]["bic"])) for n in ("length", "bic")}
    return r | p | dict(exact=bool(p["solved"]), model=F[k["mdl"]]["expr"], criterion="mdl_at_front_sd", sd=k["sd"]) | {f"{c}_{n}": d[c] for n, d in q.items() for c in ("solved", "solved_clean", "acc")}
if __name__ == "__main__":
    tot = lambda R, c: sum(bool(r[c]) for r in R)
    with Pool(4) as P, ThreadPool(4) as T:
        for s in ("odd", "autofe", "nguyen", "poisson", "classic", "srbench"):
            path = f"results/grid_operon_{s}.jsonl"; R = (T if s == "srbench" else P).map(srb if s == "srbench" else old, [json.loads(l) for l in open(path)], chunksize=1)
            open(path, "w").write("".join(json.dumps(r) + "\n" for r in R))
            if s != "srbench":
                print(s, len(R), *(f"{c} {tot(R, c)}" for c in ("exact", "exact_bic", "exact_mdl1", "exact_length", "front_exact")), flush=True)
                if s == "nguyen": print(" refit", tot(R, "exact_refit"), "front", tot(R, "front_exact_refit"))
                if s == "classic":
                    for n, t in (("sin/cos", True), ("no sin/cos", False)):
                        Q = [r for r in R if ("sin(" in r["truth"] or "cos(" in r["truth"]) == t]; print(" ", n, len(Q), *(f"{c} {tot(Q, c)}" for c in ("exact", "exact_bic", "exact_mdl1", "exact_length", "front_exact")))
            else:
                for z in (0, .01):
                    Q = [r for r in R if r["noise"] == z]; print(s, z, len(Q), *(f"{c} {tot(Q, c)}" for c in ("solved", "solved_clean", "acc", "check_failed", "solved_mdl1", "solved_clean_mdl1", "acc_mdl1", "solved_bic", "solved_clean_bic", "acc_bic", "solved_length", "solved_clean_length", "acc_length")))
