"""PySR at 120 s x host factor (results/grid_host_grid-pysr-b.jsonl; *_raw120 = unscaled 120 s) on fair_term (rand_like cell, 120) and random (rand_base.subset(), 102). Adapter and exact check: rand_base.pysr / rand_base.score, unchanged.
usage: python grid_pysr.py SUITE K/N [LIMIT]   (worker K of N; appends to results/grid_pysr_SUITE.jsonl; resumable).  python grid_pysr.py check"""
import os, sys, json
BUDGET = round(120 * json.loads(open("results/grid_host_grid-pysr-b.jsonl").read())["factor"]); assert BUDGET == 210
os.environ.update(BUDGET=str(BUDGET), JULIA_PKG_SERVER="", JULIA_NUM_THREADS="1", PYTHON_JULIACALL_THREADS="1")
import time, itertools, numpy as np, sympy as sp
import rand_base as RB, bench_rand as BR, bench_classic as BC

def jobs(suite):  # -> (case, seed, random_state, data loader)
    if suite == "fair_term": J = [(n, s, i, lambda i=i: RB.like("fair_term", i)) for i, (n, s) in enumerate(itertools.product(BC.T, (0, 1, 2)))]; assert len(J) == 120; return J
    assert suite == "random"; S = RB.subset(); assert len(S) == 102
    def load(r): D = (BR.sim_rand if r["suite"] == "rand_rand" else BR.rand_classic)(r["seed"]); assert D["truth"] == r["truth"]; return D
    return [(r["suite"], r["seed"], r["seed"], lambda r=r: load(r)) for r in S]

def fit(X, y, rs):  # RB.pysr unchanged, plus the Pareto front of the model it fitted
    from pysr import PySRRegressor as P
    M, f = [], P.fit; P.fit = lambda self, *a, **k: (M.append(self), f(self, *a, **k))[1]; E = RB.pysr(X, y, rs); P.fit = f
    front = [dict(expr=r.equation, loss=float(r.loss), complexity=int(r.complexity)) for r in M[0].equations_.itertuples()]; assert len(M) == 1 and len(front) == len(E) - 1
    return E, front

def check():  # a known truth passes the exact check, a wrong formula does not
    x1, x2, x3 = RB.SYM(3); D = jobs("fair_term")[0][3](); assert D["terms"][0].startswith("gravity") and RB.score(x1 * x2 / x3 ** 2 + x1, D)[0] and not RB.score(x1 * x2 / x3 + x1, D)[0]
    case, seed, _, load = next(j for j in jobs("random") if j[0] == "rand_rand"); D = load(); p = D["X"].shape[1]; assert D["meta"]["fam"] == "law" or D["terms"]
    e = sp.sympify(D["truth"], locals={f"x{j + 1}": s for j, s in enumerate(RB.SYM(p))}); ok, err, n = RB.score(e, D); assert ok and n <= RB.nroots(D), (D["truth"], err, n); print("check ok:", D["truth"], err)

if __name__ == "__main__":
    np.seterr(all="ignore")
    if sys.argv[1] == "check": check(); sys.exit()
    suite, (k, n) = sys.argv[1], map(int, sys.argv[2].split("/")); out = f"results/grid_pysr_{suite}.jsonl"
    done = {(r["case"], r["seed"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    J = [j for j in jobs(suite)[k::n] if j[:2] not in done][:int(sys.argv[3]) if len(sys.argv) > 3 else None]
    RB.BUDGET = 10; RB.pysr(np.random.default_rng(0).uniform(1, 2, (100, 3)), np.arange(100.), 0); RB.BUDGET = BUDGET  # warm-up: Julia compilation stays outside the first fit's budget
    for case, seed, rs, load in J:
        D = load(); t = time.time(); E, front = fit(D["X"], D["y"], rs); secs = time.time() - t; Q = [RB.score(e, D) for e in E]; ok = [q[0] and q[2] <= RB.nroots(D) for q in Q]
        row = dict(suite=suite, case=case, seed=seed, method="pysr", budget=BUDGET, secs=round(secs, 1), exact=bool(ok[0]), maxerr=Q[0][1], expr=str(E[0])[:400], status="ok", front_exact=any(ok), truth=D["truth"], front=front)
        with open(out, "a") as f: f.write(json.dumps(row) + "\n")
