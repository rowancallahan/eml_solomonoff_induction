"""Operon on the 20 sets p = 1000 of tools_speed/p1000.py. usage: python grid_operon_p1000.py select | smoke | run -> results/grid_operon_p1000.jsonl (resumable)
operon: rand_base.operon unchanged (operon_full settings: generations 1e6, one thread), all inputs; operon_select20: the 20 inputs PySR's select_k_features=20 keeps (select writes them; PySR's own function and random state).
600 reference-host seconds x host factor, 4 at a time. exact / mse / mae / true and false inputs as in grid_pysr_p1000.py. expr = pyoperon's default pick, *_pick = operon_pick.py (MDL at the estimated noise sd), *_length = its BIC-like side pick.
BMS is not run: it does not fit in memory at p = 1000."""
import grid_pysr_classic as G  # first: sets the 1-thread variables
import os, re, sys, json, time, multiprocessing as mp, numpy as np, sympy as sp, rand_base as RB, operon_pick as OP, grid_pysr_p1000 as P1
from concurrent.futures import ProcessPoolExecutor
PATH, SEL, BUDGET = "results/grid_operon_p1000.jsonl", "results/grid_operon_p1000_select20.json", 600
JOBS = [(k, n, m) for n in (100, 200) for k in range(10) for m in ("operon", "operon_select20")]

def select():
    from pysr.feature_selection import run_feature_selection
    from sklearn.utils import check_random_state
    out = {}
    for n in (100, 200):
        for k in range(10):
            X, y = P1.load(k, n)[:2]; rs = check_random_state(760_000 + k); rs.randint(0, 2 ** 31 - 1)  # PySRRegressor.fit draws the Julia seed first
            out[f"{k},{n}"] = np.flatnonzero(run_feature_selection(X, y, 20, random_state=rs)).tolist()
    R = [r for r in map(json.loads, open(P1.PATH)) if r["method"] == "pysr_select20"]; assert len(R) == 20
    for r in R:
        keep = {f"x{j + 1}" for j in out[f"{r['k']},{r['n']}"]}
        for e in [r["expr"], *(m["expr"] for m in r["front"])]: assert set(re.findall(r"\bx\d+\b", e)) <= keep, (r["k"], r["n"], e)
    json.dump(out, open(SEL, "w")); print("selection matches all 20 stored PySR select20 fronts")

def fit(k, n, method, F, budget=BUDGET):
    import pyoperon.sklearn as ps
    class Keep(ps.SymbolicRegressor):  # keeps the fitted object of the unchanged adapter
        def fit(self, X, y): global O; O = self; return super().fit(X, y)
    ps.SymbolicRegressor = Keep
    cols = json.load(open(SEL))[f"{k},{n}"] if method == "operon_select20" else list(range(1000))
    np.seterr(all="ignore"); X, y, Xt, ft, truth, true = P1.load(k, n); Xs = X[:, cols]; RB.BUDGET = round(budget * F)
    t = time.time(); RB.operon(Xs, y, 760_000 + k); raw = time.time() - t; st = O.stats_
    xs = RB.SYM(1000); loc = {v.name: v for v in xs}; D = dict(X=X, Xt=Xt, ft=ft)
    name = lambda tree: re.sub(r"X(\d+)", lambda m: f"x{cols[int(m[1]) - 1] + 1}", O.get_model_string(tree, 17))
    def one(tree):
        s = name(tree); e = sp.sympify(s, locals=loc); used = {v.name for v in e.free_symbols}; pr = np.asarray(sp.lambdify(xs, e, "numpy")(*Xt.T), float) * np.ones(len(ft))
        gap = float(np.nan_to_num(np.abs(pr - O.evaluate_model(tree, Xt[:, cols])).max() / np.abs(ft).max(), nan=1e300))
        return dict(exact=RB.score(e, D)[0], expr=s, used=sorted(used), parse_err=gap) | P1.metrics(y, ft, pr, used, true)
    front = O.pareto_front_; q = OP.pick(Xs, y, front); F_ = [dict(expr=name(m["tree"]), length=m["length"], mse=float(m["mean_squared_error"]), mdl=float(m["minimum_description_length"])) for m in front]
    return dict(k=k, n=n, seed=760_000 + k, method=method, truth=truth, budget=budget, secs_raw=round(raw, 1), host_factor=round(F, 3), secs=round(raw / F, 1), generations=st["generations"], evaluations=st["residual_evaluations"] + st["jacobian_evaluations"],
                front_exact=any(RB.score(sp.sympify(m["expr"], locals=loc), D)[0] for m in F_), **one(O.model_), **{f"{a}_pick": b for a, b in one(front[q["mdl"]]["tree"]).items()},
                **{f"{a}_length": b for a, b in one(front[q["length"]]["tree"]).items()}, front=F_)

def busy(secs): X = np.random.default_rng(1).uniform(1, 2, (300, 3)); RB.BUDGET = secs; RB.operon(X, np.random.default_rng(2).standard_normal(300), 1)

def run(smoke=False):
    done = {(r["k"], r["n"], r["method"]) for r in map(json.loads, open(PATH))} if os.path.exists(PATH) else set(); todo = [j for j in JOBS if j not in done]; print("todo", len(todo), flush=True)
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as P:
        if smoke:
            for a in [P.submit(fit, 0, 100, m, 1.4, 20) for m in ("operon", "operon_select20")]: r = a.result(); print({k: v for k, v in r.items() if k != "front" and not k.startswith("used")}, len(r["front"]))
            return
        b = [P.submit(busy, 90) for _ in range(3)]; F = P.submit(G.cal).result(); [a.result() for a in b]
        last, live, c = time.time(), [], None; print("host factor", round(F, 3), time.ctime(), flush=True)
        with open(PATH, "a") as f:
            while todo or live:
                while len(live) + bool(c) < 4 and todo:
                    if time.time() - last > 3600 and c is None: c = P.submit(G.cal); last = time.time()
                    else: live.append(P.submit(fit, *todo.pop(0), F))
                time.sleep(1)
                if c and c.done(): F, c = c.result(), None; print("host factor", round(F, 3), time.ctime(), flush=True)
                for a in [a for a in live if a.done()]: f.write(json.dumps(a.result(), default=lambda o: o.item()) + "\n"); f.flush(); live.remove(a)
    print("finished", time.ctime())

if __name__ == "__main__": dict(select=select, smoke=lambda: run(True), run=run)[sys.argv[1]]()
