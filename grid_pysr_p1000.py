"""PySR and LassoCV on the 20 sets p = 1000, N = 100 | 200 of tools_speed/p1000.py (branch speed). usage: python grid_pysr_p1000.py smoke | run -> results/grid_pysr_p1000.jsonl (resumable)
pysr: standard settings (operators of rand_base.py), all 1000 inputs; pysr_select20: the same with PySR's own select_k_features=20. 600 reference-host seconds x host factor, 4 single-threaded workers.
exact: rand_base.score (1e-6 on 2000 noiseless test rows after the constant refit). mse / mae: against the noiseless test f, relative to the training median (1 if the prediction is not finite).
exact / expr = PySR's default pick, *_pick = pysr_pick.py on the stored front."""
import grid_pysr_classic as G  # first: sets the 1-thread variables
import os, re, sys, json, time, multiprocessing as mp, numpy as np, sympy as sp, rand_base as RB, pysr_pick as PP
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, "tools_speed"); import p1000
PATH, BUDGET, SHA = "results/grid_pysr_p1000.jsonl", 600, {(int(k), int(n)): h for k, n, h in map(str.split, open("results/speed/bigp/p1000_data.sha256"))}
JOBS = [(k, n, m) for n in (100, 200) for k in range(10) for m in ("pysr", "pysr_select20")]

def load(k, n):
    assert p1000.sha(k, n) == SHA[k, n]; X, y, Xt, yt, ft, truth = p1000.data(k, n)
    true = set(re.findall(r"x\d+", truth)); assert 2 <= len(true) <= 5
    return X, y, Xt, ft, truth, true
def metrics(y, ft, pr, used, true):
    pr = pr * np.ones(len(ft)); med = np.median(y); bad = not np.isfinite(pr).all()
    return dict(mse=1. if bad else float(((pr - ft) ** 2).mean() / ((med - ft) ** 2).mean()), mae=1. if bad else float(np.abs(pr - ft).mean() / np.abs(med - ft).mean()), n_true=len(used & true), n_false=len(used - true), n_truth=len(true))

def lasso(k, n):
    from sklearn.linear_model import LassoCV
    X, y, Xt, ft, truth, true = load(k, n); t = time.time(); m = LassoCV(cv=5, max_iter=100_000, random_state=0).fit(X, y); secs = time.time() - t; sel = np.flatnonzero(m.coef_)
    A = np.c_[np.ones(len(ft)), Xt[:, sel]]; err = np.abs(A @ np.linalg.lstsq(A, ft, rcond=None)[0] - ft).max() / np.abs(ft).max()
    return dict(k=k, n=n, seed=760_000 + k, method="lasso", truth=truth, secs=round(secs, 1), exact=bool(err < 1e-6), used=[f"x{j + 1}" for j in sel], expr=" + ".join([f"{m.intercept_:.17g}"] + [f"{m.coef_[j]:.17g}*x{j + 1}" for j in sel])) | metrics(y, ft, m.predict(Xt), {f"x{j + 1}" for j in sel}, true)

def pysr(X, y, seed, secs, k_sel):
    from pysr import PySRRegressor
    m = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square", "sin", "cos"], maxsize=30, niterations=10 ** 6, timeout_in_seconds=secs, parallelism="serial", deterministic=True, random_state=seed,
                      select_k_features=k_sel, print_precision=17, progress=False, verbosity=0, temp_equation_file=True, input_stream="devnull")
    m.fit(X, y, variable_names=[f"x{j + 1}" for j in range(X.shape[1])]); Q = m.equations_
    return str(m.get_best()["equation"]), [dict(expr=str(e), loss=float(l), complexity=int(c)) for e, l, c in zip(Q["equation"], Q["loss"], Q["complexity"])]

def fit(k, n, method, F, budget=BUDGET):
    np.seterr(all="ignore"); X, y, Xt, ft, truth, true = load(k, n); t = time.time(); best, front = pysr(X, y, 760_000 + k, budget * F, 20 if method == "pysr_select20" else None); raw = time.time() - t
    xs = RB.SYM(1000); loc = {v.name: v for v in xs} | dict(square=lambda a: a ** 2); parse = lambda q: sp.sympify(q, locals=loc); D = dict(X=X, Xt=Xt, ft=ft)
    def one(e):
        used = {v.name for v in e.free_symbols}; pr = np.asarray(sp.lambdify(xs, e, "numpy")(*Xt.T), float)
        return dict(exact=RB.score(e, D)[0], expr=str(e), used=sorted(used)) | metrics(y, ft, pr, used, true)
    pick = parse(front[PP.pick(X, y, front)]["expr"]); E = [parse(m["expr"]) for m in front]
    return dict(k=k, n=n, seed=760_000 + k, method=method, truth=truth, budget=budget, secs_raw=round(raw, 1), host_factor=round(F, 3), secs=round(raw / F, 1), front_exact=any(RB.score(e, D)[0] for e in E),
                **one(parse(best)), **{f"{a}_pick": b for a, b in one(pick).items()}, front=front)

def run(smoke=False):
    done = {(r["k"], r["n"], r["method"]) for r in map(json.loads, open(PATH))} if os.path.exists(PATH) else set()
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn"), initializer=G.warm) as P, open(os.devnull if smoke else PATH, "a") as f:
        put = lambda r: (f.write(json.dumps(r, default=lambda o: o.item()) + "\n"), f.flush())
        if smoke:
            for a in [P.submit(lasso, 0, 100), P.submit(fit, 0, 100, "pysr", 1.6, 20), P.submit(fit, 1, 100, "pysr_select20", 1.6, 20)]: r = a.result(); print({k: v for k, v in r.items() if k != "front"}, len(r.get("front", [])))
            return
        for n in (100, 200):
            for k in range(10):
                if (k, n, "lasso") not in done: put(P.submit(lasso, k, n).result())
        todo = [j for j in JOBS if j not in done]; print("todo", len(todo), flush=True)
        b = [P.submit(G.busy, 90) for _ in range(3)]; F = P.submit(G.cal).result(); [a.result() for a in b]
        last, live, c = time.time(), [], None; print("host factor", round(F, 3), time.ctime(), flush=True)
        while todo or live:
            while len(live) + bool(c) < 4 and todo:
                if time.time() - last > 3600 and c is None: c = P.submit(G.cal); last = time.time()
                else: live.append(P.submit(fit, *todo.pop(0), F))
            time.sleep(1)
            if c and c.done(): F, c = c.result(), None; print("host factor", round(F, 3), time.ctime(), flush=True)
            for a in [a for a in live if a.done()]: put(a.result()); live.remove(a)
    print("finished", time.ctime())

if __name__ == "__main__": run(dict(smoke=True, run=False)[sys.argv[1]])
