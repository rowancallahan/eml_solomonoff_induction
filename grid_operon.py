"""Operon (rand_base.operon, full operator set) on the grid suites, 120 reference-host seconds per fit. usage: python grid_operon.py [check]  (resumable) -> results/grid_operon_SUITE.jsonl
Data and case names: grid_v2.jobs / data. exact = rand_base.score (constants refit to the noise-free test points) with the suite's tolerance; nguyen: max |fit - f| < 1% of max |f|, no refit, as our nguyen row
(exact_refit keeps the refit version).
Final formula: smallest BIC on the Pareto front (pyoperon's default MDL assumes noise sd 1; those rows are *_mdl1.jsonl). front = the whole front; front_exact = some member passes the same test (an upper bound). Host factor = wall time of `rand_like.py fair_term 109` under 4-way load / 20.3 s, at start / restart (median of 4) and hourly; budget = round(120 * factor) raw s."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, threading, numpy as np, sympy as sp
from multiprocessing.pool import ThreadPool
import grid_v2 as GV, rand_base as rb
SUITES = ("odd", "autofe", "nguyen", "poisson", "classic", "wide"); TOL = dict(odd=1e-6, autofe=1e-6, nguyen=1e-2, poisson=1e-6, classic=1e-6, wide=1e-8)
class Fake:  # numpy stand-in: run the suites' own lambdas on sympy symbols
    pi = sp.pi; exp, log, sqrt, sin, cos = (staticmethod(np.vectorize(f, otypes=[object])) for f in (sp.exp, sp.log, sp.sqrt, sp.sin, sp.cos)); log10 = staticmethod(np.vectorize(lambda a: sp.log(a) / sp.log(10), otypes=[object]))
def truth(s, c, p):  # sympy expression in x1..xp
    xs = rb.SYM(p); X = np.array([xs], dtype=object)
    if s == "nguyen": import data_papers as D; return sp.sympify(D.gen(c)[2], locals={f"x{j}": x for j, x in enumerate(xs)} | ({"x": xs[0]}))
    import bench_classic as BC, bench_wide as BW, bench_odd as BO, bench_autofe as BA, bench_poisson as BP
    M = dict(classic=BC, wide=BW, odd=BO, autofe=BA, poisson=BP)[s]; old, M.np = M.np, Fake
    if s == "classic": e = BC.T[c.split("|")[0]][1](*xs)
    elif s == "poisson": _, _, f, th, _, _ = BP.T[c.split("|")[0]]; e = f(X, np.array(th))
    else: e = dict(wide=lambda: BW.T[c.split("|")[0]][0](X), odd=lambda: BO.TRUTHS[c][0](X), autofe=lambda: BA.TR[c][0](X))[s]()
    M.np = old; return sp.sympify(np.asarray(e, dtype=object).item())
def fmt(e):  # sympy -> Operon infix (add, mul, div, ^ 2, sqrt, exp, log, sin, cos; X1..; 12 decimals)
    if not e.free_symbols: return f"({float(e):.12f})"
    if e.is_Symbol: return "X" + e.name[1:]
    if e.is_Add or e.is_Mul: return "(" + (" + " if e.is_Add else " * ").join(map(fmt, e.args)) + ")"
    if isinstance(e, (sp.exp, sp.log, sp.sin, sp.cos)): return f"{e.func.__name__}({fmt(e.args[0])})"
    assert e.is_Pow, e; b, n = e.args
    if n.is_Integer:
        k = abs(int(n)); t = " * ".join([f"(({fmt(b)}) ^ 2)"] * (k // 2) + [fmt(b)] * (k % 2)); return f"({t})" if n > 0 else f"((1.000000000000) / ({t}))"
    if abs(n) == sp.S.Half: return f"sqrt({fmt(b)})" if n > 0 else f"((1.000000000000) / sqrt({fmt(b)}))"
    return f"exp(({fmt(n)} * log({fmt(b)})))"
parse = lambda s, p: sp.sympify(s, locals={f"X{j + 1}": x for j, x in enumerate(rb.SYM(p))})  # the line in rand_base.operon
ev = lambda e, X: np.broadcast_to(np.asarray(sp.lambdify(rb.SYM(X.shape[1]), e, "numpy")(*X.T), float), len(X))
def judge(s, e, X, Xt, ft):  # -> exact under rand_base.score, max rel. error after the refit
    strict, err, _ = rb.score(e, dict(X=X, Xt=Xt, ft=ft)); ok = strict if TOL[s] == 1e-6 else err is not None and err < TOL[s] and (TOL[s] > 1e-6 or strict); return bool(ok), err
def check():
    for s in SUITES:
        C = sorted({c for c, k in GV.jobs(s)})
        for c in C:
            X, _, _, Xt, ft, tol = GV.data(s, c, 0); assert tol == TOL[s]; t = truth(s, c, X.shape[1]); assert np.abs(ev(t, Xt) - ft).max() < 1e-9 * np.abs(ft).max(), (s, c, t)
            ok, err = judge(s, parse(fmt(t), X.shape[1]), X, Xt, ft); assert ok, (s, c, err, fmt(t))
        print("accepts", s, len(C), flush=True)
    for s, c, j, n in (("odd", "x1^2*x2-x3", 0, 3), ("autofe", "gravity", 2, -3), ("nguyen", "nguyen1", 0, None), ("poisson", "hill2|100", 0, None), ("classic", "gravity G m1 m2/r^2|0.01", 2, -3), ("wide", "x^2|rel", 0, 3)):
        X, _, _, Xt, ft, _ = GV.data(s, c, 0); xs = rb.SYM(X.shape[1]); t = truth(s, c, X.shape[1]); x = xs[j]
        if s == "nguyen": w = t - x ** 3 + x ** 4
        elif s == "poisson": w = t.subs(x ** 2, x ** 3)
        else: old = x ** (2 if n > 0 else -2); assert t.has(old), t; w = t.subs(old, x ** n)
        assert w != t; ok, err = judge(s, parse(fmt(w), X.shape[1]), X, Xt, ft); assert not ok, (s, c, err)
        if s == "nguyen": assert np.abs(ev(w, Xt) - ft).max() > .01 * np.abs(ft).max()
        print("rejects wrong exponent", s, c, f"{err:.2g}")
    X, _, _, Xt, ft, _ = GV.data("classic", "Bateman 5(exp(-0.2 t) - exp(-1.5 t))|0.01", 0)  # +c and -c in one formula
    e = parse("((5.000000000000 * exp(((-0.200000000000) * X1))) + ((-5.000000000000) * exp(((-1.500000000000) * X1))))", 1); assert {sp.Float(5), sp.Float(-5)} <= e.atoms(sp.Float), e; assert judge("classic", e, X, Xt, ft)[0]
    X = np.random.default_rng(0).uniform(.5, 3, (100, 2)); f = .7 * X[:, 0] ** 2 - .7 * X[:, 1] + .7
    e = parse("((0.700000000000) + ((0.700000000000 * ((X1) ^ 2)) + ((-0.700000000000) * X2)))", 2); assert judge("classic", e, X, X, f)[0]; print("accepts +c / -c", flush=True)
BIC = "bayesian_information_criterion"; BAD = (sp.I, sp.zoo, sp.nan, sp.oo, -sp.oo)
def member(s, e, pred, X, Xt, ft):  # -> exact, max rel. error, exact_refit, max rel. error after the refit
    ok, err = (False, None) if e.has(*BAD) else judge(s, e, X, Xt, ft); raw = float(np.abs(pred - ft).max() / np.abs(ft).max())
    return (raw < TOL[s], raw, ok, err) if s == "nguyen" else (ok, err, ok, err)
num = lambda v: None if v is None or not np.isfinite(v) else float(v)
def solved(truth, model):  # srbench.solved, but a check process that dies counts as unsolved (fix of branch grid-operon-gplearn; theirs blocks on q.get())
    import srbench as S, multiprocessing as mp
    q = mp.Queue(); p = mp.Process(target=S.check, args=(truth, model, q)); p.start(); p.join(S.SIMP)
    if p.is_alive(): p.terminate(); return None, None
    return tuple(q.get()) if p.exitcode == 0 else (None, None)
def srb(c, k, B):  # srbench.py (branch srbench, unchanged): m_operon_full, default MDL pick, their data and solved check
    import pyoperon.sklearn as ps, srbench as S
    class Keep(ps.SymbolicRegressor):
        def fit(self, X, y): global O; O = self; return super().fit(X, y)
    ps.SymbolicRegressor = Keep; S.BUDGET = B; S.solved = solved; name, noise = c.split("|"); r = S.one("operon_full", name, k, float(noise)); st = O.stats_
    assert O.model_selection_criterion == "minimum_description_length" and O.model_ is min(O.pareto_front_, key=lambda m: m[O.model_selection_criterion])["tree"]
    evals = st["residual_evaluations"] + st["jacobian_evaluations"]; stop = "time" if r["secs"] >= B else "generations" if st["generations"] >= 10 ** 6 else "evaluations" if evals >= 10 ** 9 else "other"
    front = [dict(expr=O.get_model_string(m["tree"], 17), length=m["length"], mse=float(m["mean_squared_error"]), bic=float(m[BIC]), mdl=float(m["minimum_description_length"])) for m in O.pareto_front_]
    keep = {q: r[q] for q in ("problem", "noise", "truth", "r2_test", "r2_clean", "acc", "solved", "solved_clean")} | dict(check_failed=r["solved"] is None)
    print(json.dumps(dict(keep, secs_raw=r["secs"], exact=bool(r["solved"]), expr=r["model"], model=O.get_model_string(O.model_, 17), criterion=O.model_selection_criterion, stop=stop, generations=st["generations"], evaluations=evals, front=front)))
def one(s, c, k, B):
    if s == "srbench": return srb(c, k, B)
    import pyoperon.sklearn as ps
    class Keep(ps.SymbolicRegressor):  # keeps the fitted object of the unchanged adapter
        def fit(self, X, y): global O; O = self; self.model_selection_criterion = BIC; return super().fit(X, y)
    ps.SymbolicRegressor = Keep; rb.BUDGET = B; X, y, _, Xt, ft, _ = GV.data(s, c, k); np.seterr(all="ignore")
    t = time.time(); e = rb.operon(X, y, k)[0]; secs = time.time() - t; st = O.stats_; pred = O.predict(Xt); top = np.abs(ft).max()
    evals = st["residual_evaluations"] + st["jacobian_evaluations"]; stop = "time" if secs >= B else "generations" if st["generations"] >= 10 ** 6 else "evaluations" if evals >= 10 ** 9 else "other"
    assert O.model_selection_criterion == BIC and O.model_ is min(O.pareto_front_, key=lambda m: m[BIC])["tree"]
    ok, err, rok, rerr = member(s, e, pred, X, Xt, ft); front = []
    for m in O.pareto_front_:
        txt = O.get_model_string(m["tree"], 17); em = parse(O.get_model_string(m["tree"], 12), X.shape[1]); q = member(s, em, O.evaluate_model(m["tree"], Xt), X, Xt, ft)
        front.append(dict(expr=txt, length=m["length"], mse=float(m["mean_squared_error"]), bic=float(m[BIC]), mdl=float(m["minimum_description_length"]), exact=bool(q[0]), maxerr=num(q[1]), exact_refit=bool(q[2])))
    extra = dict(exact_refit=bool(rok), maxerr_refit=num(rerr), front_exact_refit=any(m["exact_refit"] for m in front)) if s == "nguyen" else {}
    print(json.dumps(dict(secs_raw=round(secs, 1), exact=bool(ok), maxerr=num(err), expr=str(e), model=O.get_model_string(O.model_, 17), truth=str(truth(s, c, X.shape[1])), criterion=BIC,
                          stop=stop, generations=st["generations"], evaluations=evals, parse_err=float(np.nan_to_num(np.abs(ev(e, Xt) - pred).max() / top, nan=1e300)), front_exact=any(m["exact"] for m in front), front=front) | extra))
def run(*a):
    p = subprocess.run([sys.executable, *a], capture_output=True, text=True); 
    if p.returncode: print(a, p.stderr[-3000:], flush=True); os._exit(1)  # stop the whole run at once
    return p.stdout
def cal(_=0): t = time.time(); run("rand_like.py", "fair_term", "109"); return time.time() - t
def log_cal(ts, why):
    F = float(np.median(ts)) / 20.3; print(why, "host factor", round(F, 3), ts, flush=True)
    with open("results/grid_operon_cal.jsonl", "a") as f: f.write(json.dumps(dict(time=time.strftime("%F %T"), why=why, secs=[round(t, 2) for t in ts], host_factor=round(F, 3))) + "\n")
    return F
def main():
    path = lambda s: f"results/grid_operon_{s}.jsonl"; todo = []
    for s in SUITES[:-1]:  # wide is run elsewhere
        done = {(r["case"], r["seed"]) for r in map(json.loads, open(path(s)))} if os.path.exists(path(s)) else set(); todo += [(s, c, k) for c, k in GV.jobs(s) if (c, k) not in done]
    import srbench as S
    done = {(r["case"], r["seed"]) for r in map(json.loads, open(path("srbench")))} if os.path.exists(path("srbench")) else set()
    todo += [("srbench", f"{n}|{z}", 0) for z in (0, .01) for n in S.SUBSET if (f"{n}|{z}", 0) not in done]
    print(len(todo), "fits to do", flush=True); L = threading.Lock()
    with ThreadPool(4) as P: F = log_cal(P.map(cal, range(4), chunksize=1), "start"); last = time.time()
    def worker(_):
        nonlocal F, last
        while True:
            with L:
                due = todo and time.time() - last > 3600
                if due: last = time.time()
                elif not todo: return
                else: s, c, k = todo.pop(0); f = F
            if due: F = log_cal([cal()], "hourly"); continue
            B = round(120 * f); r = json.loads(run("grid_operon.py", "one", s, c, str(k), str(B)))
            row = dict(suite=s, case=c, seed=int(k), method="operon", budget=120, secs=round(r["secs_raw"] / f, 1), host_factor=round(f, 3)) | r
            with L:
                with open(path(s), "a") as out: out.write(json.dumps(row) + "\n")
                print(s, c, k, row["exact"], row["secs_raw"], row["stop"], flush=True)
    with ThreadPool(4) as P: P.map(worker, range(4), chunksize=1)
    print("DONE", flush=True)
if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["one"]: one(a[1], a[2], int(a[3]), int(a[4]))
    elif a == ["check"]: check()
    else: main()
