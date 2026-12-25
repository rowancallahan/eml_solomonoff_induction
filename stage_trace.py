"""Where the time of a fit goes and what it scores, stage by stage: a331ec8 (old), main-next (new), combined candidate without the scan (noscan).  Diagnosis only; the package is not changed, its functions are wrapped.
Data: open development laws 850,000-850,011 (outside the repair test) drawn again at 1,800 rows as in search-additive's diag/start_data.py; truth not used.   GA=   python stage_trace.py CODE ARM SEED SECONDS OUT.jsonl"""
import os, sys, json, time; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
code, arm, s, sec, out = os.path.abspath(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]; GA = os.environ["GA"]; assert 850_000 <= s <= 850_011 and (os.environ.get("EML_OFF") == "scan") == (arm == "noscan")
sys.path[:0] = [code]; import numpy as np, infer as I, bench_unified as U; assert I.__file__.startswith(code + "/") and U.__file__.startswith(code + "/")
sys.path += [f"{GA}/audit", GA]; import new_laws as NL, sympy as sp; from collections import Counter
t = next(t for t in json.load(open(f"{GA}/data_new_laws/block_truths.json")) if t["seed"] == s); g = sp.lambdify(sp.symbols(f"x1:{t['p'] + 1}", positive=True), NL.sym(t["truth"]), "numpy"); rng = np.random.default_rng([s, NL.SALT, 1800]); X = rng.uniform(NL.LO, NL.HI, (1800, t["p"])); y = g(*X.T) + t["sd"] * rng.standard_normal(1800)
stack, phase, own, cnt, scored, exact, n_run, n_climb = [], Counter(), Counter(), Counter(), Counter(), Counter(), [0], [0]; M = []; T0 = time.time(); log = []
cached = lambda: len(M[0].cache) if M else 0
def wrap(o, n, name, ph=None):  # ph: a phase, counted when no other phase is open
    if not hasattr(o, n): return
    f = getattr(o, n)
    def h(*a, **k):
        if n == "run": M[:] = [a[0]]
        p = ph and not any(q for *_, q in stack) and (ph() if callable(ph) else ph); t = time.time(); c = cached(); stack.append([name, 0., p]); r = f(*a, **k); d = time.time() - t; _, inner, _ = stack.pop(); own[name] += d - inner; cnt[name] += 1
        if stack: stack[-1][1] += d
        if p: phase[p] += d; scored[p] += cached() - c; p != "adopt" and log.append((p, round(t - T0, 1), round(d, 1), cached() - c))
        return r
    setattr(o, n, h)
def runs(): n_run[0] += 1; return f"chains {n_run[0]}"
def peels(): n_climb[0] += 1; return f"climb {min(n_climb[0], 5)}"
wrap(I, "run", "chains", runs); wrap(I.Peel, "pursue", "scan", "scan"); wrap(I.Peel, "climb", "climb", peels); wrap(I.Peel, "best", "best", "pilots"); wrap(I.Peel, "peel", "beam", "pilots"); wrap(I.Peel, "__init__", "tables", "pilots"); wrap(I.Model, "adopt", "adopt", "adopt"); wrap(I.Model, "finite", "finite", "finite"); wrap(I.Model, "polish", "polish", "final"); wrap(I.Model, "icept", "icept", "final"); wrap(I, "pick", "pick", "pilots")
for n in ("clean", "local", "guess", "waves"): wrap(I.Peel, n, n)
for n in ("build", "informed", "block", "wrap", "deep", "fit"): wrap(I.Model, n, n)
E0 = I.Peel.exact
def ex(P, top, R):
    a = len(P.tab); r = E0(P, top, R); exact[next((p for *_, p in stack if p), "other")] += len(P.tab) - a; return r
I.Peel.exact = ex; r = U.fit1(X, y, "normal", budget=sec, seed=0, max_gb=8); m = r["m"]
print(json.dumps(dict(seed=s, arm=arm, p=t["p"], secs=round(r["secs"], 1), n_scored=r["n_scored"], lp=round(float(r["st"].lp), 1), expanded=bool(r["expanded"]), sweeps=r["sweeps"], phase={k: round(v, 1) for k, v in phase.items()}, scored=dict(scored), exact=dict(exact), own={k: round(v, 1) for k, v in own.most_common()}, calls=dict(cnt), log=log), default=lambda o: o.item()), file=open(out, "a"))
