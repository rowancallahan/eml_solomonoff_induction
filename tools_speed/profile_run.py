"""Where the time of one budgeted fit goes (measurement only; the code under test is not changed: its functions are wrapped from outside).
usage: python profile_run.py CODE_DIR DATA_DIR SPEC REF_SECONDS HOST_FACTOR -> one JSON row.  DATA_DIR: a grid-mae checkout (grid and real loaders) | "-"
SPEC: grid:SUITE:CASE:SEED | real:NAME | p1000:K:N | lin:CELL:SEED (core_linear.py next to this file's cwd) | nonlin:P:SEED | n10k:A | n10k:B
Time is exclusive: a wrapped function's time counts for its own class until it calls another wrapped function. Classes: pool (build, library), lm (Model.fit: the exact fits),
exact (state, score, init, adopt around the fits), fast (greedy, proj, nbr, tables, pre and the informed / block / wrap moves), deep (deep, table, grow, qto, dfast, prep, up),
peel (the regression move: peel, pick, pairs, simple, class Peel), polish, other (the chains' loop and everything not wrapped).
found: seconds into a noise model's fit when its running best score first came within .01 of the best score before polish."""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [sys.argv[1], here] + [sys.argv[2]] * (sys.argv[2] != "-") + [os.getcwd()]
import json, time, resource, functools, types, numpy as np, bench_unified as U, graph_eml as G
spec, ref, F = sys.argv[3].split(":"), float(sys.argv[4]), float(sys.argv[5]); kind = spec[0]; noise, kw = "normal", {}
if kind == "grid":
    import grid_mae as GM; s, c, k = spec[1], spec[2], int(spec[3]); X, y, _ = GM.data(s, c, k); kw["seed"] = k
    if s in ("fair_term", "new_forms"): import rand_like as L; noise = L.cell(s, GM.CELL[s].index((c, k)))[4]
    else: import grid_v2 as GV; noise = GV.data(s, c, k)[2]
elif kind == "real": import run_real as R, data_papers as D; X, y, j, tr, te, ex = R.split(*D.load(spec[1])[:2]); X, y = X[tr], y[tr]
elif kind == "p1000": import p1000 as P; X, y = P.data(int(spec[1]), int(spec[2]))[:2]
elif kind == "lin": import core_linear as CL; X, y = CL.sim(CL.CELLS[spec[1]], int(spec[2]))[:2]
elif kind == "nonlin": rng = np.random.default_rng(int(spec[2])); X = rng.standard_normal((200, int(spec[1]))); f = 1 + X[:, 3] - X[:, 7] + 1.5 * np.exp(.8 * X[:, 11]); y = f + f.std() / np.sqrt(5) * rng.standard_normal(200)
else:
    assert kind == "n10k"; rng = np.random.default_rng(770_000 + (spec[1] == "B")); X = rng.uniform(.5, 3, (10_000, 5 if spec[1] == "A" else 8))
    f = X[:, 0] * X[:, 1] / (1 + X[:, 2]) + X[:, 3] if spec[1] == "A" else 1 + X[:, 0] - X[:, 4] + 2 * np.exp(-.7 * X[:, 2]) + X[:, 5] * X[:, 6]; y = f + f.std() / np.sqrt(20) * rng.standard_normal(10_000)
CLS = dict(pool=["Model.build", "library", "_lib"], lm=["Model.fit"], exact=["Model.state", "Model.score", "Model.init", "Model.adopt"], polish=["Model.polish"],
           fast=["Model.greedy", "Model.proj", "Model.nbr", "Model.tables", "Model.pre", "Model.informed", "Model.block", "Model.wrap", "Model.dec"], deep=["deep", "table", "grow", "qto", "dfast", "prep", "up"], peel=["peel", "pick", "pairs", "simple"])
T, calls, stack, mark = dict.fromkeys([*CLS, "other"], 0.), dict.fromkeys(CLS, 0), ["other"], [time.perf_counter()]
def sw(c): now = time.perf_counter(); T[stack[-1]] += now - mark[0]; mark[0] = now; stack.append(c) if c else stack.pop()
def wrapped(f, c):
    @functools.wraps(f)
    def g(*a, **k):
        sw(c); calls[c] += 1; r = f(*a, **k); sw(None); return r
    return g
def hook(owner, name, c):
    f = owner.__dict__.get(name) if isinstance(owner, type) else getattr(owner, name, None)
    if f is None and isinstance(owner, type): f = next((b.__dict__[name] for b in owner.__mro__ if name in b.__dict__), None)
    if isinstance(f, types.FunctionType): setattr(owner, name, wrapped(f, c)); return True
done = {c: [n for n in ns if hook(G.Model if n.startswith("Model.") else G, n.split(".")[-1], c)] for c, ns in CLS.items()}
if hasattr(G, "Peel"): done["peel"] += ["Peel." + n for n, f in list(vars(G.Peel).items()) if isinstance(f, types.FunctionType) and hook(G.Peel, n, "peel")]
runs, cur = [], {}
st0 = G.Model.state
def state(s, top, items):
    r = st0(s, top, items)
    if r.lp > cur.get("best", -G.INF): cur["best"] = r.lp; cur["trace"].append((time.perf_counter() - cur["t0"], r.lp))
    return r
po0 = G.Model.polish
def polish(s, st): cur.setdefault("lp_end", st.lp); cur.setdefault("t_end", time.perf_counter() - cur["t0"]); return po0(s, st)
f10 = U.fit1
def fit1(X, y, noise, **k):
    sw("other"); sw(None); cur.clear(); cur.update(t0=time.perf_counter(), trace=[], T0=dict(T)); r = f10(X, y, noise, **k); sw("other"); sw(None); tot = time.perf_counter() - cur["t0"]
    runs.append(dict(noise=noise, secs=tot / F, found=next((t for t, lp in cur["trace"] if lp >= cur["lp_end"] - .01), cur["t_end"]) / F,  # default: the best state entered the cache without a call of state (adopt): counted as found at the end of the search
                      search_end=cur["t_end"] / F, n_scored=r["n_scored"], share={c: (T[c] - cur["T0"][c]) / tot for c in T}, expanded=bool(r["expanded"]), sweeps=r["sweeps"])); return r
G.Model.state, G.Model.polish, U.fit1 = state, polish, fit1
t = time.perf_counter(); g, d = U.fit(X, y, noise, budget=.92 * ref * F, max_gb=float(os.environ.get("MAX_GB", 8)), **kw); sw("other"); sw(None); raw = time.perf_counter() - t; st = d["st"]; tot = sum(T.values())
ch = next(r for r in runs if r["noise"] == d["noise"])
print(json.dumps(dict(spec=sys.argv[3], n=len(y), p=X.shape[1], ref=ref, secs=round(raw / F, 1), share={c: round(v / tot, 4) for c, v in T.items()}, calls=calls, noise2=round(sum(r["secs"] for r in runs[1:]) * F / raw, 4), models=len(runs),
                      found=round(ch["found"], 1), found_share_of_its_fit=round(ch["found"] / ch["secs"], 3), found_share_of_all=round((ch["found"] + sum(r["secs"] for r in runs[:runs.index(ch)])) * F / raw, 3), runs=runs, rule=d["noise"],
                      rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, K=len(st.trees), lp=round(float(st.lp), 2), key=U.key(st)[:200], wrapped=done)), flush=True)
