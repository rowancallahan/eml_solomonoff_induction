"""Full points of the optimization of the prior (notes/prior_optimization.md): every arm on every data set, set by set in turn on the same host, the first arm rotating.  GA = checkout of grid-audit; BUDGET, NP as in grid_test.py; STATES = directory of the scored states (one per arm)
python opt_run.py DIR OUT.jsonl K/N BLOCKS NAME=t,w,s,c .. ; DIR = start point + notes/patches/prior_knobs.patch; w = 0: the grammar's own share.  BLOCKS (comma): dev 810,000-810,199 | laws (the 205 of 850,000-850,359 without sin / cos) | trig (the 155 with) | cut1, cut2, cut4 (20 family sets with all, half, a quarter of their rows) | near nearly linear laws 764,048-764,143 (generator of the three-arm test; SYN = checkout of synthesis ad07a8f; the first 48 were used in prior_test.py) | final 810,300-810,499 (needs FINAL=yes: once, for the chosen setting)"""
import os, sys, json, subprocess, numpy as np; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"; GA = os.environ["GA"]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [GA + "/audit", GA]
LAWS = GA + "/data_new_laws/block"
def block(b):
    assert b != "final" or os.environ.get("FINAL") == "yes", "the final block is run once, at the end"
    if b in ("cut1", "cut2", "cut4"): import family as F; M = {s: F.draw(s)["meta"] for s in range(810_000, 810_200)}; return [s for s, m in M.items() if m["cell"] != "N" and m["N"] >= 300 and m["k"] <= 8][:20]
    return [t["seed"] for t in json.load(open(LAWS + "_truths.json")) if (not {"sin", "cos"} & set(t["kinds"])) == (b == "laws")] if b in ("laws", "trig") else list(dict(near=range(764_048, 764_144), dev=range(810_000, 810_200), final=range(810_300, 810_500))[b])
def law(s):
    import sympy as sp; z = np.load(LAWS + ".npz"); X, y = z[f"{s}_X"], z[f"{s}_y"]; t = next(t for t in json.load(open(LAWS + "_truths.json")) if t["seed"] == s); xs = sp.symbols(f"x1:{X.shape[1] + 1}", real=True)
    f = np.broadcast_to(sp.lambdify(xs, sp.sympify(t["truth"], locals={v.name: v for v in xs}), "numpy")(*X.T), len(X)); assert np.isfinite(f).all() and .6 < f.std() / (y - f).std() / t["snr"] < 1.4, "not the law of these data"; g = sp.lambdify(xs, sp.sympify(t["truth"], locals={v.name: v for v in xs}), "numpy"); rng = np.random.default_rng([s, 77]); Z = [rng.uniform(a, b, (2000, X.shape[1])) for a, b in ((.5, 5), (5, 7.5))]; F_ = [np.broadcast_to(g(*q.T), len(q)) for q in Z]; assert all(np.isfinite(q).all() for q in F_); return dict(X=X, y=y, Xt=Z[0], ft=F_[0], Xe=Z[1], fe=F_[1])  # own test points: the published law on the generator's ranges
def capped(q, f): return min(1., float(np.mean((q - f) ** 2) / f.var())) if np.isfinite(q).all() else 1.
def cut(b, s): import family as F; D = F.draw(s); n = len(D["y"]) // int(b[3:]); return D | dict(X=D["X"][:n], y=D["y"][:n])  # the first rows; test points, law and noise unchanged
def near(s): sys.path.append(os.environ["SYN"]); import bench_final as B; assert B.__file__.startswith(os.environ["SYN"]); return B.near(s)
def one(code, b, s):
    sys.path[:0] = [code, HERE]; import bench_unified as U, model, infer, family as F, family_grade as G; assert model.__file__.startswith(code) and infer.__file__.startswith(code) and [model.KT, model.KS, model.KC] == [json.loads(os.environ["THETA"])[i] for i in (0, 2, 3)]
    D = law(s) if b in ("laws", "trig") else near(s) if b == "near" else cut(b, s) if b[:3] == "cut" else F.draw(s)
    r = U.fit(D["X"], D["y"], "normal", budget=float(os.environ["BUDGET"]), seed=s, max_gb=8)[1]; st = r["st"]; o = dict(seed=s, block=b, secs=round(r["secs"], 1), lp=st.lp, top=st.top, trees=repr(st.trees))
    if "STATES" in os.environ: import pickle; C = sorted(r["m"].finite(), key=lambda c: -c.lp)[:2000]; pickle.dump(dict(seed=s, noise=r["m"].noise, states=[(c.top, c.trees, c.lev, c.lpr, c.v) for c in C]), open(f"{os.environ['STATES']}/{s}.pkl", "wb"))
    if b in ("laws", "near", "trig"): return o | {k: capped(U.pred(st, D[z]), D[f]) for k, z, f in (("mse_in", "Xt", "ft"), ("mse_ex", "Xe", "fe"))} | dict(noise_model=r["noise"]) | dict(cell=b, right=bool(U.check(r, D["Xt"], D["ft"], 1e-6)[0]))
    import decide as DE; e = DE.eq(st, D["meta"]["p"], D["X"]); return o | dict(expr=e) | {k: D["meta"][k] for k in ("cell", "p", "N", "k", "m", "noise")} | G.grade(e, D)
def run(code, out, shard, blocks, *arms):
    from multiprocessing.pool import ThreadPool; A = [(n, json.dumps(list(map(float, v.split(","))))) for n, v in (a.split("=") for a in arms)]; k, n = map(int, shard.split("/")); S = [(b, s) for b in blocks.split(",") for s in block(b)][k::n]; done = {(r["seed"], r["arm"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set(); print(len(S), "sets", A, flush=True)
    def go(j):
        i, (b, s) = j; o = []
        for a, th in A[i % len(A):] + A[:i % len(A)]:
            if (s, a) in done: continue
            env = os.environ | dict(THETA=th) | ({"STATES": d} if (d := os.environ.get("STATES", "") and f"{os.environ['STATES']}/{a}") else {}); d and os.makedirs(d, exist_ok=True)
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "one", os.path.abspath(code), b, str(s)], capture_output=True, text=True, env=env); assert p.returncode == 0, (j, a, p.stderr[-1500:]); o.append(json.loads(p.stdout.splitlines()[-1]) | dict(arm=a, theta=json.loads(th), host=os.environ.get("HOST", "?")))
        return o
    with ThreadPool(int(os.environ.get("NP", 3))) as P, open(out, "a") as f:
        for o in P.imap_unordered(go, enumerate(S)): f.write("".join(json.dumps(r) + "\n" for r in o)); f.flush()
if __name__ == "__main__": print(json.dumps(one(sys.argv[2], sys.argv[3], int(sys.argv[4])), default=float)) if sys.argv[1] == "one" else run(*sys.argv[1:])
