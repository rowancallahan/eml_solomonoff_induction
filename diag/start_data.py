"""Data of the test of notes/start_fix.patch (rules: notes/start_fix.md).  All open development data, nothing sealed.   AUD = checkout of grid-audit, VD = folder of mild-symbolic's vasst_data.py, GA = AUD   python diag/start_data.py
n1800  200 laws of 850,000-850,359 drawn again: the same law, slope and noise sd, 1,800 fresh rows.  From 850,012 on (the 12 before were looked at in the diagnosis), the lowest seeds: 140 with 3 or 4 inputs, 60 with 1 or 2
sin100 the 100 lowest seeds of 870,120-870,359 whose law holds sin or cos (seeds only, data = laws240.npz)      fam200: 811,500-811,699 (data = fam200.npz)
vasst  its 90 raw sets as vasst_data.py draws them"""
import os, sys, json, hashlib, numpy as np; A = os.environ["AUD"]; HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [f"{A}/audit", A]; import new_laws as NL
sha = lambda *a: hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in a)).hexdigest(); OUT = f"{HERE}/data_start"; N = 1800
def write(n, D): np.savez_compressed(f"{OUT}/{n}.npz", **{f"{s}_{k}": v for s, q in D.items() for k, v in q.items()}); return hashlib.sha256(open(f"{OUT}/{n}.npz", "rb").read()).hexdigest()
T = [t for t in json.load(open(f"{A}/data_new_laws/block_truths.json")) if t["seed"] >= 850_012]; Z = np.load(f"{A}/data_new_laws/block.npz"); pick = sorted([t["seed"] for t in T if t["p"] >= 3][:140] + [t["seed"] for t in T if t["p"] <= 2][:60]); T = {t["seed"]: t for t in T}
import sympy as sp; D, full, meta = {}, {}, []
for s in pick:
    t = T[s]; p = t["p"]; g = sp.lambdify(sp.symbols(f"x1:{p + 1}", positive=True), NL.sym(t["truth"]), "numpy"); X0, y0 = Z[f"{s}_X"], Z[f"{s}_y"]; assert .8 < np.std(y0 - g(*X0.T)) / t["sd"] < 1.2, "not the law of these data"
    rng = np.random.default_rng([s, NL.SALT, N]); X, Xt, Xe = (rng.uniform(a, b, (n, p)) for a, b, n in ((NL.LO, NL.HI, N), (NL.LO, NL.HI, 2000), (NL.HI, NL.HE, 2000))); f = g(*X.T); q = dict(X=X, y=f + t["sd"] * rng.standard_normal(N), Xt=Xt, ft=g(*Xt.T), Xe=Xe, fe=g(*Xe.T)); assert all(np.isfinite(v).all() for v in q.values())
    D[s] = dict(X=X, y=q["y"]); full[s] = q; meta.append(t | dict(sha256=NL.digest(q | dict(truth=t["truth"]))))
json.dump(meta, open(f"{OUT}/n1800_full_truths.json", "w")); H = dict(n1800=write("n1800", D), n1800_full=write("n1800_full", full))
sin = [r["seed"] for r in map(json.loads, open(f"{A}/results/sine240_base.jsonl")) if r["arm"] == "ours" and ("sin(" in r["key"] or "cos(" in r["key"])]; print(len(sin), "laws with sin / cos"); sin = sorted(sin)[:100]
import vasst_data as V; W = {i: {k: v for k, v in V.paper(k_).items() if k in "Xy"} for i, k_ in enumerate(V.PAPER)}; H["vasst"] = write("vasst", W)
json.dump(dict(seeds=dict(n1800=pick, sin100=sin, fam200=list(range(811_500, 811_700)), vasst=list(range(90))), vasst_names=V.PAPER, file=H, sets=dict(n1800={s: sha(q["X"], q["y"]) for s, q in D.items()}, vasst={i: sha(q["X"], q["y"]) for i, q in W.items()})), open(f"{OUT}/sets.json", "w")); print(H, len(pick), len(sin))
