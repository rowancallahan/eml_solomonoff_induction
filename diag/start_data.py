"""Data of the test of notes/start_fix.patch (rules: notes/start_fix.md).  All open development data, nothing sealed.   AUD = checkout of grid-audit, VD = folder of mild-symbolic's vasst_data.py, GA = AUD   python diag/start_data.py
n1800  200 laws of 850,000-850,359 drawn again: the same law, slope and noise sd, 1,800 fresh rows.  From 850,012 on (the 12 before were looked at in the diagnosis), the lowest seeds: 140 with 3 or 4 inputs, 60 with 1 or 2
sin200 200 laws with sin or cos, 300 rows as drawn before; lowest seeds, first all 113 of 870,120-870,359, then all 55 of 870,000-870,119, then 850,012-850,359 without the laws of n1800
fam400: 810,000-810,199 and 811,500-811,699, drawn by the host with audit/family.py, hashes here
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
json.dump(meta, open(f"{OUT}/n1800_full_truths.json", "w")); D0 = {s: sha(q["X"], q["y"]) for s, q in D.items()}; H = dict(n1800=write("n1800", D), n1800_full=write("n1800_full", full))
per = lambda k: "sin(" in k or "cos(" in k; key = lambda f: sorted(r["seed"] for r in map(json.loads, open(f"{A}/results/{f}.jsonl")) if r["arm"] == "ours" and per(r["key"])); a, b = key("sine240_base"), key("dev870_base"); c = [s for s in sorted(T) if per(T[s]["truth"]) and s not in pick]; sin = (a + b + c)[:200]; print("sin200 from the three blocks:", len(a), len(b), 200 - len(a) - len(b))
D, full, m2 = {}, {}, []; TR = {t["seed"]: t for n in ("laws240", "dev870") for t in json.load(open(f"{A}/data_new_laws/{n}_truths.json"))} | T
for s in sin:  # the rows as the versions had them, own test points
    t, (z, f0) = TR[s], next((np.load(f"{A}/data_new_laws/{n}.npz"), n) for n, r in (("laws240", range(870_120, 870_360)), ("dev870", range(870_000, 870_120)), ("block", range(850_012, 850_360))) if s in r); X, y = z[f"{s}_X"], z[f"{s}_y"]; assert sha(X, y) == json.load(open(f"{A}/data_new_laws/{f0}_sha256.json"))["sets"][str(s)] if f0 != "block" else len(y) == 300
    p = X.shape[1]; g = sp.lambdify(sp.symbols(f"x1:{p + 1}", positive=True), NL.sym(t["truth"]), "numpy"); assert .8 < np.std(y - g(*X.T)) / t["sd"] < 1.2, (s, "not the law of these data"); rng = np.random.default_rng([s, NL.SALT, 300, 2]); Xt, Xe = (rng.uniform(u, v, (2000, p)) for u, v in ((NL.LO, NL.HI), (NL.HI, NL.HE))); q = dict(X=X, y=y, Xt=Xt, ft=g(*Xt.T), Xe=Xe, fe=g(*Xe.T)); assert all(np.isfinite(v).all() for v in q.values())
    D[s] = dict(X=X, y=y); full[s] = q; m2.append(t | dict(sha256=NL.digest(q | dict(truth=t["truth"]))))
json.dump(m2, open(f"{OUT}/sin200_full_truths.json", "w")); H |= dict(sin200=write("sin200", D), sin200_full=write("sin200_full", full)); D1 = {s: sha(q["X"], q["y"]) for s, q in D.items()}
b0 = {t["seed"]: t for t in json.load(open(f"{A}/data_new_laws/block_truths.json")) if t["seed"] < 850_012}; dry = {}  # for the dry run, outside the test: y <= 0 somewhere
for i, n in ((0, N), (1, 300)):
    for s, t in b0.items():
        g = sp.lambdify(sp.symbols(f"x1:{t['p'] + 1}", positive=True), NL.sym(t["truth"]), "numpy"); rng = np.random.default_rng([s, NL.SALT, n, 9]); X = rng.uniform(NL.LO, NL.HI, (n, t["p"])); y = g(*X.T) + t["sd"] * rng.standard_normal(n)
        if y.min() <= 0 and (i == 0 or per(t["truth"])): dry[i] = dict(X=X, y=y); break
H["dry"] = write("dry", dry); assert len(dry) == 2
import family as F, vasst_data as V; FS = [*range(810_000, 810_200), *range(811_500, 811_700)]; DF = {s: sha((q := F.draw(s))["X"], q["y"]) for s in [*FS, 810_999]}; assert F.draw(810_999)["y"].min() <= 0; OLD = json.load(open(f"{A}/data_new_laws/fam200_sha256.json"))["sets"]; assert all(DF[int(s)] == h for s, h in OLD.items()), "not the family sets of the last test"
import os; W = {i: {k: v for k, v in V.paper(k_).items() if k in "Xy"} for i, k_ in enumerate(V.PAPER)}; H["vasst"] = write("vasst", W)
json.dump(dict(seeds=dict(n1800=pick, sin200=sin, fam400=FS, vasst=list(range(90))), vasst_names=V.PAPER, file=H, sets=dict(n1800=D0, sin200=D1, fam400=DF, dry={i: sha(q["X"], q["y"]) for i, q in dry.items()}, vasst={i: sha(q["X"], q["y"]) for i, q in W.items()})), open(f"{OUT}/sets.json", "w")); print(H, len(pick), len(sin))
