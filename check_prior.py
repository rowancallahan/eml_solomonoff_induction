"""The user's prior table (model.PRIOR, class Prior).    python check_prior.py REF scores | tables | fits k/n      REF: folder with model.py and infer.py of final-v3-fix; OPEN: folder of the open sets (*.npz)
scores: 300 stored equations score as before (1e-9); tables: bad tables stop, a changed table gives the score written out by hand; fits: 12 full fits without a time limit give the same equation"""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"
import sys, json, glob, time, importlib.util, itertools, numpy as np, model, infer; from fractions import Fraction; from math import log
def ref(*names):
    keep = {n: sys.modules.pop(n) for n in ("model", "infer")}; sys.path.insert(0, sys.argv[1]); M = [importlib.import_module(n) for n in names]; assert all(m.__file__.startswith(sys.argv[1]) for m in M); sys.path.pop(0); sys.modules.update(keep); return M
def stop(**kw):
    p = os.popen(f"{sys.executable} -c \"import model; model.Prior(**{kw!r})\" 2>&1").read(); assert "AssertionError" in p, kw; return p.strip().splitlines()[-1]
if sys.argv[2] == "scores":
    m0, _ = ref("model", "infer"); R = [json.loads(l) for f in sorted(glob.glob("results/grid_final1_all_*.jsonl")) for l in open(f)]; R = [eval(r["eq.trees"], dict(Fraction=Fraction)) for r in R if r["suite"] != "real" and r["status"] == "ok"]; R = [T for T in R if T][::4][:300]; rng = np.random.default_rng(0); d = []; assert len(R) == 300
    for T in R:
        p = 1 + max(int(q) for q in __import__("re").findall(r"\('x', (\d+)\)", repr(T))); X = rng.uniform(.5, 2, (60, p)); y = np.exp(.2 * X.sum(1) / p ** .5) + .1 * rng.standard_normal(60)
        for w, top in ((.5, 0), (.2, 1)): a, b = m0.Model(X, y, w=w).score(top, list(T)), model.Model(X, y, w=w).score(top, list(T)); assert a.lev == b.lev; d.append(abs(a.lpr - b.lpr))
    assert max(d) < 1e-9; print(f"scores: {len(d)} equal, largest difference {max(d):.1e}")
elif sys.argv[2] == "tables":
    for kw in (dict(bits=dict(sin=.5)), dict(bits=dict(sin=-1.)), dict(free=.9), dict(w=1.), dict(stop=0.), dict(bits=dict(tan=9.))): print(" stops:", stop(**kw))
    for kw in (dict(nest=-1.), dict(w=.3, plain=.5), dict(plain=.5, ends=.5)): print(" stops:", stop(**kw))
    a, b = model.STD, model.Prior(plain=model.STD.plain, ends=model.STD.ends); assert abs(a.w - b.w) < 1e-12 and abs(a.stop - b.stop) < 1e-12; h = model.Prior(plain=.5, ends=.6); print(f"default: plain {a.plain:.4f}, ends {a.ends:.4f}; plain = .5, ends = .6 needs w {h.w:.4f}, stop {h.stop:.4f}")
    x, y_ = ("x", 0), ("x", 1); ln, d = lambda e: ("ln", e), model.Prior(nest=3.); n = lambda *T: round(float(model.bits(T, 4, .5, d) - model.bits(T, 4, .5)), 9) / 3
    for T, k in (((x,), 0), ((ln(x), ("sin", y_)), 0), ((("sin", ln(x)),), 1), ((("sin", ("sc", ln(x))),), 1), ((("sc", ln(x)),), 0), ((("sin", ("sc", x)),), 0), ((("mul", ("mul", x, y_), ("x", 2)),), 1), ((ln(x), ("sin", ln(x))), 1), ((("mul", ln(x), ln(x)),), 2), ((("sq", ("sin", ln(x))),), 2)): assert n(*T) == k, (T, n(*T), k)
    P = dict(w=.3, exp_output=.4, stop=.7, free=.5, rational=.2, bits=dict(sin=9., mul=5., x=3.5)); X = np.random.default_rng(0).uniform(.5, 2, (30, 3)); y = X[:, 0] + 1; m = model.Model(X, y, prior=P); L = model.PRIOR["bits"]; W0 = 2 ** -3.5; oth = log(.7 / (1 - W0)); ln2 = log(2)
    hand = log(.7) + 2 * log(.3) + log(.4) + log(2) + log(.3 / 3) + oth - ln2 * (9 + L["sc"] - np.log2(.5) + 3.5 + np.log2(3)); assert abs(m.lprior(1, (("sin", ("sc", ("x", 1))), ("x", 0))) - hand) < 1e-9
    T = [("x", j) for j in range(3)]; T += [("mul", a, b) for a, b in itertools.combinations_with_replacement(T, 2)] + [(u, a) for u in model.U for a in T + [("1",)]] + [("mul", ("1",), a) for a in T] ; s = sum(np.exp(m.lprior(t, (e,))) for t in (0, 1) for e in T); assert s < .7 * .3; print(f"tables: hand-written score equal; one root, {len(T)} trees: prior {s:.4f} < {.7 * .3:.2f}")
else:
    _, i0 = ref("model", "infer"); k, n = map(int, sys.argv[3].split("/")); Z = {q[:-2]: f for f in sorted(glob.glob(os.environ["OPEN"] + "/*.npz")) for q in np.load(f).files if q.endswith("_X")}; K = [q for q in sorted(Z) if np.load(Z[q])[q + "_X"].shape[1] <= 30]; K = K[::len(K) // 12][:12]; assert len(K) == 12
    for q in K[k::n]:
        z = np.load(Z[q]); r = []
        for i in (i0, infer): t = time.time(); m, _ = i.fast(z[q + "_X"], z[q + "_y"]); s = m.icept(max(m.finite(), key=lambda s: s.lp)); r.append((s, len(m.cache), round(time.time() - t, 1)))
        a, b = r[0][0], r[1][0]; same = (a.top, a.trees) == (b.top, b.trees) and np.allclose(a.v, b.v, rtol=1e-9, atol=1e-9 * np.abs(a.v).max()); print(q, z[q + "_X"].shape, "same" if same else "DIFFERENT", "scored", r[0][1], r[1][1], "s", r[0][2], r[1][2], b.top, b.trees if same else (a.trees, a.lp, b.trees, b.lp), flush=True)
