"""The near-tie note inside main_next3 (near.py of this patch) against the confirmed near.py (synthesis, f56e1224a93978b4), on real fits.  usage: NEW=dir OLDNEAR=near.py MILD=dir GA=dir SYN=dir TIME200=data_new_laws/time200 (grid-audit) python check_near.py SECONDS|0 K/N      (0: no limit; else a limit, so that many fits are cut)
Per set: the lines of both notes without a clock are the same; the note leaves the fit alone (every scored state, its score, the reported state); with the clock it ends in time and names what it left out; printed equation = prediction."""
import os, sys, time, json, re, importlib.util as IU
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
c = os.path.abspath(os.environ["NEW"]); sys.path[:1] = [c, os.environ["MILD"]]; import numpy as np, infer, bench_unified as U, near, opt_run as R; assert near.__file__.startswith(c + "/") and infer.__file__.startswith(c + "/")
sp = IU.spec_from_file_location("near_old", os.environ["OLDNEAR"]); old = IU.module_from_spec(sp); sp.loader.exec_module(old); B, (k, n) = float(sys.argv[1]), map(int, sys.argv[2].split("/")); np.seterr(all="ignore")
SETS = [("family", s) for s in range(810_010, 810_050)] + [("near", s) for s in range(764_048, 764_058)] + [("laws", s) for s in R.block("laws")][:20] + [("rows1800", int(s)) for s in sorted(json.load(open(os.environ["TIME200"] + "_sha256.json"))["sets"])[::5]]
FN = {k: getattr(np, v) for k, v in dict(sin="sin", cos="cos", exp="exp", ln="log", sqrt="sqrt", add="add", mul="multiply", sub="subtract", div="divide", sq="square", neg="negative", inv="reciprocal").items()} | dict(cube=lambda a: a ** 3, eml=lambda a, b: np.exp(a) - np.log(b))
for b, s in SETS[k::n]:
    D = dict(zip("Xy", (np.load(os.environ["TIME200"] + ".npz")[f"{s}_{q}"] for q in "Xy"))) if b == "rows1800" else R.law(s) if b == "laws" else R.near(s) if b == "near" else __import__("family").draw(s); r = U.fit(D["X"], D["y"], "normal", seed=s, max_gb=3, **(dict(budget=B) if B else {}))[1]; m, st = r["m"], r["st"]; X = D["X"]
    v = eval(r["say"].split("\n")[0].split("noise): ")[1], FN | {f"x{j + 1}": X[:, j] for j in range(X.shape[1])}); p = U.pred(st, X); assert np.abs(v - p).max() < .05 * np.abs(p).max() + .05 * D["y"].std(), (b, s, r["say"])
    q = r["noise"] == "normal" and not st.top; assert ("near" in r) == q; row = dict(block=b, seed=s, N=len(X), p=X.shape[1], K=len(st.trees), noise=r["noise"], top=st.top, secs=round(r["secs"], 1), near_secs=r.get("near_secs"), lines=r.get("near"))
    if q:
        snap = lambda: ({k: (x.lp, x.v.tobytes() if x.v is not None else None) for k, x in m.cache.items()}, st.lp, st.v.tobytes(), st.trees); a = snap(); t = time.time(); A = near.text(near.note(m, st)); t1 = time.time(); ref = m.fit(st.top, st.trees, st.v[1 + len(st.trees):])[0] + st.lpr - st.lp; O = old.text(old.note(m, st)) if ref < .5 else A  # the confirmed note stops with an error above .5
        assert snap() == a, "the note changed the fit"; assert A == O, ("not the confirmed lines", b, s, A, O); row |= dict(free_secs=round(t1 - t, 3), same=True, refit_minus_lp=float(ref))
        L = []; near.note(m, st, time.time() - 1, L); assert len(L) == len(st.trees), "without time every term must be named"
    print(json.dumps(row), flush=True)
