"""Score-gap classification (method of score_gap_v2.py) for losses of graph-v2 b0301de not yet diagnosed: wide Coulomb / G m1 m2 / normal (abs noise),
classic Doppler, linreg p250 / p250_int.  V3DIR=/tmp/v3 (worktree of b0301de, unedited) python score_gap_other.py run [procs] > results/score_gap_other.jsonl"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
V3 = os.environ.get("V3DIR", "/tmp/v3"); sys.path.insert(0, V3)
import json, time, collections, numpy as np
from fractions import Fraction as Fr
import graph_eml as G, bench_unified as B, bench_classic as BC, bench_wide as BW, bench_linreg as BL
assert G.__file__.startswith(V3)
x0, x1, x2, x3 = [("x", j) for j in range(4)]; ln = lambda e: ("ln", e)
FORMS = {  # target prefix -> [(label, top, [(tree, free constants)])]
    "I.12.2": [("q1 q2/(eps r^2)", 0, [(("div", ("mul", x0, x1), ("mul", x2, ("sq", x3))), ())]), ("exp: ln q1 + ln q2 - ln eps - 2 ln r", 1, [(ln(x0), ()), (ln(x1), ()), (ln(x2), ()), (ln(x3), ())]),
               ("(q1/eps)(q2/r^2)", 0, [(("mul", ("div", x0, x2), ("div", x1, ("sq", x3))), ())])],
    "I.13.12": [("m1 m2 (1/r1 - 1/r2)", 0, [(("mul", ("mul", x0, x1), ("sub", ("inv", x3), ("inv", x2))), ())]), ("m1 m2 (r2 - r1)/(r1 r2)", 0, [(("mul", ("mul", x0, x1), ("div", ("sub", x2, x3), ("mul", x2, x3))), ())]),
                ("m1 m2 (r2 - r1) / (r1 r2), one division", 0, [(("div", ("mul", ("mul", x0, x1), ("sub", x2, x3)), ("mul", x2, x3)), ())])],
    "I.6.2": [("exp(c (th/sig)^2)/sig", 0, [(("div", ("exp", ("sc", ("sq", ("div", x0, x1)))), x1), (-.5,))]), ("exp: (th/sig)^2 + ln sig", 1, [(("sq", ("div", x0, x1)), ()), (ln(x1), ())])],
    "Doppler": [("f0 c/(c - v)", 0, [(("div", ("mul", x0, x2), ("sub", x2, x1)), ())]), ("exp: ln f0 + ln c - ln(c - v)", 1, [(ln(x0), ()), (ln(x2), ()), (ln(("sub", x2, x1)), ())]),
                ("f0 / (1 - v/c)", 0, [(("mul", x0, ("inv", ("sh", ("sc", ("div", x1, x2), Fr(-1)), Fr(1)))), ())])]}
W = [*G.U, "sc", "sh"]

def truth(m, forms):
    best = None
    for lab, top, items in forms:
        for th in (False, True):
            st = m.state(top, [(G.canon(e), t if th and t else None) for e, t in items])
            for s2 in (st, m.polish(st) if np.isfinite(st.lp) else st):
                if best is None or s2.lp > best[1].lp: best = (lab, s2)
    return best

def wrapped(e, e2):
    ins = any(G.canon(G.sub(e, q, (u, G.sub(e, q)))) == e2 for q in G.nodes(e) for u in W)
    rem = any(G.canon(G.sub(e2, q, G.sub(e2, q)[1])) == e for q in G.nodes(e2) if G.sub(e2, q)[0] in G.U or G.free(G.sub(e2, q)))
    return ins or rem

def reach(m, a, T):  # moves of b0301de (informed, block, edit, wrap) whose proposal support contains the truth T from MAP skeleton a
    if a.top != T.top: return ["wrap(top)"] if a.trees == T.trees and (1 - a.top) in m.tops else []
    add, rem = collections.Counter(T.trees) - collections.Counter(a.trees), collections.Counter(a.trees) - collections.Counter(T.trees)
    na, nr = sum(add.values()), sum(rem.values()); A, R = list(add), list(rem); pool = lambda L: all(e in m.tix for e in L); out = []
    if (nr, na) in ((0, 1), (1, 0), (1, 1)) and pool(A + R): out.append("informed")
    if (nr, na) in ((2, 2), (1, 2), (2, 1)) and pool(A + R): out.append("block")
    if (nr, na) == (1, 1) and m.qedit(R[0], A[0]) > -np.inf: out.append("edit")
    if (nr, na) == (1, 1) and wrapped(R[0], A[0]): out.append("wrap")
    return out

def case(a):
    kind, name, extra, seed, row = a; t0 = time.time()
    if kind == "wide": X, y, Xg, fg = BW.data(name, extra, seed); forms = next(v for k, v in FORMS.items() if name.startswith(k)); g = B.fit1(X, y, "normal", seed=seed)
    elif kind == "classic": X, y, Xg, fg = BC.data(name, extra, seed); forms = FORMS["Doppler"]; g = B.fit1(X, y, "normal", seed=seed)
    else:
        cfg = BL.REGIMES[name]; X, y, Xt, yt, beta, gamma = BL.sim(seed=seed, **cfg); S = [int(j) for j in np.flatnonzero(beta)]
        forms = [("true inputs" + (" + interaction" if gamma else ""), 0, [(("x", j), ()) for j in S] + ([(G.canon(("mul", ("x", gamma[0]), ("x", gamma[1]))), ())] if gamma else []))]; g = B.fit1(X, y, "normal", chains=2, seed=seed)
    m, st = g["m"], g["st"]; pre = set(m.cache); lab, T = truth(m, forms); a0 = m.state(st.top, [(G.skel(e), None) for e in st.trees]); fin = bool(np.isfinite(T.lp))
    out = dict(kind=kind, target=name, extra=extra, seed=seed, rec_lp=row["lp"], rerun_lp=float(st.lp), reproduced=bool(abs(st.lp - row["lp"]) < .02), rerun_key=B.key(st)[:200], truth_form=lab, truth_key=B.key(T)[:200], truth_finite=fin, secs=round(time.time() - t0, 1))
    if fin:
        out |= dict(truth_lp=float(T.lp), d_lp_rec=float(T.lp - row["lp"]), d_lp=float(T.lp - st.lp), d_lev=float(T.lev - st.lev), d_lpr=float(T.lpr - st.lpr), truth_K=len(T.trees), map_K=len(st.trees),
                    truth_bits=float(G.bits(T.trees, X.shape[1])), map_bits=float(G.bits(st.trees, X.shape[1])), truth_visited=(T.top, T.trees) in pre, reach_from_map=reach(m, a0, T),
                    in_pool=[e in m.tix for e in T.trees][:20] if len(T.trees) <= 20 else None)
    return out

def jobs():
    rows = {}
    for f, key in (("wide", lambda r: (r["target"], r["nz"], r["seed"])), ("classic", lambda r: (r["target"], r["lvl"], r["seed"])), ("linreg", lambda r: (r["regime"], r["seed"]))):
        src = {"wide": "/tmp/v2_wide.jsonl", "classic": "/tmp/v2_classic_new.jsonl", "linreg": "/tmp/v2_linreg.jsonl"}[f]
        for l in open(src):
            r = json.loads(l)
            if r["recovered"]: continue
            if f == "wide" and r["target"].startswith(("I.12.2", "I.13.12", "I.6.2")) and r["nz"] == "abs": rows[(f, *key(r))] = (f, r["target"], r["nz"], r["seed"], r)
            if f == "classic" and r["target"].startswith("Doppler"): rows[(f, *key(r))] = (f, r["target"], r["lvl"], r["seed"], r)
            if f == "linreg" and r["regime"] in ("p250", "p250_int"): rows[(f, *key(r))] = (f, r["regime"], None, r["seed"], r)
    return list(rows.values())

if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 3) as P:
        for o in P.imap_unordered(case, jobs(), chunksize=1): print(json.dumps(o, default=lambda v: v.item() if hasattr(v, "item") else str(v)), flush=True)
