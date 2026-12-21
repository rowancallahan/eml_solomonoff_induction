"""Score-gap table for graph v2: for every classic run v2 misses, score the hand-built true graph with v2's own Model and compare with its MAP.
V2DIR=/tmp/v2 (worktree of origin/graph-v2 at 11f35fc, unedited) python score_gap_v2.py run [procs] > results/score_gap_v2.jsonl ; python score_gap_v2.py table"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
V2 = os.environ.get("V2DIR", "/tmp/v2"); sys.path.insert(0, V2)
import json, collections, numpy as np
from fractions import Fraction
from multiprocessing import Pool
import graph_eml as G, bench_unified as B, bench_classic as BC
assert G.__file__.startswith(V2)
x0, x1, x2, one = ("x", 0), ("x", 1), ("x", 2), ("1",)
sh, sc = (lambda e: ("sh", e)), (lambda e: ("sc", e))
EQ = {  # name prefix: [(label, top, [(tree, free constants in depth-first order)])]; the mean is a + sum b_k tree_k, b and a fitted
    "Hill n=2": [("inv(c+x^2)", 0, [(("inv", sh(("sq", x0))), (1.,))]), ("x^2/(c+x^2)", 0, [(("div", ("sq", x0), sh(("sq", x0))), (1.,))])],
    "Hill n=3": [("inv(c+x^3)", 0, [(("inv", sh(("cube", x0))), (1.728,))]), ("x^3/(c+x^3)", 0, [(("div", ("cube", x0), sh(("cube", x0))), (1.728,))])],
    "Monod": [("inv(c+x)", 0, [(("inv", sh(x0)), (2.,))]), ("x/(c+x)", 0, [(("div", x0, sh(x0)), (2.,))])],
    "Haldane": [("x/(x+c+a x^2)", 0, [(("div", x0, ("add", x0, sh(sc(("sq", x0))))), (.5, 1 / 3))]),
                ("inv(c+inv x+a x)", 0, [(("inv", sh(("add", ("inv", x0), sc(x0)))), (2., 2 / 3))])],  # forms with one constant too many are rank deficient (b scales them): -inf
    "logistic": [("inv(c+exp(a t))", 0, [(("inv", sh(("exp", sc(x0)))), (1 / 9, -.8))]), ("inv(1+exp(d+a t))", 0, [(("inv", ("sh", ("exp", sh(sc(x0))), Fraction(1))), (np.log(9), -.8))])],
    "relativistic": [("x0 inv(sqrt(1+a (v/c)^2))", 0, [(("mul", x0, ("inv", ("sqrt", ("sh", sc(("sq", ("div", x1, x2))), Fraction(1))))), (-1.,))]),
                     ("x0 inv(sqrt(1-(v/c)^2)), all rational", 0, [(("mul", x0, ("inv", ("sqrt", ("sh", ("sc", ("sq", ("div", x1, x2)), Fraction(-1)), Fraction(1))))), ())])],
    "Planck": [("x^3/eml(x/T, eml(1,1))", 0, [(("div", ("cube", x0), ("eml", ("div", x0, x1), ("eml", one, one))), ())]),
               ("x^3/(c+exp(x/T))", 0, [(("div", ("cube", x0), sh(("exp", ("div", x0, x1)))), (-1.,))])],
    "Michaelis-Menten": [("inv(c+x)", 0, [(("inv", sh(x0)), (.5,))]), ("x/(c+x)", 0, [(("div", x0, sh(x0)), (.5,))])],
    "competitive": [("x/(x+c+a I)", 0, [(("div", x0, ("add", x0, sh(sc(x1)))), (.5, 5 / 3))])],
    "Bateman": [("exp(a t) - exp(b t) as two roots", 0, [(("exp", sc(x0)), (-.2,)), (("exp", sc(x0)), (-1.5,))]),
                ("one root exp - exp", 0, [(("sub", ("exp", sc(x0)), ("exp", sc(x0))), (-.2, -1.5))])]}
W = [*G.U, "sc", "sh"]

def truth(m, name):
    best = None
    for lab, top, items in EQ[name]:
        for th in (False, True):  # constants: v2's own start (grid + LM) or the true values as the LM start
            st = m.state(top, [(G.canon(e), t if th else None) for e, t in items])
            for s2 in (st, m.polish(st) if np.isfinite(st.lp) else st):
                if best is None or s2.lp > best[1].lp: best = (lab, s2)
    return best

def wrapped(e, e2):  # e2 is e with one unary / sc / sh node inserted or removed
    ins = any(G.canon(G.sub(e, q, (u, G.sub(e, q)))) == e2 for q in G.nodes(e) for u in W)
    rem = any(G.canon(G.sub(e2, q, G.sub(e2, q)[1])) == e for q in G.nodes(e2) if G.sub(e2, q)[0] in G.U or G.free(G.sub(e2, q)))
    return ins or rem

def reach(m, a, T):  # which v2 moves have the truth T in the support of their proposal from MAP skeleton a
    if a.top != T.top: return ["wrap(top)"] if a.trees == T.trees and (1 - a.top) in m.tops else []
    add, rem = collections.Counter(T.trees) - collections.Counter(a.trees), collections.Counter(a.trees) - collections.Counter(T.trees)
    na, nr = sum(add.values()), sum(rem.values()); A, R = list(add), list(rem); pool = lambda L: all(e in m.tix for e in L); lp0 = lambda e: m.lp0(e, G.DMAX) > -np.inf
    out = []
    if (nr, na) in ((0, 1), (1, 0), (1, 1)) and pool(A + R): out.append("informed")
    if (nr, na) in ((2, 2), (1, 2), (2, 1)) and pool(A + R): out.append("block")
    if (nr, na) in ((0, 1), (1, 0), (1, 1)) and all(e in m.Ipos[T.top] or lp0(e) for e in A): out.append("indep")
    if len(T.trees) in (1, 2) and (all(e in m.Ipos[T.top] for e in T.trees) or all(lp0(e) for e in T.trees)): out.append("screen")
    if (nr, na) == (1, 1) and m.qedit(R[0], A[0]) > -np.inf: out.append("edit")
    if (nr, na) == (1, 1) and wrapped(R[0], A[0]): out.append("wrap")
    return out

def job(r):
    X, y, Xg, fg = BC.data(r["target"], r["lvl"], r["seed"]); g = B.fit1(X, y, "normal", seed=r["seed"]); m, st = g["m"], g["st"]; name = next(k for k in EQ if r["target"].startswith(k))
    pre = set(m.cache); lab, T = truth(m, name); a = m.state(st.top, [(G.skel(e), None) for e in st.trees])  # MAP with every constant freed: the state the chains move in
    out = dict(eq=name, target=r["target"], lvl=r["lvl"], seed=r["seed"], v2_row_lp=r["lp"], v2_rerun_lp=round(st.lp, 2), row_key=r["key"], rerun_key=B.key(st), truth_form=lab, truth_key=B.key(T), truth_finite=bool(np.isfinite(T.lp)))
    if np.isfinite(T.lp):
        top = r["key"].startswith("exp: "); K = r["K"]; lpr = G.lgamma(K + 1) - G.LN2 * (K + 1 + G.BITS["exp"] * top + r["bits"]); lev = r["lp"] - lpr  # recorded MAP row (dup roots ignored)
        out |= dict(reproduced=bool(abs(st.lp - r["lp"]) < .02), truth_lp=T.lp, row_map_lp=r["lp"], d_lp=T.lp - r["lp"], d_lev=T.lev - lev, d_lpr=T.lpr - lpr, rerun_map_lp=st.lp, d_lp_rerun=T.lp - st.lp, d_lev_rerun=T.lev - st.lev, d_lpr_rerun=T.lpr - st.lpr, truth_bits=float(G.bits(T.trees, X.shape[1])), map_bits=float(G.bits(st.trees, X.shape[1])),
                    truth_K=len(T.trees), map_K=len(st.trees), truth_visited=(T.top, T.trees) in pre, reach_from_map=reach(m, a, T), n_scored=len(m.cache))
    return out

def run(procs):
    rows = [json.loads(l) for l in open(f"{V2}/results/v2_classic.jsonl")]; miss = [r for r in rows if not r["recovered"] and any(r["target"].startswith(k) for k in EQ)]
    with Pool(procs) as P:
        for o in P.imap_unordered(job, miss, chunksize=1): print(json.dumps(o, default=lambda v: v.item() if hasattr(v, "item") else str(v)), flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "run": run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    if sys.argv[1] == "test":
        rows = [json.loads(l) for l in open(f"{V2}/results/v2_classic.jsonl")]; print(job(next(r for r in rows if r["target"].startswith(sys.argv[2]) and not r["recovered"])))
