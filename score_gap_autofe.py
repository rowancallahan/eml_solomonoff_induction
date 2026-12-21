"""Score gap of graph-v2 (V2_DIR = checkout of fa6b1a6) on its autofe800 misses (lin+exp, lin+ln, lin+x1x2, lin+x3/x4, gravity), method of score_gap_v2.py (graph-ablation):
score the hand-built true graph with v2's own Model.state; d = truth - MAP (d > 0 search miss; d < 0 prior/likelihood miss: prior if lev(truth) >= lev(MAP) else likelihood).
usage: V2_DIR=... python score_gap_autofe.py run [procs] > results/score_gap_autofe.jsonl ; python score_gap_autofe.py table"""
import os, sys, json, collections, importlib.util, numpy as np
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
V2 = os.environ["V2_DIR"]; here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("bench_autofe_mine", f"{here}/bench_autofe.py"); BA = importlib.util.module_from_spec(spec); spec.loader.exec_module(BA)
sys.path.insert(0, V2); import graph_eml as G, bench_unified as U; assert G.__file__.startswith(V2)
CELLS = ["lin+exp", "lin+ln", "lin+x1x2", "lin+x3/x4", "gravity"]; PER_CELL = 10
x = lambda j: ("x", j)
W = [*G.U, "sc", "sh"]
def wrapped(e, e2):  # e2 is e with one unary / sc / sh node inserted or removed
    ins = any(G.canon(G.sub(e, q, (u, G.sub(e, q)))) == e2 for q in G.nodes(e) for u in W)
    rem = any(G.canon(G.sub(e2, q, G.sub(e2, q)[1])) == e for q in G.nodes(e2) if G.sub(e2, q)[0] in G.U or G.free(G.sub(e2, q)))
    return ins or rem
def reach(m, a, T):  # v2 moves whose proposal support contains the truth T, from the MAP skeleton a (as in score_gap_v2.py)
    if a.top != T.top: return ["wrap(top)"] if a.trees == T.trees and (1 - a.top) in m.tops else []
    add, rem = collections.Counter(T.trees) - collections.Counter(a.trees), collections.Counter(a.trees) - collections.Counter(T.trees)
    na, nr = sum(add.values()), sum(rem.values()); A, R = list(add), list(rem); pool = lambda L: all(e in m.tix for e in L); lp0 = lambda e: m.lp0(e, G.DMAX) > -np.inf; out = []
    if (nr, na) in ((0, 1), (1, 0), (1, 1)) and pool(A + R): out.append("informed")
    if (nr, na) in ((2, 2), (1, 2), (2, 1)) and pool(A + R): out.append("block")
    if (nr, na) in ((0, 1), (1, 0), (1, 1)) and all(e in m.Ipos[T.top] or lp0(e) for e in A): out.append("indep")
    if len(T.trees) in (1, 2) and (all(e in m.Ipos[T.top] for e in T.trees) or all(lp0(e) for e in T.trees)): out.append("screen")
    if (nr, na) == (1, 1) and m.qedit(R[0], A[0]) > -np.inf: out.append("edit")
    if (nr, na) == (1, 1) and wrapped(R[0], A[0]): out.append("wrap")
    return out
def tree(k):  # autofe feature key -> (v2 tree, number of free constants)
    n = lambda q: int(q[1:]) - 1
    if k.startswith("exp(c·x"): return ("exp", ("sc", x(int(k[7:-1]) - 1))), 1
    if k.startswith("ln x"): return ("ln", x(int(k[4:]) - 1)), 0
    if "·" in k: i, j = k.split("·"); return ("mul", x(n(i)), x(n(j))), 0
    if "/" in k: i, j = k.split("/"); return ("div", x(n(i)), x(n(j))), 0
    assert k[0] == "x" and k[1:].isdigit(), k; return x(n(k)), 0
RATE = {"lin+exp": -.7}  # true exp rate, used as the second start
def job(r):
    X, y, Xt, ft, yt, fam, true = BA.sim(r["truth"], r["p"], r["N"], r["snr"], r["seed"]); g, _ = U.fit(X, y, "normal"); m, st = g["m"], g["st"]
    pre = set(m.cache); top, best = int(true["link"] == "log"), None; E = [tree(k) for k in true["keys"]]
    for th in (False, True):  # constants: v2's own start, or the true rate
        s0 = m.state(top, [(G.canon(e), (RATE[r["truth"]],) if n and th else None) for e, n in E])
        for s2 in (s0, m.polish(s0) if np.isfinite(s0.lp) else s0):
            if best is None or s2.lp > best.lp: best = s2
    T = best
    out = dict(truth=r["truth"], p=r["p"], N=r["N"], snr=r["snr"], seed=r["seed"], v2_row_lp=r["v2"]["lp"], v2_rerun_lp=round(st.lp, 2), reproduced=bool(abs(st.lp - r["v2"]["lp"]) < .02), map_key=U.key(st), truth_key=U.key(T),
               truth_finite=bool(np.isfinite(T.lp)), autofe_exact=r["autofe_exact"], autofe_top=r["autofe_top"], exp_in_pool=any(e[0] == "exp" for e in m.tix), n_pool=len(m.tix))
    if np.isfinite(T.lp):
        d = T.lp - st.lp; kind = "tie" if abs(d) < .05 else "search" if d > 0 else ("prior" if T.lev >= st.lev else "likelihood")
        out |= dict(d_lp=d, d_lev=T.lev - st.lev, d_lpr=T.lpr - st.lpr, kind=kind, truth_bits=float(G.bits(T.trees, X.shape[1])), map_bits=float(G.bits(st.trees, X.shape[1])), truth_K=len(T.trees), map_K=len(st.trees),
                    truth_visited=(T.top, T.trees) in pre, n_scored=len(m.cache), n_diff=(len(set(T.trees) ^ set(st.trees)), len(T.trees), len(st.trees)),
                    reach_from_map=reach(m, m.state(st.top, [(G.skel(e), None) for e in st.trees]), T) if kind == "search" else None)
    return out
def pick():
    V = [json.loads(l) for l in open("results/v2_autofe800.jsonl")]; A = {}
    import glob
    for f in glob.glob("results/autofe_*.jsonl"):
        for l in open(f): q = json.loads(l); A[(q["truth"], q["p"], q["N"], q["snr"], q["seed"])] = q["ours"]
    rng = np.random.default_rng(0); rows = []
    for t in CELLS:
        miss = [r for r in V if r["truth"] == t and not r["v2"]["exact"]]; idx = rng.permutation(len(miss))[:PER_CELL]
        for i in sorted(idx): r = miss[i]; a = A[(t, r["p"], r["N"], r["snr"], r["seed"])]; rows.append(r | dict(autofe_exact=a["exact"], autofe_top=a["top"]))
    return rows
def run(procs=4):
    from multiprocessing import Pool
    with Pool(int(procs)) as P:
        for o in P.imap_unordered(job, pick(), chunksize=1): print(json.dumps(o, default=lambda v: v.item() if hasattr(v, "item") else str(v)), flush=True)
def table():
    R = [json.loads(l) for l in open("results/score_gap_autofe.jsonl")]
    print("| cell | misses | autofe exact on them | median d_lp (lev / lpr) | search / prior / lik / tie / -inf | truth visited by v2 | exp(c x) in v2 pool |\n|---|---|---|---|---|---|---|")
    for t in CELLS:
        g = [r for r in R if r["truth"] == t]; f = [r for r in g if r["truth_finite"]]; kc = collections.Counter(r["kind"] for r in f)
        print(f"| {t} | {len(g)} | {sum(r['autofe_exact'] for r in g)} | {np.median([r['d_lp'] for r in f]):+.1f} ({np.median([r['d_lev'] for r in f]):+.1f} / {np.median([r['d_lpr'] for r in f]):+.1f}) | "
              f"{kc['search']} / {kc['prior']} / {kc['likelihood']} / {kc['tie']} / {len(g) - len(f)} | {sum(r['truth_visited'] for r in f)}/{len(f)} | {sum(r['exp_in_pool'] for r in g)}/{len(g)} |")
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
