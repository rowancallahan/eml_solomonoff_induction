"""Why are terms missed on real inputs? For every law of the normal arm (semi_real.py): the best graph that would be graded right (all detectable planted terms, plus those undetectable ones that raise the score) is scored by our own model and compared with the stored answer.
truth - answer > .5 nats: SEARCH failed (a better graph existed); < -.5: the MODEL prefers the answer, split into fit (log evidence) and price (log prior). Missed terms: replaced by another form of the same input, by an input correlated above .8, or by nothing (t below or above 10); wrong terms: likewise. No fits of our method are run. usage: env as semi_run.py; python semi_cause.py FILES.. -> results/semi/cause.json and tables"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
os.environ["FAMILY"] = "semi_real"
import sys, json, collections, numpy as np; sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.environ["FAMILY_DIR"]]
x = lambda j: ("x", int(j))
TREE = dict(lin=lambda a: x(a), inter=lambda a, b: ("mul", x(a), x(b)), square=lambda a: ("sq", x(a)), cube=lambda a: ("cube", x(a)), ratio=lambda a, b: ("div", x(a), x(b)), log=lambda a: ("ln", x(a)), sin=lambda a: ("sin", ("sc", x(a))), cos=lambda a: ("cos", ("sc", x(a))))
def job(r):
    np.seterr(all="ignore"); import semi_real as F, family_grade as G, new_law_run as W, sympy as sp, model as M; D = F.draw(r["seed"]); q = D["meta"]; T = q["terms"]; X = D["Xt"][:600]
    if any(F.value(t, X).std() == 0 for t in T): return None
    import semi_run; r = r | dict(expr=semi_run.same(r["expr"], D)); g = G.grade(r["expr"], D); xs = G.syms(q["p"]); got = set(); false = []; R = np.abs(np.corrcoef(D["X"].T))
    for t in G.summands(W.parse(r["expr"], "", xs)):
        if t.free_symbols:
            m = G.match(t, xs, X, T); J = sorted(xs.index(s) for s in t.free_symbols); got |= {i for i, c in (m or {}).items() if abs(c) * F.value(T[i], X).std() > 1e-6 * D["ft"].std()}
            if m is None: false.append(J)
    m = M.Model(D["X"], D["y"], "normal")
    def sc(I):
        I = sorted(I, key=lambda i: repr(M.canon(TREE[T[i]["kind"]](*T[i]["inputs"])))); E = tuple(M.canon(TREE[T[i]["kind"]](*T[i]["inputs"])) for i in I); lev = m.fit(0, E, np.array([T[i]["w"] for i in I if T[i]["w"] is not None], float))[0]; p = m.lprior(0, E); return lev + p, lev, p
    I = [i for i, t in enumerate(T) if t["seen"]]; best = sc(I); rest = [i for i in range(len(T)) if i not in I]
    while rest:
        c = {i: sc(I + [i]) for i in rest}; i = max(c, key=lambda i: c[i][0])
        if c[i][0] <= best[0]: break
        best = c[i]; I.append(i); rest.remove(i)
    near = lambda i: max([float(np.delete(R[j], j)[np.isfinite(np.delete(R[j], j))].max()) for j in T[i]["inputs"]])
    cor = lambda a, b: max(R[i, j] for i in a for j in b if np.isfinite(R[i, j])); miss = [i for i, t in enumerate(T) if t["seen"] and i not in got]; true = {j for t in T for j in t["inputs"]}
    def why(i):  # what stands where the missed term should be
        J = set(T[i]["inputs"]); return "same inputs, other form" if any(set(F_) & J for F_ in false) else "stand-in, |r| > .8" if any(cor(F_, J) > .8 for F_ in false) else "nothing, t < 10" if T[i]["t"] < 10 else "nothing, t >= 10"
    def extra(F_): return "for a missed term: same input" if any(set(F_) & set(T[i]["inputs"]) for i in miss) else "for a missed term: |r| > .8" if any(cor(F_, T[i]["inputs"]) > .8 for i in miss) else "extra form of a found input" if set(F_) <= true else "extra input"
    return dict(used=I, seed=r["seed"], table=q["table"], cell=q["cell"], N=q["N"], p=q["p"], k=len(T), noise=q["noise"], right=bool(g["right"]), diff=best[0] - r["lp"], lev=best[1], prior=best[2], lp=r["lp"], fit=r["fit"], false=[extra(F_) for F_ in false], terms=[dict(why=why(i) if i in miss else '', kind=t["kind"], seen=t["seen"], got=i in got, t=t["t"], near=near(i)) for i, t in enumerate(T)])
if __name__ == "__main__":
    from multiprocessing import Pool; R = [r for f in sys.argv[1:] for r in map(json.loads, open(f)) if r["arm"] == "normal"]; assert len(R) == 156
    with Pool(4) as P: E = [e for e in P.imap_unordered(job, R) if e]
    json.dump(E, open(f"results/semi/cause{'_permuted' if os.environ.get('PERMUTE') else ''}.json", "w")); W = [e for e in E if not e["right"]]; f = lambda e: "search" if e["diff"] > .5 else "tie" if e["diff"] >= -.5 else "model"; C = collections.Counter(map(f, W)); print(len(E), "laws,", len(W), "not right:", dict(C), "| score gap of the right ones:", np.round(np.percentile([e["diff"] for e in E if e["right"]], [10, 50, 90]), 2))
    for c in ("search", "model"): d = [e["diff"] for e in W if f(e) == c]; print(c, "nats, quartiles", np.round(np.percentile(d, [0, 25, 50, 75, 100]), 1)) if d else None
    print("\n| kind | detectable | missed | missed in search laws | in model laws | median largest correlation of its inputs: missed | found |\n|---|---|---|---|---|---|---|"); A = [(e, t) for e in E for t in e["terms"] if t["seen"]]
    for k in TREE: Z = [(e, t) for e, t in A if t["kind"] == k]; Q = [(e, t) for e, t in Z if not t["got"]]; print(f"| {k} | {len(Z)} | {len(Q)} ({len(Q) / max(1, len(Z)):.0%}) | {sum(f(e) == 'search' for e, _ in Q)} | {sum(f(e) == 'model' for e, _ in Q)} | {np.median([t['near'] for _, t in Q]) if Q else float('nan'):.2f} | {np.median([t['near'] for _, t in Z if t['got']]):.2f} |")
    print("\n| largest correlation of the term's inputs with another input | detectable | missed |\n|---|---|---|"); [print(f"| {a} to {b} | {len(Z)} | {np.mean([not t['got'] for _, t in Z]):.0%} |") for a, b in ((0, .5), (.5, .8), (.8, .95), (.95, 1.01)) if (Z := [(e, t) for e, t in A if a <= t["near"] < b])]
    print("\n| missed terms | search | tie | model | median t |\n|---|---|---|---|---|"); H = [(f(e), t) for e in W for t in e["terms"] if t["why"]]; [print(f"| {w} | " + " | ".join(str(sum(c == a and t["why"] == w for a, t in H)) for c in ("search", "tie", "model")) + f" | {np.median([t['t'] for _, t in H if t['why'] == w]):.1f} |") for w in sorted({t["why"] for _, t in H})]
    print("\n| wrong added terms | search | tie | model |\n|---|---|---|---|"); H = [(f(e), t) for e in W for t in e["false"]]; [print(f"| {w} | " + " | ".join(str(sum(c == a and t == w for a, t in H)) for c in ("search", "tie", "model")) + " |") for w in sorted({t for _, t in H})]
