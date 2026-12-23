"""The owner's case: mostly linear data with a few small symbolic terms, the user does not know.  python small_terms.py ARMS.jsonl [ARMS2.jsonl ..] -> per-equation counts as a table (import: rows).  GA = checkout of grid-audit; a term counts as found when a summand of the multiplied-out equation is that term after the grader's limited refit (family_grade.match).
Sets and counts are the auditor's (family plan, (a) and (b)): M sets with at least 2 linear terms and a detectable mild term; L sets.
Flagged: every input of the missed term stands in a symbolic summand that matches no true term.  Wrongly flagged: inputs in such a summand that are in no true mild term (detectable or not)."""
import os, sys, json; os.environ["OPENBLAS_NUM_THREADS"] = "1"; sys.path[:0] = [os.environ["GA"] + "/audit", os.environ["GA"]]
import numpy as np, pandas as pd, sympy as sp, family as F, family_grade as G, new_law_run as NR; from multiprocessing import Pool
KIND = dict(inter="product", square="square", cube="cube", ratio="ratio", log="log", sin="sin/cos", cos="sin/cos"); BIN = ("< 2%", "2-10%", "> 10%")
def read(expr, D):  # -> found {true term}, [(summand, plain linear?, its inputs)] of the false ones, inputs used, and how
    xs = G.syms(D["meta"]["p"]); X = D["Xt"][:600]; T = D["meta"]["terms"]; sd = D["ft"].std(); e = NR.parse(expr, "", xs); got, false, use = set(), [], {}
    for t in G.summands(e):
        if not t.free_symbols: continue
        J = sorted(xs.index(q) for q in t.free_symbols)
        with np.errstate(all="ignore"): v = np.broadcast_to(np.asarray(sp.lambdify([xs[j] for j in J], t, ["numpy", "scipy"])(*X[:, J].T)), len(X))
        if np.isrealobj(v) and np.isfinite(v).all() and v.std() < 1e-6 * sd: continue
        m = G.match(t, xs, X, T); lin = t.as_independent(*xs)[1] in xs; [use.setdefault(j, set()).add("linear" if lin else "symbolic") for j in J]
        if m is None: false.append((str(t.as_independent(*xs)[1])[:60], lin, J))
        else: got |= {i for i, c in m.items() if abs(c) * F.value(T[i], X).std() > 1e-6 * sd}
    return got, false, use
def one(r):  # all counts are the auditor's (family_grade.one); only the split of the found terms by size and kind is made here, and it must add up to that count
    g = G.one(r); D = F.draw(r["seed"]); T = D["meta"]["terms"]; got, false, use = read(r["expr"], D) if not g["failed"] else (set(), [], {}); share = [float((t["b"] * F.value(t, D["Xt"])).var() / D["ft"].var()) for t in T]
    bent = {j for _, lin, J in false if not lin for j in J}; real = {j for q in T if q["kind"] != "lin" for j in q["inputs"]}  # inputs in a symbolic summand that matches no true term
    t = [dict(i=i, flag=0 if i in got else np.mean([j in bent for j in q["inputs"]]), kind=KIND[q["kind"]], bin=BIN[(v >= .02) + (v >= .1)], share=v, got=i in got, use=["+".join(sorted(use.get(j, ["absent"]))) for j in q["inputs"]], t=q["t"], text=q["kind"] + str([j + 1 for j in q["inputs"]])) for i, (q, v) in enumerate(zip(T, share)) if q["kind"] != "lin" and q["seen"]]
    assert sum(q["got"] for q in t) == g["mild_found"] and len(t) == g["mild"], (r["seed"], r["arm"]); return g | dict(terms=t, wrong=len(bent - real))
def rows(R, n=4):
    with Pool(n) as P: return P.map(one, R, chunksize=4)
def table(Q):
    out = []
    for a in dict.fromkeys(q["arm"] for q in Q):
        q = [x for x in Q if x["arm"] == a]; A = [x for x in q if x["cell"] == "M" and x["k"] >= 2 and x["mild"]]; B = [x for x in q if x["cell"] == "L"]; t = [y for x in A for y in x["terms"]]; c = lambda f: f"{sum(y['got'] for y in t if f(y))}/{sum(map(bool, map(f, t)))}"; fs = lambda Z: f"{np.mean([x['false_sym'] for x in Z]):.2f} ({sum(x['false_sym'] > 0 for x in Z)} of {len(Z)})"
        out.append({"arm": a, "found": c(lambda y: 1), "missed, non-linear input flagged, wrong form": sum(y["flag"] == 1 for y in t), "missed, only one of its two inputs flagged": sum(y["flag"] == .5 for y in t), "missed, not flagged": sum(not y["got"] and y["flag"] == 0 for y in t), "inputs wrongly flagged non-linear, per set": f"{np.mean([x['wrong'] for x in A]):.2f}", **{b: c(lambda y: y["bin"] == b) for b in BIN}, **{z: c(lambda y: y["kind"] == z) for z in dict.fromkeys(KIND.values())}, "false symbolic per set, the same sets": fs(A), "false symbolic per linear set": fs(B)})
    return pd.DataFrame(out)
def show(d): print("| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns)); [print("| " + " | ".join(map(str, r)) + " |") for r in d.values]
if __name__ == "__main__":
    R = [r for f in sys.argv[1:] for r in map(json.loads, open(f)) if not r["arm"].endswith("_own")]; have = {}; [have.setdefault(r["arm"], set()).add(r["seed"]) for r in R]; keep = set.intersection(*have.values()); Q = rows([r for r in R if r["seed"] in keep]); print(len(keep), "sets that every arm has"); show(table(Q))
