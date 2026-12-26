"""Do the statements of post.py hold?  python coverage.py AUDIT OPEN RULES OUT k/n | report OUT*.jsonl     Truths of the open sets; equations and scored states of rules_run.py (nothing is fitted again except the true equation).  Marks: notes/theory.md.
(a) the TRUE equation, all its terms given (not if a term cannot be written, or terms >= N / 2);  (b) the reported equation when it holds every detectable true term and nothing else;  (c) every reported equation: a term that is not in the truth has the true coefficient 0.
Comparable: linear output, and a root that has the form of a true term or is not in the truth at all.  Every interval three times: N = the prior of the score (g = N), hyper = a prior on g, flat = the classical one; avg = averaged over the found equations (g = N)."""
import os; os.environ["OPENBLAS_NUM_THREADS"] = "1"; os.environ["FROZEN"] = "9db2177"
import sys, json, glob, pickle, collections, numpy as np; KINDS = ("N", "hyper", "flat")
def tree(t):  # a true term -> (tree, factor of its coefficient, start of its constant) or None
    x = [("x", int(j)) for j in t["inputs"]]; w = t["w"]
    return dict(lin=lambda: (x[0], 1., ()), inter=lambda: (("mul", *sorted(x, key=repr)), 1., ()), square=lambda: (("sq", x[0]), 1., ()), cube=lambda: (("cube", x[0]), 1., ()), ratio=lambda: (("div", *x), 1., ()), log=lambda: (("ln", x[0]), 1., ()), sqrt=lambda: (("sqrt", x[0]), 1., ()),
                sin=lambda: (("sin", ("sc", x[0])), 1., (w,)), cos=lambda: (("cos", ("sc", x[0])), 1., (w,)), decay=lambda: (("exp", ("sc", x[0])), 1., (-w,)), satur=lambda: (("inv", ("sh", x[0])), -w, (w,)), step=lambda: None)[t["kind"]]()
if sys.argv[1] != "report":
    AUDIT, OPEN, RULES, OUT = sys.argv[1:5]; k, n = map(int, sys.argv[5].split("/")); import model as M, post; sys.path.append(AUDIT); import family, family_b, family_dense; GEN = {82: family, 83: family_b, 84: family_dense}; Z = {int(q[:-2]): f for f in sorted(glob.glob(OPEN + "/*.npz")) for q in np.load(f).files if q.endswith("_X")}; o = open(f"{OUT}_{k}.jsonl", "w")
    for f in sorted(glob.glob(RULES + "/*.pkl"))[k::n]:
        s = int(os.path.basename(f)[:-4]); D = GEN[s // 10000].draw(s); T = D["meta"]["terms"]; z = np.load(Z[s]); X, y = z[f"{s}_X"], z[f"{s}_y"]; assert np.array_equal(X, D["X"]) and np.array_equal(y, D["y"]); R = pickle.load(open(f, "rb")); w = max(R, key=lambda q: R[q]["logZ"]); m = M.Model(X, y, w); st = M.State(*R[w]["st"]); states = [M.State(*q[:5]) for q in R[w]["kept"] if q[5]]
        W = [tree(t) for t in T]; true = {post.form(a[0]): (t["b"] * a[1], a[2], i) for i, (a, t) in enumerate(zip(W, T)) if a}; seen = {i for i, t in enumerate(T) if t["seen"]}; row = dict(seed=s, block=s // 10000, noise=D["meta"]["noise"], N=m.N, p=m.p, K=len(st.trees), top=st.top, fam=w, iv=[], terms=[])
        def target(e, th):  # true coefficient and constant of a root; None: not comparable
            q = true.get(post.form(e))
            if q is None: return 0., None
            sg = -1. if e[0] == "sin" and th and th[0] * q[1][0] < 0 else 1.; return q[0] * sg, abs(q[1][0]) * np.sign(th[0]) if e[0] == "cos" and th else q[1][0] * sg if th else None
        def add(kind, m, st, avg=None):
            I = {a: post.given(m, st, a) for a in KINDS}; c = 0; K = len(st.trees)
            for i, (e, th) in enumerate(st.items()):
                b, t0 = target(e, th); r = dict(kind=kind, form=e[0], exact=bool(I["N"][2]), false=post.form(e) not in true, small=abs(b) > 0 and true.get(post.form(e), (0, 0, -1))[2] not in seen)
                for j, tr, what in [(1 + i, b, "b")] + ([(1 + K + c, t0, "c")] if len(th) == 1 and t0 is not None else []):
                    h = {}
                    for a, (G, _, _) in I.items(): h |= {f"{a}{int(100 * l)}": [bool(L <= tr <= H), float(H - L)] for l, (L, H) in post.ends(post.part(G, j)).items()}
                    if avg and what == "b": h |= {f"avg{int(100 * l)}": [bool(L <= tr <= H), float(H - L)] for l, (L, H) in avg[i].items()}
                    row["iv"].append(r | dict(what=what) | h)
                c += len(th)
        if None not in W and len(T) < m.N / 2 and T and s // 10000 != 84:
            q = sorted(W, key=lambda a: repr(a[0])); E = tuple(a[0] for a in q); mt = M.Model(X, y); l, v, _ = mt.fit(0, E, np.array([c for a in q for c in a[2]], float))
            if np.isfinite(l): add("a", mt, M.State(0, E, l, 0., v))
        if not st.top and w == "normal" and st.trees:
            wt, _, sh, _ = post.shares(states); av = [post.averaged(m, states, wt, 0, e) if (0, post.form(e)) in sh else None for e in st.trees]; av = None if None in av else av; got = {true[q][2] for q in map(post.form, st.trees) if q in true}; right = seen <= got and all(post.form(e) in true for e in st.trees); row["right"] = right
            add("c", m, st, av); right and add("b", m, st, av)
        _, G, sh, _ = post.shares(states); row["terms"] = [(round(float(a), 6), q in true and not t) for (t, q), a in sh.items() if a >= .01]; g = np.sort(list(G.values()))[::-1]; row["set95"] = int(np.searchsorted(np.cumsum(g), .95)) + 1; print(json.dumps(row), file=o, flush=True)
else:
    R = [json.loads(l) for f in sys.argv[2:] for l in open(f)]; print(len(R), "sets; reported with linear output and normal noise:", sum("right" in r for r in R), "; of these right:", sum(r.get("right", False) for r in R)); names = {82: "test1", 83: "breadth", 84: "dense"}
    def rate(G):  # G: per set lists of 0 / 1 -> share, error between sets
        n = np.array([len(g) for g in G]); h = np.array([sum(g) for g in G]); q = h.sum() / n.sum(); return q, np.sqrt(((h - q * n) ** 2).sum() * len(G) / max(len(G) - 1, 1)) / n.sum(), n.sum()
    print("| intervals | block | what | sets, numbers | " + " | ".join(f"{a} {l}%" for a in (*KINDS, "avg") for l in (80, 95)) + " | width N / flat | width hyper / flat |\n|" + "---|" * 14)
    for kind in "abc":
        for b in names:
            for what, F in (("coefficients", lambda i: i["what"] == "b"), ("of these, exact formula", lambda i: i["what"] == "b" and i["exact"]), ("free constants", lambda i: i["what"] == "c")):
                Q = [[i for i in r["iv"] if i["kind"] == kind and F(i)] for r in R if r["block"] == b]; Q = [q for q in Q if q]
                if len(Q) < 5: continue
                c = [];
                for a in (*KINDS, "avg"):
                    for l in (80, 95): H = [[i[f"{a}{l}"][0] for i in q if f"{a}{l}" in i] for q in Q]; H = [h for h in H if h]; c.append("%.3f (%.3f)" % rate(H)[:2] if H else "-")
                print(f"| ({kind}) | {names[b]} | {what} | {len(Q)}, {sum(map(len, Q))} | " + " | ".join(c) + f" | {np.median([i['N95'][1] / i['flat95'][1] for q in Q for i in q]):.2f} | {np.median([i['hyper95'][1] / i['flat95'][1] for q in Q for i in q]):.2f} |")
    print("\n| stated share of a term | block | terms | mean stated | in the truth (error) |\n|---|---|---|---|---|")
    for b in names:
        for lo, hi in ((.01, .2), (.2, .5), (.5, .8), (.8, .95), (.95, .99), (.99, 1.01)):
            Q = [[t for t in r["terms"] if lo <= t[0] < hi] for r in R if r["block"] == b]; Q = [q for q in Q if q]
            if Q: h, e, n = rate([[t[1] for t in q] for q in Q]); print(f"| {lo} to {min(hi, 1)} | {names[b]} | {n} | {np.mean([t[0] for q in Q for t in q]):.3f} | {h:.3f} ({e:.3f}) |")
    print("\nequations that hold 95% of the found probability: median", np.median([r["set95"] for r in R]), ", 90% point", np.percentile([r["set95"] for r in R], 90))
