"""python background_report.py rows OPEN RULES OUT ARMS ROWS.jsonl | table AUDIT ROWS.jsonl GRADES.jsonl..      between them: step2_grade.py on each block.
Two rows per set for the background: the equation (right terms) and equation + background (error)."""
import sys, os, json, glob, pickle, collections, numpy as np
SEEDS = [*range(820000, 820360, 5), *range(830000, 830100, 5), *range(845000, 845100, 5)]
if sys.argv[1] == "rows":
    from certificate_gain import _text; text = _text(); OPEN, RULES, OUT, ARMS = sys.argv[2:6]; o = open(sys.argv[6], "w"); put = lambda s, a, e, **k: print(json.dumps(dict(seed=s, arm=a, secs=1., status="ok", expr=e, **k)), file=o); lin = lambda c, b: " + ".join([repr(float(c))] + [f"({float(v)!r})*x{j + 1}" for j, v in enumerate(b) if v])
    for s in SEEDS:
        R = pickle.load(open(f"{RULES}/{s}.pkl", "rb")); w = max(R, key=lambda n: R[n]["logZ"]); q = R[w]["st"]; put(s, "today", text(q[0], q[1], q[4]), eq=repr(q[:2]))
        for a in ("hyper", "today"):
            f = f"{ARMS}/{a}_{s}.pkl"
            if os.path.exists(f): H = pickle.load(open(f, "rb")); w = max(H, key=lambda n: H[n]["logZ"]); q = H[w]["st"]; put(s, "hyper" if a == "hyper" else "today again", text(*q), eq=repr(q[:2]))
        R = pickle.load(open(f"{OUT}/{s}.pkl", "rb")); w = max((n for n in R if n != "linear"), key=lambda n: R[n]["logZ"]); q = R[w]["st"]; e = text(*q); t = R[w].get("t", 0.); put(s, "background: equation", e, eq=repr(q[:2]), t=t, share=R[w].get("share", 0.), noise=w)
        put(s, "background", e if not t else e + " + " + lin(-R[w]["mu"] @ R[w]["background"], R[w]["background"]))
        for a in ("average", "ridge", "lasso"): put(s, "linear: " + a, lin(*R["linear"][a]))
else:
    os.environ["FROZEN"] = "9db2177"; sys.path.insert(0, sys.argv[2]); import family; Q = [json.loads(l) for l in open(sys.argv[3])]; I = {(q["seed"], q["arm"]): q for q in Q}; G = {(q["seed"], q["arm"]): q for f in sys.argv[4:] for q in map(json.loads, open(f))}; assert set(I) == set(G), len(set(I) ^ set(G)); err = lambda s, a: G[s, a]["mse_in"]; rt = lambda s, a: G[s, "background: equation" if a == "background" else a]["right"]
    print("| arm against today | sets | right won : lost | mean error, today -> arm | difference (error) | 80% interval | better : worse by .001 |\n|" + "---|" * 7); rng = np.random.default_rng(0)
    for a in ("background", "hyper", "today again"):
        V = [s for s in SEEDS if (s, a) in I]
        if not V: continue
        d = np.array([err(s, a) - err(s, "today") for s in V]); b = rng.choice(d, (20000, len(d))).mean(1); print(f"| {a} | {len(V)} | {sum(rt(s, a) and not rt(s, 'today') for s in V)} : {sum(rt(s, 'today') and not rt(s, a) for s in V)} | {np.mean([err(s, 'today') for s in V]):.4f} -> {np.mean([err(s, a) for s in V]):.4f} | {d.mean():+.4f} ({d.std() / len(d) ** .5:.4f}) | {np.percentile(b, 10):+.4f} to {np.percentile(b, 90):+.4f} | {(d < -.001).sum()} : {(d > .001).sum()} |")
    V = [s for s in SEEDS if (s, "today again") in I]; print("today again, another equation in", sum(I[s, "today again"]["eq"] != I[s, "today"]["eq"] for s in V), "of", len(V)); T = {s: len(family.draw(s)["meta"]["terms"]) for s in SEEDS if s < 830000}; P = [s for s in T if T[s] <= 10]; on = [s for s in P if I[s, "background: equation"]["t"] > 0]; print(f"background on in truly sparse sets: {len(on)} of {len(P)} = {len(on) / len(P):.0%}", [(s, T[s], I[s, 'background: equation']['t'], round(I[s, 'background: equation']['share'], 3)) for s in on])
    A = ["today", "hyper", "background", "linear: average", "linear: ridge", "linear: lasso"]; A = [a for a in A if (SEEDS[0], a) in I]; print("\n| mean error (right) | sets | " + " | ".join(A) + " |\n|" + "---|" * (len(A) + 2))
    for n, V in (("test1, at most 10 terms", P), ("test1, more", [s for s in T if T[s] > 10]), ("breadth", [s for s in SEEDS if 830000 <= s < 840000]), ("dense", [s for s in SEEDS if s > 840000]), ("all, background on", [s for s in SEEDS if I[s, "background: equation"]["t"] > 0]), ("all, background off", [s for s in SEEDS if not I[s, "background: equation"]["t"]])): print(f"| {n} | {len(V)} | " + " | ".join(f"{np.mean([err(s, a) for s in V]):.4f}" + ("" if "linear" in a else f" ({sum(rt(s, a) for s in V)})") for a in A) + " |")
    for s in SEEDS:
        d = err(s, "background") - err(s, "today"); w, l = rt(s, "background") and not rt(s, "today"), rt(s, "today") and not rt(s, "background")
        if abs(d) > .03 or w or l: print(s, f"{err(s, 'today'):.3f} -> {err(s, 'background'):.3f}", "won" if w else "lost" if l else "", "t", I[s, "background: equation"]["t"], "share", round(I[s, "background: equation"]["share"], 2), I[s, "background: equation"]["noise"])
