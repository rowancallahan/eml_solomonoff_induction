"""Causes by the committed rule (notes/vasst_plan.md).   GA, NEW = checkouts.   python vasst_cause.py score ROWS > SCORED | table SCORED   (ROWS: fields of vasst_lost.py)
Margin = right answer less half's answer at w = 1/2. half's own fit gives its value: scoring a graph again starts its constants at fixed points and can miss the optimum of a long equation by thousands; without the fit's value the margin is marked ? (too large if anything)."""
import sys, os, json, collections; R = [json.loads(l) for l in open(sys.argv[2])]; G = {}
for r in R: G.setdefault(r["key"], {})[r["arm"]] = r
assert all(set(g) == {"old", "half", "own"} for g in G.values()) and len(R) == 3 * len(G)
if sys.argv[1] == "score":
    import vasst_lost as L; [print(json.dumps(r, default=float), flush=True) for k, g in G.items() for r in L.score(k, list(g.values()))]
else:
    sys.path.insert(0, os.environ["GA"] + "/audit"); import posterior as P; C = collections.Counter()
    for k, g in sorted(G.items()):
        ok = {a: g[a]["right"] for a in ("old", "half", "own")}; T = [r["lp_half"] for r in g.values() if r["right"] and r["noise"] == g["half"]["noise"]]; h = g["half"]; own = h["lp"] if "lp" in h else h["picked"]["lp"] if "picked" in h else None; d = max(T) - (h["lp_half"] if own is None else own) if T else float("nan")
        c = "" if ok["half"] else "both wrong" if not ok["old"] else "prior" if d < 0 else "new search" if not ok["own"] else "share steers"; c = c or ("gain" if not ok["old"] else "both right"); C[c] += 1; print(f"{k:10}", *(f"{a} {'right' if v else 'wrong'} " for a, v in ok.items()), f"{d:9.1f}{'?' if own is None else ' '}", c, [g[a]["n_scored"] for a in ok], [g[a]["secs"] for a in ok])
    print(dict(C)); a = lambda n: [g[n]["right"] for g in G.values()]
    for n in ("old", "own"): print(f"half minus {n}, right, flat | sceptical:", P.show(P.rate(a("half"), a(n)), "rate", .8), "||", P.show(P.rate(a("half"), a(n), P.TAU["rate"]), "rate", .8))
