"""How often would marks 1 and 2 of the 120-law comparison pass?  120 of the 360 laws of the first test, drawn 300 times; "candidate" = PySR, PySR's length pick, or no real change (each law's result swapped between ours and PySR at random).
rule A (in force): 80% interval above the amount, sceptical prior.  rule B: 80% interval above 0 and the median improvement at least the amount.  C: 80% interval above 0 only.  usage: mark_power.py GRADES.jsonl"""
import sys, json, numpy as np, posterior as PO
PO.DRAWS = 20_000; G = [json.loads(l) for l in open(sys.argv[1])]; V = {a: {q["seed"]: (q["mse_in"], q["right"]) for q in G if q["arm"] == a} for a in ("ours", "pysr", "pysr_pick")}; K = np.array(sorted(V["ours"])); T = 300
for a in ("pysr", "pysr_pick", "no change"):
    rng = np.random.default_rng(0); c = {r: np.zeros(3) for r in "ABC"}
    for t in range(T):
        k = rng.choice(K, 120, replace=False); x, y = [V["ours"][s] for s in k], [V["pysr" if a == "no change" else a][s] for s in k]
        if a == "no change": w = rng.random(120) < .5; x, y = [q if u else r for q, r, u in zip(x, y, w)], [r if u else q for q, r, u in zip(x, y, w)]
        A = max(.01, .1 * (np.mean([V["ours"][s][0] for s in k]) - min(np.mean([V[m][s][0] for s in k]) for m in ("pysr", "pysr_pick")))); S = [PO.summary(PO.error([p[0] - q[0] for p, q in zip(x, y)], tau=.02), "error", .8, A), PO.summary(PO.rate([q[1] for q in y], [p[1] for p in x], tau=.05), "rate", .8)]
        for r, f in dict(A=lambda s, m: s["lo"] > m, B=lambda s, m: s["lo"] > 0 and s["median"] >= m, C=lambda s, m: s["lo"] > 0).items(): e, w = f(S[0], A), f(S[1], .03); c[r] += (e, w, e and w)
    print(a, {r: dict(zip(("error", "right", "both"), (v / T).round(2).tolist())) for r, v in c.items()})
