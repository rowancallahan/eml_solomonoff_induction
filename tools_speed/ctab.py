import json, sys, glob, numpy as np
L = lambda t: {(r["target"], r["lvl"], r["seed"]): r for f in glob.glob(f"/tmp/claude-0/s/497454863627/scratchpad/res/tc3_{t}.[01]") for r in map(json.loads, open(f))}
N, B = L("sub"), L("ref"); K = sorted(set(N) & set(B)); V = {k: r for r in map(json.loads, open("/home/user/eml_solomonoff_induction/results/v2_classic.jsonl")) for k in [(r["target"], r["lvl"], r["seed"])]}
for nm, ks in [("seed 0", [k for k in K if k[2] == 0]), ("all seeds", K)]:
    if not ks: continue
    print(nm, "n", len(ks), "| identical MAP+lp sub=ref", sum(N[k]["key"] == B[k]["key"] and N[k]["lp"] == B[k]["lp"] for k in ks), "| ref = committed v2 rows", sum(B[k]["key"] == V[k]["key"] for k in ks))
    for t, R in (("7f6ec0d", B), ("subset", N)):
        w = np.array([R[k]["wall"] for k in ks]); rec = np.array([R[k]["rule_recovered"] for k in ks]); gen = np.array([R[k]["recovered"] for k in ks])
        print(f"  {t}: recovered {gen.sum()} rule {rec.sum()} | wall median {np.median(w):.1f} sum {w.sum():.0f} max {w.max():.0f} | finished <=60 s {(w <= 60).sum()} <=120 s {(w <= 120).sum()} | rule-recovered and <=60 s {(rec & (w <= 60)).sum()} <=120 s {(rec & (w <= 120)).sum()}")
    print("  wall ratio ref/sub: median %.2f" % np.median([B[k]["wall"] / N[k]["wall"] for k in ks]))
