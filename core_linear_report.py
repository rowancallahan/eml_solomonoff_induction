"""Tables of core_linear.py runs. usage: python core_linear_report.py BASE.jsonl NAME=FILE.jsonl ...   Per cell: means over the seeds that every method finished.
mae / med: held-out error against the noiseless mean over that of the training median; ratio: over the best baseline of the cell (lowest cell mean); ratio_y: the same against the noisy held-out y. FAIL: ratio > 1.1 or a run missing."""
import sys, json, collections, numpy as np
BL = ["ols", "ridge", "lasso", "enet", "lasso_ols", "susie"]; rd = lambda f: {(r["cell"], r["seed"]): r for r in map(json.loads, open(f))}
B, M = rd(sys.argv[1]), {a.split("=")[0]: rd(a.split("=")[1]) for a in sys.argv[2:]}; cells = list(dict.fromkeys(c for c, _ in B)); T = collections.defaultdict(list)
short = lambda c: c.replace("_enorm", "").replace("_beq", "").replace("_xind", "").replace("_", " ")
print("| regime | oracle | best baseline | " + " | ".join(f"{k}: mae/med, ratio, ratio_y, exact, fp, fn, s" for k in M) + " |\n|" + "---|" * (3 + len(M)))
for c in cells:
    S0 = [s for d, s in B if d == c]; S = [s for s in S0 if all((c, s) in m for m in M.values())]
    if not S: continue
    b = lambda k, q="mae": np.mean([B[c, s][k][q] for s in S]); k0 = [k for k in BL if k in B[c, S[0]]]; best, by = min(k0, key=b), min(b(k, "maey") for k in k0); row = f"| {short(c)} | {b('oracle') / b('med'):.3f} | {best} {b(best) / b('med'):.3f} |"
    for k, m in M.items():
        g = lambda q: np.mean([m[c, s]["graph"][q] for s in S]); r = g("mae") / b(best); miss = sum((c, s) not in m for s in S0); T[k].append((r, g("maey") / by, g("exact"), miss, max(m[c, s]["graph"]["secs"] for s in S), c))
        row += f" {g('mae') / b('med'):.3f}, {'**' if r > 1.1 or miss else ''}{r:.2f}{'**' if r > 1.1 or miss else ''}, {g('maey') / by:.3f}, {g('exact') * len(S):.0f}/{len(S)}, {g('fp'):.1f}, {g('fn'):.1f}, {g('secs'):.0f}{f' ({miss} missing)' if miss else ''} |"
    print(row)
for k, t in T.items(): r, y = np.array([a[0] for a in t]), np.array([a[1] for a in t]); print(f"\n{k}: ratio <= 1.1 in {(r <= 1.1).sum()}/{len(r)} cells ({(r <= 1.25).sum()} within 25%), geometric mean ratio {np.exp(np.log(r).mean()):.3f}, worst {r.max():.2f}; noisy y: {(y <= 1.1).sum()}/{len(y)}, worst {y.max():.2f}; runs missing {sum(a[3] for a in t)}; slowest {max(a[4] for a in t):.0f} s")
