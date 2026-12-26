"""Part 2c: the posterior shares over the listed equations of compare.json, mine against the program's; code's prices and pointer rule on both sides, so the difference is evidence only."""
import json, os, numpy as np
from collections import defaultdict
import compare as C
R = json.load(open(os.path.dirname(os.path.abspath(__file__)) + "/compare.json")); D = defaultdict(list)
for q in R: D[q[0]].append(q)
for lab, cs in (("without constants", lambda q: q[4] == 0), ("all", lambda q: True)):
    print("shares,", lab, "\n| noise | sets | same best | total variation: median, 90%, largest | sets where the program lacks > .01 of my probability by a refusal or a worse optimum |\n|---|---|---|---|---|")
    for noise in ("normal", "lognormal", "poisson"):
        T, same, lost = [], 0, []
        for i, Q in D.items():
            if C.CFG[i][2] != noise: continue
            Q = [q for q in Q if cs(q)]; pr, a, b = (np.array([q[k] for q in Q], float) for k in (7, 8, 9)); a = np.maximum(a, b) if lab == "all" else np.where(np.isfinite(b), np.maximum(a, b), a)
            u, v = pr + a, pr + b; u, v = (np.exp(w - w[np.isfinite(w)].max()) for w in (u, v)); u /= u.sum(); v /= v.sum(); T.append(np.abs(u - v).sum() / 2); same += u.argmax() == v.argmax()
            deg = [k for k in range(len(Q)) if u[k] > .01 and v[k] < u[k] / 2]; lost += [(C.CFG[i], "exp" if Q[k][2] else "lin", Q[k][1], "%.2f" % u[k], "%.2f" % v[k]) for k in deg]
        T = np.array(T); print("| %s | %d | %d | %.1e, %.1e, %.2f | %d |" % (noise, len(T), same, np.median(T), np.quantile(T, .9), T.max(), len({l[0] for l in lost})))
        for l in lost[:9]: print("   ", *l)
