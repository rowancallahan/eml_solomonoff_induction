"""Does the search time explain what our equations miss? The six sets of real_missed.py, same folds, budget x 1 and x 4 on ONE host. usage: python real_time.py report X1.jsonl X4.jsonl ; reading fixed in notes/real_missed.md before any fit."""
import sys, json, re, numpy as np, real_cv as C, real_cv_report as V
from real_missed import SETS
def terms(k):  # top-level terms of the equation, with 2 or more different inputs
    d, T = 0, [""]
    for c in k: d += (c == "(") - (c == ")"); T = T + [""] if c == "+" and d == 0 else T[:-1] + [T[-1] + c]
    return [len(set(re.findall(r"x\d+", t))) for t in T]
def main(a, b):
    R = [{(r["dataset"], r["split"]): r for r in map(json.loads, open(f)) if r["method"] == "ours"} for f in (a, b)]; TP = {(r["dataset"], r["split"]): r for r in V.rows() if r["method"] == "tabpfn"}; G = []
    print("| set | x 1 | x 4 | TabPFN | gain | needed | score gain, nats | terms | terms with 2+ inputs | same equation | graphs scored, x 4 / x 1 |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for n in SETS:
        E, base, L, K, I, W, same = np.zeros(3), 0., [], [], [], [], 0
        for f in C.SPLITS[:5]:
            X, y, Z, z = C.split(n, f); r = [q[n, f] for q in R]; assert all(q["status"] == "ok" for q in r), (n, f); o = [q["out"]["ours"] for q in r]; P = [np.array(q["out"][m]["pred"], float) for q, m in zip(r + [TP[n, f]], ("ours", "ours", "tabpfn"))]
            E += [((np.where(np.isfinite(p), p, y.mean()) - z) ** 2).sum() for p in P]; base += ((z - y.mean()) ** 2).sum(); L.append(o[1]["other"][2] - o[0]["other"][2]); W.append(o[1]["n_scored"] / o[0]["n_scored"]); t = [terms(q["key"]) for q in o]; K.append([len(v) for v in t]); I.append([sum(w > 1 for w in v) for v in t]); same += o[0]["key"] == o[1]["key"]
        E /= base; need = max(.01, .1 * (E[0] - E[2])); G.append([E[0] - E[1], need]); k, i = np.mean(K, 0), np.mean(I, 0); print(f"| {n} | {E[0]:.3f} | {E[1]:.3f} | {E[2]:.3f} | {G[-1][0]:+.3f} | {need:.3f} | {np.median(L):+.1f} ({min(L):+.1f}..{max(L):+.1f}) | {k[0]:.1f} -> {k[1]:.1f} | {i[0]:.1f} -> {i[1]:.1f} | {same} of 5 | {np.median(W):.1f} ({min(W):.1f}..{max(W):.1f}) |")
    G = np.array(G); print(f"\nmean gain {G[:, 0].mean():+.3f}; at or above the amount needed on {(G[:, 0] >= G[:, 1]).sum()} of 6")
if __name__ == "__main__": main(*sys.argv[2:])
