"""Table and marks of part 4 from part4.jsonl (rules: part4_marks.md)."""
import json, os, numpy as np
from collections import defaultdict
C = defaultdict(list); R = [json.loads(l) for l in open(os.path.dirname(os.path.abspath(__file__)) + "/part4.jsonl")]; assert len(R) == 6720
for d in R: C[d["truth"], d["rows"], d["snr"], d["rho"]].append(d)
assert len(C) == 168 and all(len(v) == 40 for v in C.values()); cap = lambda v: np.minimum(v, 2)
def get(D, a): return cap(np.array([d[a[0]][a[1]] if isinstance(a, tuple) else d[a] for d in D]))
def worse(D, a, b, f=1.1): u, v = get(D, a), get(D, b); e = u - v; return u.mean() > f * v.mean() and e.mean() > 2 * e.std(ddof=1) / 40 ** .5 and e.mean() > 1e-3
AV, BE = ("adaptive", "avg"), ("adaptive", "best"); two = lambda D: min(("ridge", "lasso"), key=lambda a: get(D, a).mean()); row = lambda k, D, b: "%s, %g rows per input, S/N %g, rho %g: %.3f v %.3f" % (*k, get(D, AV).mean(), get(D, b).mean())
S = {k: D for k, D in C.items() if k[0] == "sparse" and k[1] >= 10}; all_ = [d for D in S.values() for d in D]; same = np.mean([d["adaptive"]["sup"] == d["today"]["sup"] for d in all_]); ra, rt = (np.mean([d[a]["right"] for d in all_]) for a in ("adaptive", "today"))
print("A1 same inputs as today %.1f%% of %d sets; right inputs adaptive %.1f%%, today %.1f%%: %s" % (100 * same, len(all_), 100 * ra, 100 * rt, "met" if same >= .9 and ra >= rt - .05 else "FAILED"))
def mark(n, K, a, b):
    F = [(k, D) for k, D in K.items() if worse(D, a, b(D))]; print("%s: %d of %d cells fail: %s" % (n, len(F), len(K), "FAILED" if F else "met")); [print("   ", "%s, %g rows per input, S/N %g, rho %g: %.3f v %.3f %s" % (*k, get(D, a).mean(), get(D, b(D)).mean(), b(D) if isinstance(b(D), str) else b(D)[0])) for k, D in sorted(F, key=str)]
mark("A2 reported, sparse, many rows, v today", S, BE, lambda D: ("today", "best")); mark("A3 dense v ridge / lasso", {k: D for k, D in C.items() if k[0] == "dense"}, AV, two); mark("A4 sparse, few rows, v ridge / lasso", {k: D for k, D in C.items() if k[0] == "sparse" and k[1] <= 3}, AV, two)
mark("A5 mixed v ridge / lasso", {k: D for k, D in C.items() if k[0] == "mixed"}, AV, two); mark("A6 all v linear_only average", C, AV, lambda D: ("linear_only", "avg")); mark("(no mark) uniform prior on the count v ridge / lasso", C, ("uniform", "avg"), two); mark("(no mark) today, reported equation, v ridge / lasso", C, ("today", "best"), two)
A = [("adaptive", "best"), AV, ("uniform", "avg"), ("today", "best"), ("today", "avg"), ("linear_only", "best"), ("linear_only", "avg"), "ridge", "lasso"]
print("\nmean error / signal variance (cap 2), both correlations together\n| truth | S/N | rows per input | " + " | ".join(a if isinstance(a, str) else " ".join(a) for a in A) + " | terms, adaptive best |\n" + "|---" * (len(A) + 4) + "|")
for t in ("sparse", "dense", "mixed"):
    for s in (.3, 3, 100, 10000):
        for r in (.5, 1, 2, 3, 10, 30, 100): D = C[t, r, s, 0] + C[t, r, s, .7]; print("| %s | %g | %g | %s | %.1f |" % (t, s, r, " | ".join("%.2g" % get(D, a).mean() for a in A), np.mean([d["adaptive"]["k"] for d in D])))
print("\ncells worse than the better of ridge and lasso (rule of the marks)\n| arm | S/N .3 and 3 (84 cells) | S/N 100 and 10,000 (84 cells) |\n|---|---|---|")
for a in A[:7]: print("| %s | %d | %d |" % (" ".join(a), *[sum(worse(D, a, two(D)) for k, D in C.items() if (k[2] <= 3) == lo) for lo in (True, False)]))
