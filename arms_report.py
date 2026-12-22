"""Paired comparison of arms. usage: python arms_report.py ROWS.jsonl ARM ARM ..   (rows of search_gate.py / search_gate2.py; each arm against the one before it)
err = mean over runs of the capped relative squared error (min(mse, 1); in range and extrapolation averaged where both exist; no answer = 1). Intervals: 90% bootstrap over runs, paired."""
import sys, json, numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]; A = sys.argv[2:]; D = {}
for r in R: k = (r["suite"], r["case"], r["seed"]); assert r["arm"] not in D.setdefault(k, {}), k; D[k][r["arm"]] = r
bad = [k for k, d in D.items() if set(d) != set(A)]; assert not bad, bad
c = lambda r, a, b: np.mean([min(r[q], 1) for q in (a, b) if q in r]); KEYS = dict(err=lambda r: c(r, "mse_in", "mse_ex"), err_in=lambda r: min(r["mse_in"], 1), err_ex=lambda r: min(r.get("mse_ex", np.nan), 1), mae=lambda r: c(r, "in_", "ex"), recovered=lambda r: r["recovered"], length=lambda r: r.get("length", np.nan), secs=lambda r: r["secs"], full_run=lambda r: bool(r.get("expanded")), no_answer=lambda r: r["status"] != "ok")
def table(K, title):
    V = {q: np.array([[float(f(D[k][a])) for a in A] for k in K]) for q, f in KEYS.items()}; rng = np.random.default_rng(0); B = rng.integers(0, len(K), (4000, len(K))); print(f"\n**{title}** (n = {len(K)})\n\n| arm | " + " | ".join(KEYS) + " |\n|" + "---|" * (len(KEYS) + 1))
    for i, a in enumerate(A): print(f"| {a} | " + " | ".join(f"{int(np.nansum(v[:, i]))}" if q in ("recovered", "full_run", "no_answer") else f"{np.nanmean(v[:, i]):.4f}" if q != "secs" else f"{v[:, i].mean():.0f} (median {np.median(v[:, i]):.0f})" for q, v in V.items()) + " |")
    for i in range(1, len(A)):
        e, m, r = V["err"], V["mae"], V["recovered"]; b = e[B].mean(1); q = np.percentile(b[:, i] / b[:, i - 1] - 1, [5, 95]); g, l = (sum((r[:, x] > r[:, y])) for x, y in ((i, i - 1), (i - 1, i))); d = e[:, i] - e[:, i - 1]
        print(f"- {A[i]} vs {A[i - 1]}: err {e[:, i].mean() / e[:, i - 1].mean() - 1:+.1%} [{q[0]:+.1%}, {q[1]:+.1%}]; lower on {(d < -.001).sum()}, higher on {(d > .001).sum()} (by > .001); mae {m[:, i].mean() / m[:, i - 1].mean() - 1:+.1%}; recovery +{g} -{l}")
K = sorted(D, key=str); table(K, "all")
for a in A: c90 = [x for d in D.values() for x in d[a].get("covered90") or []]; print(f"\n90% intervals, {a}: {np.mean(c90) if c90 else np.nan:.3f} of {len(c90)} constants covered (recovered runs)")
for f in sorted({d[A[0]].get("fam") or k[0] for k, d in D.items()}): table([k for k in K if (D[k][A[0]].get("fam") or k[0]) == f], f)
P = [k for k in K if k[0] == "rand"]
if P: table([k for k in P if D[k][A[0]].get("p", 0) <= 13], "random, p <= 13"); table([k for k in P if D[k][A[0]].get("p", 99) > 13], "random, p >= 50")
for i in range(1, len(A)): print(f"\nLargest changes {A[i]} vs {A[i - 1]}:"); [print(" ", k[1], k[2], D[k][A[0]].get("noise_family"), D[k][A[0]].get("N"), D[k][A[0]].get("p"), *(f"{x}: {KEYS['err'](D[k][x]):.3f} {'REC' if D[k][x]['recovered'] else ''} {D[k][x].get('lp')} {D[k][x].get('key', '')[:60]} |" for x in (A[i - 1], A[i]))) for k in sorted(K, key=lambda k: -abs(KEYS["err"](D[k][A[i]]) - KEYS["err"](D[k][A[i - 1]])))[:14]]
