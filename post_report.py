"""Table of the posterior-prediction test. usage: python post_report.py ROWS.jsonl. Error capped at 1; failed or non-finite = 1. Paired differences arm - MAP, 90% bootstrap interval over runs."""
import sys, json, collections, numpy as np
R = [json.loads(l) for l in open(sys.argv[1])]; rng = np.random.default_rng(0)
def e(r, k): return 1. if r.get(k) is None else min(r[k], 1.)
def ci(d): b = rng.choice(d, (4000, len(d))).mean(1); return f"{d.mean():+.4f} [{np.quantile(b, .05):+.4f}, {np.quantile(b, .95):+.4f}]"
G = collections.defaultdict(list)
for r in R: G[r["suite"]].append(r); G["all simulated" if r["suite"] != "real" else "real "].append(r)
print("| suite | n | failed | col | MAP median / capped mean | mean | median | mean - MAP | median - MAP | better / worse (mean) | non-finite mean |\n|---|---|---|---|---|---|---|---|---|---|---|")
for s, Q in G.items():
    ok = [r for r in Q if "status" not in r]
    for col in ("in", "ex"):
        A = {a: np.array([e(r, f"{a}_{col}") for r in Q]) for a in ("map", "mean", "median")}; f = lambda a: f"{np.median(A[a]):.4f} / {A[a].mean():.4f}"; d = A["mean"] - A["map"]; t = np.maximum(1e-3, .1 * np.maximum(A["mean"], A["map"]))
        print(f"| {s} | {len(Q)} | {len(Q) - len(ok)} | {col} | {f('map')} | {f('mean')} | {f('median')} | {ci(d)} | {ci(A['median'] - A['map'])} | {(d < -t).sum()} / {(d > t).sum()} | {sum(r.get(f'mean_{col}') is None for r in ok)} |")
ok = [r for r in R if "status" not in r]; print("\nstates in the 99% set: median", np.median([r["n_states_in"] for r in ok]), "; one state:", sum(r["n_states_in"] == 1 for r in ok), "of", len(ok))
for name, Q in (("covered noise (normal, lognormal, Poisson)", [r for r in ok if r["suite"] == "random" and r["covered"]]), ("noise not covered", [r for r in ok if r["suite"] == "random" and not r["covered"]])):
    c = np.array([r["cover90"] for r in Q]); print(f"90% predictive interval, random draws, {name}: n {len(Q)}, mean coverage {c.mean():.3f}, median {np.median(c):.3f}, runs below 0.8: {(c < .8).sum()}, median width / sd(y) {np.median([r['width90'] for r in Q]):.2f}")
Q = [r for r in ok if r["suite"] == "real"]
if Q: print("real, 90% interval coverage: in-range mean", round(np.mean([r["cover90_in"] for r in Q]), 3), "extrapolation mean", round(np.mean([r["cover90_ex"] for r in Q]), 3), "n", len(Q))
