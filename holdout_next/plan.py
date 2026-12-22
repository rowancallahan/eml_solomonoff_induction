"""Allocation of the forms that passed the overlap check to H1-H3: random order within each stratum (kind x feature), same quota per batch.  usage: python plan.py pool.json [candidates.json]
Input scan: with a second argument the ordered candidates (quota + reserve) are written instead of plan.json."""
import sys, json, numpy as np
from forms import F
keep = json.load(open(sys.argv[1])); rng = np.random.default_rng(977_131); O = {n: rng.random() for n in F}; Q = {"": 19, "pow": 6, "hyp": 1, "spec": 2, "pw": 2}  # plain + irrelevant laws per batch
S = {f: sorted((n for n in keep if F[n][3] == "P" and F[n][4] == f), key=O.get) for f in Q}; Ln = sorted((n for n in keep if F[n][3] == "L"), key=O.get); print({f or "in": len(v) for f, v in S.items()}, "linear", len(Ln))
if len(sys.argv) > 2: c = [n for f, v in S.items() for n in v[:3 * Q[f] + max(3, 2 * Q[f])]] + Ln; json.dump(c, open(sys.argv[2], "w")); print(len(c)); sys.exit()
plan, short = {}, 0
for b in range(3):
    P = [n for f, v in S.items() for n in v[b * Q[f]:(b + 1) * Q[f]]]; L = Ln[b::3][:10]; P += S[""][3 * Q[""] + short:][:40 - len(P) - len(L)]; short += 10 - len(L); A = P + L; assert len(set(A)) == 40, len(set(A))
    P = [P[i] for i in rng.permutation(len(P))]; irr = {n: int(rng.integers(2, 8)) for n in P[:5]}; plan[f"H{b + 1}"] = [[A[i], irr.get(A[i], 0)] for i in rng.permutation(40)]
assert len({n for v in plan.values() for n, _ in v}) == 120; json.dump(plan, open("plan.json", "w"), indent=0); print({b: len(v) for b, v in plan.items()})
