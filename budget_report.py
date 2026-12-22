"""v2 7f6ec0d counted at 60 / 120 / 300 s of true wall time (process start to row written: both noise fits; the lasso baselines in the bench_rand rows are subtracted). Rows: rand_like.jsonl, rand_102_7f6ec0d.jsonl."""
import json, collections, numpy as np
import rand_base as B
rd = lambda f: [json.loads(l) for l in open(f"results/{f}.jsonl")]; L = rd("rand_like"); S = {(r["suite"], r["seed"]): r for r in B.subset()}; R = rd("rand_102_7f6ec0d"); assert {(r["suite"], r["seed"]) for r in R} == set(S) and len(R) == len(S)
w = lambda r: r["wall"] - (r["lasso"]["secs"] + r["lasso_pairs"]["secs"] if "lasso" in r else 0); T = (60, 120, 300); at = lambda X, k, t: sum(bool(r[k]) and w(r) <= t for r in X)
print("| suite | n | strict 60 s | 120 s | 300 s | finished by 120 s | not finished (300 s / 4.5 GB) |\n|---|---|---|---|---|---|---|")
def row(n, X): print(f"| {n} | {len(X)} | " + " | ".join(str(at(X, "rule_strict", t)) for t in T) + f" | {sum(w(r) <= 120 and not r.get('status') for r in X)} | {sum(bool(r.get('status')) for r in X)} |")
for c in ("new_forms", "fair_term"): row(c, [r for r in L if r["cell"] == c])
row("random draws", R); [row("  " + f, [r for r in R if S[r["suite"], r["seed"]]["fam"] == f]) for f in B.FAMS]
print("\nrandom draws, numeric:", {t: at(R, "rule_numeric", t) for t in T}, "| status:", dict(collections.Counter(r.get("status") for r in R)))
from rand_base_report import V
d = [(k, V[k]["strict"], bool(r["rule_strict"])) for r in R for k in [(r["suite"], r["seed"])] if V[k]["strict"] != bool(r["rule_strict"])]; print("part-1 rows (fbadc8b) strict:", sum(v["strict"] for v in V.values()), "| changed (suite, old, new):", d)
