"""v2 7f6ec0d per grid suite: exact within 60 / 120 / 300 s, median / p90 seconds, failures; and which stored fbadc8b outcomes changed. Rows: results/grid_v2_*.jsonl."""
import json, os, collections, numpy as np
N = dict(classic=240, new_forms=210, fair_term=120, random=102, wide=108, autofe=21, odd=16, linreg=60, poisson=48, nguyen=36); rd = lambda f: [json.loads(l) for l in open(f"results/{f}.jsonl")]
print("| suite | n | exact 60 s | 120 s | 300 s | median / p90 s | out of memory | timeout |\n|---|---|---|---|---|---|---|---|"); G = {}
for s, n in N.items():
    if not os.path.exists(f"results/grid_v2_{s}.jsonl") or not os.path.getsize(f"results/grid_v2_{s}.jsonl"): continue  # not run yet
    R = G[s] = rd(f"grid_v2_{s}"); assert len({(r["case"], r["seed"]) for r in R}) == len(R) <= n; c = collections.Counter(r["status"] for r in R); assert set(c) <= {"ok", "oom", "timeout"}, c
    t = np.array([r["secs"] for r in R]); e = np.array([r["exact"] for r in R]); print(f"| {s}{'' if len(R) == n else ' (partial)'} | {len(R)} | " + " | ".join(str((e & (t <= b)).sum()) for b in (60, 120, 300)) + f" | {np.median(t):.0f} / {np.quantile(t, .9):.0f} | {c['oom']} | {c['timeout']} |")
old = dict(classic=lambda r: (f"{r['target']}|{r['lvl']}", r["rule_recovered"]), wide=lambda r: (f"{r['target']}|{r['nz']}", r["rule_recovered"]), autofe=lambda r: (r["target"], r["rule_recovered"]), odd=lambda r: (r["target"], r["rule_recovered"]), linreg=lambda r: (r["regime"], r["recovered"]), poisson=lambda r: (f"{r['truth']}|{r['N']}", r["eml_ok"]))
print()
for s, f in old.items():
    if s in G: O = {(f(r)[0], r["seed"]): f(r)[1] for r in rd(f"v2_{s}")}; print(s, "outcomes changed vs stored rows:", [(r["case"], r["seed"], O[r["case"], r["seed"]], r["exact"], r["status"]) for r in G[s] if O[r["case"], r["seed"]] != r["exact"]])
