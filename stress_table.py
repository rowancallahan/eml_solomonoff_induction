"""Markdown tables from results/stress.jsonl: per (perturbation, regime, method) over 5 seeds."""
import json, numpy as np, collections
R = [json.loads(l) for l in open("results/stress.jsonl")]; D = collections.defaultdict(list)
for r in R: D[r["regime"], r["pert"], r["method"]].append(r)
for reg in ("p100", "p500_n50"):
    print(f"\n### {reg}\n\n| perturbation | method | n | exact | mean FP (+other roots) | test R2 | 90% cov | s/run |\n|---|---|---|---|---|---|---|---|")
    for pert in dict.fromkeys(r["pert"] for r in R):
        for m in ("v2", "glin", "ss", "susie", "lasso"):
            v = D.get((reg, pert, m), [])
            if not v: continue
            c = [x for r in v if r["cov"] for x in r["cov"]]
            print(f"| {pert} | {m} | {len(v)} | {sum(r['exact'] for r in v)}/{len(v)} | {np.mean([r['fp'] + r['other_roots'] for r in v]):.1f} | {np.mean([r['r2'] for r in v]):.3f} | {f'{np.mean(c):.2f} ({len(c)})' if c else '-'} | {np.mean([r['secs'] for r in v]):.0f} |")
