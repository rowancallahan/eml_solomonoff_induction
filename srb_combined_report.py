"""Counts of the srb_combined.py rows. usage: python srb_combined_report.py"""
import json, collections, numpy as np
for q in (1, 0):
    R = [json.loads(l) for l in open(f"results/grid_combined_srbench{q}.jsonl")]; assert len({r["problem"] for r in R}) == 54 == len(R); w = [r for r in R if r["secs"] <= 120]
    print(f"noise {q / 100}: status {dict(collections.Counter(r['status'][:40] for r in R))} | solved {sum(bool(r['solved']) for r in w)} | solved_clean {sum(bool(r['solved_clean']) for r in w)} | R2>.999 {sum(r['acc'] for r in w)} | sympy check gave none {sum(r.get('solved') is None for r in R)}"
          f" | over 120 s {[(r['problem'], r['secs']) for r in R if r['secs'] > 120]} | median s {np.median([r['secs'] for r in R]):.0f} max {max(r['secs'] for r in R):.0f} | peak MB {max(r['rss_mb'] for r in R)} | host factor {R[0]['host_factor']}")
