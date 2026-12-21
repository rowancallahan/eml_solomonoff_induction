"""Tables for notes/fast_path.md: fast path (results/fast_*.jsonl) vs graph v2 at fa6b1a6 (results/v2_*.jsonl, bl-tabpfn's fm_tabpfn_odd_v2.jsonl)."""
import json, collections, numpy as np
L = lambda f: [json.loads(l) for l in open(f"results/{f}.jsonl")]; med = lambda v: f"{np.median(v):.1f}"
def by(R, k): d = collections.defaultdict(list); [d[r[k]].append(r) for r in R]; return d
F, V = by(L("fast_linreg"), "regime"), by(L("v2_linreg"), "regime")
print("| regime | fast exact | fast s (median / max) | expanded | max deep mass | v2 exact | v2 s |\n|---|---|---|---|---|---|---|")
for k, R in F.items(): print(f"| {k} | {sum(r['recovered'] for r in R)}/{len(R)} | {med([r['secs'] for r in R])} / {max(r['secs'] for r in R):.1f} | {sum(r['expanded'] for r in R)} | {max(r['deep_mass'] for r in R):.1g} | {sum(r['recovered'] for r in V[k])}/{len(V[k])} | {med([r['secs'] for r in V[k]])} |")
for s, base in (("classic", "v2_classic"), ("odd", "fm_tabpfn_odd_v2")):
    F, V = by(L(f"fast_{s}"), "target"), by(L(base), "target"); T = lambda r: r["secs"] + (r["rule_secs"] if r["rule_noise"] != r["noise"] else 0)  # both noise fits
    print(f"\n| {s} target | fast | fast rule | fast s (both fits, median) | expanded | sweeps shallow / deep (median) | v2 | v2 rule | v2 s |\n|---|---|---|---|---|---|---|---|---|")
    for k, R in F.items():
        B = V[k]; vr = sum(r.get("recovered", r.get("recovered_v2")) for r in B); vrr = sum(r.get("rule_recovered", r.get("recovered_v2")) for r in B)
        print(f"| {k} | {sum(r['recovered'] for r in R)}/{len(R)} | {sum(r['rule_recovered'] for r in R)}/{len(R)} | {med([T(r) for r in R])} | {sum(r['expanded'] for r in R)}/{len(R)} | {med([r['sweeps'][0] for r in R])} / {med([r['sweeps'][1] for r in R])} | {vr}/{len(B)} | {vrr}/{len(B)} | {med([T(r) if 'rule_secs' in r else r['secs_v2'] for r in B])} |")
    A = [r for R in F.values() for r in R]; B = [r for R in V.values() for r in R]
    print(f"| **total** | {sum(r['recovered'] for r in A)}/{len(A)} | {sum(r['rule_recovered'] for r in A)}/{len(A)} | {med([T(r) for r in A])} | {sum(r['expanded'] for r in A)}/{len(A)} | | {sum(r.get('recovered', r.get('recovered_v2')) for r in B)}/{len(B)} | {sum(r.get('rule_recovered', r.get('recovered_v2')) for r in B)}/{len(B)} | {med([T(r) if 'rule_secs' in r else r['secs_v2'] for r in B])} |")
