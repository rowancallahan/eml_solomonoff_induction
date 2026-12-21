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
    A = [r for R in F.values() for r in R]; B = [r for R in V.values() for r in R if (r['target'], r.get('lvl'), r['seed']) in {(a['target'], a.get('lvl'), a['seed']) for a in A}]
    print(f"| **total** | {sum(r['recovered'] for r in A)}/{len(A)} | {sum(r['rule_recovered'] for r in A)}/{len(A)} | {med([T(r) for r in A])} | {sum(r['expanded'] for r in A)}/{len(A)} | | {sum(r.get('recovered', r.get('recovered_v2')) for r in B)}/{len(B)} | {sum(r.get('rule_recovered', r.get('recovered_v2')) for r in B)}/{len(B)} | {med([T(r) if 'rule_secs' in r else r['secs_v2'] for r in B])} |")
print("\n| hard target | " + " | ".join(f"v2 {s} | +deep {s}" for s in (40, 80, 120)) + " |\n|---|" + "---|" * 6)
D = {(m, s): by(L(f"deep_{m}_s{s}"), "target") for m in ("diag", "bench") for s in (40, 80, 120)}
for t in D["diag", 40]: print(f"| {t} | " + " | ".join(f"{sum(r['recovered'] for r in D[m, s][t])}/6 ({np.mean([r['secs'] for r in D[m, s][t]]):.0f} s)" for s in (40, 80, 120) for m in ("diag", "bench")) + " |")
print("| **total** | " + " | ".join(f"{sum(r['recovered'] for R in D[m, s].values() for r in R)}/42 ({np.mean([r['secs'] for R in D[m, s].values() for r in R]):.0f} s)" for s in (40, 80, 120) for m in ("diag", "bench")) + " |")
H = by(L("fast_hard"), "target"); print("\n| hard target | fast path + deep moves (early stop) | s/run (generating noise) | deep sweeps (median) |\n|---|---|---|---|")
for t, R in H.items(): print(f"| {t} | {sum(r['recovered'] for r in R)}/6 | {np.mean([r['secs'] for r in R]):.0f} | {np.median([r['sweeps'][1] for r in R]):.0f} |")
A = [r for R in H.values() for r in R]; print(f"| **total** | {sum(r['recovered'] for r in A)}/42 | {np.mean([r['secs'] for r in A]):.0f} | |")
print("\n| regime (seed 0) | same MAP as full v2 | full - fast log post | mass only full v2 scored | of it with a deeper root | fast-path estimate (deep_mass) | fast s | full v2 s |\n|---|---|---|---|---|---|---|---|")
for r in L("fast_fullcheck"): print(f"| {r['regime']} | {r['same_map']} | {r['full_minus_fast_lp']} | {r['added_mass']:.2g} | {r['added_deep_mass']:.2g} | {r['deep_mass_estimate']:.2g} | {r['fast_secs']} | {r['full_secs']} |")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # ugly plot: wall time per run, fast path vs v2 at fa6b1a6, same data
for s, base, k in (("linreg", "v2_linreg", ("regime", "seed")), ("classic", "v2_classic", ("target", "lvl", "seed"))):
    V = {tuple(r[i] for i in k): r["secs"] for r in L(base)}; P = [(V[tuple(r[i] for i in k)], r["secs"]) for r in L(f"fast_{s}")]; plt.loglog(*zip(*P), ".", label=s)
plt.plot([.5, 200], [.5, 200], "k-"); plt.xlabel("v2 fa6b1a6 s/run (generating noise)"); plt.ylabel("fast path s/run"); plt.legend(); plt.savefig("figures/fast_path_time.png")
