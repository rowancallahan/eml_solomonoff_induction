"""Step 1 (the 65 copied rows): before / now and every loss with what each noise model found. usage: python grid_v2new_report.py"""
import json, glob, os, collections
import grid_v2new as V
R = {(r["suite"], r["case"], r["seed"]): r for f in glob.glob("results/grid_v2new_*.jsonl") if "diag" not in f for r in map(json.loads, open(f))}
A = V.audit(); K = V.step1(); assert set(K) <= set(R)
ok = lambda r: r["exact"] and r["secs"] <= 120
lost = [k for k in K if A[k]["right"] and not ok(R[k])]; got = [k for k in K if not A[k]["right"] and ok(R[k])]
print(f"65 runs: right before {sum(A[k]['right'] for k in K)}, now {sum(ok(R[k]) for k in K)} | lost {len(lost)}, gained {len(got)} {got}")
print("status", collections.Counter(R[k]["status"][:30] for k in K), "| over 120 s", sum(R[k]["secs"] > 120 for k in K), "| max secs", max(R[k]["secs"] for k in K), "| peak MB", max(R[k]["rss_mb"] for k in K))
D = {}
if os.path.exists("results/grid_v2new_diag.jsonl"):
    for r in map(json.loads, open("results/grid_v2new_diag.jsonl")): D[r["suite"], r["case"], r["seed"], r["mode"].split(":")[0]] = r
for k in lost:
    r = R[k]; print(f"\nLOST {k} | v2 {A[k]['secs']} s | now {r['secs']} s exact {r['exact']} {r['status'][:30]} | picked noise {r.get('rule_noise')}")
    for n, f in r.get("fits", {}).items(): print(f"  {n}: exact {f['exact']} logZ {f['logZ']} lp {f['lp']} fit {f['secs_raw'] / r['host_factor']:.0f} s sweeps {f['sweeps']} states {f['n_scored']}")
    for m in ("single", "nobudget"):
        if (*k, m) in D: d = D[(*k, m)]; print(f"  diag {d['mode']}: exact {d['exact']} {d['secs']} s {d['status'][:30]} lp {d.get('lp')}")
