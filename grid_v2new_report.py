"""Step 1 (the 65 copied rows): before / now and every loss with what each noise model found. usage: python grid_v2new_report.py"""
import json, glob, os, collections, numpy as np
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

print("\n=== all suites: v2 (7f6ec0d, counted at 120 s) vs 0de6748 (budgeted), BOTH by the run-time check (audit field stored; linreg: grid-v2-wide exact). Audit at " + V.AUDIT)
V2 = {}
for k, a in A.items():
    b, f = a["src"].split(":")
    if b != "speed": V2[k] = (bool(a["stored"]), a["secs"])
for r in (x for x in A.values() if x["src"].startswith("speed")): V2[r["suite"], r["case"], r["seed"]] = (False, 999)  # v2 had no answer at 120 s on these 31
V2 |= {("linreg", r["case"], r["seed"]): (r["exact"], r["secs"]) for r in V.rows("origin/grid-v2-wide", "results/grid_v2_linreg.jsonl")}
assert set(R) == set(V2) and len(R) == 961
print("| suite | n | v2 at 120 s | new at 120 s | gained | lost | no answer | over 120 s | median s v2 -> new | peak MB |\n|" + "---|" * 10)
L = []
for s in V.SUITES + ["all"]:
    K = [k for k in R if s in (k[0], "all")]; o = {k: V2[k][0] and (V2[k][1] or 0) <= 120 for k in K}; g = [k for k in K if ok(R[k]) and not o[k]]; l = [k for k in K if o[k] and not ok(R[k])]
    if s != "all": L += l; print(f"  # {s} gained {[k[1:] for k in g]}") if g else None
    both = [k for k in K if (V2[k][1] or 999) < 999]
    print(f"| {s} | {len(K)} | {sum(o.values())} | {sum(ok(R[k]) for k in K)} | {len(g)} | {len(l)} | {sum(R[k]['status'] != 'ok' for k in K)} | {sum(R[k]['secs'] > 120 for k in K)} | {np.median([V2[k][1] for k in both]):.0f} -> {np.median([R[k]['secs'] for k in both]):.0f} | {max(R[k]['rss_mb'] for k in K)} |")
for k in L:
    r = R[k]; print(f"LOST {k} v2 {V2[k][1]} s | now {r['secs']} s exact {r['exact']} {r['status'][:80]} | noise {r.get('rule_noise')} | " + " ".join(f"{n}: exact {f['exact']} logZ {f['logZ']} fit {f['secs_raw'] / r['host_factor']:.0f} s;" for n, f in r.get("fits", {}).items()) + f" | {r.get('key', '')[:90]}")
bad = [(k, r["status"][:200]) for k, r in R.items() if r["status"] != "ok"]; print("not ok:", bad)
