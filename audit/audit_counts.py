"""Check 6. Every grid cell recomputed from the raw rows on the remote branches: exact, denominator, duplicates, status, seconds, and the paired comparison with v2 (all, and at secs <= 120).
usage: python audit_counts.py   (in the repository, after git fetch)"""
import json, subprocess, collections, math
SIZE = dict(classic=240, wide=108, autofe=21, odd=16, linreg=60, poisson=48, nguyen=36, new_forms=210, fair_term=120, random=102, srbench0=54, srbench1=54)
sh = lambda *a: subprocess.run(a, capture_output=True, text=True, check=True).stdout
BR = "rand-bench-2 grid-pysr-a grid-pysr-b grid-bms-a grid-bms-b grid-bms-c grid-operon-gplearn grid-sisso-sindy-autofeat grid-linear".split(); C = collections.defaultdict(list)
for b in BR:
    for f in sh("git", "ls-tree", "-r", "--name-only", f"origin/{b}", "results/").split():
        if f.startswith("results/grid_") and f.endswith(".jsonl") and not f.endswith("_cal.jsonl") and "grid_host" not in f:  # host-speed calibration, no results
            for r in map(json.loads, sh("git", "show", f"origin/{b}:{f}").splitlines()): C[r["suite"], r["method"] + "".join(t for t in ("_raw120", "_mdl1") if t in f)].append(r)
key = lambda r: (r["case"].split("|")[0] if r["suite"] == "random" else r["case"], r["seed"])
sign = lambda a, b: min(1, 2 * sum(math.comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b))
for (s, m), R in sorted(C.items()):
    D = {key(r): r for r in R}; assert len(D) == len(R), (s, m, "duplicate rows"); assert len(R) <= SIZE[s] and all(k[1] < 900_000 for k in D)
    st = collections.Counter(r["status"].split(":")[0] for r in R); t = sorted(r["secs"] for r in R if r["secs"] is not None); out = f"{s} {m}: {sum(bool(r['exact']) for r in R)}/{len(R)}" + ("" if len(R) == SIZE[s] else f" PARTIAL of {SIZE[s]}") + f" | {dict(st)} | median {t[len(t) // 2]} s, max {t[-1]} s"
    if m != "v2" and (s, "v2") in C:
        V = {key(r): r for r in C[s, "v2"]}; K = set(V) & set(D); v = {k: V[k]["exact"] and V[k]["secs"] <= 120 for k in K}; a = sum(v[k] and not D[k]["exact"] for k in K); b = sum(bool(D[k]["exact"]) and not v[k] for k in K); out += f" | paired n {len(K)}: v2 <= 120 s {sum(v.values())}, {m} {sum(bool(D[k]['exact']) for k in K)}, only v2 {a}, only {m} {b}, sign p {sign(a, b):.3g}"
    if any("front_exact" in r for r in R): out += f" | front {sum(bool(r.get('front_exact')) for r in R)}"
    print(out)
