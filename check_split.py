"""model.py with w = W0 (the prior of that time) scores a graph exactly as the code before the split (graph_eml.py of aaf20d5): 200+ graphs that real runs returned (fair_term, random draws; all three noises, both tops), |d lp| < 1e-6.  usage: python check_split.py"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import json, types, subprocess, collections
import model as M, rand_diag as RD
old = types.ModuleType("old"); exec(subprocess.check_output(["git", "show", "aaf20d5:graph_eml.py"], text=True), old.__dict__)
R = [r for f in ("fair_term", "common", "common_v2") for r in map(json.loads, open(f"results/search_additive_{f}.jsonl")) if not r.get("status")]; seen, C, worst, stored = set(), collections.Counter(), 0, 0
for r in R:
    for pre, noise in (("", r["fit_noise"]), ("rule_", r["rule_noise"])):
        i = (r.get("cell", r.get("suite")), r.get("index", r["seed"]), noise, r[pre + "key"])
        if i in seen or len(r[pre + "key"]) >= 300: continue
        seen.add(i); X, y = RD.load(r)[:2]; top, T = RD.parse(r[pre + "key"]); a, b = old.Model(X, y, noise).state(top, [(t, None) for t in T]), M.Model(X, y, noise, M.W0).score(top, T)
        assert a.trees == b.trees and abs(a.lp - b.lp) < 1e-6 and abs(a.lpr - b.lpr) < 1e-9, (i, a.lp, b.lp); worst = max(worst, abs(a.lp - b.lp)); stored = max(stored, abs(b.lp - r[pre + "lp"])); C[noise, top] += 1
assert len(seen) >= 200 and len(C) >= 5, C
print(json.dumps(dict(suite="splitcheck", graphs=len(seen), by_noise_top={f"{n} top {t}": k for (n, t), k in C.items()}, max_d_lp=worst, max_d_stored_lp=round(stored, 3))))
