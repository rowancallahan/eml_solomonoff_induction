"""Split of the 40 new real data sets into development and TEST.  Rules: notes/real_test_plan.md.  usage: real_split.py -> data/real_split.json
Seed = first 8 hex digits of the sha256 of list.json at the commit below: it depends on a file the auditor did not write."""
import json, hashlib, subprocess, numpy as np
COMMIT, N_DEV = "9a2fc4f882f09a37da18f4e46dda39f4b28548fb", dict(wide=8, mid=6, small=5)
TOGETHER = [{"QSAR-TID-10811", "QSAR-TID-8"}]  # same 1,024 fingerprint columns, another target
FORCED = {"riboflavin"}  # already fitted in this project (fm_tabpfn.py): cannot be TEST
raw = subprocess.run(["git", "show", f"{COMMIT}:data/real_sets/list.json"], capture_output=True, check=True).stdout; seed = int(hashlib.sha256(raw).hexdigest()[:8], 16); L = {r["name"]: r for r in json.loads(raw)}; assert len(L) == 40
rng = np.random.default_rng(seed); out = dict(development={}, TEST={})
for s, n in N_DEV.items():
    S = sorted(k for k, r in L.items() if r["true_stratum"] == s); units = [sorted(g) for g in TOGETHER if g <= set(S)]; units += [[k] for k in S if not any(k in g for g in units) and k not in FORCED]; dev = []
    while len(dev) != n:  # draw an order until whole units fill the development half exactly
        dev = sorted(FORCED & set(S))
        for u in rng.permutation(len(units)):
            if len(dev) < n: dev += units[u]
    out["development"][s], out["TEST"][s] = sorted(dev), sorted(set(S) - set(dev))
D, T = ({k for v in out[h].values() for k in v} for h in ("development", "TEST")); assert not D & T and D | T == set(L) and all(g <= D or g <= T for g in TOGETHER) and FORCED <= D and (len(D), len(T)) == (19, 21)
sha = lambda H: hashlib.sha256("\n".join(sorted(H)).encode()).hexdigest()
json.dump(dict(list_commit=COMMIT, list_sha256=hashlib.sha256(raw).hexdigest(), seed=seed, sha256_names=dict(development=sha(D), TEST=sha(T)), file_sha256={k: L[k]["sha256"] for k in sorted(L)}, **out), open("data/real_split.json", "w"), indent=1); print(seed, sha(D)[:16], sha(T)[:16])
for h in out: print(h, len(D if h == "development" else T), out[h])
