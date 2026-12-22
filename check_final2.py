"""Is the merged head (peel_overflow.patch + linear_only.patch on 6aac3e1) still the version of the full grid final1?  Rule fixed before the run: positions 0, 22, 44, ... of the 1,321 jobs of grid_all.py, breadth left out; same driver, budget and protocol.
usage: WT=dir CODE=sha TAG=final2 python check_final2.py run | report    -> results/check_final2.jsonl
identical = same noise model, same structure, all constants equal to 1e-9 relative.  Every other row is listed with lp, time and whether a run came to its deadline (.92 x 120 s: from there on the answer depends on the speed of the host)."""
import sys, json, glob, hashlib, os, numpy as np, grid_all as A
P = f"{A.ROOT}/results/check_final2.jsonl"
def jobs(): J = [j for s in A.ALL for j in A.jobs(s)]; assert hashlib.sha256(repr(J).encode()).hexdigest()[:12] == "0d30daa1122c"; return [j for j in J[::22] if j[0] != "breadth"]
if sys.argv[1] == "run":
    os.environ["WT"] = A.WT; A.tree(); D = {A.ident(r) for r in map(json.loads, open(P))} if os.path.exists(P) else set(); A.run([j for j in jobs() if j not in D], P)
else:
    old = {A.ident(r): r for f in glob.glob(f"{A.ROOT}/results/grid_final1_all_*.jsonl") for r in map(json.loads, open(f))}; new = {A.ident(r): r for r in map(json.loads, open(P))}; assert set(new) == set(jobs()); same = 0; st = lambda r: (r["rule_noise"], r["eq.top"], r["eq.trees"])
    for k, r in new.items():
        o = old[k]
        if r["status"] != "ok" or o["status"] != "ok": print(k, "status", o["status"][:40], r["status"][:40]); continue
        u, v = np.array(o["eq.v"]), np.array(r["eq.v"])
        if st(o) == st(r) and np.abs(u - v).max() <= 1e-9 * np.abs(u).max(): same += 1; continue
        late = [any(f["secs_raw"] >= .97 * .92 * A.ref(q["suite"]) * q["host_factor"] / len(q["fits"]) for f in q["fits"].values()) for q in (o, r)]
        print(k, "noise", o["rule_noise"], r["rule_noise"], "structure", "same" if st(o) == st(r) else "other", "lp", o["lp"], round(r["lp"], 2), "secs", o["secs"], r["secs"], "at the deadline", late, "exact", o["eq.exact"], r["eq.exact"], "|", o["eq.key"][:90], "|", r["eq.key"][:90])
    print(f"{same} of {len(new)} identical")
