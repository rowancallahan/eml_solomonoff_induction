"""Collects the rows of the family test from the branches of the hosts named in notes/family_shards.tsv.  usage: python family_collect.py status | collect DIR      A host has the name of its branch.
Counts, statuses, speed factors and hashes only: no equation and no error is shown.  collect stops unless all 224 shards are there; a row counts only from the host the list names now."""
import sys, os, io, json, hashlib, subprocess, collections, numpy as np
sh = lambda *a: subprocess.run(a, check=True, stdout=subprocess.PIPE).stdout; LIST = os.environ.get("LIST", "notes/family_shards.tsv"); sh("git", "fetch", "-q", "origin", "synthesis"); L = [l.split() for l in sh("git", "show", f"origin/synthesis:{LIST}").decode().splitlines() if l and l[0] != "#" and l != "END"]; assert len({tuple(l[:3]) for l in L}) == len(L), "a shard is listed twice"
SYM, LIN = ("ours", "operon", "pysr", "pysr_big"), 14; DRIVER = dict(sym="e5a20f5939f5bb97", lin="201dda44f3832aed"); H = sorted({l[3] for l in L}); tree = {}
for h in H: ok = subprocess.run(["git", "fetch", "-q", "origin", f"+refs/heads/{h}:refs/remotes/origin/{h}"]).returncode == 0; tree[h] = set(sh("git", "ls-tree", "-r", "--name-only", f"origin/{h}", "results/").decode().split()) if ok else set()  # a host without a branch has not started
name = lambda b, s, j: f"results/family_{j}_{b}_{s.split('/')[0]}"
def rows(b, s, j, h):  # the checked rows of one shard
    raw = sh("git", "show", f"origin/{h}:{name(b, s, j)}.jsonl"); R = [json.loads(l) for l in raw.splitlines()]; k = "method" if j == "sym" else "arm"; S = {r["seed"] for r in R}; n = len(SYM) if j == "sym" else LIN; assert len(S) == 5 and len(R) == 5 * n == len({(r["seed"], r[k]) for r in R}), (b, s, j, "rows missing or double")
    assert {r["driver"] for r in R} == {DRIVER[j]} and {(r["file"], r["shard"], r["host"]) for r in R} == {(b + ".npz", s, h)} and len({r["block"] for r in R}) == 1, (b, s, j, "another driver, file, shard or host"); assert all(abs(r["host_factor_after"] / r["host_factor"] - 1) <= .2 for r in R), (b, s, j, "drift"); return raw, R
done = [l for l in L if name(*l[:3]) + ".jsonl" in tree[l[3]]]; bad = collections.Counter(); A = {}
for l in done: raw, R = rows(*l); A[tuple(l[:3])] = raw, R; bad.update((r.get("method") or r["arm"], r["status"][:12]) for r in R if r["status"] != "ok")
if __name__ == "__main__":
    for h in H: M = [l for l in L if l[3] == h]; d = [l for l in M if l in done]; f = [R[0]["host_factor"] for k, (_, R) in A.items() if R[0]["host"] == h]; print(h, f"{len(d)} of {len(M)}", "speed factor", f"{min(f):.2f}-{max(f):.2f}" if f else "-", "drifted runs", sum(t.startswith("results/family_") and ".jsonl.drift." in t for t in tree[h]))
    print("ALL", len(done), "of", len(L), "| fits not ok:", dict(bad))
    if sys.argv[1] == "collect":
        assert len(done) == len(L), "not complete: nothing is collected"; d = sys.argv[2]; os.makedirs(d); X = {}
        for (b, s, j), (raw, R) in A.items():
            n = os.path.basename(name(b, s, j)); X[n + ".jsonl"] = raw
            if j == "lin": X[n + "_own.npz"] = sh("git", "show", f"origin/{R[0]['host']}:{name(b, s, j)}_own.npz")
        seeds = {j: [r["seed"] for (b, s, q), (_, R) in A.items() if q == j for r in R] for j in ("sym", "lin")}; assert set(seeds["sym"]) == set(seeds["lin"]) and len(set(seeds["sym"])) * 4 == len(seeds["sym"]); [open(f"{d}/{n}", "wb").write(v) for n, v in X.items()]
        json.dump({n: hashlib.sha256(v).hexdigest() for n, v in sorted(X.items())}, open(f"{d}/sha256.json", "w"), indent=1); print(len(set(seeds["sym"])), "data sets,", len(X), "files in", d)
