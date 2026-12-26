"""Collects the rows of the run on the real sets from the branches of the hosts named in notes/real_shards.tsv (as family_collect.py).  usage: python real_collect.py status | collect DIR
Counts, statuses, speed factors and hashes only: no equation, prediction or error is shown.  collect stops unless every job is there; a row counts only from the host the list names now."""
import sys, os, json, hashlib, subprocess, collections
sh = lambda *a: subprocess.run(a, check=True, stdout=subprocess.PIPE).stdout; LIST = os.environ.get("LIST", "notes/real_shards.tsv"); sh("git", "fetch", "-q", "origin", "synthesis"); T = sh("git", "show", f"origin/synthesis:{LIST}").decode().splitlines(); L = [l.split() for l in T if l and l[0] != "#" and l != "END"]; assert len({tuple(l[:3]) for l in L}) == len(L), "a job is listed twice"
COMMIT = next(l for l in T if l.startswith("# driver ")).split()[2]; code = lambda f, c: hashlib.sha256(sh("git", "show", f"{c}:{f}")).hexdigest()[:16]
ARMS = dict(sym=4, lin=14, tab=1, side=2); DRIVER = dict(sym=code("real_drive.py", COMMIT), lin=code("real_lin.py", COMMIT), tab=code("real_tab.py", COMMIT), side=code("real_side.py", COMMIT)); H = sorted({l[3] for l in L}); tree = {}
for h in H: ok = subprocess.run(["git", "fetch", "-q", "origin", f"+refs/heads/{h}:refs/remotes/origin/{h}"], stderr=subprocess.DEVNULL).returncode == 0; tree[h] = set(sh("git", "ls-tree", "-r", "--name-only", f"origin/{h}", "results/").decode().split()) if ok else set()
name = lambda b, s, j: f"results/real_{j}_{b}_{s.split('/')[0]}"
def rows(b, s, j, h):
    raw = sh("git", "show", f"origin/{h}:{name(b, s, j)}.jsonl"); R = [json.loads(l) for l in raw.splitlines()]; k, n = map(int, s.split("/")); q = int(b.rsplit("_", 1)[1]); S = {q * 10 + i for i in range(5)[k::n]}
    assert {r["seed"] for r in R} == S and len(R) == len(S) * ARMS[j] == len({(r["seed"], r.get("arm") or r["method"]) for r in R}), (b, s, j, "rows missing or double"); assert {r["driver"] for r in R} == {DRIVER[j]} and {(r["file"], r.get("shard", "0/1"), r["host"]) for r in R} == {(b + ".npz", s, h)} and len({r["block"] for r in R}) == 1, (b, s, j, "another driver, file, shard or host")
    assert all(set(r["keys"]) == {f"{r['seed']}_{a}" for a in ("XyZ" if j == "tab" else "Xy")} for r in R if r["status"] == "ok"), (b, s, j, "read other arrays"); assert j == "tab" or all(abs(r["host_factor_after"] / r["host_factor"] - 1) <= .2 for r in R), (b, s, j, "drift"); return raw, R
done = [l for l in L if name(*l[:3]) + ".jsonl" in tree[l[3]]]; bad = collections.Counter(); A = {}
for l in done: raw, R = rows(*l); A[tuple(l[:3])] = raw, R; bad.update((r.get("arm") or r["method"], r["status"][:12]) for r in R if r["status"] != "ok")
B = collections.defaultdict(set); [B[k[0]].add(R[0]["block"]) for k, (_, R) in A.items()]; assert all(len(v) == 1 for v in B.values()), "a set was split differently on two hosts"
if __name__ == "__main__":
    for h in H: M = [l for l in L if l[3] == h]; f = [R[0]["host_factor"] for l, (_, R) in A.items() if R[0]["host"] == h]; print(h, sum(l in done for l in M), "of", len(M), "speed factor", f"{min(f):.2f}-{max(f):.2f}" if f else "-", "drifted runs", sum(t.startswith("results/real_") and ".jsonl.drift." in t for t in tree[h]))
    print("ALL", len(done), "of", len(L), "| fits not ok:", dict(bad))
    if sys.argv[1] == "collect":
        assert len(done) == len(L), "not complete: nothing is collected"; d = sys.argv[2]; os.makedirs(d); X = {}
        for (b, s, j), (raw, R) in A.items():
            n = os.path.basename(name(b, s, j)); X[n + ".jsonl"] = raw
            if j in ("lin", "tab"): X[n + "_own.npz"] = sh("git", "show", f"origin/{R[0]['host']}:{name(b, s, j)}_own.npz")
        [open(f"{d}/{n}", "wb").write(v) for n, v in X.items()]; json.dump({n: hashlib.sha256(v).hexdigest() for n, v in sorted(X.items())}, open(f"{d}/sha256.json", "w"), indent=1); print(len(B), "sets,", len(X), "files in", d)
