"""Collects the shards of the last sine test exactly as notes/sine_shards.tsv assigns them: each from the branch of its host (audit = MINE, a directory).  Opens only what the checks need, prints no result.  usage: sine_collect.py MINE DEST"""
import sys, os, json, glob, subprocess, collections
mine, dest = sys.argv[1:]; os.makedirs(dest); sh = lambda *a: subprocess.run(a, check=True, capture_output=True, text=True).stdout
S = [l.split() for l in open("notes/sine_shards.tsv") if l.strip() and l[0] != "#" and l.strip() != "END"]; assert len(S) == 130 == len({(b, k, p) for b, k, _, p in S}); seen = collections.Counter(); T = collections.defaultdict(list)
for b, k, h, p in S:
    n = f"sine_{b}_{p}_{k.split('/')[0]}.jsonl"; t = open(f"{mine}/{n}").read() if h == "audit" else sh("git", "show", f"origin/{h}:results/{n}"); open(f"{dest}/{n}", "w").write(t)
    for r in map(json.loads, t.splitlines()): seen[b, r["seed"], r["method"]] += 1; T[r["method"]].append(r); assert abs(r["host_factor_after"] / r["host_factor"] - 1) <= .2, (n, "drift")
assert set(seen.values()) == {1}; c = collections.Counter((b, m) for b, _, m in seen); print(dict(c)); assert c == {("fam200", "ours"): 200, ("fam200", "cand"): 200} | {(b, m): n for b, n in (("laws240a", 100), ("laws240b", 140)) for m in ("ours", "cand", "pysr")}
print("codes", {m: collections.Counter(str(r["code"]) for r in R) for m, R in T.items()}); print("fields", sorted(T["ours"][0])); print("status", {m: collections.Counter(str(r.get("status")) for r in R) for m, R in T.items()})
