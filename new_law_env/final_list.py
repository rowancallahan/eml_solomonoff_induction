"""The files of the new-law run: 72 that count, .drift, void, each with branch, commit and sha256.  Reads status fields only; stops if anything is missing, double, not ok-shaped or from another version.
usage: python new_law_env/final_list.py > notes/new_law_files.md      COUNTS = shards that ran on more than one host -> the branch whose run counts (notes/new_law_shards.md)"""
import json, re, hashlib, subprocess as S, collections as C
B = "srbench noise grid-trig-pysr-b grid-linear grid-trig-operon grid-pysr-b grid-bms-a search-additive grid-v2-wide grid-mae synthesis".split()
COUNTS = {0: "grid-bms-a", 36: "noise", 45: "grid-bms-a", 48: "noise", 51: "noise", 54: "search-additive", 58: "grid-bms-a", 64: "search-additive", 68: "grid-mae"}; METHODS = {"ours", "pysr", "operon", "bms", "sissopp"}
g = lambda *a: S.run(["git", *a], capture_output=True, check=True).stdout
g("fetch", "-q", "origin", *[f"+refs/heads/{b}:refs/remotes/origin/{b}" for b in B]); T = dict(counts=[], drift=[], void=[]); keys, code, status, slow = C.Counter(), C.defaultdict(set), C.Counter(), []
for b in B:
    for f in g("ls-tree", "-r", "--name-only", f"origin/{b}", "results").decode().split():
        if not re.search(r"newlaw_(block|void)_\d+", f): continue
        k = int(re.search(r"_(\d+)", f)[1]); raw = g("show", f"origin/{b}:{f}"); R = [json.loads(l) for l in raw.splitlines()]; assert R, (b, f, "empty file"); d = R[0]["host_factor_after"] / R[0]["host_factor"] - 1 if "host_factor_after" in R[0] else None
        t = "drift" if ".drift" in f else "void" if "void" in f or COUNTS.get(k, b) != b else "counts"
        T[t].append((k, b, g("log", "-1", "--format=%h", f"origin/{b}", "--", f).decode().strip(), f, len(R), d, hashlib.sha256(raw).hexdigest()[:16]))
        if t == "counts":
            assert len(R) == 25 and abs(d) <= .2 and {r["seed"] for r in R} == set(range(850_000 + k, 850_360, 72)) and {(r["driver"], r["block"]) for r in R} == {("ad0d5b1f945c16ab", "97b344e8d7bdb40f")} and len({json.dumps(r["versions"], sort_keys=True) for r in R}) == 1, (b, f)
            for r in R: keys[r["seed"], r["method"]] += 1; code[r["method"]].add(r["code"]); status[r["method"], r["status"]] += 1; slow += [(r["seed"], r["method"], r["secs"])] if r["secs"] > 125 else []
assert sorted(t[0] for t in T["counts"]) == list(range(72)), sorted(set(range(72)) - {t[0] for t in T["counts"]}); assert set(keys) == {(s, m) for s in range(850_000, 850_360) for m in METHODS} and set(keys.values()) == {1} and all(len(c) == 1 for c in code.values())
print(f"# New-law run: files\n{len(keys)} rows that count, each law and method once. Status: {dict(status)}. Over 125 s: {slow or 'none'}.\nCode: {({m: next(iter(c)) for m, c in code.items()})}")
for t, h in (("counts", "The 72 files that count"), ("drift", "Drift files (over 20%, repeated in full)"), ("void", "Void files (duplicates on another host)")):
    print(f"\n## {h}: {len(T[t])}\n| shard | branch | commit | path | rows | speed change | sha256 |\n|---|---|---|---|---|---|---|"); [print(f"| {k} | {b} | {c} | {f} | {n} | {'' if d is None else f'{d:+.1%}'} | {h_} |") for k, b, c, f, n, d, h_ in sorted(T[t])]
