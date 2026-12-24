"""Collects the 40 parts of the main block, each from the host that counts (list of the coordinating session, 24 December 08:50 UTC, fixed before the last parts were in; 30 and 31 left fix-8, 15 left fix-4, 2 left fix-1, 27 left fix-7 for drift only).  Prints no result.   python diag/start_collect.py DEST"""
import sys, os, json, subprocess, collections
HOST = {k: k // 4 + 1 for k in range(40)} | {2: 10, 3: 6, 9: 2, 10: 5, 11: 9, 15: 5, 27: 6, 30: 6, 31: 10}; dest = sys.argv[1]; os.makedirs(dest); sh = lambda *a: subprocess.run(a, check=True, capture_output=True, text=True).stdout; C, com = collections.Counter(), {}
for k, h in HOST.items():
    b = f"origin/fix-{h}"; t = sh("git", "show", f"{b}:results/start_fix/main_{k}.jsonl"); R = [json.loads(l) for l in t.splitlines()]; assert len(R) == 45 and {r["host"] for r in R} == {f"fix-{h}"} and {r["shard"] for r in R} == {f"{k}/40"} and all(abs(r["host_factor_after"] / r["host_factor"] - 1) <= .2 for r in R), k
    open(f"{dest}/main_{k}.jsonl", "w").write(t); com[f"fix-{h}"] = sh("git", "rev-parse", "--short", b).strip(); C.update((r["block"], r["method"], r["status"]) for r in R)
print(com); [print(*a, n) for a, n in sorted(C.items())]
