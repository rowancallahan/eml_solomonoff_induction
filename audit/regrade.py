"""Integrity check: grade every row again from its source with the present code and compare with results/audit_rows.jsonl (whose grades are kept from run to run).  python regrade.py OUT  (resumable; prints the rows that differ)"""
import sys, json, collections, multiprocessing, audit_cells as A
KEY = ("right", "nearly", "right_form")
def group(q): return [dict(id=i, m=r[0], s=r[1], c=r[2], k=r[3], **{x: v for x, v in A.final(A.one(*r)).items() if x in KEY}) for i, r in q]
if __name__ == "__main__":
    import hashlib, os; old = {r["id"]: r for r in map(json.loads, open(f"{A.ROOT}/results/audit_rows.jsonl"))}; f = sys.argv[1]; done = {json.loads(l)["id"] for l in open(f)} if os.path.exists(f) else set(); G = collections.defaultdict(list)
    for m, s, c, k, r, w in A.rows():
        i = hashlib.md5(json.dumps(["grades1" + "b" * bool(s == "linreg" and m != "pysr" and r.get("front")), m, s, c, k, r]).encode()).hexdigest()[:12]
        if i in old and i not in done: G[s, c, k].append((i, (m, s, c, k, r, w)))
    print(sum(map(len, G.values())), "to grade", flush=True)
    with multiprocessing.Pool(3) as P, open(f, "a") as o:
        for q in P.imap_unordered(group, G.values()): [print(json.dumps(r), file=o, flush=True) for r in q]
    N = [json.loads(l) for l in open(f)]; D = [(r["m"], r["s"], r["c"], r["k"], [old[r["id"]].get(x) for x in KEY], [r.get(x) for x in KEY]) for r in N if r["id"] in old and [old[r["id"]].get(x) for x in KEY] != [r.get(x) for x in KEY]]
    print(len(N), "graded again,", len(D), "differ", sum(d[4][0] != d[5][0] for d in D), "in right"); [print(*d) for d in D]
