"""The new column on breadth: seeds 960,000-960,095 only, the recorded exception; grades by breadth_grade.py of branch breadth (the audit's rule), rivals from its stored grades.
usage, in a checkout of branch breadth: newgrid_breadth.py TAG CODE NAME=FIELD ...  -> results/audit_newgrid_breadth.jsonl, audit/newgrid_breadth.txt   (not tried on old rows: the exception covers the new rows only)"""
import os, sys, json, subprocess, multiprocessing; H = os.path.dirname(os.path.abspath(__file__)); sys.path[0] = os.getcwd(); import breadth_grade as BG; sys.path.append(H); import leads as L
git = lambda *a: subprocess.run(["git", "-C", H, *a], capture_output=True, text=True, check=True).stdout
def one(a): n, f, r = a; assert 960_000 <= r["seed"] < 960_096; return dict(arm=n, case=r["case"], seed=r["seed"], secs=r["secs"], status=r["status"]) | BG.grade(r["case"], r["seed"] % 2, r.get(f) or "")
if __name__ == "__main__":
    tag, code = sys.argv[1:3]; F = [f for f in git("ls-tree", "--full-tree", "--name-only", "origin/search-additive", "results/").split() if f.startswith(f"results/grid_{tag}_all_")]; R = [r for f in F for r in map(json.loads, git("show", f"origin/search-additive:{f}").splitlines()) if r["suite"] == "breadth"]
    assert all(r["code"].startswith(code) and r["budget"] == 120 for r in R) and len({(r["case"], r["seed"]) for r in R}) == len(R) == 96, len(R); assert all(f in r for r in R if r["status"] == "ok" for _, f in (a.split("=") for a in sys.argv[3:]))
    with multiprocessing.Pool(4) as P: Q = P.map(one, [(*a.split("="), r) for a in sys.argv[3:] for r in R])
    open(f"{H}/../results/audit_newgrid_breadth.jsonl", "w").write("".join(json.dumps(q) + "\n" for q in Q)); G = [r for r in map(json.loads, open("results/breadth_grades.jsonl")) if r["budget"] == 120]; o = open(f"{H}/newgrid_breadth.txt", "w")
    print("| arm | rival | ours | rival | wins:losses | p | verdict |\n|---|---|---|---|---|---|---|", file=o)
    for n in dict.fromkeys(q["arm"] for q in Q):
        a = {(q["case"], q["seed"] % 2): bool(q["right"]) and q["secs"] <= 121 for q in Q if q["arm"] == n}
        for b in ("v2", "pysr", "pysr_pick", "operon", "operon_default", "bms"): v = {(r["id"], r["s"]): bool(r["right"]) for r in G if r["method"] == b}; assert set(v) == set(a); z = L.right(a, v, "breadth"); print(f"| {n} | {b} | {sum(a.values())} | {sum(v.values())} | {z['wins']}:{z['losses']} | {z['p']:.2g} | {z['verdict']} |", file=o)
