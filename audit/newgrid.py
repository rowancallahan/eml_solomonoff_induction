"""Grade a grid_all.py run (branch search-additive, results/grid_TAG_all_*.jsonl): same grade and same paired tests as for `combined`, for each reported equation of a row.
usage, in the run directory of audit_cells: newgrid.py TAG CODE NAME=FIELD [NAME=FIELD ...]  (tonight: ours=eq side_ic=eq_ic; ours is the column, fixed in notes/grid_audit.md before the run; FIELD = row field with the equation; FIELD.exact, FIELD.solved for its own verdicts, FIELD "expr" uses exact, solved)  |  newgrid.py test
Left out: real, core, bigp (errors only, not graded here) and breadth (newgrid_breadth.py; the one recorded exception to "no seeds >= 900,000").  Partial suites are counted but not compared."""
import sys, json, subprocess, collections, multiprocessing, audit_cells as A, leads as L
SKIP = ("real", "core", "bigp", "breadth"); RIVALS = ("combined", "pysr", "pysr_pick", "operon", "operon_default", "bms", "sissopp")
def ident(r): return ("srbench" + {"0.0": "0", "0.01": "1"}[r["case"].split("@")[1]], r["case"].split("@")[0], r["seed"]) if r["suite"] == "srbench" else (r["suite"], r["case"], r["seed"])
def load(tag, code):
    F = sorted(f[8:-6] for f in A.has("search-additive") if f.startswith(f"results/grid_{tag}_all_")); assert F, "no file yet"; R = [r for f in F for r in A.show("search-additive", f) if r["suite"] not in SKIP]
    assert all(r["seed"] < 900_000 and r["code"].startswith(code) and r["budget"] == 120 for r in R) and len({ident(r) for r in R}) == len(R); return R
def one(a):
    n, f, r = a; s, c, k = ident(r); cut = r["status"].startswith("check"); g = lambda x: (r.get if cut else r.__getitem__)(x if f == "expr" else f"{f}.{x}"); ok = r["status"] == "ok" or r["status"].startswith("check"); assert not ok or f in r, (s, c, k, "equation field missing")
    q = r | dict(expr=r.get(f) or "", exact=g("exact") if ok else False, status="ok" if ok else r["status"]) | (dict(solved=g("solved") if ok else False, model=r.get("model") if f == "expr" else None) if s in A.SR else {}); q = {x: v for x, v in q.items() if x != "model"}
    if s == "linreg" and q["status"] == "ok": import linreg_expand as LE; q |= dict(exact=LE.one(dict(case=c, seed=k, expr=q["expr"]))[1])  # the runner's own verdict missed 2 products written as a*x1*(x2 + b); multiplied out, every row alike
    return A.final(A.one("combined", s, c, k, q, "search-additive:newgrid")) | dict(arm=n)
def judge(J):
    with multiprocessing.Pool(4) as P: return P.map(one, J, chunksize=4)
def report(Q, out):
    V = collections.defaultdict(dict); [V[r["suite"], r["method"]].__setitem__((r["case"].split("|")[0] if r["suite"] == "random" else r["case"], r["seed"]), r) for r in L.J("audit_rows")]; W = collections.defaultdict(dict); [W[r["arm"], r["suite"]].__setitem__((r["case"].split("|")[0] if r["suite"] == "random" else r["case"], r["seed"]), r) for r in Q]
    ok = lambda r: bool(r["right"]) and (r["method"] != "combined" or r["secs"] <= 121)
    print("| suite | arm | rows | right | nearly | official | failed | over 121 s | " + " | ".join(RIVALS) + " |\n|" + "---|" * (8 + len(RIVALS)), file=out)
    for (n, s), q in sorted(W.items(), key=lambda x: x[0][::-1]):
        full = len(q) == A.N[s]; v = [V[s, b] for b in RIVALS]; assert not full or set(q) == set(v[0]), s
        z_ = {m: L.right({k: ok(r) for k, r in q.items()}, {k: ok(r) for k, r in V[s, m].items()}, s)["verdict"] for m in ("operon", "operon_default")} if full else {}; both = len(set(z_.values())) == 2 and z_["operon"] == "ahead"  # ahead of the declared pick only: not "ahead of Operon"
        t = [f"{sum(map(ok, b.values()))} ({(z := L.right({k: ok(r) for k, r in q.items()}, {k: ok(r) for k, r in b.items()}, s))['wins']}:{z['losses']}, p {z['p']:.2g}, {'level: not ahead of the default pick' if both and m == 'operon' else z['verdict']})" if full and len(b) == A.N[s] else "-" for m, b in zip(RIVALS, v)]
        print(f"| {s} | {n} | {len(q)}/{A.N[s]} | {sum(map(ok, q.values()))} | {sum(bool(r['nearly']) for r in q.values())} | {sum(bool(r.get('official')) for r in q.values()) if s in A.SR else '-'} | {sum(r['status'] != 'ok' for r in q.values())} | {sum((r['secs'] or 0) > 121 for r in q.values())} | " + " | ".join(t) + " |", file=out)
def test():  # the rows of `combined` in the new layout must give the known grades
    old = {(r["suite"], r["case"], r["seed"]): r for r in L.J("audit_rows") if r["method"] == "combined"}; R = []
    for s in ("odd", "autofe", "random", "linreg", "poisson", "nguyen"): R += A.show("search-additive", f"grid_combined_{s}")
    for s, z in (("srbench0", "0.0"), ("srbench1", "0.01")): R += [r | dict(suite="srbench", case=f"{r['problem']}@{z}", expr=r["equation"], exact=r["solved"]) for r in A.show("additive-regress", f"grid_combined_{s}")]
    Q = judge([("test", "expr", r) for r in R]); D = [(q["suite"], q["case"], q["seed"], q["right"]) for q in Q if q["right"] != old[q["suite"], q["case"], q["seed"]]["right"]]; print(len(Q), "rows, different grade:", D); assert not D; report(Q, sys.stdout)
if __name__ == "__main__":
    if sys.argv[1] == "test": test(); sys.exit()
    R = load(sys.argv[1], sys.argv[2]); Q = judge([(*a.split("="), r) for a in sys.argv[3:] for r in R]); open(f"{A.ROOT}/results/audit_newgrid.jsonl", "w").write("".join(json.dumps(q) + "\n" for q in Q)); report(Q, open(f"{A.ROOT}/audit/newgrid.txt", "w"))
