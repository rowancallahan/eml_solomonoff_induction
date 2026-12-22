"""final1 on SRBench at 600 wall seconds (branch srbench), the rivals' host and time: strict = the audit's grade, official = SRBench's check.
usage, in the grid-linear checkout: srb600.py grade (one process) | srb600.py -> results/audit_srb_final1_600.jsonl, audit/srb600.txt"""
import sys, json, collections, audit_cells as A, leads as L
OUT = f"{A.ROOT}/results/audit_srb_final1_600.jsonl"; SU = {0.: "srbench0", .01: "srbench1"}
def grade():
    R = A.show("srbench", "srb_final1_600"); assert len({(r["problem"], r["noise"]) for r in R}) == len(R) == 108 and all(r["status"] == "ok" and r["budget"] == 600 and r["code"].startswith("6aac3e1") for r in R)
    Q = [A.final(A.one("combined", SU[r["noise"]], r["problem"], 0, r | dict(expr=r["model"], exact=r["solved"]), "srbench:srb_final1_600")) | dict(method="final1_600", factor=r["measured_host_factor"], rerun=r["rerun_after_driver_fault"]) for r in R]; open(OUT, "w").write("".join(json.dumps(q) + "\n" for q in Q))
def raw():  # the driver's own rows: eq again (must agree) and the side number eq_ic (with the intercept test)
    import newgrid as N; R = A.show("srbench", "srbraw_final1_grid_all_0"); assert len(R) == 108 and all(r["code"].startswith("6aac3e1") for r in R); D = {(r["suite"], r["case"]): r for r in L.J("audit_srb_final1_600")}; Q = {f: [N.one((f, f, r)) for r in R] for f in ("eq", "eq_ic")}
    for q in Q["eq"]: d = D[q["suite"], q["case"]]; assert (bool(q["right"]), bool(q["official"])) == (bool(d["right"]), bool(d["official"])), (q["case"], q["right"], d["right"], q["official"], d["official"])
    V = collections.defaultdict(dict); [V[r["suite"], r["method"]].__setitem__((r["case"], 0), r) for r in L.J("audit_rows") if r["suite"] in A.SR]
    for s in A.SR:
        for g in ("right", "official"): a = {(q["case"], 0): bool(q[g]) for q in Q["eq_ic"] if q["suite"] == s}; print("eq_ic", s, g, sum(a.values()), {b: (sum(v.values()), z["wins"], z["losses"], z["p"], z["verdict"]) for b in ("pysr_600", "operon_600", "operon_default_600", "bms_600") for v in [{k: bool(r.get(g)) and r["status"] == "ok" for k, r in V[s, b].items()}] for z in [L.right(a, v, s)]})
def report():
    V = collections.defaultdict(dict); [V[r["suite"], r["method"]].__setitem__((r["case"], 0), r) for f in ("audit_rows", "audit_srb_final1_600") for r in L.J(f) if r["suite"] in A.SR]; o = open(f"{A.ROOT}/audit/srb600.txt", "w"); print("| suite | grade | final1 | rival | right | wins:losses | p | verdict |\n|---|---|---|---|---|---|---|---|", file=o)
    for s in A.SR:
        a = V[s, "final1_600"]; assert len(a) == 54
        for g in ("right", "official"):
            f = lambda q: {k: bool(r.get(g)) and r["status"] == "ok" for k, r in q.items()}; z = {}
            for b in ("pysr_600", "pysr_600_pick", "operon_600", "operon_default_600", "bms_600"):
                v = V[s, b]
                if len(v) != 54 or g == "official" and b == "pysr_600_pick": continue
                z[b] = L.right(f(a), f(v), s); print(f"| {s} | {g} | {sum(f(a).values())} | {b} | {sum(f(v).values())} | {z[b]['wins']}:{z[b]['losses']} | {z[b]['p']:.3g} | {'level (not ahead of the default pick)' if b == 'operon_600' and z[b]['verdict'] == 'ahead' and L.right(f(a), f(V[s, 'operon_default_600']), s)['verdict'] != 'ahead' else z[b]['verdict']} |", file=o)
if __name__ == "__main__": dict(grade=grade, raw=raw).get(" ".join(sys.argv[1:]), report)()
