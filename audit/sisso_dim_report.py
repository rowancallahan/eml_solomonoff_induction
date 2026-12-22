"""python sisso_dim_report.py out*.jsonl"""
import json, sys
R = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
for ops in ("plain", "trig"):
    Q = [r for r in R if r["ops"] == ops]; T = [r for r in Q if not r["crash"] and any(r["strict"])]
    print(ops, "fits", len(Q), "crash", sum(r["crash"] for r in Q), "strict truth in some dimension", len(T), "| of those: cv crash", sum(r["cv_crash"] for r in T), {k: sum(r.get(k) is not None and r["strict"][r[k] - 1] for r in T) for k in ("bic", "cv", "cv_1se")}, "| truth has 2+ terms", sum(not r["strict"][0] for r in T), {k: sum(not r["strict"][0] and r.get(k) is not None and r["strict"][r[k] - 1] for r in T) for k in ("bic", "cv", "cv_1se")})
for r in R: print(r["suite"], r["case"][:30], r["lvl"], r["ops"], *(["crash"] if r["crash"] else ["".join(str(int(x)) for x in r["strict"]), "".join(str(int(x)) for x in r["lenient"]), r["bic"], r.get("cv"), r.get("cv_1se")]))
