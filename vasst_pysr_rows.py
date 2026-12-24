"""PySR's stored fronts on VaSST's equations (branch synthesis, results/vasst_pysr) -> two rows per set: its own pick ("best") and the auditor's length pick (pysr_pick.py, which also checks that the front belongs to the data).
secs = reference seconds, as synthesis counts them; wall = seconds on the host; start-up is in neither.   GA=..   python vasst_pysr_rows.py FILES.. > ROWS"""
import os, sys, json; sys.path.insert(0, os.environ["GA"]); import pysr_pick, vasst_data as V
J = [("paper", k) for k in V.PAPER] + [("grouped", k) for k in V.PAPER if k.split("/")[0] in V.GROUPS]; R = [json.loads(l) for f in sys.argv[1:] for l in open(f)]; assert len(J) == 150 and len({r["seed"] for r in R}) == len(R)
for r in R:
    assert r["status"] == "ok"; b, k = J[r["seed"]]; D = V.draw(b, k); i = pysr_pick.pick(D["X"], D["y"], r["front"])
    for p, e in (("best", r["expr"]), ("length", r["front"][i]["expr"])): print(json.dumps(dict(block=b, key=k, method="pysr", pick=p, secs=r["secs"], wall=r["secs_raw"], expr=e)))
