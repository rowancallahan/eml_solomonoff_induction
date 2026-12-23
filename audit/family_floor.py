"""Reference lines of the family test, not rivals: least squares on the true terms, on the detectable true terms, and the training mean, as rows for family_grade.py.  usage: family_floor.py FIRST N OUT.jsonl"""
import sys, os, json, importlib, numpy as np
F = importlib.import_module(os.environ.get("FAMILY", "family"))
with open(sys.argv[3], "w") as f:
    for s in range(int(sys.argv[1]), int(sys.argv[1]) + int(sys.argv[2])):
        D = F.draw(s); T = D["meta"]["terms"]
        for arm, Q in (("floor_true", T), ("floor_detectable", [t for t in T if t["seen"]]), ("mean", [])):
            fit = lambda Z: np.column_stack([np.ones(len(Z))] + [F.value(t, Z) for t in Q]); b = np.linalg.lstsq(fit(D["X"]), D["y"], rcond=None)[0]; e = {k: float(np.mean((fit(D[Z]) @ b - D[g]) ** 2) / D[g].var()) for k, Z, g in (("mse_in", "Xt", "ft"), ("mse_ex", "Xe", "fe"))}
            f.write(json.dumps(dict(seed=s, arm=arm + "_own", secs=0, status="ok", own=e)) + "\n")
