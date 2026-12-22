"""200 random good rows with an error: evaluate the stored equation on the suite's held-out points, assert it reproduces the stored in-range MAE.
usage: python check_all_runs.py  (uses the data generators of origin/grid-mae; v2 rows store the structure only, so its constants are refit as grid_mae does)"""
import os, re, csv, sys, json, random, subprocess, tempfile, numpy as np
repo = os.getcwd()
d = tempfile.mkdtemp(); subprocess.run(f"git archive origin/grid-mae | tar -x -C {d}", shell=True, check=True); sys.path.insert(0, d)
os.chdir(d); import grid_mae as G; os.chdir(repo)
os.chdir(d); import data_papers; os.chdir(repo)  # reads data/papers/ relative to the source tree
R = [r for r in csv.DictReader(open("results/all_runs.csv")) if not r["use"] and r["mae_in"] and not r["suite"].startswith("srbench")]  # srbench rows need the downloaded PMLB files: not checked here
F = [r for r in R if r["method"] == "final1"]
for r in random.Random(0).sample(R, 200) + random.Random(1).sample(F, 100) + [r for r in R if r["method"] == "operon"]:  # every Operon row: its pick is made here
    suite, case, seed = r["suite"], r["case"], int(r["seed"]); os.chdir(d); X, y, pts = G.data(suite, case, seed); os.chdir(repo)  # some generators read files of the source tree
    if r["method"].startswith("v2"):
        branch, f = r["source"].split(":")
        raw = [x for x in map(json.loads, G.sh("git", "show", f"origin/{branch}:{f}").splitlines()) if (x["suite"], x["case"].split("|")[0] if suite == "random" else x["case"], int(x["seed"])) == (suite, case, seed)]
        assert len(raw) == 1, (r, len(raw)); fn = G.refit(dict(expr="" if re.fullmatch(r"-?[0-9.]+(e-?[0-9]+)?", r["equation"]) else r["equation"], noise=raw[0]["rule_noise"], suite=suite, case=case, seed=seed), X, y, pts)[0]
    elif r["method"] == "final1":  # `equation` has rounded constants: refit from key + stored constants
        branch, path = r["source"].split(":")
        raw = [x for x in (json.loads(l) for l in G.sh("git", "show", f"origin/{branch}:{path}").splitlines() if '"suite": "breadth"' not in l) if (x["suite"], x["case"].split("|")[0] if suite == "random" else x["case"], x["seed"]) == (suite, case, seed)]
        assert len(raw) == 1 and raw[0]["eq"] == r["equation"], (r, len(raw)); w = raw[0]; fn = G.refit(dict(expr=w["eq.key"], noise=w["rule_noise"], v=w["eq.v"], suite=suite, case=case, seed=seed), X, y, pts)[0]
    else: fn = G.formula(r["equation"], "x1")
    mae = np.abs(fn(pts[0][0]) - pts[0][1]).mean()
    assert abs(mae - float(r["mae_in"])) <= 1e-6 * float(r["mae_in"]) + 1e-12, (suite, case, seed, r["method"], mae, r["mae_in"])
print("200 random rows, 100 final1 rows and every Operon row reproduced")
