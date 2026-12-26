"""The reference lines of family_floor.py for a sealed block, as predictions: family_grade.py then computes their errors itself (it refuses rows that bring errors along).  Same functions, no other change.  usage: FAMILY=.. FROZEN=.. floor_pred.py FIRST N DIR/NAME"""
import sys, json, numpy as np, family_floor as FL
a, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]; F, Z = FL.F, {}; R = []
for s in range(a, a + n):
    D = F.draw(s); T = D["meta"]["terms"]; seen = [t for t in D["meta"].get("large", T) if t["seen"]]; P = dict(floor_detectable=FL.least(D, seen), mean=FL.least(D, [])) | (dict(floor_bayes=FL.bayes(D), ridge=FL.ridge_cv(D, s)) if FL.NAME == "family_dense" else dict(floor_true=FL.least(D, T)))
    for m, v in P.items(): Z |= {f"{s}|{m}_own|in": np.asarray(v["Xt"], float), f"{s}|{m}_own|ex": np.asarray(v["Xe"], float)}; R.append(dict(seed=s, arm=m + "_own", secs=0, status="ok", own=dict(pred=out.split("/")[-1] + ".npz")))
np.savez(out + ".npz", **Z); open(out + ".jsonl", "w").write("".join(json.dumps(r) + "\n" for r in R))
