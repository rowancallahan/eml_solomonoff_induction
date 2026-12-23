"""Curves of PySR and Operon over their own knob, from the stored fronts, 100 family sets: the member of the front with the smallest N / 2 log(mse) + a x size (size: PySR's complexity, Operon's length), a = nats per unit of size.   python rival_curves.py OUT.json ROWS.jsonl ..   GA, NP
One search each; only the pick changes, like our re-ranked curve."""
import os, sys, json; os.environ["OPENBLAS_NUM_THREADS"] = "1"; GA = os.environ["GA"]; sys.path[:0] = [GA + "/audit", GA]
import numpy as np, family as F, family_grade as G; from multiprocessing import Pool
A = (.5, 1., 1.5, 2., 3., 5., 8., 15.)
def one(r):
    D = F.draw(r["seed"]); N = len(D["y"]); f = r["front"]; m = np.array([q.get("loss", q.get("mse")) for q in f], float); z = np.array([q.get("complexity", q.get("length")) for q in f], float); I = [int(np.argmin(N / 2 * np.log(np.maximum(m, 1e-300)) + a * z)) for a in A]; g = {i: G.grade(f[i]["expr"], D) for i in set(I)}
    return [dict(seed=r["seed"], cell=D["meta"]["cell"], method=r["method"], a=a, size=z[i], **{k: g[i][k] for k in ("mse_in", "right", "mild_found", "false_sym")}) for a, i in zip(A, I)]
if __name__ == "__main__":
    R = [r for p in sys.argv[2:] for r in map(json.loads, open(p)) if r["method"] != "ours"]; assert all(r["status"] == "ok" for r in R)
    with Pool(int(os.environ.get("NP", 1))) as P: Q = [q for o in P.imap_unordered(one, R) for q in o]
    json.dump(Q, open(sys.argv[1], "w"), default=float)
    for m in ("operon", "operon_big", "pysr", "pysr_big"): print(m, " ".join(f"a={a:g}: {np.mean([q['mse_in'] for q in Q if q['method'] == m and q['a'] == a]):.3f}/{sum(q['right'] for q in Q if q['method'] == m and q['a'] == a)}" for a in A), len({q["seed"] for q in Q if q["method"] == m}))
