"""python loss.py ROWS.jsonl .. : for every answer of ours (method or arm 'ours'), is the truth above or below it in log posterior?  Needs GA = a checkout of grid-audit (family.py, family_grade.py).
truth: true terms, constants refitted from the true ones; seen: only the detectable terms; oracle: error of least squares on the true / on the detectable terms.  lp in nats, minus the answer's own."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import sys, json, re, numpy as np; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.environ["GA"] + "/audit", os.environ["GA"]]
import infer, model, family as F, family_grade as FG; from multiprocessing import Pool
def tree(t):  # family term -> tree, constants
    x = [("x", j) for j in t["inputs"]]; k = t["kind"]; return model.canon({"lin": lambda: x[0], "inter": lambda: ("mul", *x), "square": lambda: ("sq", x[0]), "cube": lambda: ("cube", x[0]), "ratio": lambda: ("div", *x), "log": lambda: ("ln", x[0]), "sin": lambda: ("sin", ("sc", x[0])), "cos": lambda: ("cos", ("sc", x[0]))}[k]()), (t["w"],) if t["w"] else ()
def score(m, D, T):  # log posterior and test error of the state with the family terms T
    it = sorted(map(tree, T), key=lambda z: repr(z[0])); e = tuple(a for a, _ in it)
    if len(e) + 1 + sum(len(b) for _, b in it) >= m.N: return -np.inf, 1.
    l, v, _ = m.fit(0, e, np.array([c for _, b in it for c in b], float)); mu = m.design(e, v[1 + len(e):], D["Xt"]) @ v[:1 + len(e)]; return l + m.lprior(0, e), min(1., np.mean((mu - D["ft"]) ** 2) / D["ft"].var())
def one(r):
    D = F.draw(r["seed"]); M = D["meta"]; m = infer.Model(D["X"], D["y"]); g = FG.grade(r["expr"], D); T = M["terms"]; own = r.get("lp", np.nan); a, b = score(m, D, T), score(m, D, [t for t in T if t["seen"]])
    return dict(seed=r["seed"], cell=M["cell"], p=M["p"], N=M["N"], k=M["k"], m=M["m"], noise=M["noise"], secs=r["secs"], n=g["n_inputs"], right=g["right"], found=g["found"], det=g["detectable"], false=g["false"], mse=g["mse_in"], o_true=a[1], o_seen=b[1], lp=own, d_true=a[0] - own, d_seen=b[0] - own)
if __name__ == "__main__":
    R = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
    with Pool(int(os.environ.get("NP", 4))) as P: Q = P.map(one, [r for r in R if r.get("arm", r.get("method")) == "ours"], chunksize=1)
    [print(json.dumps(q)) for q in sorted(Q, key=lambda q: q["seed"])]
