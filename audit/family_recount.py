"""Independent recount of a sealed block: own error code (numpy eval, no sympy), own paired bootstrap.  MAE=1: absolute error, relative to the truth's mean distance from its median, instead of the squared one.  usage: FAMILY=.. FROZEN=.. family_recount.py SYM_ARMS.jsonl LIN_ROWS.jsonl .."""
import sys, os, re, json, importlib, numpy as np
from scipy.special import gamma, erf
F = importlib.import_module(os.environ.get("FAMILY", "family")); G = dict(sin=np.sin, cos=np.cos, tan=np.tan, exp=np.exp, log=np.log, sqrt=np.sqrt, abs=np.abs, Abs=np.abs, square=np.square, sign=np.sign, gamma=gamma, erf=erf, sinh=np.sinh, cosh=np.cosh, tanh=np.tanh, asin=np.arcsin, acos=np.arccos, atan=np.arctan, pi=np.pi, E=np.e, __builtins__={})
def loss(v, f): return min(1., float(np.mean(np.abs(v - f)) / np.mean(np.abs(f - np.median(f)))) if os.environ.get("MAE") else float(np.mean((v - f) ** 2) / f.var()))
def err(e, X, f):
    e = re.sub(r"\bX(\d+)", r"x\1", e.replace("^", "**")); J = {int(q) for q in re.findall(r"\bx(\d+)", e)}
    with np.errstate(all="ignore"): v = np.broadcast_to(np.asarray(eval(e, G | {f"x{j}": X[:, j - 1] for j in J}), dtype=complex), f.shape)
    return loss(v.real, f) if np.isfinite(v).all() and not np.abs(v.imag).any() else 1.
def own(r, d, X, f):
    with np.load(os.path.join(d, r["own"]["file"])) as z: c, w, k, i, j, om = (z[f"{r['seed']}|{r['arm']}|{q}"] for q in ("c", "coef", "kind", "i", "j", "w"))
    v = np.full(len(X), float(c)); H = (lambda a, b, o: a, lambda a, b, o: a * a, lambda a, b, o: a ** 3, lambda a, b, o: np.log(a), lambda a, b, o: 1 / a, lambda a, b, o: np.sin(o * a), lambda a, b, o: np.cos(o * a), lambda a, b, o: a * b, lambda a, b, o: a / b)
    for q in np.flatnonzero(w): v += w[q] * H[k[q]](X[:, i[q]], X[:, j[q]], float(om[q]))
    return loss(v, f)
A = {}; D = {}
for p in sys.argv[1:]:
    for r in map(json.loads, open(p)):
        s = r["seed"]; D[s] = D.get(s) or (lambda q: (q["Xt"], q["ft"]))(F.draw(s)); bad = r["status"] != "ok" or r["secs"] > 125
        A.setdefault(r["arm"], {})[s] = 1. if bad else own(r, os.path.dirname(p), *D[s]) if (r.get("own") or {}).get("file") else err(r["expr"], *D[s])
g = np.random.default_rng(7); u = A["ours"]
for a, v in sorted(A.items(), key=lambda q: np.mean(list(q[1].values()))):
    K = sorted(u); d = np.array([v[k] - u[k] for k in K]); W = g.dirichlet(np.ones(len(K)), 20000) @ d; print(f"{a:20s} {len(v)} {np.mean([v[k] for k in K]):.4f}  ours better by {d.mean():+.4f} [{np.percentile(W, 2.5):+.4f}, {np.percentile(W, 97.5):+.4f}]")
