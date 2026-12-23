"""Development block with TRULY lognormal noise: y = f(x) exp(s e), e ~ N(0, 1), f > 0; s from .05, .1, .2, .4. Conditions: notes/family_plan.md on grid-audit, last section. Seeds 843,000-843,199; half A draws from the family's generator with the inner seeds 844,000-844,499 (reserved for this). Same interface as family.py (draw, value), so FAMILY=family_logn family_grade.py grades it. env FAMILY_DIR = the auditor's family.py.
Even seeds, half A: the family's own law (inputs, terms, effects as family.draw), its constant replaced so that the smallest f over training, test and extrapolation inputs is u sd(f), u log-uniform on .1 to 2.
Odd seeds, half B: f = C prod x_j^a_j (power law; a_j uniform on .5 to 2, either sign), C prod x_j^(+-1) (product) or C exp(sum b_j x_j) (sd of b_j x_j log-uniform on .1 to 1); 1 to 4 inputs that matter. One term, `value` = the whole product without C.
f is the MEDIAN of y, f exp(s^2 / 2) its mean: meta["mean"]. Detectable: half A least squares weighted by 1 / f; half B on the log scale, every input of the product above the limit.   usage: python family_logn.py test | stats"""
import os, sys, numpy as np; sys.path.append(os.environ["FAMILY_DIR"]); import family as A
from family import inputs, KINDS; BLOCK, SALT = range(843_000, 843_200), 20261225; NS = (.05, .1, .2, .4)
def value(t, X):
    if t["kind"] == "exp": return np.exp(X[:, t["inputs"]] @ np.array(t["w"]))
    return np.prod(X[:, t["inputs"]] ** np.array(t["w"]), 1) if t["kind"] == "power" else A.value(t, X)
def draw(seed):
    assert seed in BLOCK or 843_900 <= seed < 844_000, "843,900-843,999: rehearsal, never counted"; r = np.random.default_rng([seed, SALT]); i = seed // 2; s = float(NS[i // 2 % 4])
    if seed % 2 == 0:
        q = 844_000 + (seed - 843_000) // 2; dev, A.DEV = A.DEV, range(q, q + 1); D = A.draw(q); A.DEV = dev  # i runs through the family's 20 cells; its parity is the type, so s changes with i // 2
        M = D["meta"]; T = M["terms"]; g = lambda Z: sum(t["b"] * value(t, Z) for t in T); sd = float(g(D["Xt"]).std()); low = min(g(D[k]).min() for k in ("X", "Xt", "Xe")); c = float(f"{np.exp(r.uniform(np.log(.1), np.log(2))) * sd - low:.6g}")
        f = {k: c + g(D[k]) for k in ("X", "Xt", "Xe")}; W = np.column_stack([np.ones(len(D["X"]))] + [value(t, D["X"]) for t in T]) / f["X"][:, None]; se = s * np.sqrt(np.diag(np.linalg.inv(W.T @ W)))[1:]; X, Xt, Xe, p, N, cell = D["X"], D["Xt"], D["Xe"], M["p"], M["N"], "A" + M["cell"]
        for t, e in zip(T, se): q = p * (p - 1) / 2 if len(t["inputs"]) == 2 else p; t["t"] = round(abs(t["b"]) / float(e), 2); t["seen"] = bool(t["t"] > np.sqrt(2 * np.log(q)) + 2)
    else:
        loguni = lambda a, b: int(round(np.exp(r.uniform(np.log(a), np.log(b))))); p, N, k = loguni(5, 1000), loguni(50, 500), int(r.integers(1, 5)); cell = ("power", "product", "exp")[int(r.integers(3))]; rho = float(r.choice([0, 0, .5, .8])); X, Xt, Xe = (inputs(r, n, p, rho, cell != "exp", w) for n, w in ((N, False), (2000, False), (2000, True))); J = [int(j) for j in r.choice(p, k, replace=False)]
        w = [float(f"{v:.3g}") for v in (r.uniform(.5, 2, k) * r.choice([-1, 1], k) if cell == "power" else r.choice([-1., 1.], k) if cell == "product" else np.exp(r.uniform(np.log(.1), 0, k)) * r.choice([-1, 1], k) / Xt[:, J].std(0))]; t = dict(kind="exp" if cell == "exp" else "power", inputs=J, w=w, b=float(f"{np.exp(r.uniform(-1, 1)):.4g}")); T, c = [t], 0.
        f = {k: t["b"] * value(t, Z) for k, Z in dict(X=X, Xt=Xt, Xe=Xe).items()}; L = X[:, J] if cell == "exp" else np.log(X[:, J]); W = np.c_[np.ones(N), L]; se = s * np.sqrt(np.diag(np.linalg.inv(W.T @ W)))[1:]; t["t"] = round(float((np.abs(w) / se).min()), 2); t["seen"] = bool(t["t"] > np.sqrt(2 * np.log(p)) + 2); t["effect"] = round(float(np.log(f["Xt"]).std()), 3); cell = "B" + cell
    y = f["X"] * np.exp(s * r.standard_normal(N)); D = dict(X=X, y=y, Xt=Xt, ft=f["Xt"], Xe=Xe, fe=f["Xe"], truth=truth(T, c), meta=dict(seed=seed, cell=cell, half=cell[0], p=p, N=N, s=s, mean=float(np.exp(s * s / 2)), c=c, terms=T)); assert all(np.isfinite(D[q]).all() for q in ("X", "y", "Xt", "ft", "Xe", "fe")) and min(y.min(), *(v.min() for v in f.values())) > 0; return D
def text(t, w=None):
    x = [f"x{j + 1}" for j in t["inputs"]]; w = t["w"] if w is None else w
    if t["kind"] == "exp": return "exp(" + " + ".join(f"({b!r})*{v}" for b, v in zip(w, x)) + ")"
    return "*".join(f"{v}**({b!r})" for b, v in zip(w, x)) if t["kind"] == "power" else f"{x[0]}/{x[1]}" if t["kind"] == "ratio" else A.TXT[t["kind"]].format(*[j + 1 for j in t["inputs"]], w=t["w"])
def truth(T, c): return " + ".join([repr(c)] * (c != 0) + [f"{t['b']!r}*{text(t)}" for t in T])
def test():  # rehearsal seeds: the grader on true and wrong equations
    os.environ["FAMILY"] = "family_logn"; import family_grade as G, collections; C = collections.Counter()
    for seed in range(843_900, 843_960):
        D = draw(seed); T = D["meta"]["terms"]; h = D["meta"]["cell"]; ok = all(t["seen"] for t in T); g = G.grade(D["truth"], D); C[h, "true equation right"] += g["right"] and g["mse_in"] < 1e-12; C[h, "n"] += 1; a = draw(seed); assert np.array_equal(a["y"], D["y"])
        if h[0] == "B" and T[0]["seen"]:
            t = T[0]; w = t["w"]; b = [w[0] + .2, *w[1:]] if t["kind"] == "power" else [w[0] * 1.5, *w[1:]]; C[h, "seen"] += 1; C[h, "one exponent + .2 (exp: x 1.5): wrong"] += not G.grade(f"{t['b']!r}*{text(t, b)}", D)["right"]; n = text(dict(t, inputs=t["inputs"][1:], w=w[1:])) if len(w) > 1 else "1"; C[h, "one factor missing: wrong"] += not G.grade(f"{t['b']!r}*{n}", D)["right"]
            C[h, "as printed by an exp output: right"] += G.grade("exp(" + repr(float(np.log(t["b"]))) + " + " + " + ".join(f"({b!r})*" + (f"x{j + 1}" if t["kind"] == "exp" else f"log(x{j + 1})") for b, j in zip(w, t["inputs"])) + ")", D)["right"]
    for h in sorted({k[0] for k in C}): print(h, {k[1]: v for k, v in C.items() if k[0] == h})
def stats():  # counted block: meta only
    import collections; M = [draw(s)["meta"] for s in BLOCK]; print(collections.Counter((m["cell"], m["s"]) for m in M)); print("detectable terms", sum(t["seen"] for m in M for t in m["terms"]), "of", sum(len(m["terms"]) for m in M), "| median N, p", np.median([m["N"] for m in M]), np.median([m["p"] for m in M]))
if __name__ == "__main__": globals()[sys.argv[1]]()
