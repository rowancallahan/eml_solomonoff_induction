"""Run svi_model.py/svi_infer.py on classic targets; print recovered formulas; plot data vs fit."""
import json, time, numpy as np, sympy as sp, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from svi_infer import posterior

rng = np.random.default_rng(0)
U = lambda p, lo=0.5, hi=3.0: rng.uniform(lo, hi, (200, p))
TARGETS = [  # name, X, true f, family, D, K
    ("3 x^2", U(1), lambda X: 3 * X[:, 0] ** 2, "lognormal", 3, 3),
    ("5 exp(-0.7 t)", U(1, 0, 4), lambda X: 5 * np.exp(-0.7 * X[:, 0]), "lognormal", 3, 3),
    ("2.5 + 1.5 exp(x)", U(1), lambda X: 2.5 + 1.5 * np.exp(X[:, 0]), "studentT", 3, 3),
    ("100 exp(-3/T)  Arrhenius", U(1), lambda X: 100 * np.exp(-3 / X[:, 0]), "lognormal", 3, 3),
    ("2 x y", U(2), lambda X: 2 * X[:, 0] * X[:, 1], "lognormal", 3, 3),
    ("m v^2 / 2", U(2), lambda X: 0.5 * X[:, 0] * X[:, 1] ** 2, "lognormal", 3, 3),
    ("6.674 m1 m2 / r^2  gravity", U(3), lambda X: 6.674 * X[:, 0] * X[:, 1] / X[:, 2] ** 2, "lognormal", 3, 4),
    ("sin(x)  (not an EML term)", U(1), lambda X: np.sin(X[:, 0]) + 2, "studentT", 3, 3),
]


def formula(r, family):
    """Fitted formula with e folded into numeric constants, so coefficients read off directly."""
    lin = sp.expand(sum((sp.Float(c) * t for c, t in zip(r["coef"][1:], r["terms"])), sp.Float(r["coef"][0])).subs(sp.E, np.e))
    e = sp.powsimp(sp.expand(sp.exp(lin))) if family == "lognormal" else lin
    return e.xreplace({n: sp.Float(n, 4) for n in e.atoms(sp.Float)})


fig, axs = plt.subplots(2, 4, figsize=(16, 7.5))
rows = []
for (name, X, f, family, D, K), ax in zip(TARGETS, axs.flat):
    y0 = f(X)
    y = y0 * np.exp(0.01 * rng.standard_normal(len(y0))) if family == "lognormal" else y0 + 0.05 * rng.standard_normal(len(y0))
    t = time.time()
    post = posterior(X, y, D=D, K=K, family=family, restarts=32, alpha=0.3)
    top = post[0]
    yhat = np.exp(top["fit"]) if family == "lognormal" else top["fit"]
    relerr = np.sqrt(np.mean((yhat - y0) ** 2) / np.mean(y0 ** 2))
    fs = str(formula(top, family))
    rows.append(dict(target=name, formula=fs, w=round(top["w"], 3), relerr=float(relerr), secs=round(time.time() - t, 1),
                     coef=top["coef"].round(4).tolist(), se=top["se"].round(4).tolist(), terms=[str(e) for e in top["terms"]]))
    print(json.dumps(rows[-1]), flush=True)
    if X.shape[1] == 1:
        o = np.argsort(X[:, 0])
        ax.scatter(X[:, 0], y, s=8, color="#9aa5b1", label="data")
        ax.plot(X[o, 0], y0[o], color="#257de0", lw=3, alpha=0.5, label="truth")
        ax.plot(X[o, 0], yhat[o], color="#f47230", lw=1.5, ls="--", label="EML fit")
        ax.set_xlabel("x")
    else:
        ax.scatter(y0, yhat, s=8, color="#f47230")
        ax.plot([y0.min(), y0.max()], [y0.min(), y0.max()], color="#257de0", lw=1)
        ax.set_xscale("log"), ax.set_yscale("log"), ax.set_xlabel("true y"), ax.set_ylabel("fitted y")
    ax.set_title(f"truth: {name}", fontsize=10)
    ax.text(0.03, 0.97, f"fit: {fs}\nP={top['w']:.2f}  rel.err={relerr:.1e}", transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(fc="white", ec="#ccc"))
axs.flat[0].legend(loc="lower right", fontsize=8)
fig.tight_layout()
fig.savefig("figures/demo_fits.png", dpi=130)
json.dump(rows, open("results/demo.json", "w"), indent=1)
