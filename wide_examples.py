"""Example fits: noisy data, top-posterior wide-EML fit, recovered constants vs truth, gplearn formula and R^2.
Writes figures/wide_examples.png and prints a markdown table (copied into notes/wide.md)."""
import numpy as np, sympy as sp, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from gplearn.genetic import SymbolicRegressor
import bench_wide as BW, wide_eml as W

EX = [("x^2", "y = x^2"), ("x*y", "y = x1 x2"), ("gravity G m1 m2/r^2", "y = 6.674 m1 m2 / r^2"),
      ("KE m v^2/2", "y = m v^2 / 2"), ("Arrhenius 3 exp(-2/T)", "y = 3 exp(-2/T)"),
      ("I.10.7 m0/sqrt(1-v^2/c^2)", "y = m0 / sqrt(1 - v^2/c^2)  (not representable)")]
NOISE, SEED = "abs", 0
r2 = lambda y, f: 1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)
fig, axs = plt.subplots(2, 3, figsize=(15, 9.5)); rows = []
for ax, (name, truth) in zip(axs.ravel(), EX):
    X, y, Xg, fg = BW.data(name, NOISE, SEED); p = X.shape[1]
    lib = W.library(X, 3 if p == 1 else 2, min(3, p)); post, _ = W.posterior(X, y, lib); e = post[0]
    F = lib["Phi"][:, list(e["S"])]
    _, b, se = W.fit_free(F, y, e["link"], {})  # unsnapped coefficients +- 1 sd (Laplace / LS covariance)
    _, bf, sf = W.fit_free(F, y, e["link"], e["fixed"])  # free ones after snapping
    eta = (np.log(e["mu"]) if e["link"] == "log" else e["mu"]) - sum(float(e["fixed"].get(i, 0)) * F[:, i] for i in range(F.shape[1]))
    free = [i for i in range(F.shape[1]) if i not in e["fixed"]]
    a = np.mean(eta - (F[:, free] @ bf if free else 0))  # intercept (exact: mu is the model's own output)
    expr = W.to_sympy(e, lib, p)
    vals = {sp.Symbol("a"): a, **{sp.Symbol(f"c{i}"): v for i, v in zip(free, bf)}}
    fitted = sp.N(sp.simplify(expr.subs(vals)), 4)
    mu_g, _ = W.refit(e, lib, Xg, fg); rec = BW.close(mu_g, fg, W.refit(e, lib, Xg, fg)[1])
    coef = "; ".join(f"b{i}={b[i]:.4g}±{se[i]:.2g}"
                     + (f" -> {e['fixed'][i]}" if i in e["fixed"] else "") for i in range(len(b)))
    gp = SymbolicRegressor(function_set=("add", "sub", "mul", "div", "sqrt", "log"), random_state=SEED, n_jobs=1).fit(X, y)
    gpr2 = r2(y, gp.predict(X))
    order = np.argsort(X[:, 0])
    if p == 1:
        ax.scatter(X[:, 0], y, s=8, color="#9c9c9c", label="noisy data")
        ax.plot(X[order, 0], e["mu"][order], color="#257de0", lw=2, label="top EML fit")
        ax.plot(X[order, 0], gp.predict(X)[order], color="#f2a600", lw=1.5, ls="--", label="gplearn")
        ax.set_xlabel("x")
    else:
        ax.scatter(e["mu"], y, s=8, color="#257de0", label="top EML fit")
        ax.scatter(gp.predict(X), y, s=6, color="#f2a600", alpha=.5, label="gplearn")
        lo, hi = y.min(), y.max(); ax.plot([lo, hi], [lo, hi], color="#555", lw=1); ax.set_xlabel("prediction ŷ")
    ax.set_ylabel("y"); ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    txt = (f"truth: {truth}\nEML [{e['link']}] (mass {e['fmass']:.2f}, {'RECOVERED' if rec else 'not recovered'}):\n  {str(fitted)[:60]}\n"
           f"  {coef[:95]}\n  R²={r2(y, e['mu']):.4f}\ngplearn: {str(gp._program)[:55]}\n  R²={gpr2:.4f}")
    ax.set_title(name, fontsize=10); ax.text(0.98, 0.02, txt, transform=ax.transAxes, fontsize=6.5, ha="right", va="bottom",
                                             family="monospace", bbox=dict(fc="white", ec="#ccc", alpha=.9))
    rows.append(f"| {name} | {str(fitted)} | {coef} | {e['fmass']:.2f} | {'yes' if rec else 'no'} | {r2(y, e['mu']):.4f} | "
                f"`{gp._program}` | {gpr2:.4f} |")
fig.suptitle(f"Wide EML examples (300 points, noise N(0, 0.05²), seed {SEED}); mass = posterior mass of the top function", fontsize=11)
fig.tight_layout(); fig.savefig("figures/wide_examples.png", dpi=120)
print("| target | top EML fit (fitted constants) | coefficients ± sd before snapping -> snapped | mass | recovered | R² | gplearn | R² |")
print("|---|---|---|---|---|---|---|---|"); print("\n".join(rows))
