"""figures/complex_fits.png: complex_eml fits at 5% noise, seed 0 (formula with coefficients +- sd in each panel)."""
import textwrap, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import complex_eml as C, bench_complex as B

BLUE, ORANGE, GRAY, INK = "#257de0", "#f47230", "#9c9c9c", "#191919"
names = ["damped e^-0.3t cos(2t+0.5)", "sqrt(x^2+y^2)", "atan2(y,x)", "Gaussian e^-x^2/2",
         "relativistic 1/sqrt(1-v^2)", "projectile v^2 sin(2t)/g"]
fig, axs = plt.subplots(2, 3, figsize=(16, 10))
for ax, name in zip(axs.ravel(), names):
    X, y, Xg, fg = B.data(name, .05, 0); lib, post = C.posterior(X, y); m = post[0]
    ok, _ = C.refit_check(m, lib, Xg, fg); vn = {"projectile v^2 sin(2t)/g": ["v", "θ", "g"]}.get(name, ["x", "y"] if X.shape[1] == 2 else ["t" if "damped" in name else "x"])
    if X.shape[1] == 1:
        xs = np.linspace(*B.T[name][1][0], 400)[:, None]
        ax.scatter(X[:, 0], y, s=10, color=GRAY, label="data (5% noise)")
        ax.plot(xs[:, 0], B.T[name][0](xs), color=ORANGE, lw=2, ls="--", label="truth")
        ax.plot(xs[:, 0], m["predict"](xs), color=BLUE, lw=2, label="top formula")
        ax.set_xlabel(vn[0])
    else:
        ax.scatter(fg, m["predict"](Xg), s=6, color=BLUE, label="top formula at 2000 fresh points")
        lo, hi = fg.min(), fg.max(); ax.plot([lo, hi], [lo, hi], color=ORANGE, lw=2, ls="--", label="y = truth")
        ax.set_xlabel("truth"); ax.set_ylabel("prediction")
    f = C.describe(m, lib, vn)
    ax.set_title(f"{name}   [{'exact' if ok else 'not exact'}, mass {m['fmass']:.2f}]", fontsize=11, color=INK)
    ax.text(.02, .02, "\n".join(textwrap.wrap(f, 58)), transform=ax.transAxes, fontsize=7.5, family="monospace", color=INK,
            va="bottom", bbox=dict(fc="white", ec=GRAY, alpha=.9))
    ax.legend(fontsize=8, loc="upper right", frameon=False); ax.grid(alpha=.2)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.suptitle("Complex-weight EML units (depth 1-2): top posterior formula, coefficients ± 1 sd; ln(.) = e − eml(1, .)", fontsize=13)
fig.tight_layout(); fig.savefig("figures/complex_fits.png", dpi=130)
