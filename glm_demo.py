"""GLM families for the EML network: simulate, fit (SVI + exact IRLS score), compare with statsmodels GLM baselines.

For each experiment: recovered structure, coefficients +- sd (inverse Fisher), calibration of those sds over
200 parametric-bootstrap refits, and held-out log-lik vs an oracle GLM (true features) and a linear-feature GLM.
"""
import json, numpy as np, sympy as sp, statsmodels.api as sm, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from svi_infer import posterior, glm_fit, loglik, FAM

np.seterr(all="ignore")
rng = np.random.default_rng(0)
U = lambda N, p, lo=0.5, hi=3.0: rng.uniform(lo, hi, (N, p))
lnx = lambda j: lambda X: np.log(X[:, j])
EXPS = [  # name, family, truth text, N, p, x range, true eta, oracle features, true theta, dispersion, D, K
    ("Poisson power", "poisson", "λ = 2 x^1.5", 500, 1, (0.5, 3), lambda X: np.log(2) + 1.5 * np.log(X[:, 0]),
     [lnx(0)], [np.log(2), 1.5], 1.0, 3, 2),
    ("Poisson exp-decay", "poisson", "λ = exp(0.5 + 1.5 e^-x)", 1000, 1, (0, 4), lambda X: 0.5 + 1.5 * np.exp(-X[:, 0]),
     [lambda X: np.exp(-X[:, 0])], [0.5, 1.5], 1.0, 3, 2),
    ("Poisson gravity", "poisson", "λ = 2 x1 x2 / x3", 800, 3, (0.5, 3),
     lambda X: np.log(2 * X[:, 0] * X[:, 1] / X[:, 2]), [lnx(0), lnx(1), lnx(2)], [np.log(2), 1, 1, -1], 1.0, 2, 3),
    ("Bernoulli logistic", "bernoulli", "logit p = -2 + 2 ln x1 + x2", 1000, 2, (0.5, 3),
     lambda X: -2 + 2 * np.log(X[:, 0]) + X[:, 1], [lnx(0), lambda X: X[:, 1]], [-2, 2, 1], 1.0, 3, 2),
    ("Negative binomial", "negbin", "μ = 3 x^-1.2, θ = 2", 800, 1, (0.3, 3), lambda X: np.log(3) - 1.2 * np.log(X[:, 0]),
     [lnx(0)], [np.log(3), -1.2], 2.0, 3, 2),
    ("Gamma", "gamma", "μ = 10 exp(-2/x), shape 5", 500, 1, (0.5, 3), lambda X: np.log(10) - 2 / X[:, 0],
     [lambda X: 1 / X[:, 0]], [np.log(10), -2], 5.0, 3, 2),
    ("Misspecified: Poisson data, gaussian fit", "gaussian", "λ = 2 x^1.5 (true: Poisson)", 500, 1, (0.5, 3),
     lambda X: np.log(2) + 1.5 * np.log(X[:, 0]), [lnx(0)], [np.log(2), 1.5], 1.0, 3, 2),
]
SIM = {"poisson": lambda mu, d: rng.poisson(mu).astype(float), "bernoulli": lambda mu, d: (rng.uniform(size=len(mu)) < mu) * 1.0,
       "negbin": lambda mu, d: rng.negative_binomial(d, d / (d + mu)).astype(float), "gamma": lambda mu, d: rng.gamma(d, mu / d)}
SMFAM = {"poisson": sm.families.Poisson(), "bernoulli": sm.families.Binomial(), "gamma": sm.families.Gamma(sm.families.links.Log()),
         "gaussian": sm.families.Gaussian()}
true_fam = lambda fam: "poisson" if fam == "gaussian" else fam        # the misspecified run simulates Poisson


def sm_fit(fam, y, F):
    """statsmodels baseline -> (params, bse, dispersion in infer.py's convention)."""
    if fam == "negbin":
        r = sm.NegativeBinomial(y, F).fit(disp=0, maxiter=500)
        assert r.mle_retvals["converged"]
        return r.params[:-1], r.bse[:-1], 1 / r.params[-1]
    r = sm.GLM(y, F, family=SMFAM[fam]).fit()
    return r.params, r.bse, {"gamma": 1 / r.scale, "gaussian": r.scale}.get(fam, 1.0)


def design(top, X):
    syms = sp.symbols(f"x1:{X.shape[1] + 1}", positive=True)
    cols = [np.broadcast_to(sp.lambdify(syms, t.subs(sp.E, np.e), "numpy")(*X.T), len(X)) for t in top["terms"]]
    return np.column_stack([np.ones(len(X))] + cols).astype(float)


rows, figdata = [], []
for name, fam, truth, N, p, (lo, hi), eta_f, feats, theta, disp, D, K in EXPS:
    tf = true_fam(fam)
    X, Xt = U(N, p, lo, hi), U(N, p, lo, hi)
    y, yt = (SIM[tf](FAM[tf][0](eta_f(Z)), disp) for Z in (X, Xt))
    post = posterior(X, y, D=D, K=K, family=fam, restarts=32, alpha=0.3)
    top = post[0]
    A, At = design(top, X), design(top, Xt)
    assert np.allclose(A @ top["coef"], top["fit"], rtol=1e-6, atol=1e-6), "sympy terms disagree with the net"
    F, Ft = (np.column_stack([np.ones(len(Z))] + [f(Z) for f in feats]) for Z in (X, Xt))
    # structure check: same column span as the oracle features -> theta = M coef is a reparametrisation
    M = np.linalg.lstsq(F, A, rcond=None)[0]
    exact = A.shape[1] == F.shape[1] and np.abs(F @ M - A).max() < 1e-6 * (1 + np.abs(A).max())
    th, th_sd = (M @ top["coef"], np.sqrt(np.diag(M @ top["cov"] @ M.T))) if exact else (None, None)
    # sd calibration: refit the recovered structure on 200 datasets simulated from the truth
    boot = np.array([glm_fit(A, SIM[tf](FAM[tf][0](eta_f(X)), disp), fam)[0] for _ in range(200)])
    sd_ratio = (top["se"][1:] / boot[:, 1:].std(0)).round(2).tolist()
    # baselines (in the misspecified run they are fitted with the true family: what the analyst should have done)
    o_par, o_se, o_d = sm_fit(tf, y, F)
    oracle_in_ours = glm_fit(F, y, fam)        # the true structure, scored by our own IRLS (same family as ours)
    Lin, Lint = np.column_stack([np.ones(N), X]), np.column_stack([np.ones(N), Xt])
    l_par, _, l_d = sm_fit(tf, y, Lin)
    ours_eta_t = At @ top["coef"]
    if fam == "gaussian":     # score the gaussian fit's mean as a Poisson rate on held-out data
        ours_ll = loglik("poisson", yt, np.log(np.clip(ours_eta_t, 1e-3, None)), 1.0) / N
    else:
        ours_ll = loglik(fam, yt, ours_eta_t, top["disp"]) / N
    hl = dict(ours=ours_ll, oracle=loglik(tf, yt, Ft @ o_par, o_d) / N, linear=loglik(tf, yt, Lint @ l_par, l_d) / N,
              truth=loglik(tf, yt, eta_f(Xt), disp) / N)
    terms = " + ".join(f"{c:.3g}·[{t}]" for c, t in zip(top["coef"][1:], top["terms"]))
    rows.append(dict(name=name, family=fam, truth=truth, recovered=f"{top['coef'][0]:.3g} + {terms}", P=round(top["w"], 3),
                     structure_exact=bool(exact), theta_true=np.round(theta, 4).tolist(),
                     theta=None if th is None else th.round(4).tolist(), theta_sd=None if th is None else th_sd.round(4).tolist(),
                     oracle=np.round(o_par, 4).tolist(), oracle_sd=np.round(o_se, 4).tolist(), linear=np.round(l_par, 4).tolist(),
                     disp=round(float(top["disp"]), 3), train_ll=dict(ours=round(top["ll"], 2), true_structure=round(oracle_in_ours[4], 2)), sd_over_bootstrap_sd=sd_ratio,
                     heldout_ll={k: round(float(v), 4) for k, v in hl.items()}))
    print(json.dumps(rows[-1]), flush=True)
    figdata.append((name, fam, tf, truth, X, y, eta_f(X), top["fit"], Lin @ l_par, th, th_sd, exact, feats, top))

with open("results/glm.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in rows)

# ---- figure: one panel per experiment + held-out log-lik summary
C = dict(truth="#257de0", ours="#f47230", linear="#00b894", oracle="#6a4ce2")
FEAT = {"Poisson power": ["ln x"], "Poisson exp-decay": ["e^-x"], "Poisson gravity": ["ln x1", "ln x2", "ln x3"],
        "Bernoulli logistic": ["ln x1", "x2"], "Negative binomial": ["ln x"], "Gamma": ["1/x"],
        "Misspecified: Poisson data, gaussian fit": ["ln x"]}
fig, axs = plt.subplots(2, 4, figsize=(19, 9))
for (name, fam, tf, truth, X, y, eta, fit, lin, th, sd, exact, feats, top), ax in zip(figdata, axs.flat):
    mean = lambda e, f=tf: FAM[f][0](e)
    mu_t, mu_o, mu_l = mean(eta), fit if fam == "gaussian" else mean(fit), mean(lin)
    if X.shape[1] == 1:
        x, o = X[:, 0], np.argsort(X[:, 0])
        jit = 0.15 * rng.standard_normal(len(y)) if tf != "gamma" else 0
        ax.scatter(x, y + jit, s=6, color="#9aa5b1", alpha=0.5, label="data (jittered)")
        xs = np.quantile(x, np.linspace(0, 1, 16))
        b = np.digitize(x, xs[1:-1])
        ax.scatter([x[b == i].mean() for i in range(15)], [y[b == i].mean() for i in range(15)], s=30, color="k",
                   marker="s", label="binned mean", zorder=3)
        for v, k, ls in ((mu_t, "truth", "-"), (mu_o, "ours", "--"), (mu_l, "linear", ":")):
            ax.plot(x[o], v[o], color=C[k], lw=3 if k == "truth" else 2, ls=ls, alpha=0.6 if k == "truth" else 1,
                    label={"truth": "true mean", "ours": "EML fit", "linear": "linear-feature GLM"}[k])
        ax.set_xlabel("x")
    else:     # calibration: 15 bins of the true mean
        q = np.digitize(mu_t, np.quantile(mu_t, np.linspace(0, 1, 16))[1:-1])
        bm = lambda v: np.array([v[q == i].mean() for i in range(15)])
        ax.scatter(bm(mu_t), bm(y), s=30, color="k", marker="s", label="binned observed")
        ax.plot(bm(mu_t), bm(mu_t), color=C["truth"], lw=3, alpha=0.6, label="true mean")
        ax.plot(bm(mu_t), bm(mu_o), color=C["ours"], lw=2, ls="--", marker="o", ms=8, label="EML fit")
        ax.plot(bm(mu_t), bm(mu_l), color=C["linear"], lw=2, ls=":", marker="^", ms=8, label="linear-feature GLM")
        ax.set_xlabel("true mean (binned)")
    ax.set_ylabel({"bernoulli": "P(y=1)"}.get(tf, "y"))
    ax.set_title(f"{name}\ntruth: {truth}", fontsize=10)
    lhs = {"bernoulli": "logit p", "gaussian": "E y"}.get(fam, "ln μ")
    if exact:
        txt = f"{lhs} = {th[0]:.3f}±{sd[0]:.3f}" + "".join(f"\n   {'+' if c >= 0 else '−'} ({abs(c):.3f}±{s:.3f}) {n}"
                                                       for c, s, n in zip(th[1:], sd[1:], FEAT[name]))
    else:
        txt = f"{lhs} = {top['coef'][0]:.3g}" + "".join(f"\n   + ({c:.3g}±{s:.2g})·[{t}]" for c, s, t in
                                                       zip(top["coef"][1:], top["se"][1:], top["terms"]))
        txt += "\n(structure ≠ truth)"
    ax.text(0.03, 0.97, txt, transform=ax.transAxes, va="top", fontsize=8, family="monospace", bbox=dict(fc="white", ec="#ccc"))
    if fam == "gaussian":
        ax.set_ylim(-1, np.quantile(y, 0.995) + 1)
axs.flat[0].legend(loc="lower right", fontsize=7)
axs.flat[3].legend(loc="lower right", fontsize=7)
ax = axs.flat[7]
names = [r["name"].split(":")[0] for r in rows]
for j, k in enumerate(("ours", "oracle", "linear")):
    gap = [r["heldout_ll"]["truth"] - r["heldout_ll"][k] for r in rows]
    ax.barh(np.arange(len(rows)) + (j - 1) * 0.27, gap, height=0.25, color=C[k],
            label={"ours": "EML fit", "oracle": "oracle GLM (true features)", "linear": "linear-feature GLM"}[k])
ax.set_yticks(range(len(rows)), names, fontsize=8)
ax.invert_yaxis()
ax.axvline(0, color="#444", lw=1)
ax.set_xscale("symlog", linthresh=0.01)
ax.set_xlabel("held-out log-lik per obs: truth − model  (lower is better)")
ax.legend(fontsize=7, loc="lower right")
ax.set_title("held-out fit vs the true model", fontsize=10)
fig.tight_layout()
fig.savefig("figures/glm_fits.png", dpi=120)
