"""Summary figure (<= 4 panels) + extended figures from results/*.jsonl."""
import json, glob, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import jax.numpy as jnp
import bench, eml_svi as E

C = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]  # validated categorical slots 1,2,3,7
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "text.color": "#191919"})
load = lambda p: [json.loads(l) for f in sorted(glob.glob(p)) for l in open(f)]
ORIG = [k for k in bench.TARGETS if not k.startswith("T")]


def rate(rows, D, key="recovered", flt=lambda r: True):
    rs = [r for r in rows if r["D"] == D and r["target"] in ORIG and flt(r)]
    return sum(bool(r[key]) for r in rs) / len(rs), len(rs)


def function_posterior(post, D, pts=(0.577215, 0.915966, 1.282427, 1.618034, 1.902160)):
    """Solomonoff-style sum over programs. The model's output is a + b f, so a 'function' is an affine
    class: merge trees whose values, centered and scaled (sign-fixed), agree at transcendental-ish points."""
    out = {}
    for k, w in post:
        v = np.asarray(E.key_tree(k, D, np.asarray(pts)))
        ok = np.all(np.isfinite(v)) and np.abs(v.imag).max() < 1e-9 and np.std(v.real) > 1e-12
        z = (v.real - v.real.mean()) / np.std(v.real) if ok else None
        fp = tuple(np.round(z * np.sign(z[0]), 7)) if ok else ("raw", k)
        rep, m = out.get(fp, (k, 0.0))
        out[fp] = (rep, m + w)
    return sorted(out.values(), key=lambda t: -t[1])


def panel_recovery(ax):
    meth = [("exact enumeration", load("results/baselines_enum.jsonl"), "map_recovered", lambda r: True),
            ("SVI + pooled exact scoring", load("results/svi_bench_D*.jsonl"), "recovered", lambda r: True),
            ("prior/guide sampling (no SVI)", load("results/control_random_D*.jsonl"), "recovered", lambda r: True),
            ("paper's Adam + snap (v16 port)", load("results/baselines_paper.jsonl"), "recovered",
             lambda r: not r["strict"] and not r["vp"])]
    for i, (name, rows, key, flt) in enumerate(meth):
        v = [rate(rows, D, key, flt)[0] for D in (2, 3, 4)]
        ax.bar(np.arange(3) + (i - 1.5) * 0.2, v, 0.18, color=C[i], label=name)
    ax.set_xticks(range(3), ["D=2", "D=3", "D=4"]); ax.set_ylim(0, 1.05); ax.set_ylabel("exact recovery rate")
    ax.set_title("A. Exact recovery (targets with exact tree at depth <= D, 3 seeds)", loc="left")
    ax.legend(frameon=False, fontsize=7, loc="lower left")


def panel_space(ax):
    D = np.arange(1, 7); n = [4, 36, 1444, 2090916, 4.4e12, 1.9e25]
    ax.semilogy(D, n, "o-", color=C[0], lw=2, ms=6)
    ax.axhspan(1, 3e6, color="#00b894", alpha=0.12)
    ax.text(1.1, 1e5, "exact enumeration\nfeasible (<30 s)", fontsize=7, color="#666666")
    ax.text(4.6, 1e8, "approximate\ninference needed", fontsize=7, color="#666666")
    ax.set_xlabel("max depth D"); ax.set_ylabel("distinct canonical EML trees")
    ax.set_title("B. Program space grows doubly exponentially", loc="left")


def panel_example(ax, name="exp(-x)", D=4, seed=0):
    f = bench.TARGETS[name][0]
    rng = np.random.default_rng(seed); x = rng.uniform(bench.LO, bench.HI, bench.N); fx = f(x)
    y = 1 + 2 * (fx - fx.mean()) / fx.std() + rng.normal(0, bench.NOISE, bench.N)
    params, _ = E.fit(jnp.asarray(x), jnp.asarray(y), D, seed=seed)
    funcs = function_posterior(E.posterior(params, x, y, D), D)
    g = np.linspace(bench.LO, bench.HI, 300)
    ax.scatter(x, y, s=6, color="#9c9c9c", label="data")
    for i, (k, w) in enumerate(funcs[:3]):
        fh = np.asarray(E.key_tree(k, D, g)).real; fxh = np.asarray(E.key_tree(k, D, x)).real
        A = np.stack([np.ones_like(fxh), fxh], 1); ab = np.linalg.lstsq(A, y, rcond=None)[0]
        ax.plot(g, ab[0] + ab[1] * fh, color=C[i], lw=2, ls=["-", "--", ":"][i],
                label=f"p={w:.2f}: {E.to_sympy(k, D)}")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"C. Posterior over functions, target {name}, D={D}", loc="left")
    return funcs


def panel_d5(ax):
    """Hard set (T4a-c, T5a/b) at D=5: log-posterior gap between the true tree and the best tree found."""
    hard = ("T4a", "T4b", "T4c", "T5a", "T5b")
    names = {"prior": "prior sampling", "svi": "relaxed SVI (AutoNormal)", "cem": "adaptive IS (fwd KL)",
             "reinforce": "REINFORCE (rev KL)"}
    for i, m in enumerate(names):
        rs = [r for r in load(f"results/d5_{m}_D5.jsonl") if r["target"].startswith(hard)]
        grp = lambda r, c: r["kw"].get("restarts", c["budget"])  # SVI: group by #restarts, x = median budget
        G = sorted({grp(r, c) for r in rs for c in r["curve"]})
        sel = lambda g: [(c["budget"], max(r["true_score"] - c["best_score"], 0)) for r in rs for c in r["curve"] if grp(r, c) == g]
        B = [np.median([b for b, _ in sel(g)]) for g in G]
        gap = [np.median([v for _, v in sel(g)]) for g in G]
        ax.semilogx(B, gap, "o-", color=C[i], lw=2, ms=6, label=names[m])
    ax.axhline(0, color="#666666", lw=1)
    ax.set_xlabel("distinct trees scored"); ax.set_ylabel("median log-posterior gap to truth (nats)")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("D. Hard targets at D=5 (4e12 trees): learned q vs sampling", loc="left")


if __name__ == "__main__":
    os.makedirs("figures", exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(11, 8))
    panel_recovery(ax[0, 0]); panel_space(ax[0, 1]); panel_example(ax[1, 0]); panel_d5(ax[1, 1])
    fig.tight_layout(); fig.savefig("figures/summary.png", dpi=160)
