"""Our learned ODE/PDE vs naive (last value, linear trend), forecast horizons 1x/2x/5x the context length.
(Time-series foundation models, Chronos / Timestral-style: deferred, see notes/fm_chronos.md.)
usage: python fm_chronos.py run >> results/fm_chronos.jsonl ; python fm_chronos.py table|plot
Context = first n points (span T), refit on that window only; horizon h*n steps past it (h in 1, 2, 5).
ODE systems: baselines_fm.SYSTEMS (our fit = pde_ode.fit_eml on SG derivatives, as in baselines_fm.run_ts).
PDE point series: heat / Fisher-KPP, u(x0, t); ours = fit u_t = f(u,u_x,u_xx), integrate spectrally, read x0."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, json, itertools, warnings, numpy as np, sympy as sp
warnings.filterwarnings("ignore")
HS, NOISE, SEEDS = (1, 2, 5), (.01, .05, .2), range(3)

def naive(C, H, tail=50):  # last value; linear trend = least-squares line through the last `tail` points
    last = np.tile(C[-1], (H, 1)); tt = np.arange(tail); k = np.arange(1, H + 1)[:, None]
    sl = np.array([np.polyfit(tt, C[-tail:, i], 1)[0] for i in range(C.shape[1])])
    return last, C[-1] + k * sl

def run(n=1000):
    import pde_ode as P, baselines_fm as B
    from scipy.signal import savgol_filter as sg
    def emit(sysname, seed, noise, true, preds, n=n, **kw):  # per-horizon relative error over (0, h*n]; the first h*n steps of the forecast
        err = {m: {str(h): P.rel(p[:h * n], true[:h * n]) for h in HS} for m, p in preds.items()}
        print(json.dumps(dict(system=sysname, seed=seed, noise=noise, n=n, err=err, **kw)), flush=True)
    for (name, names, rhs, z0, z1, T, kw), seed, noise in itertools.product(B.SYSTEMS, SEEDS, NOISE):
        syms = sp.symbols(names, real=True); rhs_ = [sp.sympify(r, locals=dict(zip(names, syms))) for r in rhs]; Fn = sp.lambdify(syms, rhs_)
        truef = lambda z: np.array(Fn(*z), float); N = (1 + max(HS)) * n; t = np.linspace(0, (1 + max(HS)) * T, N); dt = t[1]
        Z = P.simulate(truef, z0, t, 1e9); sd = Z[:n].std(0); Zn = Z + noise * sd * np.random.default_rng(seed).standard_normal(Z.shape)
        C = Zn[:n]; Zs, dZ = sg(C, 31, 3, axis=0)[15:-15:10], sg(C, 31, 3, deriv=1, delta=dt, axis=0)[15:-15:10]
        fl = [P.fit_eml(Zs, dZ[:, i], syms, P.true_terms(rhs_[i]), **kw) for i in range(len(names))]
        f = lambda z: np.array([e["f"](np.asarray(z)[None])[0] for e in fl]); H = max(HS) * n
        last, lin = naive(C, H); true = Z[n:n + H]
        preds = dict(ours=P.simulate(f, sg(C, 31, 3, axis=0)[-1], t[n - 1:n + H], np.abs(Z).max())[1:], last=last, linear=lin)
        emit(name, seed, noise, true, preds, eqs=[e["eq"] for e in fl])
    for name, pde_pt in (("heat (point)", heat_point), ("Fisher-KPP (point)", fisher_point)):
        for seed, noise in itertools.product(SEEDS, NOISE):
            m = 100; true, C, pours = pde_pt(m, noise, seed); H = max(HS) * m; last, lin = naive(C[:, None], H)
            emit(name, seed, noise, true[:, None], dict(ours=pours[:, None], last=last, linear=lin), n=m)

def pde_series(x, t, U, n, noise, seed, rhs_true, nd=2, dlog=False):
    """U (nt, nx) clean on t; context = first n rows at the point x0 = x[len//4]. Returns clean point series after the context, noisy context, ours."""
    import pde_ode as P
    from scipy.integrate import solve_ivp
    names = ["u", "u_x", "u_xx"]; syms = sp.symbols(names, real=True); k = P.kgrid(len(x), len(x) * (x[1] - x[0])); x0 = len(x) // 4
    Un = U + noise * U.std() * np.random.default_rng(seed).standard_normal(U.shape)
    G, ut = P.features(Un[:n], k, x[1] - x[0], t[1] - t[0], True, nd)
    G, ut = G[5:-5, ::8].reshape(-1, nd + 1), ut[5:-5, ::8].ravel(); idx = np.random.default_rng(seed).choice(len(ut), min(2000, len(ut)), replace=False)
    e = P.fit_eml(G[idx], ut[idx], syms, P.true_terms(sp.sympify(rhs_true, locals=dict(zip(names, syms)))))
    r = lambda _, u: e["f"](np.stack([u] + [P.spec(u, k, d) for d in range(1, nd + 1)], 1))
    sol = solve_ivp(r, t[[n - 1, -1]], sg_state(Un[n - 1], x), t_eval=t[n:], method="RK45", rtol=1e-6, atol=1e-8)
    y = np.full(len(t) - n, np.nan); y[:len(sol.t)] = sol.y[x0, :len(sol.t)] if len(sol.t) else []  # a learned PDE that blows up (solver stops) scores nan, as in pde_ode.simulate
    return U[n:, x0], Un[:n, x0], y, e["eq"]

def sg_state(u, x):  # smooth the last noisy row along x before integrating (same filter as the features)
    from scipy.signal import savgol_filter as sg
    return sg(u, 31, 6, mode="wrap")

def heat_point(n, noise, seed):
    x = np.linspace(0, 2 * np.pi, 128, endpoint=False); t = np.linspace(0, 6 * 4., 6 * n); D = .37
    U = 1 + sum(a * np.exp(-D * m ** 2 * t)[:, None] * np.sin(m * x)[None] for m, a in {1: 1., 3: .5, 5: .3}.items())
    tr, C, po, eq = pde_series(x, t, U, n, noise, seed, "0.37*u_xx"); return tr, C, po

def fisher_point(n, noise, seed):
    from scipy.integrate import solve_ivp
    import pde_ode as P
    x = np.linspace(0, 60, 256, endpoint=False); t = np.linspace(0, 6 * 20., 6 * n); k = P.kgrid(256, 60)
    u0 = .6 * np.exp(-(x - 15) ** 2) + .4 * np.exp(-(x - 40) ** 2 / 4) + 1e-3
    U = solve_ivp(lambda _, u: .5 * P.spec(u, k, 2) + u * (1 - u), t[[0, -1]], u0, t_eval=t, method="BDF", rtol=1e-8, atol=1e-10).y.T
    tr, C, po, eq = pde_series(x, t, U, n, noise, seed, "0.5*u_xx + u - u**2"); return tr, C, po

def load(): return [json.loads(l) for l in open("results/fm_chronos.jsonl")]
METH = ("ours", "linear", "last"); COL = dict(ours="#257de0", linear="#00b894", last="#6a4ce2")

def agg(R, sysn=None, noise=None):  # median over seeds of the error, per method and horizon
    R = [r for r in R if (sysn is None or r["system"] == sysn) and (noise is None or r["noise"] == noise)]
    return {m: [float(np.nanmedian([r["err"][m][str(h)] for r in R])) for h in HS] for m in METH}

def table():
    R = load(); print("| system | noise | method | 1x | 2x | 5x |\n|---|---|---|---|---|---|")
    for s in dict.fromkeys(r["system"] for r in R):
        for nz in NOISE:
            for m, e in agg(R, s, nz).items(): print(f"| {s} | {nz} | {m} | " + " | ".join(f"{v:.3g}" for v in e) + " |")
    print("\nwins (lowest median error, over system x noise x horizon):")
    W = {m: 0 for m in METH}
    for s in dict.fromkeys(r["system"] for r in R):
        for nz in NOISE:
            a = agg(R, s, nz)
            for i in range(3): W[min(METH, key=lambda m: np.inf if np.isnan(a[m][i]) else a[m][i])] += 1
    print(W)

def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = load(); S = list(dict.fromkeys(r["system"] for r in R)); fig, axs = plt.subplots(2, 4, figsize=(17, 7.5))
    for a, s in zip(axs.ravel(), S):
        for m, e in agg(R, s, .05).items(): a.plot(HS, e, "o-", color=COL[m], label=m)
        a.set_xscale("log"); a.set_yscale("log"); a.set_xticks(HS, [f"{h}x" for h in HS]); a.set_title(s + " (noise 5%)", fontsize=9); a.set_xlabel("horizon / context"); a.set_ylabel("rel. L2 error")
    axs.ravel()[0].legend(fontsize=8); [a.axis("off") for a in axs.ravel()[len(S):]]; fig.tight_layout(); fig.savefig("figures/fm_chronos.png", dpi=110)

if __name__ == "__main__": dict(run=run, table=table, plot=plot)[sys.argv[1]]()
