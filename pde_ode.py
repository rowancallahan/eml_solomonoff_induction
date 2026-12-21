"""Learn ODEs/PDEs with the wide EML layer (wide_eml.py), then integrate the learned equation forward.
Regression target: du/dt (or d ln u/dt for positive states, "log form", see fit_eml) against the EML library over the state
(ODE) or (u, u_x, u_xx[, u_xxx]) (PDE). Derivatives: Savitzky-Golay (local polynomial fits, as PDE-FIND's polynomial
interpolation); clean PDE data use spectral x-derivatives. Optional Fourier unit eml(i w x, 1) = e^{iwx} -> cos wx, sin wx.
Baseline: pysindy STLSQ on the same derivative estimates. Writes results/pde_ode.jsonl and figures/."""
import json, sys, time, numpy as np, sympy as sp, scipy.io as sio, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.animation as anim
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter as sg
import pysindy as ps, wide_eml as W
W.JOINT_EVIDENCE = True; OUT = open("results/pde_ode.jsonl", "a"); RES = []

def ev(t, X):  # wide_eml.ev + Fourier unit ('cos'|'sin', j, w) = Re|Im eml(i w x_j, 1), + constant ('one',)
    if isinstance(t, int): return W.ev(t, X).real
    if t[0] == "one": return np.ones(len(X))
    if t[0] in ("cos", "sin"): return (np.cos if t[0] == "cos" else np.sin)(t[2] * X[:, t[1] - 1])
    return W.ev(t, X).real

def build(X, D=2, mono=2, fourier=False):
    """wide_eml library + the leaves x_j themselves as columns (depth-0 trees, lb bits; otherwise x_j only enters
    as e - x_j at 11 bits, more than exp(x_j) at 7, so exp(z) - 1 ~ z aliases win), replacing their affine copies.
    Monomials with negative powers of a variable that comes near 0 (u_x, u_xx, a soliton's u) are dropped."""
    lib = W.library(X, D, mono); p = X.shape[1]; lb = 1 + np.log2(p + 1); leaf = {W.affine_key(X[:, j] + 0j) for j in range(p)}
    near0 = np.abs(X).min(0) < 0.02 * np.abs(X).max(0)  # negative powers only of variables bounded away from 0
    bad = lambda t: not isinstance(t, int) and t[0] == "m" and any(c < 0 and near0[j - 1] for j, c in t[1])
    keep = [k for k, t in enumerate(lib["trees"]) if W.affine_key(lib["Phi"][:, k] + 0j) not in leaf and not bad(t)]
    lib = dict(trees=list(range(1, p + 1)) + [lib["trees"][k] for k in keep], bits=np.r_[np.full(p, lb), lib["bits"][keep]],
               Phi=np.c_[X, lib["Phi"][:, keep]])
    if not fourier: return lib  # Fourier bits: node + leaf 1 + weight i*w + leaf x_j + Re/Im flag
    F = [(f, j, w) for j in range(1, X.shape[1] + 1) for w in (1, 2, .5) for f in ("cos", "sin")]
    return dict(trees=lib["trees"] + F, bits=np.r_[lib["bits"], [4 + 2 * lb + W.rat_bits(w) for *_, w in F]],
                Phi=np.c_[lib["Phi"], np.stack([ev(t, X) for t in F], 1)])

def tr(t, s):  # sympy expression of a library column
    if isinstance(t, int): return 1 if t == 0 else s[t - 1]
    if t[0] == "one": return sp.Integer(1)
    if t[0] == "m": return sp.Mul(*[s[j - 1] ** sp.nsimplify(c) for j, c in t[1]])
    if t[0] in ("cos", "sin"): return getattr(sp, t[0])(sp.nsimplify(t[2]) * s[t[1] - 1])
    return sp.exp(tr(t[0], s)) - sp.log(tr(t[1], s))

def lsq(F, y, fixed):  # intercept + free coefficients by least squares; (a, b, covariance of [a, b], 0 for fixed)
    fr = [i for i in range(F.shape[1]) if i not in fixed]; g = F[:, list(fixed)] @ np.array([float(v) for v in fixed.values()]) if fixed else 0 * y
    M = np.c_[np.ones(len(y)), F[:, fr]]; th = np.linalg.lstsq(M, y - g, rcond=None)[0]; ix = np.r_[0, 1 + np.array(fr, int)]
    C = np.zeros((F.shape[1] + 1,) * 2); C[np.ix_(ix, ix)] = np.sum((y - g - M @ th) ** 2) / (len(y) - M.shape[1]) * np.linalg.inv(M.T @ M)
    b = np.array([float(fixed[i]) if i in fixed else 0. for i in range(F.shape[1])]); b[fr] = th[1:]
    return th[0], b, C

def terms(a, b, C, trees, syms, akey=sp.Integer(1)):  # {term: (coef, sd)}; columns expanded: (e - u) -> e and u
    rows = {akey: {0: 1.}}
    for k, t in enumerate(trees):
        for m, c in sp.expand(tr(t, syms)).as_coefficients_dict().items():
            num, m = m.as_independent(*syms, as_Add=False)  # numeric factors, e.g. e^e/x -> 15.15 * (1/x)
            r = rows.setdefault(m, {}); r[k + 1] = r.get(k + 1, 0.) + float(c * num)
    A = np.zeros((len(rows), len(b) + 1)); th = np.r_[a, b]
    for i, r in enumerate(rows.values()): A[i, list(r)] = list(r.values())
    return dict(zip(rows, zip(A @ th, np.sqrt(np.maximum(np.diag(A @ C @ A.T), 0)))))

def optional(m):  # constant-like terms (intercept, or 1/x for the log form): shown only if > 3 sd from 0
    return m == 1 or (m.is_Pow and m.exp == -1 and m.base.is_Symbol)

def show(T, nd=4):
    big = [m for m, (c, sd) in T.items() if not optional(m) or abs(c) > 3 * sd]
    return " + ".join(f"{T[m][0]:.{nd}g}" + ("" if m == 1 else f"·{m}") for m in sorted(big, key=str)).replace("+ -", "- ") or "0"

def coef_err(T, true):  # mean / max relative error on true terms; structure = same significant terms
    rel = [abs(T.get(m, (0, 0))[0] - c) / abs(c) for m, c in true.items()]
    sig = {m for m, (c, sd) in T.items() if not optional(m) or abs(c) > 3 * sd}
    return float(np.mean(rel)), float(np.max(rel)), sig == set(true)

def fit_eml(X, y, syms, true, mult=None, **kw):
    """y = u_t. mult=i: log form d ln x_i/dt = sum_k b_k T_k, fitted as x_i' = a + x_i sum_k b_k T_k (columns x_i T_k plus x_i;
    this is weighted LS in log space with weight x_i^2, the right weight when the noise is on x_i')."""
    lib = build(X, **kw); m = np.ones(len(y)) if mult is None else X[:, mult]
    if mult is not None:
        Phi = np.c_[m[:, None] * lib["Phi"], m]; keep = np.flatnonzero(Phi.std(0) > 1e-9 * Phi.std(0).max())
        lib = dict(trees=[(lib["trees"] + [("one",)])[k] for k in keep], bits=np.r_[lib["bits"], lib["bits"].min()][keep], Phi=Phi[:, keep])
    ak = sp.Integer(1) if mult is None else 1 / syms[mult]; post, _ = W.posterior(X, y, lib, links=("id",)); top = []
    for e in post[:3]:
        trees = [lib["trees"][k] for k in e["S"]]; F = lib["Phi"][:, list(e["S"])]
        top.append((show(terms(*lsq(F, y, e["fixed"]), trees, syms, ak)), round(float(e["mass"]), 3)))
    e = post[0]; trees = [lib["trees"][k] for k in e["S"]]; F = lib["Phi"][:, list(e["S"])]
    a, b, s = lsq(F, y, e["fixed"]); Tf = terms(*lsq(F, y, {}), trees, syms, ak)  # snapped fit; all-free fit (for the error)
    a0 = a if abs(a) > 3 * np.sqrt(s[0, 0]) else 0.  # drop an insignificant intercept (it would integrate to a drift)
    f = lambda Z: a0 + np.stack([ev(t, Z) for t in trees], 1) @ b * (1 if mult is None else Z[:, mult])
    return dict(f=f, eq=show(terms(a, b, s, trees, syms, ak)), eq_free=show(Tf, 5), posterior=top,
                err=coef_err(Tf, true), sd={str(m): Tf[m][1] for m in true if m in Tf}, ncol=len(lib["trees"]))

def fit_sindy(X, y, names, syms, true, lib=None, thr=0.05):
    lib = (lib or ps.PolynomialLibrary(degree=3)).fit(X); Th = np.asarray(lib.transform(X))
    c = ps.STLSQ(threshold=thr, alpha=1e-5).fit(Th, y[:, None]).coef_[0]
    loc = dict(zip(names, syms), sin=sp.sin, cos=sp.cos)
    expr = sum(ci * sp.sympify(n.replace(" ", "*").replace("^", "**"), locals=loc) for ci, n in zip(c, lib.get_feature_names(names)) if ci)
    T = {m: (float(v), 0.) for m, v in sp.expand(expr).as_coefficients_dict().items()} if expr else {}
    return dict(f=lambda Z: np.asarray(lib.transform(Z)) @ c, eq=show(T), err=coef_err(T, true))

def true_terms(expr): return {m: float(c) for m, c in sp.expand(expr).as_coefficients_dict().items()}

def rel(P, Q): return float(np.linalg.norm(P - Q) / np.linalg.norm(Q)) if P.shape == Q.shape and np.isfinite(P).all() else float("nan")

def record(**r):
    r = {k: v for k, v in r.items() if not callable(v)}; RES.append(r); OUT.write(json.dumps(r, default=str) + "\n"); OUT.flush()
    print(json.dumps(r, default=str)[:700], flush=True)

# ---------------------------------------------------------------- ODEs
def simulate(f, z0, t, scale):  # stops (-> nan rows) if the state leaves 20x the data scale
    blow = lambda _, z: np.max(np.abs(z)) - 20 * scale; blow.terminal = True
    sol = solve_ivp(lambda _, z: f(z), t[[0, -1]], z0, t_eval=t, rtol=1e-8, atol=1e-8, events=blow, method="LSODA")
    Z = np.full((len(t), len(z0)), np.nan); Z[:sol.y.shape[1]] = sol.y.T; return Z

def ode(name, names, rhs, z0, z1, T, n=1000, noise=0.01, dlog=(), fourier=False, sindy_lib=None, D=2, mono=2):
    syms = sp.symbols(names, real=True); rhs = [sp.sympify(r, locals=dict(zip(names, syms))) for r in rhs]
    F = sp.lambdify(syms, rhs); t = np.linspace(0, T, n); rng = np.random.default_rng(0); dt = t[1]; scale = 1.0
    truef = lambda z: np.array(F(*z), float)
    Z = simulate(truef, z0, t, 1e9); scale = np.abs(Z).max(); Zn = Z + noise * Z.std(0) * rng.standard_normal(Z.shape)
    Zs, dZ = sg(Zn, 31, 3, axis=0)[15:-15:10], sg(Zn, 31, 3, deriv=1, delta=dt, axis=0)[15:-15:10]
    # Savitzky-Golay w=31 cubic, edges cut; every 10th point, since SG errors are correlated over the window
    Ztest = simulate(truef, z1, t, 1e9); fe, fs, rows = [], [], []
    for i in range(len(names)):
        lg = i in dlog; y = dZ[:, i]; tt = true_terms(rhs[i] / syms[i] if lg else rhs[i])
        e = fit_eml(Zs, y, syms, tt, i if lg else None, fourier=fourier, D=D, mono=mono); s = fit_sindy(Zs, dZ[:, i], names, syms, true_terms(rhs[i]), sindy_lib)
        fe.append(e["f"]); fs.append(s["f"])
        rows.append(dict(var=names[i], form="d ln/dt" if lg else "d/dt", true=str(sp.expand(rhs[i] / syms[i] if lg else rhs[i])),
                         eml=e["eq"], eml_free=e["eq_free"], posterior=e["posterior"], eml_err=e["err"], sd=e["sd"], ncol=e["ncol"],
                         sindy=s["eq"], sindy_err=s["err"]))
    vec = lambda fl: lambda z: np.array([f_(np.asarray(z)[None])[0] for f_ in fl])
    Pe, Ps = simulate(vec(fe), z1, t, scale), simulate(vec(fs), z1, t, scale)
    record(system=name, kind="ode", deriv="Savitzky-Golay w=31 p=3, stride 10", noise=noise, z0=z0, z_new=z1, eqs=rows,
           newic_err_eml=rel(Pe, Ztest), newic_err_sindy=rel(Ps, Ztest))
    return dict(name=name, t=t, Z=Ztest, Pe=Pe, Ps=Ps, names=names)

# ---------------------------------------------------------------- PDEs (periodic, spectral method of lines)
def kgrid(n, L): return 2 * np.pi * np.fft.fftfreq(n, L / n)
def spec(u, k, order): return np.fft.ifft((1j * k) ** order * np.fft.fft(u, axis=-1), axis=-1).real

def features(U, k, dx, dt, noisy, nd, kc=None):  # U (nt, nx) -> u, u_x.. (nt, nx, nd+1) and u_t; kc: clean-data low-pass
    if noisy:
        Us = sg(U, 31, 6, axis=1, mode="wrap")
        G = [Us] + [sg(U, 31, 6, deriv=d, delta=dx, axis=1, mode="wrap") for d in range(1, nd + 1)]
        ut = sg(Us, 11, 3, deriv=1, delta=dt, axis=0)
    else:
        U = U if kc is None else np.fft.ifft(np.fft.fft(U, axis=1) * (np.abs(k) < kc), axis=1).real
        G, ut = [U] + [spec(U, k, d) for d in range(1, nd + 1)], sg(U, 5, 4, deriv=1, delta=dt, axis=0)
    return np.stack(G, -1), ut

def pde(name, x, t, U, rhs, ttrain, noise=0.0, nd=2, dlog=False, mono=2, npts=2000, video=None, sindy_deg=2, kc=None):
    names = ["u", "u_x", "u_xx", "u_xxx"][:nd + 1]; syms = sp.symbols(names, real=True)
    rhs = sp.sympify(rhs, locals=dict(zip(names, syms))); rng = np.random.default_rng(0); L = len(x) * (x[1] - x[0]); k = kgrid(len(x), L)
    Un = U + noise * U.std() * rng.standard_normal(U.shape)
    G, ut = features(Un, k, x[1] - x[0], t[1] - t[0], noise > 0, nd, kc)
    it = np.flatnonzero(t <= ttrain)[5:-5]; sx = 8 if noise else 1  # SG errors are correlated over the window: thin x
    G, ut = G[it, ::sx].reshape(-1, nd + 1), ut[it, ::sx].ravel()
    ok = np.flatnonzero(G[:, 0] > 0.05) if dlog else np.arange(len(ut))
    idx = rng.choice(ok, min(npts, len(ok)), replace=False); X, y = G[idx], ut[idx]
    tt = true_terms(rhs / syms[0] if dlog else rhs)
    e = fit_eml(X, y, syms, tt, 0 if dlog else None, mono=mono)
    s = fit_sindy(X, y, names, syms, true_terms(rhs), ps.PolynomialLibrary(degree=sindy_deg), thr=0.02)
    lam = sp.lambdify(syms, rhs)
    def mol(f):  # integrate u_t = f(u, u_x, ...) from the clean u(t=0)
        end = time.time() + 300  # give up after 5 min wall clock (nan RHS -> solver stops) or on blow-up -> nan rows
        r = lambda _, u: f(np.stack([u] + [spec(u, k, d) for d in range(1, nd + 1)], 1)) * (1 if time.time() < end else np.nan)
        blow = lambda _, u: 5 * np.abs(U).max() - np.abs(u).max(); blow.terminal = True
        sol = solve_ivp(r, t[[0, -1]], U[0], t_eval=t, method="RK45", rtol=1e-6, atol=1e-8, events=blow)
        P = np.full_like(U, np.nan); P[:sol.y.shape[1]] = sol.y.T; return P
    Pe, Ps, Pt = mol(e["f"]), mol(s["f"]), mol(lambda Z: lam(*Z.T) + 0 * Z[:, 0])
    ex = t > ttrain
    record(system=name, kind="pde", deriv=f"spectral x (low-pass |k|<{kc}), SG(5,4) t" if noise == 0 else "SG x (31,6) wrap, SG t (11,3); grid stride 8 in x",
           noise=noise, form="d ln u/dt" if dlog else "u_t", true=str(sp.expand(rhs / syms[0] if dlog else rhs)),
           eml=e["eq"], eml_free=e["eq_free"], posterior=e["posterior"], eml_err=e["err"], sd=e["sd"], ncol=e["ncol"],
           sindy=s["eq"], sindy_err=s["err"], ttrain=ttrain, extrap_err_eml=rel(Pe[ex], U[ex]),
           extrap_err_sindy=rel(Ps[ex], U[ex]), extrap_err_true_eq=rel(Pt[ex], U[ex]))
    if video: movie(video, x, t, U, Un, Pe, Ps, ttrain, f"{name}: true {sp.expand(rhs)}\nlearned {e['eq']}")

def movie(stem, x, t, U, Un, Pe, Ps, ttrain, title):
    err = lambda P: np.linalg.norm(P - U, axis=1) / np.linalg.norm(U, axis=1)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 7), gridspec_kw=dict(height_ratios=[3, 2]))
    fig.suptitle(title, fontsize=9); lo, hi = U.min(), U.max(); pad = .1 * (hi - lo)
    dots = a1.plot([], [], ".", color="#9c9c9c", ms=3, label="noisy data (train)")[0]
    lt, = a1.plot(x, U[0], color="black", lw=2, label="truth"); le, = a1.plot(x, Pe[0], "--", color="#257de0", lw=2, label="learned EML PDE")
    ls, = a1.plot(x, Ps[0], ":", color="#f2a600", lw=2, label="pysindy PDE"); a1.set_ylim(lo - pad, hi + pad); a1.set_xlabel("x")
    a1.legend(loc="upper right", fontsize=8); lab = a1.text(.02, .92, "", transform=a1.transAxes, fontsize=10, weight="bold")
    for P, c, l in ((Pe, "#257de0", "EML"), (Ps, "#f2a600", "pysindy")): a2.semilogy(t, err(P), color=c, label=l)
    a2.axvline(ttrain, color="#555", ls="--"); a2.axvspan(t[0], ttrain, color="#e8e8e8"); a2.text(ttrain, a2.get_ylim()[1], " extrapolate →", va="top", fontsize=8)
    a2.set_xlabel("t"); a2.set_ylabel("relative L2 error"); a2.legend(fontsize=8); mk = a2.axvline(t[0], color="#c03030")
    def draw(i):
        lt.set_ydata(U[i]); le.set_ydata(Pe[i]); ls.set_ydata(Ps[i]); mk.set_xdata([t[i]] * 2)
        dots.set_data((x, Un[i]) if t[i] <= ttrain else ([], [])); lab.set_text(f"t = {t[i]:.2f}  " + ("TRAIN" if t[i] <= ttrain else "EXTRAPOLATE"))
        lab.set_color("#333" if t[i] <= ttrain else "#c03030"); return lt, le, ls, mk, dots, lab
    fig.tight_layout(); a = anim.FuncAnimation(fig, draw, frames=len(t), interval=80)
    a.save(f"figures/{stem}.mp4", writer=anim.FFMpegWriter(fps=12)); a.save(f"figures/{stem}.gif", writer=anim.PillowWriter(fps=12))
    fig2, ax = plt.subplots(1, 4, figsize=(16, 3.4), sharey=True)
    for a_, i in zip(ax, np.linspace(0, len(t) - 1, 4).astype(int)):
        a_.plot(x, U[i], "k", lw=2, label="truth"); a_.plot(x, Pe[i], "--", color="#257de0", lw=2, label="EML")
        a_.plot(x, Ps[i], ":", color="#f2a600", lw=2, label="pysindy"); a_.set_title(f"t={t[i]:.2f} " + ("(train)" if t[i] <= ttrain else "(extrapolated)"))
    ax[0].legend(fontsize=8); fig2.suptitle(title, fontsize=9); fig2.tight_layout(); fig2.savefig(f"figures/{stem}.png", dpi=110); plt.close("all")

def heat():
    x = np.linspace(0, 2 * np.pi, 128, endpoint=False); t = np.linspace(0, 4, 81); D = 0.37; k = kgrid(128, 2 * np.pi)
    c = {1: 1., 3: .5, 5: .3}  # u0 = 1 + sin x + .5 sin 3x + .3 sin 5x, exact solution
    U = 1 + sum(a * np.exp(-D * m ** 2 * t)[:, None] * np.sin(m * x)[None] for m, a in c.items())
    pde("heat", x, t, U, "0.37*u_xx", 1.0, noise=0.01, video="heat_extrapolation")

def fisher(dlog):
    x = np.linspace(0, 60, 256, endpoint=False); t = np.linspace(0, 20, 101); k = kgrid(256, 60)
    u0 = 0.6 * np.exp(-(x - 15) ** 2) + 0.4 * np.exp(-(x - 40) ** 2 / 4) + 1e-3
    r = lambda _, u: 0.5 * spec(u, k, 2) + u * (1 - u)
    U = solve_ivp(r, t[[0, -1]], u0, t_eval=t, method="BDF", rtol=1e-8, atol=1e-10).y.T
    pde("Fisher-KPP" + (" (log form)" if dlog else ""), x, t, U, "0.5*u_xx + u - u**2", 6.0, noise=0.01, dlog=dlog)

def pdefind(name, f, rhs, nd, ttrain, noise, video=None, kc=None):
    d = sio.loadmat(f"data/pdefind/{f}"); pde(name, d["x"].ravel(), d["t"].ravel(), np.real(d["usol"]).T, rhs, ttrain,
                                            noise=noise, nd=nd, video=video, kc=kc)

def ode_plot(runs):
    fig, axs = plt.subplots(2, (len(runs) + 1) // 2, figsize=(4.2 * ((len(runs) + 1) // 2), 7))
    for a, r in zip(axs.ravel(), runs):
        for j, (n, c) in enumerate(zip(r["names"], ("#222", "#7a3fbf"))):
            a.plot(r["t"], r["Z"][:, j], color=c, lw=2.5, alpha=.5, label=f"{n} truth")
            a.plot(r["t"], r["Pe"][:, j], "--", color="#257de0", lw=1.5, label="EML" if j == 0 else None)
            a.plot(r["t"], r["Ps"][:, j], ":", color="#f2a600", lw=1.5, label="pysindy" if j == 0 else None)
        a.set_title(r["name"] + " (new IC)", fontsize=9); a.set_xlabel("t"); a.legend(fontsize=7)
    fig.tight_layout(); fig.savefig("figures/ode_newic.png", dpi=110)

if __name__ == "__main__":
    which = sys.argv[1:] or ["ode", "heat", "fisher", "pdefind"]
    if "ode" in which:
        fl = ps.PolynomialLibrary(degree=1) + ps.FourierLibrary(n_frequencies=2)
        runs = [ode("exp decay", ["x"], ["-0.7*x"], [2.], [8.], 5),
                ode("logistic", ["x"], ["1.3*x - 0.13*x**2"], [0.5], [15.], 8),
                ode("logistic (log form)", ["x"], ["1.3*x - 0.13*x**2"], [0.5], [15.], 8, dlog=(0,)),
                ode("damped oscillator", ["x", "v"], ["v", "-4*x - 0.3*v"], [2., 0.], [-1., 3.], 10),
                ode("Lotka-Volterra", ["x", "y"], ["2/3*x - 4/3*x*y", "x*y - y"], [2., 1.], [0.5, 1.5], 15),
                ode("Lotka-Volterra (log form)", ["x", "y"], ["2/3*x - 4/3*x*y", "x*y - y"], [2., 1.], [0.5, 1.5], 15, dlog=(0, 1)),
                ode("pendulum, no sin unit", ["th", "w"], ["w", "-9.81*sin(th)"], [2., 0.], [2.6, 0.], 8),
                ode("pendulum + Fourier unit", ["th", "w"], ["w", "-9.81*sin(th)"], [2., 0.], [2.6, 0.], 8, fourier=True, sindy_lib=fl)]
        ode_plot(runs)
    if "heat" in which: heat()
    if "fisher" in which: fisher(False); fisher(True)
    if "pdefind" in which:
        for nz in (0.0, 0.01):
            pdefind("Burgers (PDE-FIND data)", "burgers.mat", "-u*u_x + 0.1*u_xx", 3, 4.0, nz, video="burgers_extrapolation" if nz else None)
            pdefind("KdV (PDE-FIND data)", "kdv.mat", "-6*u*u_x - u_xxx", 3, 10.0, nz, kc=6)  # dt=0.1 cannot resolve
            # the tiny k > ~4 dispersive radiation (omega = k^3) in time; without the low-pass: u_t = -5.14 u u_x - 0.71 u_xxx
