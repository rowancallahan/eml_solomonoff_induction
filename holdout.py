"""FROZEN held-out test set (see notes/HOLDOUT.md). usage: python holdout.py write | check
write: generate data/holdout/*.npz + manifest.json.  check: regenerate in a temp dir, assert every sha256 equals manifest.json and the files on disk.
Never run a method on data/holdout/ before the owner says so. Seeds 900000 + dataset index. Truth = noiseless mean function."""
import sys, json, hashlib, zipfile, tempfile, os, numpy as np
SEED, OUT = 900000, "data/holdout"
# ---- equations: name -> (expr in x0.., input box, noise (kind, par), N). normal: f + par*rms(f)*N(0,1); t3: f + par*rms(f)*t_3;
# lognormal: f*exp(par*N(0,1)) i.e. LogNormal(ln f, par); poisson: Poisson(f) (scale is inside f).
def E(s, box, noise=("normal", .05), N=300): return s, box, noise, N
EQ = {
 "I.15.3x Lorentz x'": E("(x0 - x1*x2)/sqrt(1 - x1**2/x3**2)", [(1, 3), (.1, .9), (1, 3), (2, 3)]),
 "I.18.4 centre of mass": E("(x0*x1 + x2*x3)/(x0 + x2)", [(1, 3)] * 4, ("t3", .05)),
 "I.27.6 lens": E("1/(1/x0 + x1/x2)", [(1, 3)] * 3),
 "I.29.16 law of cosines": E("sqrt(x0**2 + x1**2 - 2*x0*x1*cos(x2 - x3))", [(1, 5), (1, 5), (0, 6), (0, 6)]),
 "I.37.4 interference": E("x0 + x1 + 2*sqrt(x0*x1)*cos(x2)", [(1, 5), (1, 5), (0, 6)]),
 "II.6.11 dipole potential": E("x0*cos(x1)/(4*pi*x2*x3**2)", [(1, 3), (0, 3), (1, 3), (1, 3)]),
 "II.11.17 orientation": E("x0*(1 + x1*x2*cos(x3)/x4)", [(1, 3), (1, 3), (1, 3), (0, 3), (1, 3)]),
 "II.35.18 paramagnet": E("x0/(exp(x1*x2/x3) + exp(-x1*x2/x3))", [(1, 3), (.5, 2), (.5, 2), (1, 3)]),
 "III.15.12 band energy": E("2*x0*(1 - cos(x1*x2))", [(1, 3), (.5, 2), (.5, 2)]),
 "I.44.4 isothermal work": E("x0*x1*log(x2/x3)", [(1, 3), (1, 3), (2.5, 4), (1, 2)]),
 "I.40.1 barometric": E("x0*exp(-x1*x2/x3)", [(1, 3), (.5, 2), (.5, 2), (1, 3)]),
 "I.30.3 N-slit": E("x0*sin(x1*x2/2)**2/sin(x2/2)**2", [(1, 3), (1, 3), (.5, 3)]),
 "Emax sigmoid n=1.8": E("1 + 4*x0**1.8/(1.5**1.8 + x0**1.8)", [(.05, 6)]),
 "Weibull survival": E("exp(-(x0/3)**1.7)", [(.1, 8)]),
 "Weibull growth": E("10*(1 - exp(-(x0/4)**1.5))", [(.2, 10)], ("lognormal", .1)),
 "Gompertz N0,K": E("8*(0.5/8)**exp(-0.4*x0)", [(0, 12)], ("lognormal", .1)),
 "von Bertalanffy cubic": E("50*(1 - exp(-0.3*(x0 + 0.5)))**3", [(0, 12)]),
 "uncompetitive inhibition": E("2*x0/(0.5 + x0*(1 + x1/0.4))", [(.05, 5), (0, 2)]),
 "noncompetitive inhibition": E("2*x0/((0.5 + x0)*(1 + x1/0.4))", [(.05, 5), (0, 2)]),
 "two-site binding": E("1.5*x0/(0.2 + x0) + 3*x0/(5 + x0)", [(.02, 20)], ("t3", .05)),
 "1-compartment IV bolus": E("x0/x1*exp(-x2/x1*x3)", [(1, 5), (1, 3), (.3, 1), (.1, 6)]),
 "Ricker": E("3*x0*exp(-0.5*x0)", [(.2, 8)], ("lognormal", .15)),
 "lognormal pdf": E("exp(-(log(x0) - 0.5)**2/(2*0.4**2))/(x0*0.4*sqrt(2*pi))", [(.3, 6)]),
 "2nd-order kinetics": E("1/(1/x0 + x1*x2)", [(.5, 3), (.1, 1), (0, 8)]),
 "Eyring-like T exp(-b/T)": E("x0*exp(-x1/x0)", [(1, 5), (2, 6)]),
 "van der Waals P": E("8.314*x0/(x1 - 0.04) - 0.3/x1**2", [(1, 5), (.3, 2)]),
 "competitive Langmuir": E("2*x0/(1 + 2*x0 + 0.5*x1)", [(.05, 5), (.05, 5)]),
 "Debye-Hueckel": E("-0.51*x0**2*sqrt(x1)/(1 + sqrt(x1))", [(1, 3), (.01, .5)]),
 "Beer transmittance": E("10**(-x0*x1*x2)", [(.2, 1), (.5, 2), (.2, 1.5)], ("lognormal", .1)),
 "Antoine vapour pressure": E("10**(8 - 1700/(230 + x0))", [(20, 100)], ("lognormal", .1)),
 "Beddington-DeAngelis (counts)": E("10*1.5*x0/(1 + 1.5*0.4*x0 + 0.3*x1)", [(.1, 6), (.1, 4)], ("poisson", 0)),
 "competition growth": E("0.8*x0*(1 - (x0 + 0.6*x1)/5)", [(.2, 4), (.2, 4)]),
 "two-substrate Monod": E("0.9*x0/(0.5 + x0)*x1/(1.2 + x1)", [(.1, 6), (.1, 6)], ("lognormal", .1)),
 "Holling III (counts)": E("15*x0**2/(2 + x0**2)", [(.1, 5)], ("poisson", 0)),
 "ODE SIR dI/dt": E("1.8*x0*x1 - 0.4*x1", [(.05, 1), (.01, .6)]),
 "ODE van der Pol dv/dt": E("1.5*(1 - x0**2)*x1 - x0", [(-2.5, 2.5), (-3, 3)], ("t3", .05)),
 "ODE Roessler dz/dt": E("0.2 + x0*(x1 - 5.7)", [(0, 8), (-6, 8)]),
 "ODE Brusselator dx/dt": E("1 + x0**2*x1 - 3*x0", [(.2, 3), (.5, 4)]),
 "ODE FitzHugh-Nagumo dv/dt": E("x0 - x0**3/3 - x1 + 0.5", [(-2.5, 2.5), (-1, 2)]),
 "ODE Lorenz dy/dt": E("x0*(28 - x1) - x2", [(-20, 20), (5, 45), (-25, 25)]),
 "ODE predator-prey Holling dN/dt": E("x0*(1 - x0/5) - 1.5*x0*x1/(0.8 + x0)", [(.1, 5), (.05, 3)]),
}
# ---- sparse regression: p inputs, n rows, k active (|beta| ~ U(.5,2), intercept 1), cov ('ar'|'block'|None, rho), SNR = var(f)/var(noise),
# inter = number of 1.5*x_a*x_b terms between active inputs, noise: normal | t (df, scale = sd/sqrt(3)) | poisson | lognormal (log link: f = exp(eta), sigma .3).
def R(p, n, k=None, cov=None, rho=0, snr=5, inter=0, noise="normal", df=3): return locals()
REG = {f"lin_ar{r}_p200": R(200, 200, 10, "ar", r) for r in (.3, .6, .9)} | {"lin_block.6_p200": R(200, 200, 10, "block", .6)} \
    | {f"lin_snr{s}_p200": R(200, 300, 10, "ar", .5, s) for s in (1, 2, 5, 20)} | {f"lin_p{p}_n300": R(p, 300, -(-p // 20)) for p in (50, 200, 2000)} \
    | {f"lin_pgtn_n{n}_p{p}": R(p, n, 5) for n in (30, 80) for p in (200, 2000)} | {f"lin_inter{i}_p200": R(200, 400, 10, snr=20, inter=i) for i in (1, 2)} \
    | {f"lin_t{d}_p200": R(200, 300, 10, "ar", .3, 5, noise="t", df=d) for d in (3, 2)} \
    | {"glm_poisson_p50": R(50, 500, 5, noise="poisson"), "glm_lognormal_p50": R(50, 500, 5, noise="lognormal")}

def noisy(f, kind, par, rng):
    if kind == "poisson": assert (f >= 0).all(); return rng.poisson(f).astype(float)
    if kind == "lognormal": assert (f > 0).all(); return f * np.exp(par * rng.standard_normal(len(f)))
    return f + par * np.sqrt(np.mean(f ** 2)) * (rng.standard_t(3, len(f)) if kind == "t3" else rng.standard_normal(len(f)))

def gen_eq(name, seed):
    s, box, (kind, par), N = EQ[name]; lo, hi = np.array(box, float).T; w = hi - lo; rng = np.random.default_rng(seed)
    f = eval(f"lambda {','.join(f'x{j}' for j in range(len(box)))}: {s}", vars(np)); p = len(box)
    X, Xt, Xe = rng.uniform(lo, hi, (N, p)), rng.uniform(lo, hi, (2000, p)), rng.uniform(hi, hi + .25 * w, (1000, p))  # extrapolation: 25% above the box
    fx, ft, fe = f(*X.T), f(*Xt.T), f(*Xe.T); assert all(np.isfinite(a).all() for a in (fx, ft, fe))
    return dict(X=X, y=noisy(fx, kind, par, rng), Xt=Xt, ft=ft, Xe=Xe, fe=fe), dict(truth=s, ranges=box, N=N, noise=f"{kind}({par})", extrapolation="x in [hi, hi + 0.25 (hi - lo)]")

def gen_reg(name, seed):
    c = REG[name]; p, n, k, rng = c["p"], c["n"], c["k"], np.random.default_rng(seed); log = c["noise"] in ("poisson", "lognormal")
    def design(m, scale):
        z = rng.standard_normal((m, p))
        if c["cov"] == "ar":
            for j in range(1, p): z[:, j] = c["rho"] * z[:, j - 1] + np.sqrt(1 - c["rho"] ** 2) * z[:, j]
        if c["cov"] == "block": assert p % 10 == 0; z = np.sqrt(c["rho"]) * np.repeat(rng.standard_normal((m, p // 10)), 10, 1) + np.sqrt(1 - c["rho"]) * z
        return (scale * z).astype(np.float32).astype(float)  # float32-representable: stored as float32 (size)
    S = rng.choice(p, k, replace=False); beta = np.zeros(p); beta[S] = rng.uniform(*((.2, .5) if log else (.5, 2)), k) * rng.choice([-1, 1], k)
    pairs = [(S[2 * i], S[2 * i + 1]) for i in range(c["inter"])]
    eta = lambda X: 1 + X @ beta + sum(1.5 * X[:, a] * X[:, b] for a, b in pairs)
    X, Xt, Xe = design(n, 1), design(500, 1), design(300, 2)  # extrapolation: same covariance, sd x2
    f, ft, fe = (np.exp(eta(a)) if log else eta(a) for a in (X, Xt, Xe)); assert all(np.isfinite(a).all() for a in (f, ft, fe))
    sd = f.std() / np.sqrt(c["snr"])
    y = {"normal": lambda: f + sd * rng.standard_normal(n), "t": lambda: f + sd / np.sqrt(3) * rng.standard_t(c["df"], n),
         "poisson": lambda: rng.poisson(f).astype(float), "lognormal": lambda: f * np.exp(.3 * rng.standard_normal(n))}[c["noise"]]()
    nz = {"normal": f"normal(sd=sd(f)/sqrt(snr)), snr={c['snr']}", "t": f"student_t(df={c['df']}) * sd(f)/sqrt(snr)/sqrt(3), snr={c['snr']}",
          "poisson": "poisson(exp(eta))", "lognormal": "lognormal(ln exp(eta), 0.3)"}[c["noise"]]
    cov = f"{c['cov']} rho={c['rho']}" if c["cov"] else "independent N(0,1)"
    return dict(X=X, y=y, Xt=Xt, ft=ft, Xe=Xe, fe=fe, beta=beta), dict(
        truth=("exp(" if log else "(") + "1 + X beta" + "".join(f" + 1.5 x{a} x{b}" for a, b in pairs) + ")", ranges=f"x ~ {cov}", N=n, p=p, k=k,
        noise=nz, active=sorted(map(int, S)), interactions=[(int(a), int(b)) for a, b in pairs], extrapolation="x ~ same covariance, sd x2")

def save(path, arrs):  # deterministic npz: fixed zip timestamps, no compression
    with zipfile.ZipFile(path, "w") as z:
        for k in sorted(arrs):
            with z.open(zipfile.ZipInfo(k + ".npy", (1980, 1, 1, 0, 0, 0)), "w") as f:  # regression designs are float32-representable: store float32
                np.lib.format.write_array(f, np.ascontiguousarray(arrs[k].astype(np.float32) if "beta" in arrs and k[0] == "X" else arrs[k]))

def build(out):
    os.makedirs(out, exist_ok=True); man = []
    for i, name in enumerate([*EQ, *REG]):
        arrs, info = (gen_eq if name in EQ else gen_reg)(name, SEED + i); fn = "".join(ch if ch.isalnum() or ch in ".-" else "_" for ch in name) + ".npz"
        save(f"{out}/{fn}", arrs); man.append(dict(name=name, kind="regression" if name in REG else "equation", seed=SEED + i, file=fn,
                                                   sha256=hashlib.sha256(open(f"{out}/{fn}", "rb").read()).hexdigest(), **info))
    return dict(numpy=np.__version__, seed_base=SEED, datasets=man)

if __name__ == "__main__":
    if sys.argv[1] == "write": json.dump(build(OUT), open(f"{OUT}/manifest.json", "w"), indent=1)
    else:
        want = json.load(open(f"{OUT}/manifest.json")); assert want["numpy"] == np.__version__, "numpy version differs: hashes need not match"
        with tempfile.TemporaryDirectory() as d: got = build(d)
        assert json.loads(json.dumps(got)) == want, "regenerated manifest differs"
        for m in want["datasets"]: assert hashlib.sha256(open(f"{OUT}/{m['file']}", "rb").read()).hexdigest() == m["sha256"], m["file"]
        print("OK", len(want["datasets"]), "datasets reproduce")
