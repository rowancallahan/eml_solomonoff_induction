"""Sealed core batch C1 (rule: C1_RULE.md; opening rule: notes/holdout_next.md).  usage: python c1.py fetch|write|check|data
Arrays: X, y (train), Xt, yt (test, noisy), ft (test, noiseless; parts A, B), beta (part A), group (part A: equal number = duplicate columns).  data -> data/holdout_next/C1/<name>.npz (gitignored).
Raw files of real data: data/holdout_next/C1_raw (gitignored, sha256 in the manifest)."""
import sys, os, json, hashlib, subprocess, warnings, itertools, numpy as np
from multiprocessing import Pool
warnings.simplefilter("ignore"); HERE = os.path.dirname(os.path.abspath(__file__)); RAW, OUT, MAN = f"{HERE}/../data/holdout_next/C1_raw", f"{HERE}/../data/holdout_next/C1", f"{HERE}/manifest_C1.json"
URL = dict(wheat="BGLR/master/data/wheat.RData", mice="BGLR/master/data/mice.RData", gasoline="pls/master/data/gasoline.RData", cookie="ppls/master/data/cookie.rda", PAC="chemometrics/master/data/PAC.rda",
           permeability="AppliedPredictiveModeling/master/data/permeability.RData", eyedata="flare/master/data/eyedata.rda", NIRsoil="prospectr/master/data/NIRsoil.RData", logd1k="enpls/master/data/logd1k.rda", NCI60="ISLR/master/data/NCI60.rda")
URL = {k: "https://raw.githubusercontent.com/cran/" + u for k, u in URL.items()} | dict(liver="https://raw.githubusercontent.com/mixOmicsTeam/mixOmics/master/data/liver.toxicity.rda")
sha = lambda b: hashlib.sha256(b).hexdigest(); f32 = lambda a: np.ascontiguousarray(a, np.float32).astype(float)
def load(k):
    import rdata
    from rdata.conversion import DEFAULT_CLASS_MAP
    return rdata.read_rda(f"{RAW}/{k}", constructor_dict={**DEFAULT_CLASS_MAP, "data.frame": lambda o, a: dict(o)})
mat = lambda d: np.column_stack([np.asarray(v, float) for v in d.values()]) if isinstance(d, dict) else np.asarray(d, float)
REAL = {"wheat": lambda d: (d["wheat.X"], np.asarray(d["wheat.Y"])[:, 0]), "mice": lambda d: (d["mice.X"], d["mice.pheno"]["Obesity.BMI"]), "gasoline": lambda d: (d["gasoline"]["NIR"], d["gasoline"]["octane"]),
        "cookie": lambda d: (d["cookie"]["NIR"], d["cookie"]["constituents"]["fat"]), "PAC": lambda d: (d["PAC"]["X"], d["PAC"]["y"]), "permeability": lambda d: (d["fingerprints"], np.asarray(d["permeability"]).ravel()),
        "eyedata": lambda d: (d["x"], d["y"]), "NIRsoil": lambda d: (d["NIRsoil"]["spc"], d["NIRsoil"]["Nt"]), "liver": lambda d: (d["liver.toxicity"]["gene"], d["liver.toxicity"]["clinic"]["ALT.IU.L."]), "logd1k": lambda d: (d["logd1k"]["x"], d["logd1k"]["y"])}
def clean(X, keep=None): X = X[keep] if keep is not None else X; X = X[:, np.isfinite(X).all(0)]; return X[:, X.max(0) > X.min(0)]
def draw(levels, m, rng): return [levels[i % len(levels)] for i in rng.permutation(m)]
def noise(rng, f, z, kind, snr):  # z: standardised first input
    n = len(f); s = np.sqrt(f.var() / snr) if snr else 1.
    if kind == "t3": return s * rng.standard_t(3, n) / np.sqrt(3)
    w = np.exp(.7 * z) if kind == "hetero" else np.ones(n); return s * w / np.sqrt(np.mean(w ** 2)) * rng.standard_normal(n)
# ---- part A
PN = [(50, 200), (50, 1000), (50, 5000), (100, 500), (100, 2000), (100, 5000), (200, 1000), (200, 5000), (400, 2000), (1000, 5000)]; PS = [(50, 5), (100, 20), (200, 50), (400, 100), (1000, 20), (1000, 500)]
K, SN, NZ = [0, 1, 3, 10, 30, 60, "dense"], [.5, 1, 2, 5, 10, 20], ["normal", "normal", "t3", "hetero"]; MATS = ["wheat", "mice", "NCI60", "liver", "cookie", "NIRsoil"]
def design(rng, kind, m, p):  # elementwise operations only (no BLAS), so the bytes do not depend on the machine
    z = rng.standard_normal((m, p)); g = np.arange(p)
    if kind[:2] == "ar":
        r = float(kind[2:])
        for j in range(1, p): z[:, j] = r * z[:, j - 1] + np.sqrt(1 - r * r) * z[:, j]
    if kind == "block": z = np.sqrt(.7) * np.repeat(rng.standard_normal((m, -(-p // 10))), 10, 1)[:, :p] + np.sqrt(.3) * z
    if kind == "factor": L = rng.standard_normal((5, p)); c = sum(rng.standard_normal((m, 1)) * L[i] for i in range(5)); z = (c + z) / np.sqrt(1 + (L ** 2).sum(0))
    if kind == "dup": g = rng.permutation(np.arange(p) // 5); z = z[:, g]
    return z, g
def part_a(i, c):
    rng = np.random.default_rng(941_000 + i); mt = c["design"] if c["design"] in MATS else None
    if mt:
        d = load(mt); X = clean(np.asarray(d["NCI60"]["data"], float) if mt == "NCI60" else mat(REAL[mt](d)[0])); X = X[:, np.sort(rng.choice(X.shape[1], min(5000, X.shape[1]), replace=False))]; X = (X - X.mean(0)) / X.std(0)
        q = rng.permutation(len(X)); n = min(1000, int(.7 * len(q))); X = X[q[:n + 500]]; u = np.round(X * np.sign(X[0] + 1e-9), 4).T; g = np.unique(u, axis=0, return_inverse=True)[1].ravel()
    else: n = c["n"]; X, g = design(rng, c["design"], n + 500, c["p"])
    X = f32(X); p = X.shape[1]; k = p if c["k"] == "dense" else min(c["k"], p); b = np.zeros(p); S = np.sort(rng.choice(p, k, replace=False)); mag = {"equal": np.ones(k), "uniform": rng.uniform(.3, 2, k), "decay": 2 * .9 ** np.arange(k) if k <= 60 else 2 * .995 ** np.arange(k)}[c["coef"]]
    b[S] = np.round(rng.permutation(mag) * rng.choice([-1, 1], k), 6); f = np.ones(len(X))
    for j in S: f = f + b[j] * X[:, j]
    z = (X[:, 0] - X[:, 0].mean()) / X[:, 0].std(); e = noise(rng, f[:n], z[:n], c["noise"], c["snr"] if k else 0); s2 = np.mean(e ** 2)
    if k: et = noise(rng, f[n:], z[n:], c["noise"], c["snr"]) * f[:n].std() / f[n:].std()  # same noise level in train and test
    else: et = noise(rng, f[n:], z[n:], c["noise"], 0)
    y = f32(f + np.r_[e, et]); return dict(X=X[:n], y=y[:n], Xt=X[n:], yt=y[n:], ft=f[n:], beta=b, group=g), dict(part="A", seed=941_000 + i, matrix="real" if mt else "synthetic", n=n, p=p, k=k, dense=k == p, n_test=len(X) - n, distinct_columns=int(len(np.unique(g))), snr=c["snr"] if k else None, **{q: c[q] for q in ("design", "coef", "noise")})
def grid_a():
    r = np.random.default_rng(940_999); m = 76; np_ = draw(PN, 51, r) + draw(PS, 25, r); a = [np_[j] for j in r.permutation(m)]
    A = [dict(n=n, p=p, design=d, k=k, coef=c, snr=s, noise=z) for (n, p), d, k, c, s, z in zip(a, draw(["indep", "ar.5", "ar.9", "block", "factor", "dup"], m, r), draw(K, m, r), draw(["equal", "uniform", "decay"], m, r), draw(SN, m, r), draw(NZ, m, r))]
    return A + [dict(design=d, k=k, coef=c, snr=s, noise=z) for d, k, c, s, z in zip(MATS * 4, draw(K, 24, r), draw(["equal", "uniform", "decay"], 24, r), draw(SN, 24, r), draw(NZ, 24, r))]
# ---- part B: a form is a list of monomials {input: exponent}
FAM = ["product", "ratio", "squares", "three-factor", "polynomial", "sparse polynomial", "interactions", "interactions + own linear", "interactions + other linear", "product or ratio + linear"]
def form(fam, r):
    P = lambda m: r.permutation(m).tolist(); I = lambda a, b: int(r.integers(a, b + 1))
    if fam == "product": return [{0: 1, 1: 1}]
    if fam == "ratio": return [{0: 1, 1: -1}]
    if fam == "squares": return [{j: 2} for j in range(I(1, 3))]
    if fam == "three-factor": return [[{0: 1, 1: 1, 2: 1}, {0: 1, 1: 1, 2: -1}, {0: 1, 1: -1, 2: -1}][I(0, 2)]]
    if fam == "polynomial": return [{0: d} for d in range(1, I(2, 4) + 1)]
    if fam == "sparse polynomial":
        while True:  # rejection: every input used, the top degree present
            q, D = I(2, 5), I(2, 4); M = [e for e in itertools.product(range(D + 1), repeat=q) if 1 <= sum(e) <= D]; t = min(I(3, 8), len(M)); T = [M[i] for i in r.choice(len(M), t, replace=False)]
            if all(any(e[j] for e in T) for j in range(q)) and any(sum(e) == D for e in T): return [{j: a for j, a in enumerate(e) if a} for e in T]
    if fam == "product or ratio + linear": return [{0: 1, 1: [1, -1][I(0, 1)]}] + [{j: 1} for j in range(2, 2 + I(1, 4))]
    q = I(3, 5); A = list(itertools.combinations(range(q), 2)); T = [A[i] for i in r.choice(len(A), I(2, min(5, len(A))), replace=False)]; u = {j: i for i, j in enumerate(sorted({j for t in T for j in t}))}; T = [{u[a]: 1, u[b]: 1} for a, b in T]
    return T + ([{j: 1} for j in range(len(u))] if "own" in fam else [{len(u) + j: 1} for j in range(I(1, 4))] if "other" in fam else [])
def mono(X, t):
    v = np.ones(len(X))
    for j, a in sorted(t.items()):
        for _ in range(abs(a)): v = v * X[:, j] if a > 0 else v / X[:, j]
    return v
def part_b(i, c):
    rng = np.random.default_rng(943_000 + i); T = form(c["family"], rng); q = 1 + max(j for t in T for j in t); p, n = q + c["irrelevant"], c["n"]; pos = rng.permutation(p); T = [{int(pos[j]): a for j, a in t.items()} for t in T]
    box = "uniform .5-3" if any(a < 0 for t in T for a in t.values()) else ["uniform -2..2", "normal", "uniform .5-3"][rng.integers(3)]; m = n + 1000
    X = f32(rng.standard_normal((m, p)) if box == "normal" else rng.uniform(*((.5, 3) if box == "uniform .5-3" else (-2, 2)), (m, p))); f0 = float(np.round(rng.uniform(-2, 2), 4)); f = np.full(m, f0); out = []
    for t in T: v = mono(X, t); b = float(f"{rng.choice([-1, 1]) * rng.uniform(.3, 1) / v[:n].std():.5g}"); f = f + b * v; out.append([b, {str(j): a for j, a in sorted(t.items())}])
    z = (X[:, 0] - X[:, 0].mean()) / X[:, 0].std(); e = noise(rng, f[:n], z[:n], c["noise"], c["snr"]); et = noise(rng, f[n:], z[n:], c["noise"], c["snr"]) * f[:n].std() / f[n:].std(); y = f32(f + np.r_[e, et])
    return dict(X=X[:n], y=y[:n], Xt=X[n:], yt=y[n:], ft=f[n:]), dict(part="B", seed=943_000 + i, p=p, inputs=box, intercept=f0, terms=out, n_test=1000, **c)
def grid_b():
    r = np.random.default_rng(940_998); G = []
    for fam in FAM: G += [dict(family=fam, n=n, irrelevant=q, snr=s, noise=z) for n, q, s, z in zip([50, 100, 200, 400, 800, 1500, 3000, 5000], draw([0, 0, 0, 0, 3, 10, 30, 100], 8, r), draw([1, 5, 20, 100], 8, r), draw(NZ, 8, r))]
    return G
# ---- part C
def part_c(i, c):
    X, y = REAL[c["name"]](load(c["name"])); X, y = mat(X), np.asarray(y, float); ok = np.isfinite(y); y = y[ok]; X = clean(X, ok); n, p = X.shape; why = "n < 50" if n < 50 else f"p = {p} <= n = {n}" if p <= n else "< 20 distinct target values" if len(np.unique(y)) < 20 else ""
    if why: return None, dict(part="C", name=c["name"], rejected=why)
    S = np.zeros((3, n), np.int8)
    for s in range(3): S[s, np.random.default_rng(945_000 + 10 * i + s).permutation(n)[:round(.25 * n)]] = 1  # 1 = test
    return dict(X=np.ascontiguousarray(X), y=y, split=S), dict(part="C", seed=945_000 + 10 * i, name=c["name"], n=n, p=p, n_train=int((S[0] == 0).sum()), url=URL[c["name"]])
def jobs(): return [("A", i, c) for i, c in enumerate(grid_a())] + [("B", i, c) for i, c in enumerate(grid_b())] + [("C", i, dict(name=k)) for i, k in enumerate(REAL)]
def make(j): return dict(A=part_a, B=part_b, C=part_c)[j[0]](j[1], j[2])
def digest(A): return sha(b"".join(np.ascontiguousarray(A[k].astype(np.float32) if k == "ft" else A[k]).tobytes() for k in sorted(A)))
def one(j):
    A, i = make(j)
    if A is None: return i
    assert all(np.isfinite(v).all() for v in A.values()) and np.std(A["y"]) > 0, j; return dict(file=f"C1_{j[0]}{j[1]:03d}", **i, sha256=digest(A))
def build():
    D = Pool(2).map(one, jobs(), chunksize=1); return dict(batch="C1", numpy=np.__version__, raw_sha256={k: sha(open(f"{RAW}/{k}", "rb").read()) for k in URL}, rejected=[d for d in D if "rejected" in d], datasets=[d for d in D if "sha256" in d])
if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        os.makedirs(RAW, exist_ok=True)
        for k, u in URL.items(): os.path.exists(f"{RAW}/{k}") or subprocess.run(["curl", "-sSL", "-f", "-m", "120", "-o", f"{RAW}/{k}", u], check=True)
    if sys.argv[1] == "write": assert not os.path.exists(MAN), "sealed"; json.dump(build(), open(MAN, "w"), indent=0)
    if sys.argv[1] == "check":
        w = json.load(open(MAN)); assert w["numpy"] == np.__version__; g = json.loads(json.dumps(build())); assert w["raw_sha256"] == g["raw_sha256"], "a raw file changed upstream"; bad = [u["file"] for u, v in zip(w["datasets"], g["datasets"]) if u != v]; assert not bad and w == g, bad
        print("OK C1", {q: sum(d["part"] == q for d in w["datasets"]) for q in "ABC"}, "rejected", len(w["rejected"]), "| manifest sha256", sha(open(MAN, "rb").read()))
    if sys.argv[1] == "data":
        os.makedirs(OUT, exist_ok=True); H = {d["file"]: d["sha256"] for d in json.load(open(MAN))["datasets"]}
        for j in jobs():
            f = f"C1_{j[0]}{j[1]:03d}"
            if f in H: A = make(j)[0]; assert digest(A) == H[f], f; np.savez_compressed(f"{OUT}/{f}.npz", **{k: v.astype(np.float32) if k in ("X", "Xt") and j[0] != "C" else v for k, v in A.items()})
