"""Benchmark datasets from the baselines' own papers. usage: python data_papers.py fetch | manifest | check
load(name) -> (X, y, truth or None, meta). y is (n,) or (n, d) for ODE right-hand sides; truth is a str (or list of str) over x0..x{p-1}
(SRBench: over the PMLB column names). Hosts used: raw.githubusercontent.com, media.githubusercontent.com. See notes/paper_benchmarks.md."""
import sys, os, re, io, zipfile, json, hashlib, urllib.request, numpy as np, pandas as pd, rdata
from rdata.conversion import DEFAULT_CLASS_MAP
from scipy.integrate import solve_ivp
D, RAW, MEDIA = "data/papers", "https://raw.githubusercontent.com", "https://media.githubusercontent.com/media"
NAMES = open(f"{D}/srbench_names.txt").read().split()
FILES = {"sparse/riboflavin.RData": "cran/hdi/master/data/riboflavin.RData", "sparse/N3finemapping.RData": "stephenslab/susieR/master/data/N3finemapping.RData",
         "sparse/prostate.rda": "cran/lasso2/master/data/Prostate.rda", "sparse/diabetes_data_raw.csv.gz": "scikit-learn/scikit-learn/main/sklearn/datasets/data/diabetes_data_raw.csv.gz",
         "sparse/diabetes_target.csv.gz": "scikit-learn/scikit-learn/main/sklearn/datasets/data/diabetes_target.csv.gz"}
CTR = pd.read_csv(f"{D}/openml_ctr23.tsv", sep="\t"); BB = open(f"{D}/pmlb_bb.txt").read().split()  # OpenML-CTR23 (TabPFN regression suite); PMLB regression black-box sets (SRBench)
UCI = {"yacht": "243/yacht+hydrodynamics", "auto_mpg": "9/auto+mpg"}
for n in BB: FILES[f"pmlb/{n}/{n}.tsv.gz"] = f"EpistasisLab/pmlb/master/datasets/{n}/{n}.tsv.gz"
for n in NAMES: FILES[f"srbench/{n}/metadata.yaml"] = f"EpistasisLab/pmlb/master/datasets/{n}/metadata.yaml"
URL = {f: f"{RAW}/{u}" for f, u in FILES.items() if not f.startswith("pmlb/")} | {f: f"{MEDIA}/{u}" for f, u in FILES.items() if f.startswith("pmlb/")} | \
      {f"openml/{r.data_id}.arff": f"https://www.openml.org/data/v1/download/{r.file_id}" for r in CTR.itertuples()} | {f"uci/{n}.zip": f"https://archive.ics.uci.edu/static/public/{u}.zip" for n, u in UCI.items()} | {f"srbench/{n}/{n}.tsv.gz": f"{MEDIA}/EpistasisLab/pmlb/master/datasets/{n}/{n}.tsv.gz" for n in NAMES}
NG = {1: ("x**3+x**2+x", -1, 1), 2: ("x**4+x**3+x**2+x", -1, 1), 3: ("x**5+x**4+x**3+x**2+x", -1, 1), 4: ("x**6+x**5+x**4+x**3+x**2+x", -1, 1),
      5: ("sin(x**2)*cos(x)-1", -1, 1), 6: ("sin(x)+sin(x+x**2)", -1, 1), 7: ("log(x+1)+log(x**2+1)", 0, 2), 8: ("sqrt(x)", 0, 4)}
NG2 = {9: ("sin(x0)+sin(x1**2)", 0, 1), 10: ("2*sin(x0)*cos(x1)", 0, 1), 11: ("x0**x1", 0, 1), 12: ("x0**4-x0**3+x1**2/2-x1", 0, 1)}  # Uy et al. 2011
ODE = {  # SINDy (Brunton 2016), SINDy-PI (Kaheman 2020): rhs, truth strings, initial state, T. Parameters are ours where the paper's are unverified.
    "lorenz": (lambda t, s: [10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - 8 / 3 * s[2]], ["10*(x1-x0)", "x0*(28-x2)-x1", "x0*x1-8/3*x2"], [-8, 8, 27], 20),
    "michaelis_menten": (lambda t, s: [-0.6 * s[0] / (0.3 + s[0])], ["-0.6*x0/(0.3+x0)"], [2.0], 10),
    "lotka_volterra": (lambda t, s: [s[0] - 0.5 * s[0] * s[1], 0.25 * s[0] * s[1] - s[1]], ["x0-0.5*x0*x1", "0.25*x0*x1-x1"], [3, 1], 20),
    "roessler": (lambda t, s: [-s[1] - s[2], s[0] + 0.2 * s[1], 0.2 + s[2] * (s[0] - 5.7)], ["-x1-x2", "x0+0.2*x1", "0.2+x2*(x0-5.7)"], [1, 1, 0], 100)}

def sha(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def fetch():
    for f, u in URL.items():
        if not os.path.exists(f"{D}/{f}"): os.makedirs(os.path.dirname(f"{D}/{f}"), exist_ok=True); urllib.request.urlretrieve(u, f"{D}/{f}")
def rda(f): return rdata.read_rda(f"{D}/sparse/{f}", constructor_dict={**DEFAULT_CLASS_MAP, "data.frame": lambda o, a: dict(o)})
def gen(name, seed=0):
    rng = np.random.default_rng(seed)
    if name == "pysr_toy": X = rng.standard_normal((100, 5)); return X, 2.5382 * np.cos(X[:, 3]) + X[:, 0] ** 2 - 0.5, "2.5382*cos(x3)+x0**2-0.5"  # PySR README example
    if name.startswith("nguyen"):
        k = int(name[6:]); f, lo, hi = NG.get(k) or NG2[k]; X = rng.uniform(lo, hi, (100, 1 if k in NG else 2)); ns = dict(np.__dict__, x=X[:, 0], x0=X[:, 0], x1=X[:, -1])
        return X, eval(f.replace("sqrt", "np.sqrt").replace("sin", "np.sin").replace("cos", "np.cos").replace("log", "np.log"), {"np": np} | ns), re.sub(r"\bx\b", "x0", f) if k in NG else f
    rhs, truth, s0, T = ODE[name]; t = np.arange(0, T, 0.01); X = solve_ivp(rhs, (0, T), s0, t_eval=t, rtol=1e-10, atol=1e-10).y.T
    return X, np.array([rhs(0, s) for s in X]).reshape(len(X), -1), truth
def load(name):
    if name in NAMES:
        d = pd.read_csv(f"{D}/srbench/{name}/{name}.tsv.gz", sep="\t"); cols = [c for c in d.columns if c != "target"]
        truth = re.findall(r"^ {4}\S+\s*=\s*(.*)$", open(f"{D}/srbench/{name}/metadata.yaml").read(), re.M)[0].replace("^", "**")
        return d[cols].values, d["target"].values, truth, dict(group="srbench", cols=cols, n=len(d), p=len(cols))
    if name == "riboflavin": r = rda("riboflavin.RData")["riboflavin"]; return r["x"], r["y"], None, dict(group="sparse", n=71, p=4088, note="y = log riboflavin production rate")
    if name.startswith("susie_trait"):  # real genotypes (Wang et al. 2020), simulated phenotypes; truth = nonzero true_coef of the trait
        r = rda("N3finemapping.RData")["N3finemapping"]; k = int(name[-1]); b = r["true_coef"][:, k]; return r["X"], r["Y"][:, k], b, dict(group="sparse", n=574, p=1001, causal=np.flatnonzero(b).tolist())
    if name == "prostate": r = rda("prostate.rda")["Prostate"]; c = [k for k in r if k != "lpsa"]; return np.column_stack([r[k] for k in c]), r["lpsa"], None, dict(group="sparse", cols=c, n=97, p=8)
    if name == "diabetes": rd = lambda f: pd.read_csv(f"{D}/sparse/{f}.csv.gz", sep=r"\s+", header=None).values; return rd("diabetes_data_raw"), rd("diabetes_target")[:, 0], None, dict(group="sparse", n=442, p=10, note="raw (unscaled) columns age sex bmi bp s1-s6")
    if name.startswith("ctr23_"):  # OpenML arff; nominal columns -> category codes; the OpenML default target
        r = CTR[CTR.name == name[6:]].iloc[0]; t = open(f"{D}/openml/{r.data_id}.arff", errors="replace").read(); h, body = re.split(r"(?im)^@data\s*$", t)  # arff: pandas on the @data block
        cols = [m.group(1).strip("'\"") for m in re.finditer(r"(?im)^@attribute\s+('[^']*'|\"[^\"]*\"|\S+)", h)]; d = pd.read_csv(io.StringIO(body), names=cols, na_values="?", quotechar="'", skipinitialspace=True)
        d = d.apply(lambda c: pd.factorize(c)[0] if c.dtype == object or str(c.dtype).startswith("str") else c).fillna(0.)  # nominal -> codes; missing -> 0 (Moneyball, fps_benchmark)
        return d.drop(columns=r.target).values.astype(float), d[r.target].values.astype(float), None, dict(group="ctr23", n=r.n, p=r.p, data_id=int(r.data_id))
    if name.startswith("pmlb_"): d = pd.read_csv(f"{D}/pmlb/{name[5:]}/{name[5:]}.tsv.gz", sep="\t"); return d.drop(columns="target").values, d["target"].values, None, dict(group="pmlb_bb", n=len(d), p=d.shape[1] - 1)
    if name.startswith("uci_"):
        z = zipfile.ZipFile(f"{D}/uci/{name[4:]}.zip"); f = {"yacht": "yacht_hydrodynamics.data", "auto_mpg": "auto-mpg.data"}[name[4:]]
        d = pd.read_csv(io.BytesIO(z.read(f)), sep=r"\s+", header=None, na_values="?", usecols=range(7 if name[4:] == "yacht" else 8)).dropna(); a = d.values  # auto_mpg: mpg first, car name dropped, rows with missing horsepower dropped
        return (a[:, :-1], a[:, -1], None, dict(group="uci", n=len(a), p=a.shape[1] - 1)) if name[4:] == "yacht" else (a[:, 1:], a[:, 0], None, dict(group="uci", n=len(a), p=7))
    X, y, truth = gen(name); return X, y, truth, dict(group="generated", n=len(X), p=X.shape[1], seed=0)
GEN = ["pysr_toy"] + [f"nguyen{k}" for k in list(NG) + list(NG2)] + list(ODE)
NEW = [f"ctr23_{n}" for n in CTR.name] + [f"pmlb_{n}" for n in BB] + [f"uci_{n}" for n in UCI]
NAN = ["pmlb_auto_insurance_losses", "pmlb_auto_insurance_price"]  # PMLB files with NaN features (9 and 14 cells): kept as published
ALL = NEW + NAMES + ["riboflavin", "susie_trait0", "susie_trait1", "prostate", "diabetes"] + GEN
def manifest():
    m = {"files": {f: sha(f"{D}/{f}") for f in sorted(URL)} | {f: sha(f"{D}/{f}") for f in FILES if f not in URL}, "url": URL,
         "generated_sha256_of_X_y_bytes": {n: hashlib.sha256(np.ascontiguousarray(gen(n)[0]).tobytes() + np.ascontiguousarray(gen(n)[1]).tobytes()).hexdigest() for n in GEN}, "numpy": np.__version__}
    json.dump(m, open(f"{D}/manifest.json", "w"), indent=1)
def holdout():  # none of the datasets here (names, file hashes) may be in the frozen holdout manifest f88a9b1d
    raw = os.popen("git show origin/holdout:data/holdout/manifest.json").read(); assert hashlib.sha256(raw.encode()).hexdigest().startswith("f88a9b1d"); h = json.loads(raw)
    names = {d["name"] for d in h["datasets"]}; hs = {d["sha256"] for d in h["datasets"]}; mine = {sha(f"{D}/{f}") for f in URL}
    assert not names & set(ALL) and not hs & mine; print("no overlap with", len(names), "holdout sets,", len(mine), "files hashed")
def check():
    m = json.load(open(f"{D}/manifest.json")); assert all(sha(f"{D}/{f}") == h for f, h in m["files"].items()); assert m["numpy"] == np.__version__
    for n in ALL: X, y, t, meta = load(n); assert len(X) == len(y) and (np.isfinite(X).all() and np.isfinite(y).all() or n in NAN), n
    print("ok", len(ALL), "datasets")
if __name__ == "__main__": globals()[sys.argv[1]]()
