"""Real-data holdout R1 (rule: R1_RULE.md).  usage: python real.py fetch|write|check.   Raw files: data/holdout_next/R1_raw (gitignored, sha256 in the manifest); sealed arrays: data/holdout_next/R1/*.npz"""
import sys, os, io, re, json, hashlib, subprocess, warnings, numpy as np, pandas as pd
from scipy.stats import spearmanr
from cand import CAND
warnings.simplefilter("ignore"); HERE = os.path.dirname(os.path.abspath(__file__)); RAW, OUT, MAN = f"{HERE}/../data/holdout_next/R1_raw", f"{HERE}/../data/holdout_next/R1", f"{HERE}/manifest_R1.json"
G, API = "https://raw.githubusercontent.com", "https://www.openml.org"; RD = f"{G}/wch/r-source/trunk/src/library/datasets/data"; PM = "https://media.githubusercontent.com/media/EpistasisLab/pmlb/master/datasets"
NOORIGIN = {40601: "description has no origin", 43463: "description says the origin is unknown"}  # rule (c), judged from the descriptions
def rnum(t, col): return np.array([float(v) for v in re.search(rf"\b{col}\s*=\s*c\(([^)]*)\)", t)[1].split(",")])  # a numeric vector in an R source file
def rcols(f, *c): t = open(f"{RAW}/{f}").read(); return [rnum(t, k) for k in c]
def rda(f, k): import rdata; return rdata.read_rda(f"{RAW}/{f}")[k]
def exo():
    d = pd.read_csv(f"{RAW}/exo.csv").rename(columns=lambda c: c.strip("# ")); d = d[(d["binaryflag"] == 0) & d["list"].eq("Confirmed planets")]; return d[["semimajoraxis", "hoststar_mass", "period"]].apply(pd.to_numeric).dropna().drop_duplicates().values.T
def tsv(f): d = pd.read_csv(f"{RAW}/{f}", sep="\t"); return d.values.T
LAW = {  # name: (file, url, loader -> inputs..., y;  input names and units; y; main input; accepted form; citation; note)
 "Kepler third law, exoplanets": ("exo.csv", f"{G}/OpenExoplanetCatalogue/oec_tables/master/comma_separated/open_exoplanet_catalogue.txt", exo, ["semi-major axis [AU]", "stellar mass [Msun]"], "period [d]", 0, "k0*x0**1.5/x1**.5", "Rein 2012, arXiv:1211.7121 (Open Exoplanet Catalogue)", "in many entries the semi-major axis was itself derived from period and stellar mass with this law, so this set tests recovery under rounding and catalogue error, not the law"),
 "Vapour pressure of mercury": ("pressure.R", f"{RD}/pressure.R", lambda: rcols("pressure.R", "temperature", "pressure"), ["temperature [C]"], "pressure [mmHg]", 0, "exp(k0 - k1/(x0 + 273.15))", "Weast 1973, CRC Handbook of Chemistry and Physics; McNeil 1977, Interactive Data Analysis", ""),
 "Michaelis-Menten, Puromycin-treated enzyme": ("Puromycin.R", f"{RD}/Puromycin.R", lambda: [rcols("Puromycin.R", "conc")[0][:12], rcols("Puromycin.R", "vel")[0][:12]], ["substrate [ppm]"], "rate [counts/min^2]", 0, "k0*x0/(k1 + x0)", "Treloar 1974; Bates & Watts 1988, A1.3", ""),
 "Brain-body allometry": ("mammals.rda", f"{G}/cran/MASS/master/data/mammals.rda", lambda: rda("mammals.rda", "mammals").values.astype(float).T, ["body mass [kg]"], "brain mass [g]", 0, "k0*x0**k1", "Allison & Cicchetti 1976, Science 194:732; Weisberg 1985", ""),
 "Timber volume": ("trees.R", f"{RD}/trees.R", lambda: rcols("trees.R", "Girth", "Height", "Volume"), ["diameter [in]", "height [ft]"], "volume [ft^3]", 0, "k0*x0**2*x1", "Ryan, Joiner & Ryan 1976, Minitab Student Handbook; Atkinson 1985", ""),
 "Hubble law": ("hubble.rda", f"{G}/cran/gamair/master/data/hubble.rda", lambda: rda("hubble.rda", "hubble")[["x", "y"]].values.astype(float).T, ["distance [Mpc]"], "velocity [km/s]", 0, "k0*x0", "Freedman et al. 2001, ApJ 553:47", ""),
 "Immunoassay calibration": ("DNase.R", f"{RD}/DNase.R", lambda: rcols("DNase.R", "conc", "density"), ["DNase [ng/ml]"], "optical density", 0, "k0/(1 + (k1/x0)**k2)", "Davidian & Giltinan 1995, sec. 5.2.4", "runs pooled"),
 "Two-compartment elimination": ("Indometh.R", f"{RD}/Indometh.R", lambda: rcols("Indometh.R", "time", "conc"), ["time [h]"], "plasma concentration [ug/ml]", 0, "k0*exp(-k1*x0) + k2*exp(-k3*x0)", "Kwan et al. 1976, J. Pharmacokinet. Biopharm. 4:255", "subjects pooled"),
 "Stopping distance": ("cars.R", f"{RD}/cars.R", lambda: rcols("cars.R", "speed", "dist"), ["speed [mph]"], "distance [ft]", 0, "k0*x0 + k1*x0**2", "Ezekiel 1930, Methods of Correlation Analysis", ""),
 "Period-luminosity relation": ("leavitt.tsv.gz", f"{PM}/first_principles_leavitt/first_principles_leavitt.tsv.gz", lambda: tsv("leavitt.tsv.gz"), ["log10 period [d]"], "magnitude", 0, "k0 - k1*x0", "Leavitt & Pickering 1912, Harvard Circ. 173", "digitised, maxima and minima pooled; the file is part of PMLB")}
def sha(b): return hashlib.sha256(b).hexdigest()
order = sorted(CAND, key=lambda d: sha(CAND[d].encode()))
def get(u, o): subprocess.run(["curl", "-sSL", "-f", "-m", "120", "-o", o, u], check=True)
def fetch():
    os.makedirs(RAW, exist_ok=True)
    for f, u, *_ in LAW.values(): os.path.exists(f"{RAW}/{f}") or get(u, f"{RAW}/{f}")
    for d in order:
        j = f"{RAW}/{d}.json"; os.path.exists(j) or get(f"{API}/api/v1/json/data/{d}", j); m = json.load(open(j))["data_set_description"]; a = f"{RAW}/{d}.arff"; os.path.exists(a) or get(f"{API}/data/v1/download/{m['file_id']}", a)
def arff(d):  # -> X, y, input names, target | reason for rejection
    m = json.load(open(f"{RAW}/{d}.json"))["data_set_description"]; t = m.get("default_target_attribute"); h, b = re.split(r"(?im)^@data\s*$", open(f"{RAW}/{d}.arff", errors="replace").read(), maxsplit=1)
    A = [(q[1].strip("'\""), q[2]) for q in re.finditer(r"(?im)^@attribute\s+('[^']*'|\"[^\"]*\"|\S+)\s+(.*)$", h)]; cols = [c for c, _ in A]
    if d in NOORIGIN: return "c: " + NOORIGIN[d]
    if t not in cols: return "b: no single default target"
    if any(not re.match(r"(?i)\s*(numeric|real|integer)", k) for _, k in A): return "a: not numeric"
    D = pd.read_csv(io.StringIO(b), names=cols, na_values="?", skipinitialspace=True, comment="%").astype(float).dropna(); y = D[t].values; X = D.drop(columns=t); X = X.loc[:, X.nunique() > 1]
    if len(y) < 200 or not 1 <= X.shape[1] <= 50: return f"a: N = {len(y)}, p = {X.shape[1]}"
    if len(np.unique(y)) < 20: return f"b: {len(np.unique(y))} distinct target values"
    if max(abs(spearmanr(X[c], y)[0]) for c in X) > .999: return "f: copy of the target"
    if D.duplicated().mean() > .5: return "f: duplicated rows"
    return X.values, y, list(X.columns), t
def split(X, y, main, seed):  # -> 3 rows of codes: 0 train, 1 in-range test, 2 extrapolation (top 20% of the main input)
    n = len(y); ex = X[:, main] > np.quantile(X[:, main], .8, method="lower"); assert 0 < ex.sum() < n / 2; I = np.flatnonzero(~ex); S = np.full((3, n), 2, np.int8)
    for s in range(3): q = np.random.default_rng(seed + s).permutation(I); k = round(.25 * len(q)); S[s, q[:k]] = 1; S[s, q[k:]] = 0
    return S
def build():
    man, arr, rej, fam = [], {}, {}, 0
    def add(name, X, y, main, seed, **k):
        S = split(X, y, main, seed); X, y = np.ascontiguousarray(X, float), np.ascontiguousarray(y, float); assert np.isfinite(X).all() and np.isfinite(y).all() and X.shape == (len(y), len(k["inputs"])); f = f"R1_{len(man):02d}.npz"; arr[f] = dict(X=X, y=y, split=S)
        man.append(dict(name=name, file=f, seed=seed, n=len(y), p=X.shape[1], main=k["inputs"][main], n_train=int((S[0] == 0).sum()), n_test=int((S[0] == 1).sum()), n_extrap=int((S[0] == 2).sum()), sha256=sha(X.tobytes() + y.tobytes() + S.tobytes()), **k))
    for d in order:
        if fam == 18: break
        r = arff(d)
        if isinstance(r, str): rej[CAND[d]] = r; continue
        X, y, c, t = r; seed = 940_000 + 10 * len(man); N0 = len(y)
        if N0 > 2000: i = np.sort(np.random.default_rng(seed + 9).choice(N0, 2000, replace=False)); X, y = X[i], y[i]
        rho = [abs(spearmanr(X[:, j], y)[0]) if len(np.unique(X[:, j])) >= 10 else -1 for j in range(X.shape[1])]; fam += 1
        add(CAND[d], X, y, int(np.argmax(rho)), seed, part="regression", inputs=c, target=t, n_source=N0, url=f"{API}/d/{d}", raw_sha256=sha(open(f"{RAW}/{d}.arff", "rb").read()))
    for n, (f, u, load, xs, yn, main, law, cite, note) in LAW.items(): *X, y = load(); assert len(y) >= 12; add(n, np.column_stack(X), np.asarray(y), main, 940_000 + 10 * len(man), part="law", inputs=xs, target=yn, n_source=len(y), url=u, raw_sha256=sha(open(f"{RAW}/{f}", "rb").read()), accepted_form=law, citation=cite, note=note)
    return dict(batch="R1", numpy=np.__version__, rejected=rej, datasets=man), arr
if __name__ == "__main__":
    if sys.argv[1] == "fetch": fetch()
    if sys.argv[1] == "write": assert not os.path.exists(MAN), "sealed"; m, A = build(); os.makedirs(OUT, exist_ok=True); [np.savez_compressed(f"{OUT}/{f}", **a) for f, a in A.items()]; json.dump(m, open(MAN, "w"), indent=0)
    if sys.argv[1] == "check":  # the sealed arrays always; the way from the raw files when they are there
        m = json.load(open(MAN)); D = m["datasets"]
        for d in D: z = np.load(f"{OUT}/{d['file']}"); assert sha(z["X"].tobytes() + z["y"].tobytes() + z["split"].tobytes()) == d["sha256"], d["file"]
        raw = os.path.isdir(RAW)
        if raw: g = json.loads(json.dumps(build()[0])); assert g == m, "rebuild from the raw files differs"
        print("OK R1", len(D), "datasets", {p: sum(d["part"] == p for d in D) for p in ("regression", "law")}, "| rebuilt from raw files:", raw, "| rejected", len(m["rejected"]), "| manifest sha256", sha(open(MAN, "rb").read()))
