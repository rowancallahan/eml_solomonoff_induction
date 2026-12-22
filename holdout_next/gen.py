"""Sealed equation batches H1-H3: generator, manifest and hash check.  usage: python gen.py write|check|data H1 [H2 ...]
data writes the arrays to data/holdout_next/<batch>/*.npz (gitignored); a batch may only be opened under the rule in notes/holdout_next.md.
Conditions drawn per dataset from its own seed: N, SNR = sd(f)/sd(noise), noise (normal; lognormal where f > 0; Poisson where f > 0), constants (log-uniform, 5 digits)."""
import sys, os, json, re, hashlib, zlib, numpy as np
from multiprocessing import Pool
from collections import Counter
from overlap import NS
from forms import F
HERE = os.path.dirname(os.path.abspath(__file__)); SEED = dict(H1=910_000, H2=920_000, H3=930_000); NS_, SNR, SEEDS = (50, 200, 1000), (2, 5, 10, 50), 3
cls = lambda n: "outside" if F[n][4] in ("spec", "pw") else "hard" if F[n][4] else "in"
def make(name, irr, seed):  # -> arrays, info.  irr: number of irrelevant inputs (columns shuffled when > 0)
    s, box, K, kind, feat, src = F[name]; rng = np.random.default_rng(seed); k = [float(f"{np.exp(rng.uniform(np.log(a), np.log(b))):.5g}") for a, b in K]; d = len(box)
    box = list(box) + [tuple(np.sort(rng.uniform(0, 10, 2)).round(2)) for _ in range(irr)]; p = len(box); pos = rng.permutation(p) if irr else np.arange(p)  # law input j sits in column pos[j]
    e = re.sub(r"\bk(\d)", lambda m: repr(k[int(m[1])]), s); f = eval("lambda " + ", ".join(f"x{j}" for j in range(d)) + ": " + e, NS); truth = re.sub(r"\bx(\d)", lambda m: f"x{pos[int(m[1])]}", e)
    lo, hi = np.array([b[:2] for b in box], float).T; cap = np.array([b[2] if len(b) > 2 else np.inf for b in box]); he = np.minimum(hi + .25 * (hi - lo), cap)
    N, snr = int(rng.choice(NS_)), int(rng.choice(SNR)); Z = [rng.uniform(a, b, (n, p)) for n, a, b in ((N, lo, hi), (2000, lo, hi), (1000, np.where(he > hi, hi, lo), he))]  # inputs already at a physical limit are not extrapolated
    fx, ft, fe = (np.broadcast_to(f(*z.T[:d]), len(z)).astype(float) for z in Z); assert all(np.isfinite(a).all() for a in (fx, ft, fe)) and fx.std() > 0, name
    pos_f = min(fx.min(), ft.min(), fe.min()) > 0; noise = str(rng.choice(["normal"] + ["lognormal", "poisson"] * int(pos_f))); a = 1.
    if noise == "poisson": a = float(f"{snr ** 2 * fx.mean() / fx.var():.5g}"); fx, ft, fe = a * fx, a * ft, a * fe; truth = f"{a}*({truth})"  # counts with var(f) / mean(f) = snr^2
    y = {"normal": lambda: fx + fx.std() / snr * rng.standard_normal(N), "lognormal": lambda: fx * np.exp(fx.std() / fx.mean() / snr * rng.standard_normal(N)), "poisson": lambda: rng.poisson(fx).astype(float)}[noise]()
    inv = np.argsort(pos); X, Xt, Xe = (z[:, inv] for z in Z); r = lambda v: v.astype(np.float32).astype(float)  # y rounded to float32: hashes then do not depend on the last bit of exp / log
    return dict(X=X, y=r(y), Xt=Xt, ft=ft, Xe=Xe, fe=fe), dict(form=name, truth=truth, seed=seed, N=N, p=p, snr=snr, noise=noise, k=k, relevant=sorted(int(j) for j in pos[:d]))
def sha(A): return hashlib.sha256(b"".join(v.tobytes() for v in (A["X"], A["y"], A["Xt"], A["Xe"], A["ft"].astype(np.float32), A["fe"].astype(np.float32)))).hexdigest()
def one(j): A, i = make(*j); return i | dict(irrelevant=j[1], cls=cls(j[0]), feature=F[j[0]][4], kind="irrelevant" if j[1] else "linear" if F[j[0]][3] == "L" else "plain", source=F[j[0]][5], sha256=sha(A))
def jobs(b): P = json.load(open(f"{HERE}/plan.json"))[b]; assert len(P) == 40; return [(n, irr, SEED[b] + 10 * i + s) for i, (n, irr) in enumerate(P) for s in range(SEEDS)]
def build(b): return dict(batch=b, numpy=np.__version__, datasets=Pool(4).map(one, jobs(b)))
if __name__ == "__main__":
    for b in sys.argv[2:]:
        path = f"{HERE}/manifest_{b}.json"
        if sys.argv[1] == "write": assert not os.path.exists(path), "sealed: a manifest is written once"; json.dump(build(b), open(path, "w"), indent=0)
        if sys.argv[1] == "check":
            w = json.load(open(path)); g = json.loads(json.dumps(build(b))); assert w["numpy"] == g["numpy"], "numpy version differs"; bad = [i for i, (u, v) in enumerate(zip(w["datasets"], g["datasets"])) if u != v]; assert not bad and len(w["datasets"]) == len(g["datasets"]) == 120, bad
            D = w["datasets"]; C = lambda q: dict(sorted(Counter(d[q] for d in D).items(), key=str)); print("OK", b, len(D), "datasets reproduce |", *(f"{q} {C(q)}" for q in ("cls", "kind", "noise", "N", "snr")), "| manifest sha256", hashlib.sha256(open(path, "rb").read()).hexdigest())
        if sys.argv[1] == "data":
            o = f"{HERE}/../data/holdout_next/{b}"; os.makedirs(o, exist_ok=True)
            for m, j in zip(json.load(open(path))["datasets"], jobs(b)): A, _ = make(*j); assert sha(A) == m["sha256"]; np.savez(f"{o}/{m['seed']}.npz", **A)
