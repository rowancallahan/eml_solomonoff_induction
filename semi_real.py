"""Semi-synthetic sets: inputs of a measured development set, a planted law of the auditor's family, noise from real residuals. Definition and marks: notes/semi_real.md.
Same interface as family.py (draw, value, F), so family_grade.py grades it: FAMILY=semi_real. usage: python semi_real.py donors   (env FAMILY_DIR = the auditor's family.py; SEMI_BASE = first seed of the block)
seed = SEMI_BASE + 4 * law + arm; the 4 arms of a law share table, rows, law and noise variance."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, zlib, collections, numpy as np; sys.path.append(os.environ["FAMILY_DIR"]); import family as A
from family import F, value, KINDS, SHARE, CELL
from real_table import SIM
ARMS = ("normal", "shape", "shape_ours", "shape_uneven"); BASE = int(os.environ.get("SEMI_BASE", 0)); SALT = 20261224; DONORS = "results/semi_donors.npz"
NEW = set(json.load(open("data/real_split.json"))["development"]["wide"]) | {n for g in ("mid", "small") for n in json.load(open("data/real_split.json"))["development"][g]} | {e["name"] for e in json.load(open("data/real_sets/extra.json"))}
TABLES = sorted(NEW | {t["set"] for t in json.load(open("results/real_tags.json"))} - SIM)
PERMUTE = bool(os.environ.get("PERMUTE"))
def table(n):
    if n in NEW: import real_sets as S; return S.load(n)[:2]
    import real_cv as C; return C.data(n)
def donors():  # held-out residuals of the five folds: rank of the prediction, residual / sd; from boosting and from our equation. Needs 200 rows, 20 distinct y, finite predictions
    import subprocess; D = {}
    for n in TABLES: p = subprocess.run([sys.executable, "-W", "ignore", __file__, "donor", n], capture_output=True, text=True, check=True); D |= {f"{n}|{k}": np.array(v) for k, v in json.loads(p.stdout.split("ROW ")[1]).items()}
    np.savez_compressed(DONORS, **D); print(len({k.split("|")[0] for k in D}), "donors of", len(TABLES), "tables")
def donor(n):
    y = table(n)[1]
    if len(y) < 200 or len(np.unique(y)) < 20: print("ROW {}"); return
    from scipy.stats import rankdata; D = __import__("real_new" if n in NEW else "real_cv"); R = [r for r in __import__("real_new_report" if n in NEW else "real_cv_report").rows() if r["dataset"] == n and r["split"][0] == "f" and r["status"] == "ok"]; o = {}
    for m in ("gbm", "ours"):
        Q = [r for r in R if r["method"] == m]; assert len(Q) == 5, (n, m, len(Q)); G = []
        for r in Q:
            X, y, Z, z = D.split(n, r["split"]); p = np.array(r["out"][m]["pred"], float)
            if np.isfinite(p).all(): e = z - p; G.append(np.c_[rankdata(p) / (len(p) + 1), e / e.std()])
        G = np.concatenate(G); G = G[np.argsort(G[:, 0], kind="stable")]; G[:, 1] = (G[:, 1] - G[:, 1].mean()) / G[:, 1].std(); o[m] = G.tolist()
    print("ROW " + json.dumps(o))
def draw(seed):
    law, arm = divmod(seed - BASE, 4); assert law >= 0 and (not 847_000 <= seed < 847_624 or os.environ.get("FROZEN")), "sealed block"; rng = np.random.default_rng([BASE, law, SALT]); n = TABLES[law % len(TABLES)]; X, _ = table(n); X = X[rng.permutation(len(X))]; X = X[:, X[:int(.7 * len(X))].std(0) > 0]; Nt = int(.7 * len(X)); X, Xt = X[:Nt], X[Nt:]; p = X.shape[1]; W = np.r_[X, Xt]
    sd = W.std(0); many = np.array([len(np.unique(c)) >= 10 for c in W.T]); pos = W.min(0) > 0; use = [int(j) for j in rng.permutation(p) if 1 / 50 <= np.mean(W[:, j] != np.median(W[:, j]))]  # an input that is constant on all but 2% of the rows carries no findable term
    cell = CELL[int(rng.integers(20))]; big = min(40, len(use) // 2, Nt // 4); k = 0 if cell == "N" else int(rng.integers(10, big + 1)) if big >= 10 and rng.random() < (1 / 3 if cell == "L" else 1 / 6) else int(rng.integers(1, min(8, len(use) // 2 + 1, Nt // 8) + 1)); m = 0 if cell == "L" else int(rng.integers(1, 4))
    lin = use[:k]; T = [dict(kind="lin", inputs=[j], w=None) for j in lin]; one = [j for j in use if many[j]]; ok = [q for q in KINDS if (q == "inter" and len(use) > 1) or (q in ("square", "cube", "sin", "cos") and one) or (q == "log" and any(pos[one])) or (q == "ratio" and sum(pos[one]) and len(one) > 1)]; sh = np.array([SHARE[KINDS.index(q)] for q in ok]); have = set()
    for _ in range(200):
        if len(T) == k + m: break
        q = str(rng.choice(ok, p=sh / sh.sum())); pool = [j for j in (use if q == "inter" else one) if q != "log" or pos[j]]; pick = lambda P: int(rng.choice([j for j in P if j in lin] or P)) if rng.random() < .5 else int(rng.choice(P)); J = [pick(pool)]
        if q in ("inter", "ratio"): J.append(pick([j for j in pool if q == "inter" or pos[j]]))
        J = sorted(J) if q == "inter" else J
        if len(set(J)) < len(J) or (q, *J) in have: continue
        t = dict(kind=q, inputs=J, w=float(f"{rng.uniform(1, 3) / sd[J[0]]:.3g}") if q in ("sin", "cos") else None); v = value(t, W); have.add((q, *J))
        if np.isfinite(v).all() and v.std() > 1e-9 * (1 + abs(v.mean())): T.append(t)
    m = len(T) - k; assert T
    for t in T: e = float(np.exp(rng.uniform(np.log(.1), 0)) * rng.choice([-1, 1])); t["b"] = float(f"{e / value(t, W).std():.4g}"); t["effect"] = round(e, 3)
    g = lambda Z: sum(t["b"] * value(t, Z) for t in T); s = float(g(W).std()); assert s > 1e-3; noise = float(rng.choice([.1, .3, 1.])); c = float(f"{rng.uniform(-2, 2) * s:.4g}") - float(f"{g(W).mean():.4g}"); D = np.load(DONORS); names = sorted({q.split("|")[0] for q in D.files} - {n}); dn = str(rng.choice(names))
    if PERMUTE:  # control: the same law and the same absolute noise on columns permuted one by one, within the fitted and within the held-out rows: margins stay, correlation goes. Drawn again if a planted term is constant on the grading rows
        for k in range(20):
            r3 = np.random.default_rng([BASE, law, SALT, 99, k]); P1, P2 = (np.column_stack([r3.permutation(q) for q in Z.T]) for Z in (X, Xt))
            if all(value(t, P1).std() > 0 and value(t, P2[:600]).std() > 0 for t in T) or law in (3, 80, 118): break
        else: assert 0, (law, "a term is constant in 20 permutations")
        X, Xt = P1, P2
    f = c + g(X); r2 = np.random.default_rng([BASE, law, arm, SALT]); a = ARMS[arm]; G = D[f"{dn}|{'ours' if a == 'shape_ours' else 'gbm'}"]
    if a == "normal": e = r2.standard_normal(Nt)
    elif a == "shape_uneven": h = max(10, len(G) // 40); q = (np.argsort(np.argsort(f, kind="stable")) + .5) / Nt; e = G[np.clip((q * len(G)).astype(int) + r2.integers(-h, h + 1, Nt), 0, len(G) - 1), 1]
    else: e = G[r2.integers(len(G), size=Nt), 1]
    for i, t in enumerate(T):  # detectable: the part of the term that the constant, the other terms and a straight line in its own inputs do not explain
        B = np.c_[np.ones(Nt), np.column_stack([value(u, X) for j, u in enumerate(T) if j != i] + ([] if t["kind"] == "lin" else [X[:, j] for j in t["inputs"]]) + [np.zeros(Nt)])]; B = B / np.maximum(np.linalg.norm(B, axis=0), 1e-300); v = value(t, X); v = v - v.mean(); r = v - B @ np.linalg.lstsq(B, v, rcond=1e-10)[0]
        M = p * (p - 1) / 2 if len(t["inputs"]) == 2 else p; t["t"] = round(abs(t["b"]) * float(np.linalg.norm(r)) / (noise * s), 2); t["seen"] = bool(t["t"] > np.sqrt(2 * np.log(max(M, 1))) + 2)
    return dict(X=X, y=f + noise * s * e, Xt=Xt, ft=c + g(Xt), Xe=Xt, fe=c + g(Xt), truth="", meta=dict(seed=seed, cell=cell, p=p, N=Nt, k=k, m=m, rho=None, noise=noise, sd=noise * s, c=c, terms=T, table=n, donor=dn, arm=a, law=law))
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "donors": donors()
    if c == "donor": donor(sys.argv[2])
