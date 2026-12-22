"""Scores only: truth structure and both gate_ab arms' answers on the 46 Poisson-scored draws, under Poisson and under negbin.  usage: WT=dir python nb2_score.py
WT/nb2 = f258d6a + notes/patches/negbin_family.patch. Answers: results/diag_nb_fits{,_rest}.pkl. -> results/nb2_score.jsonl
Each candidate: best of the fixed starts and a warm start (answers: their constants; truth: the noiseless fit). err = capped MSE (in, ex averaged), a property of the answer."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, pickle, inspect, numpy as np
sys.path.insert(0, f"{os.environ['WT']}/nb2"); ROOT = os.path.dirname(os.path.abspath(__file__))
import infer, bench_rand as BR, rand_diag as RD
assert infer.__file__.startswith(os.environ["WT"]); np.seterr(all="ignore")
src = inspect.getsource(BR.draw); assert src.count("return dict(X=X,") == 1; ns = dict(vars(BR)); exec(src.replace("return dict(X=X,", "return dict(f=f, X=X,"), ns)
fits = pickle.load(open(f"{ROOT}/results/diag_nb_fits.pkl", "rb")) | pickle.load(open(f"{ROOT}/results/diag_nb_fits_rest.pkl", "rb"))
seeds = sorted({s for s, _ in fits}); assert len(seeds) == 46

def lp(m, top, trees, v):
    a = m.score(top, trees).lp; l = m.fit(top, trees, v[1 + len(trees):])[0]; return float(max(a, l + m.lprior(top, trees)))

def err(m, top, trees, v, D, med):
    out = []
    for Z, ft in ((D["Xt"], D["ft"]), (D["Xe"], D["fe"])):
        p = m.design(trees, v[1 + len(trees):], Z) @ v[:1 + len(trees)]; p = np.exp(p) if top else p
        out.append(min(1., float(((p - ft) ** 2).mean() / ((med - ft) ** 2).mean())) if np.isfinite(p).all() else 1.)
    return sum(out) / 2

with open(f"{ROOT}/results/nb2_score.jsonl", "w") as out:
    for s in seeds:
        D = ns["draw"](s); X, y = D["X"], D["y"]; M2 = infer.Model(D["Xt"], D["ft"], "poisson"); row = dict(seed=s, family=D["meta"]["noise_family"], N=len(y))
        truths = []
        for t, R in RD.truths(D["terms"], D["meta"]["fam"]):
            R = tuple(sorted(map(RD.G.canon, R), key=repr)); er, v, _ = RD.exact(M2, t, R)
            if er <= 1e-6: truths.append((t, R, v))
        for nz in ("poisson", "negbin"):
            m = infer.Model(X, y, nz); m.Pf = X[:48]; med = np.median(y)
            row[nz] = {a: dict(lp=lp(m, fits[s, a]["top"], fits[s, a]["trees"], fits[s, a]["v"]), err=err(m, fits[s, a]["top"], fits[s, a]["trees"], fits[s, a]["v"], D, med)) for a in ("base", "G")}
            row[nz]["truth"] = dict(lp=max((lp(m, t, R, v) for t, R, v in truths), default=None))  # None: no encoding of the truth fits the noiseless target
        out.write(json.dumps(row) + "\n"); out.flush(); print(s, row["family"], {nz: {a: c["lp"] and round(c["lp"], 1) for a, c in row[nz].items()} for nz in ("poisson", "negbin")}, flush=True)
R = [json.loads(l) for l in open(f"{ROOT}/results/nb2_score.jsonl")]
print("\n| draws | n (truth encodable) | likelihood | truth above both answers | truth above G | truth above base | G above base | err of the higher-scored answer |\n|" + "---|" * 8)
for nm, T in (("all", R), ("negative binomial", [r for r in R if r["family"] != "poisson"]), ("true Poisson", [r for r in R if r["family"] == "poisson"])):
    for nz in ("poisson", "negbin"):
        C = [r[nz] for r in T]; E = [c for c in C if c['truth']['lp'] is not None]
        print(f"| {nm} | {len(T)} ({len(E)}) | {nz} | {sum(c['truth']['lp'] > max(c['base']['lp'], c['G']['lp']) + .01 for c in E)} | {sum(c['truth']['lp'] > c['G']['lp'] + .01 for c in E)} | {sum(c['truth']['lp'] > c['base']['lp'] + .01 for c in E)} | {sum(c['G']['lp'] > c['base']['lp'] + 1 for c in C)} | {np.mean([max((c['base'], c['G']), key=lambda a: a['lp'])['err'] for c in C]):.4f} |")
print("\nfamily chosen per data set (the one whose best candidate scores higher), as the code picks families by evidence:")
for nm, T in (("negative binomial", [r for r in R if r["family"] != "poisson"]), ("true Poisson", [r for r in R if r["family"] == "poisson"])):
    pick = [max(("poisson", "negbin"), key=lambda z: max(c["lp"] for c in r[z].values() if c["lp"] is not None)) for r in T]; C = [r[z] for r, z in zip(T, pick)]; E = [c for c in C if c["truth"]["lp"] is not None]
    print(f"{nm}: n {len(T)} | picks negbin {pick.count('negbin')} | truth above both {sum(c['truth']['lp'] > max(c['base']['lp'], c['G']['lp']) + .01 for c in E)}, at least ties {sum(c['truth']['lp'] >= max(c['base']['lp'], c['G']['lp']) - .01 for c in E)} of {len(E)} | err of the chosen answer {np.mean([max((c['base'], c['G']), key=lambda a: a['lp'])['err'] for c in C]):.4f}")
