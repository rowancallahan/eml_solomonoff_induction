"""Grammar-pricing ablation of the macro grammar (macro_eml.py): same library, search, scoring; only the PRIOR BITS of the macros change.
  base : chosen bits (macro_eml.BITS)        eml : every macro priced by its EML expansion (Lean-proven template / K), arguments x multiplicity
  std  : conventional SR grammar {+,-,*,/,exp,log,pow,sqrt,sin,cos}: nsym symbols x log2(11 + p) bits (sq = pow+const, inv = div+1, ...)
  flat : every library column costs the same (12 bits).      (d) pure EML = bench_classic 'wide' / bench_wide 'enum' (existing jsonl)
usage: python grammar_ablation.py run SUITE VARIANT > results/gram_SUITE_VARIANT.jsonl   (SUITE: classic | wide | autofe)
       python grammar_ablation.py report      (tables + flips -> notes/grammar_ablation.md input);  python grammar_ablation.py plot"""
import sys, os, json, time, numpy as np
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import macro_eml as M, bench_classic as C, bench_wide as BW

NSYM = dict(sq=2, cube=2, inv=2, neg=2)  # pow+const, pow+const, div+1, sub 0 / mul -1; everything else is one symbol
GRAMMAR = M.grammar
V = {}  # current variant tables: fixed bits per op, argument multiplicities, leaf i, column cap

def set_variant(v, p):
    q = np.log2(p + 1); lf = 1 + q  # EML leaf '1' costs 1 + log2(p+1) bits, an 'E' costs 1 bit (macro_table)
    fixed, mult = dict(M.BITS), {u: (1,) * (1 if u in M.U else 2) for u in list(M.U) + list(M.B2)}
    ib = M.IBITS
    if v == "eml":
        for m, t in M.MACRO_EML.items():
            fixed[m] = t.count("E") + t.replace("{a}", "").replace("{b}", "").count("1") * lf
            mult[m] = tuple(t.count(k) for k in ("{a}", "{b}") if "{b}" in t or k == "{a}")
        for m, (K, _) in M.TRIG_EML.items(): fixed[m], mult[m] = (K - 1) / 2 + (K + 1) / 2 * lf, (2,)  # e^{ix} and e^{-ix}
        ib = 41 + 42 * lf  # i: EML tree K = 83
    if v == "std":
        fixed = {m: NSYM.get(m, 1) * np.log2(11 + p) for m in fixed}; ib = np.log2(11 + p)
    V.update(variant=v, fixed=fixed, mult=mult, ib=ib)
    d = 0 if v == "flat" else fixed["ln"] - M.BITS["ln"]  # the ln column wrapper is the ln macro
    M.WRAP.update(id=0.0, ln=1.0 + d, lnc=3.0 + d) if v != "flat" else M.WRAP.update(id=0., ln=0., lnc=0.)
    M.grammar = GRAMMAR  # noconst: base pricing, no inner constants c*x / ln(G + c) (prior 2^-2000 = excluded); linear coefficients stay free
    if v == "noconst": M.WRAP["lnc"] = 2000.; M.grammar = lambda p, trig=True: [e for e in GRAMMAR(p, trig) if M.ncon(e) == 0]

def bits(e, p):
    if V["variant"] == "flat": return 12.0
    if e[0] == "i": return V["ib"]
    if e[0] in ("x", "cx", "ix"): return 1 + np.log2(p) + (M.CBITS if e[0] != "x" else 0) + (V["ib"] if e[0] == "ix" else 0)
    return V["fixed"][e[0]] + sum(m * bits(c, p) for m, c in zip(V["mult"][e[0]], e[1:]))
M.bits = bits
from fractions import Fraction  # np.log2 crashes on python ints > 2^63 (huge snapped rationals from degenerate fits): same value via math.log2
import math, wide_eml as W
W.rat_bits = lambda r: 1 + 2 * math.log2(abs(Fraction(r).numerator) + 1) + 2 * math.log2(Fraction(r).denominator)

def tup(e): return tuple(tup(c) if isinstance(c, list) else c for c in e)
def cols_bits(cols, p): return [bits(c[1], p) + M.WRAP[c[0]] for c in cols]  # same as library(): bits(e) + WRAP[kind]

def data(suite, name, lvl, seed):
    if suite == "classic": return C.data(name, lvl, seed)
    if suite == "wide": return BW.data(name, lvl, seed)
    import bench_autofe as A  # name = truth, lvl = (p, N, snr)
    p, N, snr = lvl; X, y, Xt, ft, yt, fam, true = A.sim(name, p, N, snr, seed); return X, y, Xt, ft

def pure(X, y, Xg, fg, mono):  # (d) pure EML, as bench_classic.run_wide (mono = 0: no weighted monomial units)
    import wide_eml as W
    lib = W.library(X, 3 if X.shape[1] == 1 else 2, mono=min(mono, X.shape[1])); K = len(lib["trees"])
    post, _ = W.posterior(X, y, lib, B=min(200, K * (K - 1) // 4)); mu, term = W.refit(post[0], lib, Xg, fg)
    return mu, term, str(W.to_sympy(post[0], lib, X.shape[1]))

def job(a):
    suite, v, name, lvl, seed = a; X, y, Xg, fg = data(suite, name, lvl, seed); p = X.shape[1]; t = time.time()
    close = BW.close if suite == "wide" else C.close
    if v.startswith("pure"):
        mu, term, ex = pure(X, y, Xg, fg, 0 if v == "pure0" else 3)
        return json.dumps(dict(suite=suite, variant=v, target=name, level=str(lvl), seed=seed, p=p, secs=round(time.time() - t, 1),
                               recovered=close(mu, fg, term), exact_fit=close(mu, fg), false_terms=int(term <= 1e-6), expr=ex))
    set_variant(v, p)
    post = M.posterior(X, y); d = post[0]; mu, term, z = M.refit(d, Xg, fg); k = 1 + len(d["cols"]); sizes = []
    for j, col in enumerate(d["cols"]):  # contribution of each column in the noiseless refit, relative to std f
        n = M.ncol(col); sizes.append(abs(z[1 + j]) * np.std(M.evcol(col, Xg, z[k:k + n]).real) / np.std(fg)); k += n
    return json.dumps(dict(suite=suite, variant=v, target=name, level=str(lvl), seed=seed, p=p, secs=round(time.time() - t, 1),
        recovered=close(mu, fg, term), exact_fit=close(mu, fg), ncols=len(sizes), false_terms=int(sum(s < 1e-6 for s in sizes)),
        expr=M.formula(d), top=[dict(score=float(e["score"]), lp=float(e["lp"]), mass=float(e["mass"]), link=e["link"], fixed=len(e["fixed"]),
                                     nfree=len(e["z"]) - len(e["fixed"]), cols=[[c[0], c[1]] for c in e["cols"]], expr=M.formula(e)) for e in post[:3]]))

def jobs(suite, v):
    if suite == "classic": return [(suite, v, n, l, s) for s in range(3) for l in C.LVL for n in C.T]
    if suite == "wide": return [(suite, v, n, l, s) for s in range(3) for l in ("rel", "abs") for n in BW.T]
    import bench_autofe as A  # p = 5 only (the macro grammar has <= 4 columns), Gaussian truths only, 3 seeds
    return [(suite, v, n, (5, N, snr), s) for s in range(3) for N in (200,) for snr in (10, 2) for n in A.TRUTHS if n != "poisson-size"]  # N = 1000 needs > 3 GB per worker: N = 200 only

VARS = ["base", "eml", "std", "flat", "noconst", "pure", "pure0"]
def load(suite):
    R = {v: {(r["target"], r["level"], r["seed"]): r for r in map(json.loads, open(f"results/gram_{suite}_{v}.jsonl"))}
         for v in VARS if os.path.exists(f"results/gram_{suite}_{v}.jsonl")}
    keys = set.intersection(*[set(r) for r in R.values()]); return R, sorted(keys)

def report(suite):
    R, keys = load(suite); vs = list(R); print(f"\n### {suite}: {len(keys)} runs common to all variants {vs}\n")
    print("| variant | recovered | exact fit but extra zero term | runs with a false term | median s |\n|---|---|---|---|---|")
    for v in vs:
        r = [R[v][k] for k in keys]
        print(f"| {v} | {sum(x['recovered'] for x in r)} | {sum(x['exact_fit'] and not x['recovered'] for x in r)} | {sum(x['false_terms'] > 0 for x in r)} | "
              f"{np.median([x['secs'] for x in r]):.0f} |")
    T = sorted({k[0] for k in keys}); print("\n| target | " + " | ".join(vs) + " |\n|---|" + "---|" * len(vs))
    for t in T:
        n = {v: sum(R[v][k]["recovered"] for k in keys if k[0] == t) for v in vs}
        if len(set(n.values())) > 1: print(f"| {t} (/{sum(k[0] == t for k in keys)}) | " + " | ".join(str(n[v]) for v in vs) + " |")
    print("\nflips vs base (one example run per target and variant; dloglik = loglik+Occam(C) - (T), prior bits under the variant's pricing)\n")
    print("| target | run | variant | truth T (recovered by) | competitor C (top of failing) | dloglik C-T | bits T / C (variant) | bits T / C (base) |\n|---|---|---|---|---|---|---|---|")
    for v in [x for x in vs if x in ("eml", "std", "flat", "noconst")]:
        seen = set()
        for k in keys:
            a, b = R["base"][k], R[v][k]
            if a["recovered"] == b["recovered"] or (k[0], a["recovered"]) in seen: continue
            seen.add((k[0], a["recovered"])); T, Cc = (a, b) if a["recovered"] else (b, a); p = T["p"]
            bt = {}
            for w in (v, "base"):
                set_variant(w, p); bt[w] = [sum(cols_bits([tup(c) for c in x["top"][0]["cols"]], p)) for x in (T, Cc)]
            dl = (Cc["top"][0]["score"] - Cc["top"][0]["lp"]) - (T["top"][0]["score"] - T["top"][0]["lp"])
            print(f"| {k[0][:28]} | {k[1]}/s{k[2]} | {v} ({'lost' if a['recovered'] else 'won'}) | {T['expr'][:48]} | {Cc['expr'][:48]} | {dl:.1f} | "
                  f"{bt[v][0]:.0f} / {bt[v][1]:.0f} | {bt['base'][0]:.0f} / {bt['base'][1]:.0f} |")

def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(12, 3))
    for a, s in zip(ax, ("classic", "wide", "autofe")):
        R, keys = load(s); a.bar(list(R), [sum(R[v][k]["recovered"] for k in keys) / len(keys) for v in R]); a.set_title(f"{s} ({len(keys)} runs)"); a.set_ylabel("recovered")
    fig.savefig("figures/grammar_ablation.png")

if __name__ == "__main__":
    if sys.argv[1] == "report": [report(s) for s in sys.argv[2:] or ("classic", "wide", "autofe")]
    if sys.argv[1] == "plot": plot()
    if sys.argv[1] == "run":
        import multiprocessing as mp
        f = f"results/gram_{sys.argv[2]}_{sys.argv[3]}.jsonl"  # resume: skip runs already in the file, append the rest
        done = {(r["target"], r["level"], r["seed"]) for r in map(json.loads, open(f))} if os.path.exists(f) else set()
        todo = [j for j in jobs(*sys.argv[2:4]) if (j[2], str(j[3]), j[4]) not in done]
        with mp.get_context("spawn").Pool(int(os.environ.get("NPROC", 4))) as pool, open(f, "a") as out:
            for line in pool.imap(job, todo): print(line, file=out, flush=True)
