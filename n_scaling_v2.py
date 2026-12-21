"""Recovery vs N on v2 (V2DIR worktree at 11f35fc): truth lp - MAP lp as N grows. python n_scaling_v2.py run [procs] > results/n_scaling_v2.jsonl ; python n_scaling_v2.py plot"""
import os, sys, json, time, itertools, collections
import numpy as np
import score_gap_v2 as S
G, B, BC = S.G, S.B, S.BC
EQS = ["relativistic", "Haldane", "logistic", "Bateman", "Michaelis-Menten"]; NS = (50, 100, 300, 1000, 3000, 10000)

def job(a):
    name, n, lvl, seed = a; t = next(k for k in BC.T if k.startswith(name)); X, y, Xg, fg = BC.data(t, lvl, seed, n=n); t0 = time.time()
    g = B.fit1(X, y, "normal", seed=seed); m, st = g["m"], g["st"]; ok = B.check(g, Xg, fg, 1e-6)[0]; secs = time.time() - t0; lab, T = S.truth(m, name)
    return dict(eq=name, N=n, lvl=lvl, seed=seed, recovered=bool(ok), key=B.key(st), map_lp=float(st.lp), map_lev=float(st.lev), map_lpr=float(st.lpr), truth_key=B.key(T), truth_lp=float(T.lp), truth_lev=float(T.lev), truth_lpr=float(T.lpr),
                d_lp=float(T.lp - st.lp), d_lev=float(T.lev - st.lev), d_lpr=float(T.lpr - st.lpr), secs=round(secs, 1))

def run(procs):
    from multiprocessing import Pool
    done = {(r['eq'], r['N'], r['lvl'], r['seed']) for r in map(json.loads, open('results/n_scaling_v2.jsonl'))} if os.path.exists('results/n_scaling_v2.jsonl') else set()
    jobs = sorted([a for a in itertools.product(EQS, NS, (.01, .05), (0, 1, 2)) if a not in done], key=lambda a: -a[1])
    with Pool(procs) as P:
        for o in P.imap_unordered(job, jobs, chunksize=1): print(json.dumps(o), flush=True)

def crossover(rows):  # smallest grid N from which the truth is preferred or found for all larger N (d_lp >= -.05 or recovered); log-linear interpolation of d_lp = 0 below it
    d = {r["N"]: (r["d_lp"] if np.isfinite(r["d_lp"]) else -1e9) for r in rows}; ok = {r["N"]: r["d_lp"] >= -.05 or r["recovered"] for r in rows}; Ns = sorted(d)
    for i, n in enumerate(Ns):
        if all(ok[m] for m in Ns[i:]):
            if i == 0: return f"<={n}"
            n0 = Ns[i - 1]
            if d[n0] < -1e8 or d[n] <= 0: return f"({n0},{n}]"
            return f"{np.exp(np.log(n0) + (0 - d[n0]) / (d[n] - d[n0]) * (np.log(n) - np.log(n0))):.0f}"
    return f">{Ns[-1]}"

def plot():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    R = [json.loads(l) for l in open("results/n_scaling_v2.jsonl")]; fig, ax = plt.subplots(2, 5, figsize=(20, 7), sharex=True)
    for j, e in enumerate(EQS):
        for i, lvl in enumerate((.01, .05)):
            a = ax[i, j]; a.set_title(f"{e[:18]} {lvl:.0%}"); a.axhline(0, c="k", lw=.5); a.set_xscale("log"); a.set_yscale("symlog")
            for s in (0, 1, 2):
                r = sorted([r for r in R if r["eq"] == e and r["lvl"] == lvl and r["seed"] == s], key=lambda r: r["N"]); a.plot([r["N"] for r in r], [r["d_lp"] for r in r], "o-", label=f"seed {s}")
                a.plot([r["N"] for r in r if r["recovered"]], [r["d_lp"] for r in r if r["recovered"]], "k*", ms=12)
            a.set_xlabel("N"); a.set_ylabel("truth lp - MAP lp (* = recovered)")
    plt.tight_layout(); plt.savefig("figures/n_scaling_v2.png", dpi=80)

def table():
    R = [json.loads(l) for l in open("results/n_scaling_v2.jsonl")]; out = ["| equation | noise | recovered / 3 at N = " + ", ".join(map(str, NS)) + " | median d_lp at the same N | crossover N per seed |", "|---|---|---|---|---|"]
    for e in EQS:
        for lvl in (.01, .05):
            rec = [sum(r["recovered"] for r in R if r["eq"] == e and r["lvl"] == lvl and r["N"] == n) for n in NS]; dl = [np.median([r["d_lp"] for r in R if r["eq"] == e and r["lvl"] == lvl and r["N"] == n] or [np.nan]) for n in NS]
            out.append(f"| {e} | {lvl:.0%} | {' / '.join(map(str, rec))} | {' / '.join(f'{d:+.1f}' for d in dl)} | {', '.join(crossover([r for r in R if r['eq'] == e and r['lvl'] == lvl and r['seed'] == s]) for s in (0, 1, 2))} |")
    return "\n".join(out)

def one(argv):  # python n_scaling_v2.py one EQ N LVL SEED  (a single job, so a timeout / OOM kills only it)
    print(json.dumps(job((argv[0], int(argv[1]), float(argv[2]), int(argv[3])))), flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "run": run(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
    elif sys.argv[1] == "one": one(sys.argv[2:])
    elif sys.argv[1] == "test": print(job(("Michaelis-Menten", int(sys.argv[2]), .01, 0)))
    elif sys.argv[1] == "plot": plot(); print(table())
