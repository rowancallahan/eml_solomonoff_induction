"""Paired fits, DEVELOPMENT data: base (f258d6a + deadline fix, noise "poisson") against negbin (the same + notes/patches/negbin.patch, noise "negbin").
usage: WT=dir python nb_ab.py run | report.  Cases: the first 40 bench_rand.sim_rand seeds from 3300 whose noise family is a count (poisson, nb2, nb10), and the 48 runs of bench_poisson.
budget = .92 x 120 x F, F as in grid_v2new.cal; 4 processes, the arms of a case back to back (order alternating), max_gb = 3.  right = bench_unified.check at 1e-6 (draws: strict, as the frozen test).
err = MSE, in and ex averaged, relative to the training median, capped at 1 (no answer 1); ex of the suite by grid_mae's rule.  Rows: results/nb_ab.jsonl.
MARKS, fixed before any paired fit: (1) suite: right of negbin not below base's by more than 1;  (2) negative binomial draws: mean err of negbin at least 10% below base's."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, zlib, itertools, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
import grid_v2new as V
ROOT, W = V.ROOT, os.environ["WT"]
SCRIPT = os.path.abspath(__file__)
OUT, ARMS = f"{ROOT}/results/nb_ab.jsonl", dict(base=f"{W}/base_fix", negbin=f"{W}/nb")

def one(arm, case, B):
    sys.path[0] = ARMS[arm]; sys.path.append(f"{W}/v2")  # bench_poisson lives only in the v2 tree; every other module comes from the arm
    import resource, bench_unified as U, bench_rand as BR, graph_eml as G
    import model; assert all(m.__file__.startswith(ARMS[arm] + "/") for m in (U, BR, G, model)) and (arm != "negbin" or hasattr(model, "lint") == ARMS[arm].endswith("/nb2"))
    kind, *k = case.split("|")
    if kind == "draw":
        seed = int(k[0]); D = BR.sim_rand(seed); fam = D["meta"]["noise_family"]; assert BR.FIT[fam] == "poisson"
        X, y, Z = D["X"], D["y"], [(D["Xt"], D["ft"]), (D["Xe"], D["fe"])]; lim = (lambda top: BR.nroots(D["terms"], top)) if D["meta"]["fam"] != "law" else None
    else:
        import bench_poisson as BP; name, N, seed = k[0], int(k[1]), int(k[2]); X, y, Xt, _, mu = BP.sim(name, N, seed); p, hi, f, th = BP.T[name][:4]; fam, lim = "poisson", None
        rng = np.random.default_rng([seed, zlib.crc32(f"poisson|{name}|{N}".encode())]); Xe = rng.uniform(0, hi, (2000, p))
        def used(j): A, C = Xe[:40], Xe[:40].copy(); C[:, j] = C[::-1, j]; return np.abs(f(C, th) - f(A, th)).max() > 1e-9 * np.abs(f(A, th)).max()
        for j in [j for j in range(p) if used(j)]: Xe[:, j] = rng.uniform(hi, 1.4 * hi, 2000)
        Z = [(Xt, mu), (Xe, f(Xe, th))]
    t = time.time(); _, d = U.fit(X, y, "negbin" if arm == "negbin" else "poisson", seed=seed, budget=B, max_gb=3); raw = time.time() - t; st = d["st"]; med = np.median(y); out = {}
    for n, (Q, ft) in zip(("in", "ex"), Z):
        pr = U.pred(st, Q); ok = np.isfinite(ft); bad = not np.isfinite(pr[ok]).all(); a, b = np.abs(pr[ok] - ft[ok]), np.abs(med - ft[ok])
        out |= {"mse_" + n: 1. if bad else min(1., float((a ** 2).mean() / (b ** 2).mean())), "mae_" + n: 1. if bad else min(1., float(a.mean() / b.mean()))}
    good, _ = U.check(d, *Z[0], 1e-6)
    print(json.dumps(dict(family=fam, right=bool(good and (lim is None or len(st.trees) <= lim(st.top))), key=U.key(st), constants=st.v.tolist(), lp=float(st.lp), K=len(st.trees), secs=round(raw, 1), status="ok",
                          alpha=float(getattr(d["m"], "a0", 0)), rule=d["noise"], rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, **out), default=lambda o: o.item()))

def cases():
    sys.path.append(ARMS["base"]); import bench_rand as BR
    S = (s for s in itertools.count(3300) if BR.FIT[BR.sim_rand(s)["meta"]["noise_family"]] == "poisson"); draws = [f"draw|{s}" for s in itertools.islice(S, 40)]
    sys.path.append(f"{W}/v2"); names = ("exp1", "exp2", "inter", "mm", "hill2", "linoff", "sp50a", "sp50b")  # bench_poisson.T
    return draws + [f"suite|{n}|{N}|{k}" for n, N, k in itertools.product(names, (100, 1000), range(3))]

def go(arm, case, F):
    B = .92 * 120 * F
    r = subprocess.run(["timeout", str(int(1.5 * B) + 60), sys.executable, SCRIPT, "one", arm, case, str(B)], cwd=ARMS[arm], capture_output=True, text=True)
    r = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else dict(family=None, status=f"exit {r.returncode}: {r.stderr[-300:]}", right=False, mse_in=1., mse_ex=1., mae_in=1., mae_ex=1., secs=B)
    open(OUT, "a").write(json.dumps(r | dict(case=case, arm=arm, F=round(F, 3), secs=round(r["secs"] / F, 1))) + "\n"); return r["status"][:60]

def run():
    J = cases(); assert len(J) == 88; done = {(r["case"], r["arm"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    with ThreadPool(4) as P:
        F = V.cal(P); print("host factor", round(F, 3), flush=True)
        for c, st in P.imap_unordered(lambda x: (x[1], [go(a, x[1], F) for a in (list(ARMS) if x[0] % 2 else list(ARMS)[::-1]) if (x[1], a) not in done]), enumerate(J), chunksize=1): print(c, st, flush=True)
    print("ALL DONE", flush=True)

def report():
    R = [json.loads(l) for l in open(OUT)]; B, N = ({r["case"]: r for r in R if r["arm"] == a} for a in ARMS); assert len(R) == 176 and len(B) == len(N) == 88
    fam = {c: B[c]["family"] or N[c]["family"] for c in B}; m = lambda A, T, k: float(np.mean([A[c][k] for c in T])); err = lambda A, T: (m(A, T, "mse_in") + m(A, T, "mse_ex")) / 2
    print("| cases | n | right base / negbin | gained, lost | err | MSE in | MSE ex | MAE in | MAE ex | mean s | median s |\n|" + "---|" * 11)
    G = {"suite (48)": [c for c in B if c[:5] == "suite"], "draws, negative binomial": [c for c in B if c[:4] == "draw" and fam[c] != "poisson"], "draws, Poisson": [c for c in B if c[:4] == "draw" and fam[c] == "poisson"]}
    for n, T in G.items():
        print(f"| {n} | {len(T)} | {sum(B[c]['right'] for c in T)} / {sum(N[c]['right'] for c in T)} | +{sum(N[c]['right'] > B[c]['right'] for c in T)} -{sum(B[c]['right'] > N[c]['right'] for c in T)} | {err(B, T):.4f} / {err(N, T):.4f} | " +
              " | ".join(f"{m(B, T, k):.4f} / {m(N, T, k):.4f}" for k in ("mse_in", "mse_ex", "mae_in", "mae_ex")) + f" | {m(B, T, 'secs'):.1f} / {m(N, T, 'secs'):.1f} | {np.median([B[c]['secs'] for c in T]):.1f} / {np.median([N[c]['secs'] for c in T]):.1f} |")
    s, nb = G["suite (48)"], G["draws, negative binomial"]; d = sum(N[c]["right"] for c in s) - sum(B[c]["right"] for c in s); e = err(N, nb) / err(B, nb) - 1
    print(f"\nmark 1 (suite right down by at most 1): {d:+d} -> {'PASS' if d >= -1 else 'FAIL'} | mark 2 (NB draws err at least 10% lower): {100 * e:+.1f}% -> {'PASS' if e <= -.1 else 'FAIL'}")
    print("no answer:", [(r["case"], r["arm"], r["status"][:80]) for r in R if r["status"] != "ok"], "| host factor", sorted({r["F"] for r in R}))

if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], sys.argv[3], float(sys.argv[4]))
    else: globals()[sys.argv[1]]()
