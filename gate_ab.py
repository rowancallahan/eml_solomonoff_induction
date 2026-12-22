"""Paired deletion test, DEVELOPMENT data: base = f258d6a (branch synthesis), G = f258d6a with the gate condition in infer.fast dropped (m.expanded = True).
usage: WT=dir python gate_ab.py run LO HI FILE | report.  Draws LO..HI-1 -> results/FILE.jsonl (open_gate: this host, open_gate_2: a second host; both arms of a draw stay on one host).
WT/base, WT/G = the two arms (differ in that one line), WT/v2 = the calibration code (all made if missing).
120 draws bench_rand.sim_rand(3000..3119), fitted and scored by bench_synth.one as in the frozen test (noise = BR.FIT of the draw's family with the domain rule, max_gb = 3, errors capped at 1).
budget = .92 x 120 x F, F as in grid_v2new.cal; 4 processes, the arms of a draw back to back (order alternating); no answer = not right, errors 1, secs = budget.
T_BF = -inf alone is not the deletion: the condition also asks for a non-shallow root.  Report reads results/open_gate*.jsonl.
Mark fixed before the run: G goes in if right is not down by more than 2 and err (MSE, in and ex averaged) is at least 2% lower; if err is within 2% either way, prefer G only if median time is at most 1.5 x base."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, io, glob, json, time, contextlib, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
import grid_v2new as V
ROOT, BASE = V.ROOT, "f258d6a"
OLD = "m.expanded = st.lp > s0 + T_BF and (st.top or not all(map(shallow, st.trees)))"

def trees():
    if not os.path.exists(f"{os.environ['WT']}/v2"): V.git(ROOT, "worktree", "add", "--detach", f"{os.environ['WT']}/v2", "493a3e1")
    for a in ("base", "G"):
        d = f"{os.environ['WT']}/{a}"
        if not os.path.exists(d):
            V.git(ROOT, "worktree", "add", "--detach", d, BASE)
            if a == "G": s = open(f"{d}/infer.py").read(); assert s.count(OLD) == 1; open(f"{d}/infer.py", "w").write(s.replace(OLD, "m.expanded = True"))
        assert V.git(d, "rev-parse", "HEAD").startswith(BASE)
    B, G = (f"{os.environ['WT']}/{a}" for a in ("base", "G"))
    assert V.git(B, "status", "--porcelain", "-uno") == "" and V.git(G, "diff", "HEAD", "--numstat").split() == ["1", "1", "infer.py"]

def one(arm, seed, B):
    sys.path[0] = arm
    import resource, bench_synth as S, bench_unified as U, bench_rand as BR
    assert 3000 <= seed < 3120 and all(m.__file__.startswith(arm + "/") for m in (S, U, BR))
    def data(seed):
        D = BR.sim_rand(seed); D["noise"] = BR.FIT[D["meta"]["noise_family"]]; D["lim"] = (lambda top: BR.nroots(D["terms"], top)) if D["meta"]["fam"] != "law" else None; D["meta"] |= dict(group="rand", kind=D["meta"]["fam"]); return D
    fit, got = U.fit, {}
    def rec(*a, **kw): g, d = fit(*a, **kw); got.update(expanded=bool(d["expanded"])); return g, d
    U.fit, S.data = rec, data; out = io.StringIO()
    with contextlib.redirect_stdout(out): S.one(seed, B)
    print(json.dumps(json.loads(out.getvalue().strip().splitlines()[-1]) | got | dict(rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)))

def draw(arm, s, F, OUT):
    B = .92 * 120 * F; t = time.time()
    r = subprocess.run(["timeout", str(int(1.5 * B) + 60), sys.executable, os.path.abspath(__file__), "one", f"{os.environ['WT']}/{arm}", str(s), str(B)], cwd=f"{os.environ['WT']}/{arm}", capture_output=True, text=True)
    r = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else dict(seed=s, p=None, status=f"exit {r.returncode}: {r.stderr[-300:]}", right=False, func=False, numeric=False, mse_in=1., mse_ex=1., mae_in=1., mae_ex=1., secs=round(B, 1))
    open(OUT, "a").write(json.dumps(r | dict(seed=s, arm=arm, F=round(F, 3), secs=round(r["secs"] / F, 1), wall=round(time.time() - t, 1))) + "\n"); return r["status"][:40]

def run(lo, hi, name):
    OUT, J = f"{ROOT}/results/{name}.jsonl", range(int(lo), int(hi))
    trees(); done = {(r["seed"], r["arm"]) for r in map(json.loads, open(OUT))} if os.path.exists(OUT) else set()
    with ThreadPool(4) as P:
        F = V.cal(P); print("host factor", round(F, 3), flush=True)
        for s, st in P.imap_unordered(lambda s: (s, [draw(a, s, F, OUT) for a in (("base", "G") if (s // 4) % 2 else ("G", "base")) if (s, a) not in done]), J, chunksize=1): print(s, st, flush=True)
    print("ALL DONE", flush=True)

def report():
    R = [json.loads(l) for f in sorted(glob.glob(f"{ROOT}/results/open_gate*.jsonl")) for l in open(f)]; B, G = ({r["seed"]: r for r in R if r["arm"] == a} for a in ("base", "G")); S = list(range(3000, 3120)); assert len(R) == 240 and all(s in B and s in G for s in S)
    p = {s: B[s]["p"] or G[s]["p"] for s in S}; m = lambda A, T, k: float(np.mean([A[s][k] for s in T])); err = lambda A, T: (m(A, T, "mse_in") + m(A, T, "mse_ex")) / 2
    print("| draws | n | right base / G | gained, lost | err base / G | MSE in | MSE ex | MAE in | MAE ex | mean s | median s | full run |\n|" + "---|" * 12)
    for n, T in (("all", S), ("p <= 13", [s for s in S if p[s] < 50]), ("p >= 50", [s for s in S if p[s] >= 50])):
        print(f"| {n} | {len(T)} | {sum(B[s]['right'] for s in T)} / {sum(G[s]['right'] for s in T)} | +{sum(G[s]['right'] > B[s]['right'] for s in T)} -{sum(B[s]['right'] > G[s]['right'] for s in T)} | {err(B, T):.4f} / {err(G, T):.4f} ({100 * (err(G, T) / err(B, T) - 1):+.1f}%) | " +
              " | ".join(f"{m(B, T, k):.4f} / {m(G, T, k):.4f}" for k in ("mse_in", "mse_ex", "mae_in", "mae_ex")) + f" | {m(B, T, 'secs'):.1f} / {m(G, T, 'secs'):.1f} | {np.median([B[s]['secs'] for s in T]):.1f} / {np.median([G[s]['secs'] for s in T]):.1f} | {sum(B[s].get('expanded', False) for s in T)} / {sum(G[s].get('expanded', False) for s in T)} |")
    rng = np.random.default_rng(0); I = rng.integers(0, 120, (10000, 120)); e = {a: np.array([(A[s]["mse_in"] + A[s]["mse_ex"]) / 2 for s in S]) for a, A in (("B", B), ("G", G))}; q = e["G"][I].mean(1) / e["B"][I].mean(1) - 1
    dr = sum(G[s]["right"] for s in S) - sum(B[s]["right"] for s in S); de = err(G, S) / err(B, S) - 1; tr = np.median([G[s]["secs"] for s in S]) / np.median([B[s]["secs"] for s in S])
    verdict = "G goes in" if dr >= -2 and de <= -.02 else ("prefer G" if dr >= -2 and abs(de) < .02 and tr <= 1.5 else "keep base")
    print(f"\nerr change {100 * de:+.1f}% [95% bootstrap over draws {100 * np.quantile(q, .025):+.1f}%, {100 * np.quantile(q, .975):+.1f}%] | right change {dr:+d} | median time ratio {tr:.2f} | mark: {verdict}")
    print("no answer:", {a: [(s, A[s]["status"][:80]) for s in S if A[s]["status"] != "ok"] for a, A in (("base", B), ("G", G))}, "| peak MB", max(r.get("rss_mb", 0) for r in R), "| host factor", sorted({r["F"] for r in R}))

if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]))
    else: globals()[sys.argv[1]](*sys.argv[2:])
