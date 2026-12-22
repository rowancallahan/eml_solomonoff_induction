"""PySR / Operon at 600 reference-host seconds per fit, no memory cap, on the 102 draws of results/grid_v2_random.jsonl; adapters and strict rule of rand_base.py.
Operon's pick: operon_pick.py (MDL, from grid-audit), BIC pick in exact_bic.  Both keep the whole front as text with exact per member (PySR: from sparse_lin on).
rational (both packages), PySR law, periodic and the refits of the PySR rows without a front run on another host, not here.
usage: python rand600.py   (4 fits in parallel, resumable) -> results/grid_{pysr,operon}_random600.jsonl
host_factor = median time of 4 parallel `rand_like.py fair_term 109` / 20.3, redone between batches when an hour old and after every start.  A fit gets 600 * factor raw seconds, secs = secs_raw / factor.
secs_raw = wall of fit() (package import excluded).  Order: lin_odd first, then family by family, both packages."""
import os, sys, json, time, subprocess, numpy as np
import rand_base as RB
from multiprocessing.pool import ThreadPool
M, FAMS, OUT = ("pysr", "operon"), ("lin_odd", "sparse_lin", "mult_log", "rational", "law", "periodic"), "results/grid_{}_random600.jsonl"
def draw(case, seed):
    import bench_rand as BR; assert seed < 900000; return (BR.sim_rand if case == "rand_rand" else BR.rand_classic)(seed)
def one(method, case, seed, F):
    import pysr, pyoperon.sklearn  # before the clock
    D = draw(case, seed); np.seterr(all="ignore"); RB.BUDGET = round(600 * F); RB.LIMITS[:] = 10 ** 12, 10 ** 9
    t = time.time(); E = getattr(RB, method)(D["X"], D["y"], seed); raw = time.time() - t; Q = [RB.score(e, D) for e in E]; ok = [bool(q[0] and q[2] <= RB.nroots(D)) for q in Q]; assert len(RB.RAW["front"]) == len(ok) - 1
    for r, o in zip(RB.RAW["front"], ok[1:]): r["exact"] = o
    if method == "operon": RB.RAW["exact_bic"] = ok[1 + RB.RAW["bic_index"]]
    print("ROW " + json.dumps(dict(suite="random", case=case, seed=seed, fam=D["meta"]["fam"], method=method, budget=600, budget_raw=RB.BUDGET, secs=round(raw / F, 1), secs_raw=round(raw, 1), host_factor=round(F, 3),
                                   exact=ok[0], front_exact=any(ok[1:]), maxerr=Q[0][1], n_terms=Q[0][2], **RB.RAW, truth=D["truth"])))
def run(args): return subprocess.run([sys.executable, *args], capture_output=True, text=True)
def cal(P):
    def t_(_): t = time.time(); p = run(["rand_like.py", "fair_term", "109"]); assert p.returncode == 0, p.stderr[-2000:]; return (time.time() - t) / 20.3
    r = P.map(t_, range(4), chunksize=1); print(time.strftime("%H:%M"), "host factor", [round(x, 2) for x in r], flush=True); return float(np.median(r))
def go(a):
    p = run(["rand600.py", "one", *map(str, a)]); rows = [l for l in p.stdout.splitlines() if l.startswith("ROW ")]; assert p.returncode == 0 and len(rows) == 1, (a, p.returncode, p.stderr[-3000:]); return json.loads(rows[0][4:])
if __name__ == "__main__":
    if sys.argv[1:]: one(sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5])); sys.exit()
    S = [(r["case"], r["seed"]) for r in map(json.loads, open("results/grid_v2_random.jsonl"))]; assert len(set(S)) == 102
    fam = {d: draw(*d)["meta"]["fam"] for d in S}; assert sorted(fam.values()) == sorted(FAMS * 17)
    jobs = [(m, *d) for f in FAMS for d in S if fam[d] == f for m in M]
    rows = [r for m in M if os.path.exists(OUT.format(m)) for r in map(json.loads, open(OUT.format(m)))]; k_ = lambda r: (r["method"], r["case"], r["seed"])
    done = {k_(r) for r in rows if "front" in r}; old = {k_(r) for r in rows} - done  # rows without a stored front are refit, last
    jobs = [j for j in jobs if j not in done | old and fam[j[1:]] != "rational" and not (j[0] == "pysr" and fam[j[1:]] in ("law", "periodic"))]; last = 0; print(len(jobs), "fits to do", flush=True)
    with ThreadPool(4) as P:
        while jobs:
            if time.time() - last > 3600: F, last = cal(P), time.time()
            for r in P.imap_unordered(go, [(*j, F) for j in jobs[:4]]):
                with open(OUT.format(r["method"]), "a") as f: f.write(json.dumps(r) + "\n")
                print(time.strftime("%H:%M"), r["method"], r["fam"], r["seed"], r["exact"], r["secs"], r.get("stats", {}).get("generations", ""), flush=True)
            jobs = jobs[4:]
