"""v2 (graph_eml.py @ 7f6ec0d) vs candidate (@ 5e87d68) on the 102 draws of results/grid_v2_random.jsonl. usage: python grid_pair.py WORKTREE_V2 WORKTREE_CAND
Each run is the unchanged `bench_rand.py GEN SEED SEED+1` (both noise fits, domain rule, strict scorer, lasso) in its worktree; secs_raw = process wall as in the original rows.
4 in parallel, the two versions of a draw started together; cap 300 s x host_before, 4.5 GB address space; peak_rss_mb = peak resident memory.
Calibration (grid_v2_host) before and after each window (<= 20 min of starts, pool drained); rows are written at window end, secs = secs_raw / mean factor."""
import sys, os, json, time, subprocess, numpy as np
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
assert "HOLDOUT_CHECK" not in os.environ
W = dict(v2=sys.argv[1], cand=sys.argv[2]); CODE = dict(v2="7f6ec0d", cand="5e87d68"); OUT = dict(v2="results/grid_v2pair_random.jsonl", cand="results/grid_cand_random.jsonl")
git = lambda d, *a: subprocess.run(["git", "-C", d, *a], capture_output=True, text=True, check=True).stdout.strip()
def frozen():
    assert git(W["v2"], "rev-parse", "HEAD") == git(W["cand"], "rev-parse", "HEAD") and git(W["v2"], "status", "--porcelain") == "" and git(W["cand"], "diff", "HEAD", "--name-only") == "graph_eml.py"
    for m in W: assert git(W[m], "hash-object", "graph_eml.py") == git(W[m], "rev-parse", f"{CODE[m]}:graph_eml.py"), m
def cal1(_):
    t = time.time(); p = subprocess.run([sys.executable, "rand_like.py", "fair_term", "109"], cwd=W["v2"], capture_output=True, text=True); d = time.time() - t
    assert p.returncode == 0, p.stderr[-500:]; r = json.loads(p.stdout); assert r["key"] == "exp: sq(ln(x1)) + x1" and r["lp"] == 502.19, r; return d
def cal(P):
    ts = list(P.map(cal1, range(4))); h = round(float(np.median(ts)) / 20.3, 3); print(time.strftime("%T"), "host_factor", h, flush=True)
    open("results/grid_pair_random_host.jsonl", "a").write(json.dumps(dict(time=time.strftime("%F %T"), secs=[round(x, 2) for x in ts], host_factor=h)) + "\n"); return h
def go(m, case, seed, h):
    gen = case[5:]; assert seed < 900_000
    with open(f"{W[m]}/../{m}_{case}_{seed}.out", "w+") as o, open(f"{W[m]}/../{m}_{case}_{seed}.err", "w+") as e:
        t = time.time(); p = subprocess.Popen(["bash", "-c", f'ulimit -v 4500000; exec timeout {300 * h:.1f} "$@"', "_", sys.executable, "bench_rand.py", gen, str(seed), str(seed + 1)], cwd=W[m], stdout=o, stderr=e)
        _, st, ru = os.wait4(p.pid, 0); raw = time.time() - t; c = p.returncode = os.waitstatus_to_exitcode(st); o.seek(0); e.seek(0); out, err = o.read(), e.read()
    status = "ok" if c == 0 else "timeout" if c == 124 else "oom" if "MemoryError" in err or "Unable to allocate" in err else f"crash {c}: {err[-300:]}"
    r = json.loads(out) if c == 0 else {}
    return m, dict(suite="random", case=case, seed=seed, method=m, budget=300, code=CODE[m], exact=r.get("rule_strict", False), numeric=r.get("rule_numeric", False), maxerr=r.get("rule_maxerr"),
                   expr=r.get("rule_key", ""), status=status, rule_noise=r.get("rule_noise"), fit_secs_raw=r.get("rule_secs"), secs_raw=round(raw, 1), peak_rss_mb=round(ru.ru_maxrss / 1024), host_before=h)
def meta(case, seed):
    import bench_rand as BR
    D = (BR.sim_rand if case == "rand_rand" else BR.rand_classic)(seed); return dict(family=D["meta"]["fam"], noise_family=D["meta"]["noise_family"], truth=D["truth"])
rows = lambda m: [json.loads(l) for l in open(OUT[m])] if os.path.exists(OUT[m]) else []
J = [(r["case"], r["seed"]) for r in map(json.loads, open("results/grid_v2_random.jsonl"))]; assert len(J) == 102 == len(set(J))
done = {(r["case"], r["seed"]) for r in rows("v2")}; assert done == {(r["case"], r["seed"]) for r in rows("cand")}; todo = [j for j in J if j not in done]
frozen()
with ThreadPoolExecutor(4) as P:
    h0 = cal(P) if todo else None
    while todo:
        t0 = time.time(); run, res, i = set(), [], 0
        while run or (todo and time.time() - t0 < 1200):
            while todo and len(run) <= 2 and time.time() - t0 < 1200:
                j = todo.pop(0); run |= {P.submit(go, m, *j, h0) for m in (("v2", "cand") if i % 2 == 0 else ("cand", "v2"))}; i += 1
            fin, run = wait(run, return_when=FIRST_COMPLETED); res += [x.result() for x in fin]
        frozen(); h1 = cal(P); h = round((h0 + h1) / 2, 3)
        for m, r in res: open(OUT[m], "a").write(json.dumps(r | meta(r["case"], r["seed"]) | dict(host_after=h1, host_factor=h, secs=round(r["secs_raw"] / h, 1))) + "\n")
        print("written", len(rows("v2")), len(rows("cand")), flush=True); h0 = h1
assert len(rows("v2")) == 102 == len(rows("cand")); print("done")
