"""v2 (11f35fc) + the deep moves of origin/deep-search (deep_moves.py, worktree DSDIR) at large N.
python deep_n_v2.py orch SWEEPS > results/deep_n_v2.jsonl   (each job in its own process; peak RSS from wait4)   |   python deep_n_v2.py one NAME N LVL SEED SWEEPS"""
import os, sys, json, time, subprocess, resource
DS = os.environ.get("DSDIR", "/tmp/ds"); sys.path.insert(0, DS)
import numpy as np
BATEMAN, REL = "Bateman 5(exp(-0.2 t) - exp(-1.5 t))", "relativistic m0/sqrt(1-v^2/c^2)"
JOBS = [(BATEMAN, n, .01, s) for n in (3000, 10000) for s in range(3)] + [(REL, n, .05, s) for n in (1000, 3000) for s in range(3)]
if os.environ.get("SKIP_REL3000"): JOBS = [j for j in JOBS if not (j[0] == REL and j[1] == 3000)]

def one(name, n, lvl, seed, sweeps):
    import deep_moves as D, graph_eml as G, bench_classic as BC
    assert G.__file__.startswith(DS)
    X, y, Xg, fg = BC.data(name, lvl, seed, n=n); out = {}
    for mode, mv in (("v2", G.MOVES), ("v2+deep", D.MOVES)):
        t = time.time(); m, tr = G.run(X, y, "normal", seed=seed, mv=mv, sweeps=sweeps); st = m.polish(max(m.cache.values(), key=lambda s: s.lp)); secs = time.time() - t
        tru = m.polish(D.truth(m, name)); out[mode] = dict(recovered=D.recovered(m, st, Xg, fg), map=D.key(st), map_lp=float(st.lp), truth=D.key(tru), truth_lp=float(tru.lp), d_lp=float(tru.lp - st.lp), secs=round(secs, 1), n_scored=len(m.cache), acc=m.acc)
        print(json.dumps(dict(target=name, N=n, lvl=lvl, seed=seed, sweeps=sweeps, mode=mode, **out[mode]), default=lambda o: o.item() if hasattr(o, "item") else str(o)), flush=True)

def orch(sweeps):
    for name, n, lvl, seed in JOBS:
        t = time.time(); p = subprocess.Popen([sys.executable, __file__, "one", name, str(n), str(lvl), str(seed), str(sweeps)], stdout=subprocess.PIPE, text=True)
        txt = p.stdout.read(); _, status, ru = os.wait4(p.pid, 0); p.returncode = None
        rows = [l for l in txt.splitlines() if l.startswith("{")]
        for l in rows: print(json.dumps(dict(json.loads(l), peak_rss_gb=round(ru.ru_maxrss / 1e6, 1))), flush=True)
        if status != 0: print(json.dumps(dict(target=name, N=n, lvl=lvl, seed=seed, sweeps=sweeps, failed=True, exit_status=status, peak_rss_gb=round(ru.ru_maxrss / 1e6, 1), secs=round(time.time() - t, 1))), flush=True)

if __name__ == "__main__":
    if sys.argv[1] == "one": one(sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
    else: orch(int(sys.argv[2]))
