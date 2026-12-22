"""The other 34 Poisson-scored draws of gate_ab.py, both arms, refitted as in diag_nb.refit (full constants). -> results/diag_nb_fits_rest.pkl"""
import os, pickle, subprocess, sys, tempfile
from multiprocessing.pool import ThreadPool
import diag_nb as D, grid_v2new as V, gate_ab as g
seeds = [r["seed"] for r in g.original() if r["arm"] == "base" and r["noise"] == "poisson" and r["seed"] not in D.SEEDS]; assert len(seeds) == 34
with ThreadPool(4) as P:
    F = V.cal(P); print("host factor", round(F, 3), flush=True)
    def go(j):
        s, a = j; out = f"{tempfile.gettempdir()}/diag_nb_{s}_{a}.pkl"
        subprocess.run([sys.executable, "diag_nb.py", "one", f"{D.W}/{a}_fix", str(s), str(.92 * 120 * F), os.path.abspath(out)], check=True); print(s, a, flush=True); return (s, a), pickle.load(open(out, "rb")) | dict(F=F)
    pickle.dump(dict(P.map(go, [(s, a) for s in seeds for a in ("base", "G")], chunksize=1)), open("results/diag_nb_fits_rest.pkl", "wb")); print("ALL DONE")
