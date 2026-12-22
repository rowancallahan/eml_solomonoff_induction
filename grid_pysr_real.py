"""PySR on the 28 real data sets (development), 120 reference s x host factor. Loader, split, adapter, scoring: real_grid.one of branch grid-mae; second pick: its pysr_pick.py.
usage (cwd = checkout of origin/grid-mae): PYTHONPATH=. python <this file> K/N OUT.jsonl   (worker K of N, resumable).  Rows are in the format real_grid.py rows reads."""
import io, os, sys, json, contextlib, numpy as np
import real_grid as RG, real_mae as RM, run_real as R, data_papers as D, pysr_pick
from pysr import PySRRegressor as P
B = 120; F = json.loads(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results/grid_host_grid-pysr-b.jsonl")).read())["factor"]; RAW = round(B * F); assert RAW == 210
base, fit0, M = RG.pysr, P.fit, []
P.fit = lambda self, *a, **k: (M.append(self), fit0(self, *a, **k))[1]

def pysr(X, y, budget):  # RG.pysr unchanged, plus the pysr_pick member of its front as alt
    f, size, eq, extra = base(X, y, budget); m = M[-1]; fr = extra["front"]; assert len(fr) == len(m.equations_)
    i = pysr_pick.pick(X, y, [dict(equation=q["expr"], complexity=q["length"], loss=q["mse"]) for q in fr])
    return f, size, eq, extra | dict(alt=dict(pysr_pick=(lambda Z: m.predict(Z, index=i), fr[i]["length"], fr[i]["expr"])))

if __name__ == "__main__":
    (k, n), out = map(int, sys.argv[1].split("/")), sys.argv[2]; names = RM.names(); assert len(names) == 28
    done = {r["dataset"] for r in map(json.loads, open(out))} if os.path.exists(out) else set()
    base(np.random.default_rng(0).uniform(1, 2, (100, 3)), np.arange(100.), 10)  # warm-up: Julia compilation stays outside the first fit's budget
    RG.pysr = pysr
    for name in [x for x in names[k::n] if x not in done]:
        with contextlib.redirect_stdout(io.StringIO()) as s: RG.one(name, "pysr", RAW)
        r = json.loads(s.getvalue().strip().splitlines()[-1]); row = dict(dataset=name, method="pysr", budget=B, host_factor=F, secs=round(r["secs_raw"] / F, 1), status="ok") | r
        with open(out, "a") as f: f.write(json.dumps(row) + "\n")
