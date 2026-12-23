"""old against new finiteness proof on every scored state of a short run: verdicts at cap 2000 and 100, and time. usage (cwd gm): python fin_test.py SETLINE STEPS"""
import os, sys, time, importlib.util, json
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
sys.argv = ["identity.py", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))] + sys.argv[1:]
import runpy, io, contextlib
buf = io.StringIO()
with contextlib.redirect_stdout(buf): g = runpy.run_path(os.path.dirname(os.path.abspath(__file__)) + "/identity.py", run_name="__main__")
import infer, model, numpy as np
sp = importlib.util.spec_from_file_location("model_old", "' + sys.argv.pop() + '/model.py"); om = importlib.util.module_from_spec(sp); sp.loader.exec_module(om)
class old: model = om
m = g["m"]; lo, hi = m.X.min(0), m.X.max(0); T = [(e, th) for st in m.cache.values() if st.lp > -np.inf for e, th in st.items()]; out = {}
for cap in (2000, 100):
    t = time.time(); a = [old.model.finite(e, lo, hi, th, cap) for e, th in T]; ta = time.time() - t; t = time.time(); b = [model.finite(e, lo, hi, th, cap) for e, th in T]; tb = time.time() - t
    out[cap] = dict(trees=len(T), finite_old=sum(a), differ=sum(x != y for x, y in zip(a, b)), secs_old=round(ta, 2), secs_new=round(tb, 2))
print(json.dumps(dict(set=g["s"] + " " + g["c"], **{str(k): v for k, v in out.items()})))
