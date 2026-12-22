"""Baselines for breadth_run.py, configured as on grid-audit (rand_base.py, audit/audit_pysr_poisson.py, operon_pick.py, pysr_pick.py). RUN[method](X, y, meta, T raw seconds) -> expr (headline pick), extra columns.
pysr: default pick (get_best); expr_pick = pysr_pick.py's pick; the front is stored.  pysr_pois (class counts only): PySR with the Poisson deviance loss, mean = exp(expression).
operon: pick = operon_pick.py's MDL pick; expr_length = its length-rule pick.  bms: machine-scientist in BMS_DIR (Gaussian). One thread; all minimise squared error on y as it is, except pysr_pois."""
import os, sys, numpy as np
V = lambda p: [f"x{j + 1}" for j in range(p)]
def _pysr(X, y, m, T, pois=False):
    from pysr import PySRRegressor; import pysr_pick as PP
    kw = dict(elementwise_loss="poisson_dev(p, t) = exp(p) - t * p + (t > 0 ? t * log(t) - t : zero(t))") if pois else {}
    r = PySRRegressor(binary_operators=["+", "-", "*", "/"], unary_operators=["exp", "log", "sqrt", "square", "sin", "cos"], maxsize=30, niterations=10 ** 6, timeout_in_seconds=int(T), parallelism="serial", deterministic=True, random_state=m["seed"] % 10 ** 6,
                      progress=False, verbosity=0, temp_equation_file=True, input_stream="devnull", **kw).fit(X, y, variable_names=V(X.shape[1]))
    E = r.equations_; w = (lambda q: f"exp({q})") if pois else (lambda q: q); front = [dict(equation=w(q), loss=float(l), complexity=int(c)) for q, l, c in zip(E["equation"], E["loss"], E["complexity"])]
    return w(r.get_best()["equation"]), dict(expr_pick=front[PP.pick(X, y, front, poisson=pois)]["equation"], front=front)
def _operon(X, y, m, T):
    from pyoperon.sklearn import SymbolicRegressor; import operon_pick as OP
    o = SymbolicRegressor(allowed_symbols="add,sub,mul,div,exp,log,sqrt,square,sin,cos,constant,variable", objectives=["r2", "length"], max_length=30, optimizer_iterations=10, max_evaluations=10 ** 9, generations=10 ** 6, max_time=int(T), n_threads=1, random_state=m["seed"]).fit(X, y)
    S = [dict(expr=o.get_model_string(q["tree"], 17), length=int(q["length"]), mse=float(q["mean_squared_error"])) for q in o.pareto_front_]; k = OP.pick(X, y, o.pareto_front_); low = lambda s: __import__("re").sub(r"\bX(\d+)\b", r"x\1", s).replace("^", "**")
    import breadth_eqs as E, breadth_run as R; _, _, Xi, Xe, _ = E.data(m["id"], m["seed"] % 2); model = {}  # the fitted model's own (float32) predictions: the string evaluated in float64 can differ near singularities
    for c, (Z, f) in (("in", Xi), ("ex", Xe)):
        with np.errstate(all="ignore"): model["rse_" + c + "_model"], model["rae_" + c + "_model"] = R.err(o.evaluate_model(o.pareto_front_[k["mdl"]]["tree"], Z), f)
    return low(S[k["mdl"]]["expr"]), model | dict(expr_length=low(S[k["length"]]["expr"]), expr_default=low(o.get_model_string(o.model_, 17)), front=[q | dict(expr=low(q["expr"])) for q in S])
def _bms(X, y, m, T):  # as rand_base.bms
    import pandas as pd, sympy as sp; d = os.environ["BMS_DIR"]; sys.path += [d, d + "/Prior"]; from bms import BMS, available_priors
    p = X.shape[1]; c = V(p); A = available_priors(d + "/Prior"); nv = min((a[0] for a in A if a[0] >= p), default=39); pr = max((a for a in A if a[0] == nv and (a[1] <= 10 or p > 39)), key=lambda a: a[1]); n = min(pr[1], 10)
    b = BMS(pd.DataFrame(X, columns=c), pd.Series(y), variables=c, npar=n, prior_par=pr[3], seed=m["seed"], quiet=True); b.sample(max_time=int(T), quiet=True); t = b.mdl_model; pv = list(t.par_values.values())[0]
    loc = dict(zip(c, sp.symbols(c, positive=True))) | {k: sp.Float(v) for k, v in pv.items()} | dict(pow2=lambda a: a ** 2, pow3=lambda a: a ** 3, fac=sp.gamma); return str(sp.sympify(t.pr(show_pow=True), locals=loc)), {}
RUN = dict(pysr=_pysr, pysr_pois=lambda X, y, m, T: _pysr(X, y, m, T, True), operon=_operon, bms=_bms)
