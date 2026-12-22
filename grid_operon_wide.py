"""grid_operon.py for the suites `wide` then `linreg`, same fits / scorer / host calibration; headline pick = operon_pick.py's MDL pick on the fitted front trees (BIC pick kept as bic_pick).
usage: python grid_operon_wide.py  (resumable) -> results/grid_operon_{wide,linreg}.jsonl.
linreg: exact = the rule of the PySR linreg rows (grid_pysr.lin_exact): true inputs and product, nothing else; front members likewise.   Needs grid-trig-operon's files and operon_pick.py (branch breadth)."""
import sys, io, json, contextlib, numpy as np, grid_operon as GO, operon_pick
import baselines_fm as F, bench_linreg as BL
data, truth, member = GO.GV.data, GO.truth, GO.member; T = {}
def lin_data(s, c, k):
    if s != "linreg": return data(s, c, k)
    X, y, Xt, _, beta, gamma = BL.sim(seed=k, **BL.REGIMES[c]); ft = 1 + Xt @ beta + (0 if gamma is None else gamma[2] * Xt[:, gamma[0]] * Xt[:, gamma[1]]); T.update(beta=beta, gamma=gamma); return X, y, "normal", Xt, ft, None
def lin_member(s, e, pred, X, Xt, ft):  # grid_pysr.lin_exact
    if s != "linreg": return member(s, e, pred, X, Xt, ft)
    p = X.shape[1]; e = e.xreplace(dict(zip(GO.rb.SYM(p), F.SYM(p))))
    if e.has(*GO.BAD): return False, None, False, None
    bh, gh, nl = F.lin_coef(e, p); beta, gamma = T["beta"], T["gamma"]; q = BL.score(beta, bh, gamma, gh)
    ok = bool(q["tp"] == q["k"] and q["fp"] + nl == 0 and (gh is None if gamma is None else q["interaction"])); err = GO.num(np.abs(F.lam(e, p)(Xt) - ft).max() / np.abs(ft).max()); return ok, err, ok, err
def lin_truth(s, c, p):
    if s != "linreg": return truth(s, c, p)
    beta, gamma = T["beta"], T["gamma"]; return " + ".join(["1"] + [f"{float(beta[j])!r}*x{j + 1}" for j in np.flatnonzero(beta)] + ([] if gamma is None else [f"{gamma[2]!r}*x{gamma[0] + 1}*x{gamma[1] + 1}"]))
GO.GV.data, GO.member, GO.truth = lin_data, lin_member, lin_truth
if sys.argv[1:2] == ["one"]:
    s, c, k, B = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); buf = io.StringIO()
    with contextlib.redirect_stdout(buf): GO.one(s, c, k, B)
    r = json.loads(buf.getvalue()); X, y, _, Xt, ft, _ = GO.GV.data(s, c, k); p = operon_pick.pick(X, y, GO.O.pareto_front_); i = p["mdl"]; m, t = r["front"][i], GO.O.pareto_front_[i]["tree"]
    assert len(r["front"]) == len(GO.O.pareto_front_) and m["expr"] == GO.O.get_model_string(t, 17) and p["lost"] == 0
    perr = float(np.nan_to_num(np.abs(GO.ev(GO.parse(GO.O.get_model_string(t, 12), X.shape[1]), Xt) - GO.O.evaluate_model(t, Xt)).max() / np.abs(ft).max(), nan=1e300))
    bic = {q: r[q] for q in ("exact", "maxerr", "expr", "model", "parse_err")}
    print(json.dumps(r | dict(exact=m["exact"], maxerr=m["maxerr"], expr=m["expr"], model=m["expr"], parse_err=perr, criterion="operon_pick mdl", sd=p["sd"], pick=i, mdls=p["mdls"], bic_pick=bic)))
else:
    GO.SUITES = ("wide", "linreg"); run = GO.run; GO.run = lambda *a: run("grid_operon_wide.py", *a[1:]) if a[0] == "grid_operon.py" else run(*a); GO.main()
