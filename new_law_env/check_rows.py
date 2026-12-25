import json, sys, numpy as np, sympy as sp   # usage: check_rows.py BLOCK.npz ROWS.jsonl..  The grader's comparison: printed equation against the package's own training error
Z=np.load(sys.argv[1]); R=[json.loads(l) for f in sys.argv[2:] for l in open(f)]
for r in R:
    if r["status"]!="ok": print(r["seed"],r["method"],r["status"]); continue
    X,y=Z[f"{r['seed']}_X"],Z[f"{r['seed']}_y"]; xs=sp.symbols(f"x1:{X.shape[1]+1}",positive=True); e=sp.sympify(r["expr"].replace("^","**"),locals={v.name:v for v in xs}|{v.name.upper():v for v in xs}|dict(square=lambda a:a**2)); q=float(np.mean((np.broadcast_to(sp.lambdify(xs,e,["numpy","scipy"])(*X.T),len(y))-y)**2)); print(r["seed"],r["method"],r["secs"],r["peak_gb"],"mse ratio",round(q/r["mse_train"],5), "" if abs(q/r["mse_train"]-1)<.01 else "DIFFERS")
