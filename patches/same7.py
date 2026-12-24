import sys,json; sys.path.insert(0,"."); import numpy as np, bench_unified as U
def sets():
    for k in range(6):
        r=np.random.default_rng(k); X=r.standard_normal((120,20)); e=r.standard_normal(120); d=X@r.standard_normal(20)/5
        yield X,[d*5+3*e, 2*X[:,0]+np.sin(X[:,1])+.3*e, np.exp(d+.4*e), np.exp(.5*X[:,0]+.1*e), X[:,0]*X[:,1]+.5*e, d+2*e][k]
for X,y in sets():
    for q in U.fit(X,y,"normal"): print(json.dumps([U.key(q["st"]),q["noise"],q["st"].v.tolist(),float(q["st"].lp),q["logZ"],q["n_scored"],q["dense"][1] if "dense" in q else None, q.get("say")]))
