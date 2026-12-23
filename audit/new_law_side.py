"""After the result, exploratory: laws with and without sin / cos, early stops, and the void double runs of shards 51, 54, 58.  usage, in the grid-linear checkout: new_law_side.py BLOCK VOID.jsonl.."""
import sys, json, collections, numpy as np, new_law_run as R, leads as L
Q = L.J("new_law_grades"); B = {D["meta"]["seed"]: D for D in R.load(sys.argv[1])}; V = collections.defaultdict(dict); [V[q["arm"]].__setitem__(q["seed"], q) for q in Q]; trig = lambda k: any(o in B[k]["meta"]["kinds"] for o in ("sin", "cos"))
for n, K in (("no sin/cos", [k for k in B if not trig(k)]), ("sin/cos", [k for k in B if trig(k)])):
    for a in ("pysr", "pysr_pick", "operon"):
        d = np.array([V["ours"][k]["mse_in"] - V[a][k]["mse_in"] for k in K]); r = [int(V["ours"][k]["right"]) - int(V[a][k]["right"]) for k in K]; print(f"{n} ({len(K)}) v {a}: mse_in {d.mean():+.5f} p {R.flips(d):.3g} | right {sum(V['ours'][k]['right'] for k in K)} v {sum(V[a][k]['right'] for k in K)}, {r.count(1)}:{r.count(-1)} p {L.signflip(r):.3g}")
bad = [k for k in B if V["ours"][k]["mse_in"] > .1]; print("ours mse_in > .1:", len(bad), "with sin/cos", sum(map(trig, bad)), "| stopped before 10 s", sum(V["ours"][k]["secs"] < 10 for k in bad), "before 60 s", sum(V["ours"][k]["secs"] < 60 for k in bad), "| all laws stopped before 10 s", sum(q["secs"] < 10 for q in V["ours"].values()), "of these right", sum(q["right"] for q in V["ours"].values() if q["secs"] < 10))
N = collections.defaultdict(list)
for r in (json.loads(l) for f in sys.argv[2:] for l in open(f)):
    for a in R.ARMS:
        if a.split("_")[0] == r["method"]: q = R.one((a, r, B[r["seed"]])); N[a].append((q["right"], V[a][r["seed"]]["right"], q["mse_in"] - V[a][r["seed"]]["mse_in"]))
for a, v in N.items(): print("void runs", a, len(v), "right void / counted", sum(x for x, *_ in v), sum(x for _, x, _ in v), "mean mse_in void - counted %+.4f" % np.mean([x for *_, x in v]))
