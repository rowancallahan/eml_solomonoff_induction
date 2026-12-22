import sys, json, pickle, collections as C; sys.path.insert(0, "mae_gap"); sys.path.insert(0, ".")
import gap, grid_mae as GM
E = {(r["suite"], r["case"], r["seed"], r["method"]): r for r in GM.rows()}
out = {}
for col in ("in_", "ex"):
    for k, a, b, m, ex in gap.gaps(col):
        d = out.setdefault(k, dict(k=k, exact=ex)); d[col] = (a, b, m); d["clear_" + col] = a > 1.5 * b and a > .01
out = [d for d in out.values() if d["clear_in_"] or d["clear_ex"]]
for d in out:
    v = E[(*d["k"], "v2")]; d["v2"] = v["expr"]; d["noise"] = v.get("noise"); d["pk"] = {m: E[(*d["k"], m)]["expr"][:200] for m in {d["in_"][2], d["ex"][2]}}
pickle.dump(out, open("mae_gap/gap2.pkl", "wb")); print(len(out), C.Counter(d["k"][0] for d in out))
