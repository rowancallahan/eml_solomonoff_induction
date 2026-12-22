import sys, pickle, collections as C; sys.path.insert(0, "."); import bench_rand as BR
out = pickle.load(open("mae_gap/gap4.pkl", "rb")); CL = ["right equation, constants", "wrong noise family", "weak term dropped", "search miss (truth scores higher)", "shorter preferred, truth fits better", "wrong form fits as well", "other"]
def cls(d):
    s, c, k = d["k"]; g = d["diag"] or {}
    if d["exact"]: return 0
    want = BR.FIT[(BR.sim_rand if c == "rand_rand" else BR.rand_classic)(k)["meta"]["noise_family"]] if s == "random" else "lognormal" if s == "wide" and c.endswith("rel") else "normal"
    if d["noise"] != want: return 1
    if g.get("tk"):
        a, b = (set(x.replace("exp: ", "").split(" + ")) for x in (d["v2"], g["tk"]))
        if a < b and d["v2"].startswith("exp:") == g["tk"].startswith("exp:"): return 2
    if g.get("cls") == "search": return 3
    if g.get("cls") in ("prior", "likelihood"): return 4 if g["D"]["fit"] > 0 else 5
    return 6
for d in out: d["c"] = cls(d)
pickle.dump(out, open("mae_gap/gap5.pkl", "wb"))
tot = {col: sum(d[col][0] - d[col][1] for d in out if d["clear_" + col]) for col in ("in_", "ex")}
print("| class | runs | in-range: runs, gap, share | extrapolation: runs, gap, share | suites |\n|---|---|---|---|---|")
for i, n in enumerate(CL):
    Q = [d for d in out if d["c"] == i]; r = []
    for col in ("in_", "ex"): q = [d for d in Q if d["clear_" + col]]; g = sum(d[col][0] - d[col][1] for d in q); r.append(f"{len(q)}, {g:.2f}, {100 * g / tot[col]:.0f}%")
    print(f"| {n} | {len(Q)} | {r[0]} | {r[1]} | {', '.join(f'{s} {k}' for s, k in C.Counter(d['k'][0] for d in Q).most_common())} |")
print("total", len(out), tot)
for i in (1, 2, 6): print(CL[i], [(d["k"], d["noise"], d["v2"][:40], (d["diag"] or {}).get("cls"), round(d["ex"][0]-d["ex"][1],2)) for d in out if d["c"] == i])
Q=[d for d in out if d["c"]==0]; print("exact: best pkg", C.Counter(d["ex"][2] for d in Q))
Q=[d for d in out if d["c"]==4]; print("shorter: prior vs paramcost", C.Counter(d["diag"]["cls"] for d in Q), "bits D median", sorted(d["diag"]["D"]["bits"] for d in Q))
Q=[d for d in out if d["c"]==3]; print("search: exp-top MAP", sum(d["v2"].startswith("exp:") for d in Q), "of", len(Q), "; fair_term", sum(d["k"][0]=="fair_term" for d in Q), "gap ex of exp-top", round(sum(d["ex"][0]-d["ex"][1] for d in Q if d["v2"].startswith("exp:") and d["clear_ex"]),2))
allq=[d for d in out if d["v2"].startswith("exp:") and not d["exact"]]; print("exp-top non-exact runs", len(allq), "ex gap", round(sum(d["ex"][0]-d["ex"][1] for d in allq if d["clear_ex"]),2), "fair_term", sum(d["k"][0]=="fair_term" for d in allq))
