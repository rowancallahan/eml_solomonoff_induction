"""Random suite: PySR, Operon and BMS at 600 reference seconds against `combined` at 120 s, same draws; by family, only draws the rival has.  v2 = the old version, up to 300 s (it was never run at 600 s on this suite).  python random600.py"""
import collections, leads as L
D = collections.defaultdict(dict)
for r in L.J("audit_rows"):
    if r["suite"] == "random": D[r["method"]][r["case"], r["seed"]] = r
R = {m: {k: bool(r["right"]) and (m not in ("combined", "v2_new") or r["secs"] <= 121) for k, r in q.items()} for m, q in D.items()}; G = {k: (r["fam"], r["p"], r["N"]) for k, r in D["v2"].items()}
P = [(f, lambda g, f=f: g[0] == f) for f in ("sparse_lin", "lin_odd", "mult_log", "rational", "law", "periodic")] + [("linear", lambda g: g[0] in ("sparse_lin", "lin_odd")), ("all so far", lambda g: True)]
print("| part | rival at 600 s | draws | combined 120 s | rival | on its front | rival 120 s | v2 (300 s) | combined's wins:losses | p | verdict |\n|" + "---|" * 11)
for n, f in P:
    for b in ("pysr_600", "pysr_600_pick", "operon_600", "bms_600"):
        K = [k for k in R.get(b, {}) if f(G[k])]
        if not K or n not in ("linear", "all so far") and len(K) < 17: continue
        q = L.right({k: R["combined"][k] for k in K}, {k: R[b][k] for k in K}, "random"); s = lambda m: sum(R[m][k] for k in K); fr = [D[b][k].get("front") for k in K]
        print(f"| {n} | {b} | {len(K)} | {s('combined')} | {s(b)} | {'-' if None in fr else sum(fr)} | {s(b.replace('_600', ''))} | {s('v2')} | {q['wins']}:{q['losses']} | {q['p']:.2g} | {q['verdict']} |")
