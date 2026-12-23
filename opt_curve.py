"""Curves over the stated share w of plain terms, from the rows of opt_round.py (OUT=..).   python opt_curve.py FAMILY.json [LAWS.json NEAR.json]    plan: notes/prior_optimization.md"""
import sys, json, numpy as np
T = [[dict(y, cell={"laws": "laws", "near": "near"}.get(y["kind"], y.get("cell")), now=t[0]) for y in t] for f in sys.argv[1:] for t in json.load(open(f))]; V = [y["v"] for y in T[0]]; assert all([y["v"] for y in t] == V for t in T); name = lambda v: "now" if v == "0" else v
def table(title, groups, key, fmt):  # one line per group, one column per w
    print(f"\n**{title}**\n| data | sets | " + " | ".join(map(name, V)) + " |\n|" + "---|" * (len(V) + 2))
    for g, sel in groups:
        q = [t for t in T if sel(t[0])]
        if q: print(f"| {g} | {len(q)} | " + " | ".join(fmt([key(t[j]) for t in q]) for j in range(len(V))) + " |")
mean, total = (lambda d: lambda x: f"{np.mean(x):.{d}f}"), lambda x: f"{sum(x)}"
kinds = [(n, lambda y, c=c: y["cell"] == c) for n, c in (("L, purely linear", "L"), ("M, linear + mild", "M"), ("N, mild only", "N"), ("205 laws", "laws"), ("nearly linear laws", "near"))]
sizes = [(f"{c}, {n}", lambda y, c=c, f=f: y["cell"] in c and f(y)) for c in ("L", "M") for n, f in (("N <= 100", lambda y: y["N"] <= 100), ("N 101-200", lambda y: 100 < y["N"] <= 200), ("N > 200", lambda y: y["N"] > 200))] + [(f"{c}, noise {s}", lambda y, c=c, s=s: y["cell"] == c and np.isclose(y["noise"], s)) for c in ("L", "M") for s in (.1, .3, 1.)]
for t, G in (("by kind of data", kinds), ("by size and noise", sizes)):
    table("Error, " + t, G, lambda y: y["mse_in"], mean(3)); table("Right equations, " + t, G, lambda y: y["right"], total); table("Share of sets with another answer than now, " + t, G, lambda y: y["idx"] != 0, mean(2))
table("Hidden mild terms found", kinds[:3], lambda y: y["mild_found"], total); table("False symbolic terms per set", kinds[:3], lambda y: y["false_sym"], mean(2)); table("False linear terms per set", kinds[:3], lambda y: y["false"] - y["false_sym"], mean(2)); table("Extrapolation error", kinds, lambda y: y["mse_ex"], mean(3))
print("\nsets without any purely linear saved state (w = 1 not defined there, the first state is kept):", {n: sum(not t[0]["linear_state"] for t in T if s(t[0])) for n, s in kinds})
