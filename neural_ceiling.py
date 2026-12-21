"""Ceiling for ANY better proposal on the mini-set: is the true graph's exact lp above the best lp found? (random draws except laws: truth terms parsed into trees with their true constants as starts)."""
import re, sys, json, collections, numpy as np, graph_eml as G, bench_rand as BR
from fractions import Fraction
x = lambda i: ("x", int(i) - 1); F = r"(-?[\d.]+(?:e[+-]?\d+)?)"
def pw(i, a): a = float(a); e = x(i); b = {.5: ("sqrt", e), 1: e, 2: ("sq", e), 3: ("cube", e)}[abs(a)]; return b if a > 0 else ("inv", b)
def tree(t):  # term string of bench_rand.draw -> (tree, constants)
    t = t.split("*", 1)[1]
    if m := re.fullmatch(r"x(\d+)", t): return x(m[1]), ()
    if m := re.fullmatch(r"x(\d+)\*x(\d+)", t): return ("mul", x(m[1]), x(m[2])), ()
    if m := re.fullmatch(r"x(\d+)/x(\d+)", t): return ("div", x(m[1]), x(m[2])), ()
    if m := re.fullmatch(rf"exp\({F}\*x(\d+)\)", t): return ("exp", ("sc", x(m[2]))), (float(m[1]),)
    if m := re.fullmatch(r"ln\(x(\d+)\)", t): return ("ln", x(m[1])), ()
    if m := re.fullmatch(rf"sin\({F}\*x(\d+)\)", t): return ("sin", ("sc", x(m[2]))), (float(m[1]),)
    if m := re.fullmatch(rf"x(\d+)\^(\d+)/\({F}\^\d+\+x\d+\^\d+\)", t): return ("inv", ("sh", pw(m[1], m[2]))), (float(m[3]) ** int(m[2]),)
    if m := re.fullmatch(r"x(\d+)\*x(\d+)/x(\d+)\^2", t): return ("div", ("mul", x(m[1]), x(m[2])), ("sq", x(m[3]))), ()
    if m := re.fullmatch(rf"x(\d+)\^{F}", t): return pw(m[1], m[2]), ()
    assert 0, t
VS = sys.argv[1:]; R = {v: {(r["suite"], r["case"]): r for r in map(json.loads, open(f"results/mini_{v}.jsonl"))} for v in VS}; C = collections.Counter()
for k in sorted(k for k in R[VS[0]] if k[0] == "rand"):
    if R[VS[0]][k]["fam"] == "law": continue
    Z = BR.draw(k[1]); m = G.Model(Z["X"], Z["y"], BR.FIT[Z["meta"]["noise_family"]]); T = []
    if Z["meta"]["fam"] == "mult_log": V = re.findall(rf"x(\d+)\^{F}", Z["terms"][0]); T = [m.state(1, [(("ln", x(i)), ()) for i, _ in V])]
    else: T = [m.state(0, [(G.canon(e), c) for e, c in map(tree, Z["terms"])])]
    lt = max(t.lp for t in T); lb = max(R[v][k]["lp"] for v in VS); s = any(R[v][k]["strict"] for v in VS); g = lt - R[VS[0]][k]["lp"]; assert np.isfinite(lt), k
    c = "solved by base" if R[VS[0]][k]["strict"] else "truth above base by > .5 (search miss)" if g > .5 else "truth below or equal (posterior prefers another graph)"; C[c] += 1
    if not R[VS[0]][k]["strict"]: print(k[1], Z["meta"]["fam"], Z["meta"]["noise_family"], "snr", Z["meta"]["snr"], "N", Z["meta"]["N"], "p", Z["meta"]["p"], f"| truth - base {g:+.1f}, truth - best variant {lt - lb:+.1f}", "| solved by a variant" * (s))
print(dict(C))
