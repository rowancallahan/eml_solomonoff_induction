"""Tables of the like-for-like cells (results/rand_like.jsonl) against the stored rows: v2_classic (original constants, classic conditions) and rand_classic (jittered constants, random conditions). All: domain rule, strict."""
import json, numpy as np
rd = lambda f: [json.loads(l) for l in open(f"results/{f}.jsonl")]
L, V, Q = rd("rand_like"), {(r["target"], r["lvl"], r["seed"]): r for r in rd("v2_classic")}, {r["seed"]: r for r in rd("rand_classic")}
C = {c: [r for r in L if r["cell"] == c] for c in sorted({r["cell"] for r in L})}; NAMED = ("Monod", "Michaelis", "Hill", "Haldane", "Planck", "Bateman")
def pair(n, a, b): a, b = np.array(a, bool), np.array(b, bool); assert len(a) == len(b); print(f"| {n} | {len(a)} | {a.sum()} | {b.sum()} | {(a & ~b).sum()} | {(~a & b).sum()} |")
print("| comparison (A vs B, same draws) | n | A | B | only A | only B |\n|---|---|---|---|---|---|")
J = C["jit_classic"]; law = lambda i: __import__("rand_like").GRID[i]; o = [V[law(r["index"])]["rule_recovered"] for r in J]; j = [r["rule_strict"] for r in J]
pair("classic conditions: original vs jittered constants", o, j)
for l in (.01, .05): ix = [k for k, r in enumerate(J) if law(r["index"])[1] == l]; pair(f"  {l:.0%} noise", [o[k] for k in ix], [j[k] for k in ix])
for n in NAMED: ix = [k for k, r in enumerate(J) if law(r["index"])[0].startswith(n)]; pair("  " + n, [o[k] for k in ix], [j[k] for k in ix])
I = C.get("inner_classic", []); g = [__import__("rand_like").IGRID[r["index"]] for r in I]; o = [V[a[0], a[2], a[3]]["rule_recovered"] for a in g]; j = [r["rule_strict"] for r in I]; pair("classic conditions: original vs EVERY inner constant jittered (13 laws)", o, j)
for n in dict.fromkeys(a[1] for a in sorted(g)): ix = [k for k, a in enumerate(g) if a[1] == n]; pair("  " + n, [o[k] for k in ix], [j[k] for k in ix])
O = [r for r in C["orig_rand"] if Q[r["index"]]["noise_family"] in ("normal", "hetero1", "hetero|f|", "lognormal", "poisson")]; o = [r["rule_strict"] for r in O]; j = [Q[r["index"]]["rule_strict"] for r in O]; q = [Q[r["index"]] for r in O]; pair("random conditions: original vs jittered constants", o, j)
for n, f in (("SNR >= 10, N >= 200", lambda r: r["snr"] in (10, 50) and r["N"] >= 200), ("  and no extra term", lambda r: r["snr"] in (10, 50) and r["N"] >= 200 and len(r["terms"]) == 1), ("  with extra term", lambda r: r["snr"] in (10, 50) and r["N"] >= 200 and len(r["terms"]) > 1),
             ("no extra term", lambda r: len(r["terms"]) == 1), ("extra term", lambda r: len(r["terms"]) > 1)): ix = [k for k, r in enumerate(q) if f(r)]; pair(n, [o[k] for k in ix], [j[k] for k in ix])
base = {n: V[n, .05, 0]["rule_recovered"] for n, _, _ in map(law, range(240))}
for c in C:
    if c.startswith("one"): S = C[c]; pair("classic, 5%, seed 0 vs " + c, [base[list(base)[r["index"]]] for r in S], [r["rule_strict"] for r in S])
print("over budget:", {c: sum("status" in r for r in S) for c, S in C.items()})
