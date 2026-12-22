"""Final proof on the sealed plan: every pair (form, reference) and (form, form) with equal input number, both directions, and forms against forms with frozen inputs; asserts no overlap.  usage: python pairs.py K/N [same|frozen] [pool.json]
same: equal input number (5 starts) and forms against each other with frozen inputs; frozen: references with more inputs, second pass with new random starts."""
import sys, json, zlib, numpy as np
from overlap import F, mine, refs, sample, fit, maps, symm, monomial
only = sys.argv[4] if len(sys.argv) > 4 else ''  # restrict to pairs with one form
i, m = map(int, sys.argv[1].split("/")); what = sys.argv[2]; N = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else [n for v in json.load(open("plan.json")).values() for n, _ in v]
G = refs() | {"own:" + n: mine(n) for n in N}; more = lambda n, r: G[r][2] > len(F[n][1]); J = [(n, r) for n in N for r in G if (only in (n, r[4:]) or not only) and r != "own:" + n and (more(n, r) and not r.startswith("own:") and not monomial(*G[r]) if what == "frozen" else G[r][2] == len(F[n][1]) or r.startswith("own:") and more(n, r)) and zlib.crc32((r + "|" + n).encode()) % m == i]; bad = []
for n, r in J:
    rng = np.random.default_rng(zlib.crc32((r + n).encode())); g, k0, p = G[r]; X, y = sample(n, rng, 40); e = fit(g, k0, X, y, maps(len(X), p, symm(g, k0, p, rng)), p, rng, 2 if what == "frozen" else 5)
    if e < 1e-5: bad.append((n, r, float(e))); print("OVERLAP", n, "|", r, e, flush=True)
assert not bad, bad
print("OK", i, len(J), "pairs")
