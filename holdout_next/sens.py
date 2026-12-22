"""Every input and every constant of a form must matter: changing it by its own range moves f by > 1% of sd(f).  usage: python sens.py"""
import numpy as np
from overlap import F, mine
for n in F:
    s, box, K, *_ = F[n]; f, k0, p = mine(n); rng = np.random.default_rng(0); X = np.stack([rng.uniform(b[0], b[1], 2000) for b in box]); y = np.broadcast_to(f(k0, *X), 2000); d = {}
    for j in range(p): Z = X.copy(); Z[j] = rng.permutation(Z[j]); d[f"x{j}"] = np.std(f(k0, *Z) - y) / np.std(y)
    for j, (a, b) in enumerate(K): k = list(k0); k[j] = a; v = f(k, *X); k[j] = b; w = f(k, *X); d[f"k{j}"] = np.std(w - v) / np.std(y) + (np.std(w - v) == 0) * abs(np.mean(w - v)) / np.std(y)
    bad = {q: round(float(v), 4) for q, v in d.items() if v < .02}
    if bad: print(n, bad)
