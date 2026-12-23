"""How often a reported equation leaves the scale of y on a held-out row (five folds, 28 development sets). usage: python real_blowup.py
blow-up: not finite, or outside [min y - k R, max y + k R], y and R = max - min from the training rows. Distance of a row from the training box: the largest excess over the inputs the equation uses, in units of (training range of that input / training N)."""
import re, collections, numpy as np, real_cv as C, real_cv_report as R
used = lambda o: sorted({int(a) - 1 for a in re.findall(r"[xX](\d+)", o.get("key", o.get("eq")))}); T = collections.defaultdict(lambda: np.zeros(8, int)); L = []; folds = collections.defaultdict(set)
for r in R.rows():
    if r["split"][0] != "f" or r["status"] != "ok": continue
    X, y, Z, z = C.split(r["dataset"], r["split"]); lo, hi, w = X.min(0), X.max(0), np.ptp(y); d = np.mean((z - np.median(y)) ** 2)
    for m, o in r["out"].items():
        p, u = np.array(o["pred"], float), used(o); ex = (np.maximum(lo - Z, Z - hi) / (hi - lo) * len(y))[:, u].max(1) if u else np.full(len(z), -1.); inf = ~np.isfinite(p); q = np.where(inf, np.inf, np.maximum(y.min() - p, p - y.max()) / w)
        T[m] += [len(z), (ex > 0).sum(), inf.sum(), (q > 3).sum(), (q > 1).sum(), ((q > 1) & (ex > 0)).sum(), (inf & (ex > 0)).sum(), 1]
        for i in np.flatnonzero(q > 1): folds[m].add((r["dataset"], r["split"])); L.append((m, r["dataset"], r["split"], q[i], ex[i], Z[i, u], lo[u], hi[u], np.mean((p - z) ** 2) / d, (o.get("key", o.get("eq")))[:90]))
print("| method | folds | held-out rows | outside the training box | not finite | > 3 R beyond y | > 1 R beyond y | of these outside the box | folds touched |\n|---|---|---|---|---|---|---|---|---|")
for m, t in T.items(): print(f"| {m} | {t[7]} | {t[0]} | {t[1]} | {t[2]} | {t[3]} | {t[4]} | {t[5]} | {len(folds[m])} |")
print("\n| method | set, fold | beyond y, in R | distance from the box, in range / N | error of the fold | equation |\n|---|---|---|---|---|---|")
for l in sorted(L, key=lambda l: (l[0], -l[3])): print(f"| {l[0]} | {l[1]} {l[2]} | {l[3]:.3g} | {'inside' if l[4] <= 0 else f'{l[4]:.1f}'} | {l[8]:.3g} | `{l[9]}` |")
