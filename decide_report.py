"""python decide_report.py ROWS.jsonl : best equation (map), projected equation (proj), median probability model (half), closest scored state (near), plain average (avg); paired sign-flip tests against map (100,000 flips), and where the losses of map come from."""
import sys, numpy as np, pandas as pd
d = pd.read_json(sys.argv[1], lines=True).sort_values("seed"); assert d.seed.is_unique; rng = np.random.default_rng(0)
def flip(x): x = np.asarray(x, float); z = np.concatenate([rng.choice([-1., 1.], (10_000, len(x))) @ x for _ in range(10)]); return (1 + (np.abs(z) >= abs(x.sum()) - 1e-12).sum()) / 100_001
P = [("all", d.seed > 0), ("L", d.cell == "L"), ("M", d.cell == "M"), ("N", d.cell == "N"), ("N < p", d.N < d.p), ("> 8 linear", d.k > 8)] + [(f"noise {q}", np.isclose(d.noise, q)) for q in (.1, .3, 1.)]
print("| part | n | answer | squared error | against map, p | better / worse by > .01 | abs error | right terms | right vars | found of detectable | false per set | terms, mean / max |\n|" + "---|" * 12)
for n, k in P:
    q = d[k]
    for a in ("map", "proj", "half", "near", "avg"):
        x = q[a] - q["map"]; o = f"| {n} | {len(q)} | {a} | {q[a].mean():.4f} | " + (" | " if a == "map" else f"{x.mean():+.4f}, {flip(x):.2g} | {(x < -.01).sum()} / {(x > .01).sum()}") + " | "
        print(o + ("| | | | | |" if a == "avg" else f"{q[a + '_ae'].mean():.4f} | {q[a + '_right'].sum()} | {q[a + '_vars'].sum()} | {q[a + '_found'].sum()} of {q.det.sum()} | {q[a + '_false'].mean():.2f} | {q[a + '_K'].mean():.1f} / {q[a + '_K'].max()} |"))
d["lost"] = d["map"] - d[["o_seen", "o_true"]].min(axis=1); e = d["map"] - d.o_seen; s = d[["d_true", "d_seen"]].max(axis=1)
print("\nmean error: map %.4f, detectable terms %.4f, all true terms %.4f | excess over the detectable terms > .01: %d sets, sum %.2f" % (d["map"].mean(), d.o_seen.mean(), d.o_true.mean(), (e > .01).sum(), e[e > .01].sum()))
print("truth or its detectable part scores above map by > .5 nats (search):", d[s > .5][["seed", "cell", "p", "N", "k", "m", "noise", "map", "o_seen", "d_true", "d_seen"]].round(3).to_string(index=False) if (s > .5).any() else "none", "| other noise model, not comparable:", d[d.d_true.isna()].seed.tolist())
print(d[e > .01].assign(lost=e)[["seed", "cell", "p", "N", "k", "m", "noise", "map", "proj", "avg", "o_seen", "d_seen", "d_true", "map_K", "proj_K", "w0"]].sort_values("map").round(3).to_string(index=False))
