"""PySR vs v2 on the cells classic / new_forms / fair_term, noise seed 0 (results/rand_base.jsonl, rand_like.jsonl, v2_classic.jsonl). Strict / numeric, same draws. v2 seconds: wall time per run; classic rows have none, there the two noise fits are counted (approximate, other machine)."""
import json, numpy as np, rand_like as L
rd = lambda f: [json.loads(l) for l in open(f"results/{f}.jsonl")]; ix = {g: i for i, g in enumerate(L.GRID)}; B = rd("rand_base")
V = {("classic", ix[r["target"], r["lvl"], r["seed"]]): r | dict(strict_=r["rule_recovered"]) for r in rd("v2_classic")} | {(r["cell"], r["index"]): r | dict(strict_=r["rule_strict"]) for r in rd("rand_like")}
sec = lambda r: r.get("wall", r["secs"] + r["rule_secs"] if r["rule_noise"] != "normal" else 2 * r["secs"])
print("| cell (noise seed 0) | n | v2 strict | v2 within 60 s | PySR 60 s strict | PySR any front member | v2 only / PySR only |\n|---|---|---|---|---|---|---|")
for c in [c for c in ("classic", "new_forms", "fair_term") if any(r["suite"] == c for r in B)]:
    P = {r["seed"]: r for r in B if r["suite"] == c and r["method"] == "pysr"}; v = np.array([V[c, i]["strict_"] for i in P]); s = np.array([sec(V[c, i]) for i in P]); p = np.array([r["strict"] for r in P.values()])
    print(f"| {c} | {len(P)} | {v.sum()} | {(v & (s <= 60)).sum()} (median {np.median(s):.0f} s, p90 {np.quantile(s, .9):.0f} s) | {p.sum()} | {sum(r['front_strict'] for r in P.values())} | {(v & ~p).sum()} / {(p & ~v).sum()} |")
