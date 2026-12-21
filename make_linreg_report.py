"""results/linreg_ours.jsonl -> figures/linreg.png + markdown table (stdout)."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import bench_linreg as B
R = [json.loads(l) for l in open("results/linreg_ours.jsonl")]; regs = [r for r in sorted(B.REGIMES, key=lambda r: ("n50" in r, B.REGIMES[r]["p"], "int" in r)) if any(x["regime"] == r for x in R)] + sorted({x["regime"] for x in R if x["regime"] not in B.REGIMES}, key=lambda r: (int(r.split("_")[0][1:]), r))
sel = lambda g: [x for x in R if x["regime"] == g]; m = lambda v: float(np.mean(v)); ok = lambda d, gam: d["fp"] == 0 and d["missed"] == 0 and (not gam or d["interaction"])
rows = ["| regime | method | exact recovery | recovered (+3 sd) | TP / k | FP | FP nodes | interaction | max coef err | test R2 | wall s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for g in regs:
    r = sel(g); gam = r[0]["inter"]; n = len(r)
    rows.append(f"| {g} | MCMC (ours) | {sum(x['exact'] for x in r)}/{n} | {sum(x['recovered'] for x in r)}/{n} | {m([x['tp'] for x in r]):.1f}/{r[0]['k']} | {m([x['fp'] for x in r]):.1f} | {m([x['fp_nodes'] for x in r]):.1f} | {sum(bool(x['interaction']) for x in r)}/{n if gam else 0} | {max(x['max_err'] for x in r if x['max_err'] is not None):.3f} | {m([x['test_r2'] for x in r]):.3f} | {m([x['wall'] for x in r]):.1f} |")
    for nm in ("lasso", "enet", "oracle"):
        d = [x[nm] for x in r]; me = [x["max_err"] for x in d if x["max_err"] is not None]
        rows.append(f"| {g} | {nm} | {sum(ok(x, gam) for x in d)}/{n} | {sum(x['recovered'] for x in d) if nm == 'oracle' else '-'}{'/' + str(n) if nm == 'oracle' else ''} | {m([x['tp'] for x in d]):.1f}/{r[0]['k']} | {m([x['fp'] for x in d]):.1f} | - | {'0/' + str(n) if gam and nm != 'oracle' else ('%d/%d' % (n, n) if gam else 0)} | {max(me):.3f} | {m([x['test_r2'] for x in d]):.3f} | {m([x.get('wall', 0) for x in d]):.1f} |")
print("\n".join(rows))
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2)); x = np.arange(len(regs)); w = .2
for i, (nm, c) in enumerate((("ours", "C0"), ("lasso", "C1"), ("enet", "C2"), ("oracle", "k"))):
    ax[0].bar(x + (i - 1.5) * w, [m([(xx["exact"] if nm == "ours" else ok(xx[nm], xx["inter"])) for xx in sel(g)]) for g in regs], w, color=c, label=nm)
    ax[1].bar(x + (i - 1.5) * w, [m([(xx["test_r2"] if nm == "ours" else xx[nm]["test_r2"]) for xx in sel(g)]) for g in regs], w, color=c, label=nm)
ax[0].set(title="Exact recovery rate (5 seeds; incl. interaction node)", ylim=(0, 1.05)); ax[1].set(title="Test R2", ylim=(.5, 1.0))
for a in ax[:2]: a.set_xticks(x); a.set_xticklabels(regs, rotation=60, ha="right"); a.legend(fontsize=7)
ax[2].bar(x, [m([xx["wall"] for xx in sel(g)]) for g in regs], color="C0"); ax[2].set(yscale="log", title="MCMC wall s / run (4 parallel)"); ax[2].set_xticks(x); ax[2].set_xticklabels(regs, rotation=60, ha="right")
plt.tight_layout(); plt.savefig("figures/linreg.png", dpi=130)
