"""figures/mcmc_vs_enum_svi.png + markdown tables for notes/mcmc.md, from results/mcmc_*.jsonl."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from mcmc_bench import TARGETS, LEVELS, CHAINS
rd = lambda f: [json.loads(l) for l in open(f"results/{f}.jsonl")]
noise = {m: rd(f"mcmc_noise_{m}") for m in ("enum", "svi")}
runs = {v: rd(f"mcmc_runs_{v}") for v in ("prior", "dd", "svi_prop", "svi_init")}
C = dict(enum="#257de0", svi="#f47230", prior="#00b894", dd="#f2a600", svi_prop="#ee7fac", svi_init="#008a17")
LBL = dict(enum="enumeration", svi="SVI proposals", prior="MCMC, prior moves", dd="MCMC + residual pool",
           svi_prop="MCMC + SVI-weighted pool", svi_init="MCMC, SVI init")
MK = dict(enum="o", svi="s", prior="^", dd="v", svi_prop="D", svi_init="P")

def at(r, t):  # MCMC summary at per-chain time t (largest curve point <= t)
    c = [x for x in r["curve"] if x["t"] <= t + 1e-9]; return c[-1] if c else None

def rec(m, lev, targets=TARGETS, key="rec_top", cpu=None):  # cpu: MCMC budget incl. pool / SVI set-up (default: all)
    if m in noise:
        rs = [r for r in noise[m] if r["noise"] == lev and r["target"] in targets]
        return np.mean([r["recovered"] for r in rs]), np.mean([r["rec_mass_top10"] for r in rs]), len(rs)
    rs = [r for r in runs[m] if r["level"] == lev and r["target"] in targets]
    s = [at(r, 99 if cpu is None else (cpu - r["pre_secs"]) / CHAINS) for r in rs]
    return np.mean([x[key] if x else 0 for x in s]), np.mean([x["true_mass"] if x else 0 for x in s]), len(rs)

fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
x = np.arange(len(LEVELS))
for j, m in enumerate(["enum", "svi", "prior", "dd", "svi_prop", "svi_init"]):
    r = [rec(m, l) for l in LEVELS]
    ax[0].plot(x + (j - 2.5) * .03, [a for a, _, _ in r], marker=MK[m], color=C[m], lw=2, ms=8, label=LBL[m])
    ax[1].plot(x, [b for _, b, _ in r], marker=MK[m], color=C[m], lw=2, ms=8, label=LBL[m])
allt = sorted({r["target"] for r in noise["enum"]})
for m in ["enum", "svi"]:
    ax[2].plot(x, [rec(m, l, allt)[0] for l in LEVELS], marker=MK[m], color=C[m], lw=2, ms=8, label=LBL[m] + f" ({len(allt)} targets)")
for a, t in zip(ax[:3], ["A. top formula recovered (7 targets)", "B. posterior mass on the true function (7 targets)",
                          "C. enumeration vs SVI, all 19 wide targets"]):
    a.set_xticks(x, [f"{int(l * 100)}%" for l in LEVELS]); a.set_xlabel("noise sd / sd(f)"); a.set_title(t, loc="left", fontsize=10)
    a.set_ylim(-0.03, 1.03); a.grid(axis="y", color="#e7e7e7"); a.spines[["top", "right"]].set_visible(False)
ax[0].legend(fontsize=8, frameon=False, loc="lower left"); ax[2].legend(fontsize=8, frameon=False, loc="lower left")
ts = [x_["t"] for x_ in runs["prior"][0]["curve"]]
for m in ["prior", "dd", "svi_prop", "svi_init"]:
    for lev, ls in zip(LEVELS, ["-", "--", ":"]):
        rs = [r for r in runs[m] if r["level"] == lev]
        ax[3].plot([np.median([r["pre_secs"] for r in rs]) + CHAINS * t for t in ts], [np.mean([at(r, t)["true_mass"] for r in rs]) for t in ts], ls, color=C[m], lw=2,
                   label=LBL[m] if lev == LEVELS[0] else None)
for m in ["enum", "svi"]:
    sec = np.median([r["secs"] for r in noise[m] if r["target"] in TARGETS])
    ax[3].axvline(sec, color=C[m], lw=1, alpha=.6); ax[3].text(sec, 1.0, f" {m}: median {sec:.0f} s", color="#555", fontsize=8, rotation=90, va="top")
    ax[3].plot([sec] * 3, [rec(m, l)[1] for l in LEVELS], MK[m], color=C[m], ms=8, mec="white", label=LBL[m] + " (1/5/20%)")
ax[3].set_xscale("log"); ax[3].set_xticks([4, 10, 20, 40], ["4", "10", "20", "40"]); ax[3].minorticks_off(); ax[3].set_xlabel("CPU-seconds (MCMC: set-up + 8 chains)")
ax[3].set_title("D. true-function mass vs compute\n(MCMC lines: solid 1%, dashed 5%, dotted 20% noise)", loc="left", fontsize=10)
ax[3].set_ylim(-0.03, 1.03); ax[3].grid(axis="y", color="#e7e7e7"); ax[3].spines[["top", "right"]].set_visible(False)
ax[3].legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0.99))
plt.tight_layout(); plt.savefig("figures/mcmc_vs_enum_svi.png", dpi=130)

# tables
print("| target | noise | enum | SVI | MCMC prior | MCMC+pool | MCMC+SVI pool | MCMC SVI-init | mass: enum / SVI / prior / pool |")
print("|---|---|---|---|---|---|---|---|---|")
for tg in TARGETS:
    for lev in LEVELS:
        cell = lambda m: (lambda a, b, n: f"{int(round(a * n))}/{n}" if n else "-")(*rec(m, lev, [tg]))
        ms = " / ".join(f"{rec(m, lev, [tg])[1]:.2f}" for m in ("enum", "svi", "prior", "dd"))
        print(f"| {tg} | {int(lev * 100)}% | " + " | ".join(cell(m) for m in ("enum", "svi", "prior", "dd", "svi_prop", "svi_init")) + f" | {ms} |")
print("\ntotals (recovered / runs) and mean true mass, per noise level")
for m in ["enum", "svi", "prior", "dd", "svi_prop", "svi_init"]:
    print(m, [(f"{rec(m, l)[0] * rec(m, l)[2]:.0f}/{rec(m, l)[2]}", round(rec(m, l)[1], 2)) for l in LEVELS],
          "secs med", np.median([r["secs"] for r in noise[m] if r["target"] in TARGETS]) if m in noise else
          (np.median([r["cpu"] for r in runs[m]]), "sweeps/chain med", np.median([r["sweeps"] for r in runs[m]])))
print("\nall-19-target enum vs SVI:", {m: [f"{rec(m, l, allt)[0] * rec(m, l, allt)[2]:.0f}/{rec(m, l, allt)[2]}" for l in LEVELS] for m in noise})
# SVI miss classification: enum recovered and enum's top score > SVI's top score -> SVI search failure
for l in LEVELS:
    e = {(r["target"], r["seed"]): r for r in noise["enum"] if r["noise"] == l}
    miss = [(r, e[r["target"], r["seed"]]) for r in noise["svi"] if r["noise"] == l and not r["recovered"] and e[r["target"], r["seed"]]["recovered"]]
    print(f"noise {l}: SVI misses that enum recovers {len(miss)}, of which search failures {sum(b['top_score'] > a['top_score'] + 1e-6 for a, b in miss)}")
    both = [r for r in noise["svi"] if r["noise"] == l and not r["recovered"] and not e[r["target"], r["seed"]]["recovered"]]
    print(f"   both miss {len(both)}; SVI top score >= enum top score in {sum(r['top_score'] >= e[r['target'], r['seed']]['top_score'] - 1e-6 for r in both)}")
# equal compute: MCMC at CPU = enum's median seconds and SVI's
for m in ["prior", "dd", "svi_prop", "svi_init"]:
    for ref in ["enum", "svi"]:
        sec = np.median([r["secs"] for r in noise[ref] if r["target"] in TARGETS])
        print(f"{m} at {ref}'s median {sec:.1f} CPU-s:", [f"{rec(m, l, cpu=sec)[0] * rec(m, l)[2]:.0f}/{rec(m, l)[2]}" for l in LEVELS],
              "mass", [round(rec(m, l, cpu=sec)[1], 2) for l in LEVELS])
for m in runs:
    s = [at(r, 99) for r in runs[m]]
    print(m, "convergence: groups agree on top function", f"{np.mean([x['groups_agree'] for x in s]):.2f}",
          "| mean |massA - massB| of top fn", f"{np.mean([abs(x['groupA_top_mass'] - x['groupB_top_mass']) for x in s]):.2f}",
          "| best-visited recovered", f"{np.mean([x['rec_best_visited'] for x in s]):.2f}", "| top state recovered", f"{np.mean([x['rec_top_state'] for x in s]):.2f}")
