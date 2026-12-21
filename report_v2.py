"""graph-v2's tables for notes/graph_v2.md and figures/v2_recovery.png (moved out of bench_unified.py to keep the headline path under 500 lines). usage: python report_v2.py"""
import json, numpy as np
import graph_eml as G

def report():
    """Tables for notes/graph_v2.md (stdout) and figures/v2_recovery.png from results/v2_*.jsonl, the old graph model (results/unified_*.jsonl) and the specialized pipelines."""
    import collections, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    L = lambda f: [json.loads(l) for l in open(f"results/{f}.jsonl")]; med = lambda v: float(np.median(v)) if len(v) else float("nan"); S = ("sanity", "linreg", "classic", "wide", "autofe", "single", "ode")
    V = {s: L(f"v2_{s}") for s in S}; O = {s: L(f"unified_{s}") for s in S if s != "linreg"}; rec = lambda r: r.get("passed", r.get("recovered"))
    d4 = L("svi_bench_D4"); ode_spec = [e["eml_err"][2] for r in L("pde_ode") if r["system"] in ("exp decay", "logistic", "damped oscillator", "Lotka-Volterra", "pendulum + Fourier unit") for e in r["eqs"]]
    spec = dict(classic=("macro grammar", L("classic_macro")), wide=("enumeration", L("wide_enum")), single=("EML tree SVI, depth 4 (13 targets x 3 seeds)", d4),
                ode=("wide EML + Fourier unit", [dict(recovered=o, secs=float("nan")) for o in ode_spec]))
    frac = lambda R: f"{sum(map(bool, map(rec, R)))}/{len(R)}"; rows = []
    print("| suite | v2, generating noise | v2, domain rule | old graph model | specialized pipeline | v2 s/run (median) | old s | specialized s | chains agree | MAP mass | 90% interval coverage |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for s in S:
        R = V[s]; o = O.get(s); sp = spec.get(s); cov = [c for r in R if r.get("refit") and r["recovered"] and s != "single" for c in r["refit"]["covered90"]]  # single: data are an affine map of the target, so refit values are not the truth
        print(f"| {s} | {frac(R)} | {sum(r['rule_recovered'] for r in R)}/{len(R)} |" if "rule_recovered" in R[0] else f"| {s} | {frac(R)} | = |", f"{frac(o) if o else '-'} | {sp[0] + ': ' + frac(sp[1]) if sp else '-'} | {med([r['secs'] for r in R]):.1f} |",
              f"{med([r['secs'] for r in o]):.1f} | " if o else "- |", f"{med([r['secs'] for r in sp[1]]):.1f} |" if sp else "- |", f"{np.mean([r['chains_agree'] for r in R]):.2f} | {med([r['mass'] for r in R]):.2f} | {np.mean(cov):.3f} ({len(cov)}) |" if cov else f"{np.mean([r['chains_agree'] for r in R]):.2f} | {med([r['mass'] for r in R]):.2f} | - |")
        rows.append((s, np.mean([bool(rec(r)) for r in R]), np.mean([bool(rec(r)) for r in o]) if o else np.nan, np.mean([bool(r["recovered"]) for r in sp[1]]) if sp else np.nan))
    by = lambda R, k="target": {t: [r for r in R if r[k] == t] for t in dict.fromkeys(r[k] for r in R)}
    print("\n| classic target | p | v2 | v2 rule | old graph | macro | v2 s | macro s | v2 MAP (seed 0, 1% noise) |\n|---|---|---|---|---|---|---|---|---|")
    bo, bm = by(O["classic"]), by(spec["classic"][1])
    for t, R in by(V["classic"]).items():
        print(f"| {t} | {R[0]['p']} | {frac(R)} | {sum(r['rule_recovered'] for r in R)}/{len(R)} | {frac(bo[t])} | {frac(bm[t])} | {med([r['secs'] for r in R]):.0f} | {med([r['secs'] for r in bm[t]]):.0f} | `{[r['key'] for r in R if r['seed'] == 0 and r['lvl'] == .01][0][:70]}` |")
    print("\n| wide target | v2 | v2 rule | old graph | enumeration |\n|---|---|---|---|---|"); bo, bm = by(O["wide"]), by(spec["wide"][1])
    for t, R in by(V["wide"]).items(): print(f"| {t} | {frac(R)} | {sum(r['rule_recovered'] for r in R)}/{len(R)} | {frac(bo[t])} | {frac(bm[t])} |")
    for s in ("autofe", "single", "ode"):
        print(f"\n| {s} target | v2 | old graph | v2 MAP (first run) |\n|---|---|---|---|"); bo = by(O[s])
        for t, R in by(V[s]).items(): print(f"| {t} | {frac(R)} | {frac(bo[t]) if t in bo else '-'} | `{R[0]['key'][:80]}` |")
    print("\n| linreg regime | p | N | v2 exact | tp / k | fp | interaction found | v2 test R2 | oracle R2 | v2 s | lasso exact | lasso fp | lasso s |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for t, R in by(V["linreg"], "regime").items():
        m = lambda f: np.mean([f(r) for r in R]); b = lambda k, f: np.mean([r["base"][k][f] for r in R])
        print(f"| {t} | {R[0]['p']} | {R[0]['N']} | {frac(R)} | {m(lambda r: r['tp']):.1f} / {R[0]['k']} | {m(lambda r: r['fp'] + len(r['other_roots'])):.1f} | {sum(bool(r['interaction']) for r in R) if 'int' in t else '-'} | {m(lambda r: r['test_r2']):.3f} | {b('oracle', 'test_r2'):.3f} | {med([r['secs'] for r in R]):.0f} |",
              f"{sum(r['base']['lasso']['exact'] for r in R)}/{len(R)} | {b('lasso', 'fp'):.1f} | {b('lasso', 'secs'):.1f} |")
    print("\n| sanity case | passed | exact roots | spurious terms | domain rule noise | max abs(coef - OLS) / OLS sd | max se / OLS se | s |\n|---|---|---|---|---|---|---|---|")
    for t, R in by([dict(r, case=f"{r['kind']} p={r['p']}" + (" dense" if r["dense"] else " sparse" if r["kind"] == "lin" else "")) for r in V["sanity"]], "case").items():
        print(f"| {t} | {frac(R)} | {sum(r['exact'] for r in R)}/{len(R)} | {sum(len(r['spurious']) for r in R)} | {collections.Counter(r['rule_noise'] for r in R).most_common(1)[0][0]} | {max(r['coef_vs_ols_sd'] for r in R if r['exact']):.2g} | {max(r['se_vs_ols'] for r in R if r['exact']):.3f} | {med([r['secs'] for r in R]):.1f} |")
    for r in L("v2_check13"): print(f"\ncheck13 {r['target']}: truth {r['truth_lp']}, old MAP {r['old_map_lp']}, difference {r['truth_minus_old']} nats")
    for r in L("v2_mixcheck"): print(f"\nmixcheck {r['problem']}: visit {r['visit']} vs mass {r['mass']} (max abs diff {r['max_abs_diff']}, of shares among these 6: {r['max_share_diff']}); per-chain visit of the top 2: {r['per_chain_top2']}")
    K = L("v2_kernelcheck"); print(f"\nkernelcheck: {len(K)} state pairs over {len({r['move'] for r in K})} moves, max |empirical - used| outside the multi-path range = {max(max(r['log_ratio_used'][0] - r['log_ratio_empirical'], r['log_ratio_empirical'] - r['log_ratio_used'][1], 0) for r in K):.3f} (max se {max(r['se'] for r in K):.3f})")
    acc = collections.Counter(); [acc.update(r["acc"]) for r in V["classic"]]; print("\naccepted moves, classic (cold chains):", dict(acc))
    # figure: recovery fraction per suite; fixed categorical order (blue = v2, orange = old graph, aqua = specialized), direct value labels, light surface
    fig, ax = plt.subplots(figsize=(8, 4.6)); col = ("#257de0", "#f47230", "#00b894"); lab = ("graph v2 (one posterior)", "old graph model", "specialized pipeline"); n = len(rows)
    for j in range(3):
        for i, r in enumerate(rows):
            if np.isfinite(r[1 + j]): ax.barh(i + (j - 1) * .27, r[1 + j], .24, color=col[j], label=lab[j] if i == 2 else None); ax.text(r[1 + j] + .012, i + (j - 1) * .27, f"{100 * r[1 + j]:.0f}%", va="center", fontsize=8, color="#191919")
    ax.set_yticks(range(n), [f"{r[0]} ({len(V[r[0]])} runs)" for r in rows], color="#191919"); ax.invert_yaxis(); ax.set_xlim(0, 1.12); ax.set_xticks([0, .25, .5, .75, 1], ["0", "25%", "50%", "75%", "100%"], color="#666666")
    ax.set_xlabel("runs with the exact equation recovered", color="#666666"); ax.grid(axis="x", color="#e6e6e6", lw=.8); ax.set_axisbelow(True); [ax.spines[k].set_visible(False) for k in ("top", "right", "left")]; ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(length=0)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3); ax.set_title("Exact recovery per suite", fontsize=10, color="#191919", loc="left", pad=24)
    fig.tight_layout(); fig.savefig("figures/v2_recovery.png", dpi=200)

if __name__ == "__main__":
    report()
