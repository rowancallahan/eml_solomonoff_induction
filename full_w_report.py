"""w = 1/2 against the present prior from full runs (full_w.sh).   python full_w_report.py ROWS.jsonl ..    GA = checkout of grid-audit.   Marks: notes/full_w.md, committed before any of these runs."""
import os, sys; sys.path[:0] = [os.environ["GA"] + "/audit"]
import numpy as np, pandas as pd, posterior as Q
d = pd.concat([pd.read_json(f, lines=True) for f in sys.argv[1:]]); assert not d.duplicated(["seed", "arm"]).any(); b, g = (d[d.arm == a].set_index("seed").sort_index() for a in ("now", "half")); assert b.index.equals(g.index); m, FAM = {}, ("dev", "final")
for n in dict.fromkeys(b.block):
    assert n != "final" or list(b.index[b.block == n]) == list(range(810_300, 810_500)), "the final block is graded once, complete"
    k = b.block == n; u, v = b[k], g[k]; e, r = Q.error(u.mse_in - v.mse_in, Q.TAU["error"]), Q.rate(v.right, u.right, Q.TAU["rate"]); x = Q.error(u.mse_ex - v.mse_ex, Q.TAU["error"]); t = v.secs.median() / u.secs.median() - 1
    print(f"\n{n}: {k.sum()} sets\n| | now | w = 1/2 | {Q.HEAD} |\n|" + "---|" * 8 + f"\n| error | {u.mse_in.mean():.4f} | {v.mse_in.mean():.4f} | {Q.show(e, 'error', .8)} |\n| extrapolation | {u.mse_ex.mean():.4f} | {v.mse_ex.mean():.4f} | {Q.show(x, 'error', .8)} |\n| right | {u.right.sum()} | {v.right.sum()} | {Q.show(r, 'rate', .8)} |\ngained / lost right: {(v.right & ~u.right.astype(bool)).sum()} / {(~v.right.astype(bool) & u.right).sum()}; median time {t:+.0%}")
    if n in FAM:
        L = u.cell == "L"; print(f"hidden mild terms found {u.mild_found.sum():.0f} -> {v.mild_found.sum():.0f} of {u.mild.sum():.0f} | false symbolic per L set {u.false_sym[L].mean():.3f} -> {v.false_sym[L].mean():.3f}, others {u.false_sym[~L].mean():.2f} -> {v.false_sym[~L].mean():.2f} | false linear per L set {(u.false - u.false_sym)[L].mean():.2f} -> {(v.false - v.false_sym)[L].mean():.2f}")
        for c, q in [(c, u.cell == c) for c in "LMN"] + [("N < p", u.N < u.p), ("noise 1", np.isclose(u.noise, 1))]: print(f"  {c}: {q.sum()} sets, error {u.mse_in[q].mean():.4f} -> {v.mse_in[q].mean():.4f}, right {u.right[q].sum()} -> {v.right[q].sum()}")
    if n == "final":
        E, S = Q.summary(e, "error", .8), Q.summary(r, "rate", .8); m = {"one goal ahead (rule B)": (E["lo"] > 0 and E["median"] >= .01) or (S["lo"] > 0 and S["median"] >= .03), "the other not behind": E["hi"] >= 0 and S["hi"] >= 0, "hidden terms": v.mild_found.sum() >= u.mild_found.sum() - .03 * u.mild.sum(), "false symbolic on L": v.false_sym[L].mean() <= .05, "time": t <= .1}
        strict = E["lo"] > .01 or S["lo"] > .03; print("\nMARKS:", {a: "pass" if q else "FAIL" for a, q in m.items()}, "->", "ALL PASS" if all(m.values()) else "not passed", "| first mark in the strict form (lower end above the amount):", "pass" if strict else "FAIL")
