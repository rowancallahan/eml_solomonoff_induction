"""The frequency grid when picking inputs for p > 12 (notes/patches/pick_grid.patch) against a331ec8.  GA = checkout of grid-audit (4c52bde or later); BUDGET = wall seconds per fit; NP = fits at a time; STATES = directory for the 2000 best scored states of each fit (one arm only)
python grid_test.py run BASE_DIR|- GRID_DIR OUT.jsonl K/N BLOCK .. (each set's two fits directly after each other; -: grid only) | report OUT.jsonl .. (rows with arm base / grid).  Marks: notes/mild_symbolic.md, written before the run.
blocks: tune 810,000-810,199 (p > 12); fresh 810,200-810,299; waves 810,700-810,999, only the sets with p > 12 and a detectable sin / cos term (chosen from the generator, before any fit)."""
import os, sys, json, subprocess, numpy as np; os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"; GA = os.environ["GA"]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [GA + "/audit", GA]
import family as F
def block(b):
    M = {s: F.draw(s)["meta"] for s in dict(tune=range(810_000, 810_200), fresh=range(810_200, 810_300), waves=range(810_700, 811_000))[b]}
    return [s for s, m in M.items() if b == "fresh" or m["p"] > 12 and (b == "tune" or any(t["seen"] and t["kind"] in ("sin", "cos") for t in m["terms"]))]
def one(code, s):
    sys.path[:0] = [code, HERE]; import bench_unified as U, model, infer; assert model.__file__.startswith(code) and infer.__file__.startswith(code); import decide as DE, family_grade as G; D = F.draw(s); M = D["meta"]
    r = U.fit(D["X"], D["y"], "normal", budget=float(os.environ["BUDGET"]), seed=s, max_gb=8)[1]; e = DE.eq(r["st"], M["p"], D["X"])
    if "STATES" in os.environ: import pickle; C = sorted(r["m"].finite(), key=lambda c: -c.lp)[:2000]; pickle.dump(dict(seed=s, noise=r["m"].noise, states=[(c.top, c.trees, c.lev, c.lpr, c.v) for c in C]), open(f"{os.environ['STATES']}/{s}.pkl", "wb"))
    return dict(seed=s, secs=round(r["secs"], 1), lp=r["st"].lp, expr=e) | {k: M[k] for k in ("cell", "p", "N", "k", "m", "noise")} | G.grade(e, D)
def run(base, grid, out, shard, *B):
    from multiprocessing.pool import ThreadPool; k, n = map(int, shard.split("/")); S = [(b, s) for b in B for s in block(b)][k::n]; done = {(r["seed"], r["arm"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set(); print(len(S), "sets", flush=True)
    def go(j):
        b, s = j; o = []
        for a, d in (("base", base), ("grid", grid))[::1 if s % 2 else -1]:
            if d == "-" or (s, a) in done: continue
            p = subprocess.run([sys.executable, os.path.abspath(__file__), "one", os.path.abspath(d), str(s)], capture_output=True, text=True); assert p.returncode == 0, (j, a, p.stderr[-1500:]); o.append(json.loads(p.stdout.splitlines()[-1]) | dict(arm=a, block=b))
        return o
    with ThreadPool(int(os.environ.get("NP", 3))) as P, open(out, "a") as f:
        for o in P.imap_unordered(go, S): f.write("".join(json.dumps(r) + "\n" for r in o)); f.flush()
def report(*files):
    import pandas as pd, posterior as Q; d = pd.concat([pd.read_json(f, lines=True) for f in files]); b, g = (d[d.arm == a].set_index("seed").sort_index() for a in ("base", "grid")); assert b.index.equals(g.index) and b.index.is_unique; marks = {}
    for n in dict.fromkeys(b.block):
        k = b.block == n; u, v = b[k], g[k]; e, r = Q.error(u.mse_in - v.mse_in, Q.TAU["error"]), Q.rate(v.right, u.right, Q.TAU["rate"]); L = v.cell == "L"; t = v.secs.median() / u.secs.median() - 1
        print(f"{n}: {k.sum()} sets | error {u.mse_in.mean():.4f} -> {v.mse_in.mean():.4f}, {Q.show(e, 'error', .8)} | right {u.right.sum()} -> {v.right.sum()}, {Q.show(r, 'rate', .8)} | mild found {u.mild_found.sum()} -> {v.mild_found.sum()} of {u.mild.sum()} | false symbolic per L set {u.false_sym[L].mean():.3f} -> {v.false_sym[L].mean():.3f} ({L.sum()}), other {u.false_sym[~L].mean():.2f} -> {v.false_sym[~L].mean():.2f} | median s {u.secs.median():.1f} -> {v.secs.median():.1f} ({t:+.0%}), sum {u.secs.sum():.0f} -> {v.secs.sum():.0f}")
        if n == "fresh": marks |= dict(error=np.percentile(e, 10) > -.01, right=np.percentile(r, 10) > -.03, false_L=v.false_sym[L].mean() <= .05, time=t <= .2)
    k = b.block.isin(["fresh", "waves"]) & (b.mild > 0); x = (g.mild_found - b.mild_found)[k]; z = Q.rate(x > 0, x < 0); print(f"claim: {k.sum()} sets with a detectable mild term, more found in {(x > 0).sum()}, fewer in {(x < 0).sum()} | {Q.show(z, 'rate', .8)}"); marks["more terms"] = np.percentile(z, 10) > 0
    print("marks:", {a: "pass" if q else "FAIL" for a, q in marks.items()}, "->", "PASS" if all(marks.values()) and len(marks) == 5 else "not passed"); q = (g.mse_in - b.mse_in).abs() > .01; q |= g.mild_found != b.mild_found; q |= g.right != b.right; c = ["mse_in", "right", "mild_found", "false_sym", "lp"]; print(b[q][["block", "cell", "p", "N", "mild"] + c].join(g[q][c], rsuffix="_grid").round(3).to_string())
if __name__ == "__main__": print(json.dumps(one(sys.argv[2], int(sys.argv[3])), default=float)) if sys.argv[1] == "one" else globals()[sys.argv[1]](*sys.argv[2:])
