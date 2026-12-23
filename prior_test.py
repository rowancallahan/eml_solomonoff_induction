"""One prior variant against a331ec8, ours only.  python prior_test.py run BASE_DIR HEAVY_DIR SYN_DIR OUT.jsonl | report OUT.jsonl      GA = checkout of grid-audit; BUDGET = wall seconds per fit
family: seeds 810,100-810,199 (audit/family.py, family_grade.py).  near: nearly linear laws, 764,048-764,095, the generator of the three-arm test (bench_final.near; it used 764,000-764,047).  Marks and prior: notes/mild_symbolic.md, written before the run."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, subprocess, numpy as np
FAM, NEAR = list(range(810_100, 810_200)), list(range(764_048, 764_096)); GA = os.environ["GA"]
def one(code, syn, group, s):  # in its own process, with the model of the checkout `code`
    sys.path[:0] = [code, os.path.dirname(os.path.abspath(__file__)), GA + "/audit", GA]; import bench_unified as U, model, infer; assert model.__file__.startswith(code) and infer.__file__.startswith(code)
    if group == "family": import family as F; D = F.draw(s)
    else: sys.path.append(syn); import bench_final as B; assert B.near.__module__ == "bench_final"; D = B.near(s)
    r = U.fit(D["X"], D["y"], "normal", budget=float(os.environ["BUDGET"]), seed=s, max_gb=8)[1]; st = r["st"]; o = dict(group=group, seed=s, secs=round(r["secs"], 1), lp=st.lp, trees=repr(st.trees), top=st.top, noise_model=r["noise"], key=U.key(st)[:300], status="ok")
    if group == "near":
        e = lambda Z, f: (lambda q: min(1., float(np.mean((q - f) ** 2) / f.var())) if np.isfinite(q).all() else 1.)(U.pred(st, Z)); return o | dict(kind=D["meta"]["kind"], mse_in=e(D["Xt"], D["ft"]), mse_ex=e(D["Xe"], D["fe"]), right=bool(U.check(r, D["Xt"], D["ft"], 1e-6)[0]))
    import decide as DE, family_grade as FG; g = FG.grade(DE.eq(st, D["meta"]["p"], D["X"]), D); return o | {k: D["meta"][k] for k in ("cell", "p", "N", "k", "m", "noise")} | g
def run(base, heavy, syn, out):
    from multiprocessing.pool import ThreadPool; done = {(r["group"], r["seed"], r["arm"]) for r in map(json.loads, open(out))} if os.path.exists(out) else set(); J = [(a, d, g, s) for g, S in (("near", NEAR), ("family", FAM)) for s in S for a, d in (("base", base), ("heavy", heavy)) if (g, s, a) not in done]
    def go(j): a, d, g, s = j; p = subprocess.run([sys.executable, os.path.abspath(__file__), "one", d, syn, g, str(s)], capture_output=True, text=True); assert p.returncode == 0, (j, p.stderr[-1500:]); return json.loads(p.stdout.splitlines()[-1]) | dict(arm=a)
    with ThreadPool(int(os.environ.get("NP", 4))) as P, open(out, "a") as f:
        for r in P.imap_unordered(go, J): f.write(json.dumps(r) + "\n"); f.flush()
def report(out):
    import pandas as pd; d = pd.read_json(out, lines=True); rng = np.random.default_rng(0); flip = lambda x: (1 + sum((np.abs(rng.choice([-1., 1.], (10_000, len(x))) @ x) >= abs(x.sum()) - 1e-12).sum() for _ in range(10))) / 100_001
    A = {(g, a): q.set_index("seed").sort_index() for (g, a), q in d.groupby(["group", "arm"])}; b, h = A["family", "base"], A["family", "heavy"]; assert b.index.tolist() == h.index.tolist() == FAM and A["near", "base"].index.tolist() == A["near", "heavy"].index.tolist() == NEAR
    for n, k in [("all", b.p > 0)] + [(c, b.cell == c) for c in "LMN"] + [("> 8 linear", b.k > 8), ("noise 1", b.noise == 1)]:
        x = (h.mse_in - b.mse_in)[k]; print(f"family {n:10s} n {k.sum():3d} | mse {b.mse_in[k].mean():.4f} -> {h.mse_in[k].mean():.4f}, p {flip(x.values):.3g}, better/worse by .01 {(x < -.01).sum()}/{(x > .01).sum()} | right {b.right[k].sum()} -> {h.right[k].sum()} | found {b.found[k].sum()} -> {h.found[k].sum()} of {b.detectable[k].sum()} | false per set {b.false[k].mean():.2f} -> {h.false[k].mean():.2f} | median s {b.secs[k].median():.1f} -> {h.secs[k].median():.1f}")
    u, v = A["near", "base"], A["near", "heavy"]; print(f"near n {len(u)} | mse {u.mse_in.mean():.5f} -> {v.mse_in.mean():.5f} ({v.mse_in.mean() / u.mse_in.mean() - 1:+.1%}) | mse_ex {u.mse_ex.mean():.4f} -> {v.mse_ex.mean():.4f} | right {u.right.sum()} -> {v.right.sum()}")
    x = (h.mse_in - b.mse_in).values; M = dict(error=x.mean() < 0 and flip(x) < .05, right=h.right.sum() >= b.right.sum(), false=h.false.mean() <= .30, near=v.mse_in.mean() <= 1.02 * u.mse_in.mean() and v.right.sum() >= u.right.sum() - 1); print("marks:", {k: "pass" if q else "FAIL" for k, q in M.items()}, "->", "PASS" if all(M.values()) else "FAIL: stop")
if __name__ == "__main__": print(json.dumps(one(*sys.argv[2:5], int(sys.argv[5])), default=float)) if sys.argv[1] == "one" else globals()[sys.argv[1]](*sys.argv[2:])
