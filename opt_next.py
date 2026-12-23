"""Two-level surrogate and the next full points (rule: notes/prior_optimization.md).   python opt_next.py CHEAP_FAMILY.pkl CHEAP_LAWS.pkl|- [FULL.jsonl ..]     GA = checkout of grid-audit
Quantities: J (family), false symbolic terms per L set, laws' error and right answers (improvement); each = GP(cheap) + GP(full - cheap at the full points, 0 at the present prior).  Time: GP on the full points only.
FULL: rows of opt_run.py; arms of one round share a file, 'now' is its start point."""
import os, sys, json, pickle; os.environ["OPENBLAS_NUM_THREADS"] = "4"; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.environ["GA"] + "/audit"]
import numpy as np, opt_prior as O; A = dict(err=.01, right=.03); unit = lambda k: (np.array([k[0], np.log((k[1] or O.W0) / (1 - (k[1] or O.W0))), np.log(k[2]), np.log(k[3])]) - O.LO) / (O.HI - O.LO); mv = lambda d: (d.mean(-1), d.var(-1, ddof=1) / d.shape[-1])
def quantities(e, r, f, e0, r0, L):  # rows: settings, columns: data sets -> (mean, variance) per setting
    return dict(J=mv((e0 - e) / A["err"] + (r - r0) / A["right"]), falseL=mv(f[..., L])) if L is not None else dict(law_err=mv(e0 - e), law_right=mv(r - r0))
def cheap(z, law): return quantities(z["err"], z["right"], z["false"], z["err"][0], z["right"][0], None if law else z["cell"] == "L")
def full(files):  # -> [(unit point, knobs, {quantity: (mean, var)}, log time ratio)]
    out = []
    for f in files:
        R = [json.loads(l) for l in open(f)]; T = {}; [T.setdefault(r["arm"], {}).__setitem__(r["seed"], r) for r in R]; now = T.pop("now")
        for a, q in T.items():
            assert set(q) == set(now), (f, a, "not complete"); fam, law = ([s for s in sorted(q) if (q[s]["block"] == "laws") == w] for w in (False, True)); c = lambda t, S, k: np.array([[float(t[s][k]) for s in S]]); o = {}
            for S, w in ((fam, 0), (law, 1)):
                L = None if w else np.array([q[s]["cell"] == "L" for s in S]); o |= quantities(c(q, S, "mse_in"), c(q, S, "right"), None if w else c(q, S, "false_sym"), c(now, S, "mse_in"), c(now, S, "right"), L) if S else {}
            th = next(iter(q.values()))["theta"]; out.append((unit(th), th, {k: (float(m[0]), float(v[0])) for k, (m, v) in o.items()}, float(np.log(np.median([r["secs"] for r in q.values()]) / np.median([r["secs"] for r in now.values()])))))
    return out
def surrogate(C, F, Z):  # -> {quantity: (mean, sd) at Z}
    o = {}
    for k, (m, v) in C.items():
        base = m[0]; G1 = O.GP(O_U, m - base, v); X = [O.UNOW] + [u for u, *_ in F]; at, _ = G1(np.array(X)); G2 = O.GP(np.array(X), np.r_[0., [q[k][0] - base - a for (_, _, q, _), a in zip(F, at[1:])]] / (s := max(np.std(m), 1e-9)), np.r_[0., [q[k][1] for _, _, q, _ in F]] / s ** 2)
        a, sa = G1(Z); b, sb = G2(Z); o[k] = base + a + s * b, np.hypot(sa, s * sb)
    return o
if __name__ == "__main__":
    zf = pickle.load(open(sys.argv[1], "rb")); O_U = zf["U"]; C = cheap(zf, False)
    if sys.argv[2] != "-": zl = pickle.load(open(sys.argv[2], "rb")); assert np.array_equal(zl["U"], O_U); C |= cheap(zl, True)
    F = full(sys.argv[3:]); Z = np.vstack([O.UNOW, O.points(4096)]); P = surrogate(C, F, Z); m, sd = P["J"]; ok = P["falseL"][0] <= .05
    if "law_err" in P: ok &= (P["law_err"][0] >= -.01) & (P["law_right"][0] >= -.03)
    if F: ok &= O.GP(np.array([O.UNOW] + [u for u, *_ in F]), np.r_[0., [t for *_, t in F]], np.full(len(F) + 1, 1e-3))(Z)[0] <= np.log(1.1)
    f = lambda i: " ".join(f"{q:.3f}" for q in O.knobs(Z[i])); best = max(0., m[ok].max() if F else 0.); g = np.where(ok, O.expected_gain(m, sd, best), -1.); i = int(np.argmax(g))
    for u, th, q, t in F: print("full:", th, {k: f"{a:.3f} +- {v ** .5:.3f}" for k, (a, v) in q.items()}, f"time x{np.exp(t):.2f}")
    print(f"allowed: {ok.mean():.2f} of the space | present prior: J {m[0]:.2f} +- {sd[0]:.2f}"); j = int(np.argmax(np.where(ok, m, -np.inf))); print(f"best posterior mean: J {m[j]:.2f} +- {sd[j]:.2f} at t w s c = {f(j)}")
    print(f"next full point 1: {f(i)}, expected gain {g[i]:.2f}, J {m[i]:.2f} +- {sd[i]:.2f}"); u = Z[i]; q = {k: (float(p[0][i]), 1e-9) for k, p in P.items()}; P2 = surrogate({"J": C["J"]}, F + [(u, None, q, 0.)], Z)["J"]; b2 = max(best, float(m[i])); g2 = np.where(ok, O.expected_gain(*P2, b2), -1.); i2 = int(np.argmax(g2)); print(f"next full point 2 (first one set to its mean): {f(i2)}, expected gain {g2[i2]:.2f}, J {P2[0][i2]:.2f} +- {P2[1][i2]:.2f}")
    R = np.array([unit(k) for k in [(0, w, 1, 1) for w in (.115, .15, .2, .25, .33, .5, .6, .7, .8, .9)] + [(t, 0, 1, 1) for t in (.25, .5, 1)] + [(0, 0, s, 1) for s in (.7, .85, 1.2, 1.4)] + [(0, 0, 1, c) for c in (1 / 16, 1 / 4, 1 / 2, 2, 4)] + [(1, .5, 1, 1), (0, .5, 1, 2)]]); Q = surrogate(C, F, np.clip(R, 0, 1))
    print("\nround values, posterior mean +- sd\n| t | w | s | c | " + " | ".join(Q) + " |\n|" + "---|" * (4 + len(Q))); [print("| " + " | ".join(f"{v:.3g}" for v in O.knobs(u)) + " | " + " | ".join(f"{Q[k][0][n]:.3f} +- {Q[k][1][n]:.3f}" for k in Q) + " |") for n, u in enumerate(R)]
