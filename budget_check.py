"""Can the data tell a nonlinear truth from its best linear approximation? margin = N / 2 log(1 + v snr^2) - extra price (nats), against the stored outcome of each random draw.
v = share of var(f) that no linear function of the truth's inputs explains; price = shape code + 1/2 log(1 + N) per real, truth minus linear graph (the cheaper of: all its inputs, none).  usage: python budget_check.py ROWS.jsonl.."""
import sys, json, numpy as np, graph_eml as G, bench_rand as BR, rand_diag as RD
def margin(r):
    D = (BR.sim_rand if r["suite"] == "rand_rand" else BR.rand_classic)(r["seed"]); X, p, N = D["X"], D["X"].shape[1], len(D["y"]); L = np.log1p(N) / 2; out = []
    f, y = D["ft"], D["y"]; snr = r["snr"] if r["snr"] != "shape5" else np.std(f) / np.sqrt(np.mean(f ** 2) / 5)
    for t, R in RD.truths(D["terms"], r["fam"]):
        S = sorted(set().union(*map(G.xvars, R))); R = tuple(map(G.canon, R)); res = lambda J: f - (A := np.c_[np.ones(len(f)), D["Xt"][:, J]]) @ np.linalg.lstsq(A, f, rcond=None)[0]; pt = -G.lpset(R, p) + G.LN2 * 2 * t + L * (len(R) + sum(map(G.nth, R)))
        out.append(min(N / 2 * np.log1p(res(J).var() / f.var() * snr ** 2) - pt - G.lpset(tuple(("x", j) for j in J), p) * -1 + L * len(J) for J in (S, [])))
    v = res(S).var() / f.var(); return max(out), v
if __name__ == "__main__":
    R = [r for f in sys.argv[1:] for r in map(json.loads, open(f)) if not r.get("status") and r["fam"] != "sparse_lin" and r["noise_family"] in ("normal", "hetero1", "hetero|f|", "t3", "gamma5", "lognormal")]; Q = [(*margin(r), r) for r in R]
    lin = lambda k: k == "" or all(t[0] == "x" and t[1:].isdigit() for t in k.split(" + ")); print(len(Q), "nonlinear draws with v > 1e-6:", sum(q[1] > 1e-6 for q in Q))
    for a, b in ((-1e9, 0), (0, 10), (10, 100), (100, 300), (300, 1e9)): q = [r for m, _, r in Q if a <= m < b]; print(f"margin {a:.0f}..{b:.0f}: right {sum(r['rule_strict'] for r in q)} of {len(q)}, answer linear in {sum(lin(r['rule_key']) for r in q)}")
