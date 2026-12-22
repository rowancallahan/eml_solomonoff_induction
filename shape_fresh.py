"""The fresh test as fixed in notes/one_framework.md. usage: python shape_fresh.py"""
import json, numpy as np, shape_bench as SB
def load(f): V = {}; [V.setdefault((r["case"], r["seed"]), {}).__setitem__(r["arm"], r) for r in map(json.loads, open(f))]; return V
def line(n, V):
    m, a = [np.array([[min(v[x][k], 1) for x in ("A", "Bg")] for v in V]) for k in ("mse", "mae")]; r = np.array([[bool(v[x]["right"]) for x in ("A", "Bg")] for v in V]); d = m[:, 1] - m[:, 0]; b = np.random.default_rng(0).integers(len(V), size=(10000, len(V))); lo, hi = np.quantile(d[b].mean(1), [.025, .975]); e = [np.mean([max(0, v[x]["K"] - v[x]["T"]) for v in V if v[x].get("T") is not None and "K" in v[x]] or [0]) for x in ("A", "Bg")]
    print(f"| {n} | {len(V)} | {m[:, 0].mean():.4f} | {m[:, 1].mean():.4f} | {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] | {a[:, 0].mean():.4f} | {a[:, 1].mean():.4f} | {r[:, 0].sum()} | {r[:, 1].sum()} | +{(r[:, 1] > r[:, 0]).sum()} / -{(r[:, 1] < r[:, 0]).sum()} | {e[0]:.2f} | {e[1]:.2f} | {sum('status' in v['A'] for v in V)} / {sum('status' in v['Bg'] for v in V)} | {np.median([v['A']['secs'] for v in V]):.0f} / {np.median([v['Bg']['secs'] for v in V]):.0f} |"); return r.sum(0), m.mean(0)
if __name__ == "__main__":
    F = load("results/shape/fresh_joint.jsonl"); assert len(F) == 200 and all(len(v) == 2 for v in F.values()); print("| part | n | mse A | mse Bg | Bg - A (95%) | mae A | mae Bg | right A | right Bg | gained / lost | extra roots A | Bg | no answer A / Bg | s |\n|" + "---|" * 14)
    r, m = line("ALL (the mark)", list(F.values())); hi = {k: (q := SB.share("fresh", *k)) is not None and q < 1 for k in F}; [line(n, [v for k, v in F.items() if hi[k] == h]) for n, h in (("high SNR", True), ("rest", False))]
    for s in dict.fromkeys(k[0].split(":")[0] for k in F): line(s, [v for k, v in F.items() if k[0].split(":")[0] == s])
    N = load("results/shape/noiseless_joint.jsonl"); assert len(N) == 20; line("noiseless (not in the mark)", list(N.values())); print("\nMARK: right", "pass" if r[1] >= r[0] else "FAIL", "| mse", "pass" if m[1] <= m[0] else "FAIL", m)
