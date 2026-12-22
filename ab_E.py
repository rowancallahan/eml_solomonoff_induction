"""Paired test of the root fix of peel (arm E): O = 6aac3e1 (without), E = b4f682a (with).  Rule fixed before the first row.
Draws: the 200 of the frozen test (bench_synth: classic, rand, wide 60 each, nested 773,000-773,019; seen before, nothing about E was tuned on them) + 60 new nested ones, 773,020-773,079.
Already known when this was written: on 20 of the 200 (check_merge20.py) E is worse on 773014 and 773018, both nested, equal on the others.
RULE: E stays if all four hold, else the grid runs with 6aac3e1:
  1 right (bench_synth) on the 260: at most 1 fewer          2 right on the 80 nested: at most 1 fewer
  3 mean squared error in range (relative to the training median, capped at 1, no answer = 1) on the 260: at most 2% higher
  4 core-poly's fresh test passes its own marks
usage: WT=dir python ab_E.py run k/7   (WT/v2 = calibration code, as set up by grid_all.py; both versions back to back on one host, order alternating; 4 processes, resumes, prints status only) | report"""
import sys, os, json, glob, subprocess, numpy as np, bench_synth as S, grid_combined as V
from multiprocessing.pool import ThreadPool
ARMS, HERE = dict(O="6aac3e1", E="b4f682a"), S.HERE; J = [770000 + o + i for g, o, n in (("classic", 0, 60), ("rand", 1000, 60), ("wide", 2000, 60), ("nested", 3000, 80)) for i in range(n)]; assert len(J) == 260
def run(part):
    k, n = map(int, part.split("/")); f, W = f"{HERE}/results/ab_E_{k}.jsonl", os.path.abspath(os.environ["WT"]) + "/ab"; assert n == 7
    for a, c in ARMS.items():
        if not os.path.exists(f"{W}/{a}"): V.git(HERE, "worktree", "add", "--detach", f"{W}/{a}", c)
        assert V.git(f"{W}/{a}", "rev-parse", "HEAD").startswith(c) and not V.git(f"{W}/{a}", "status", "--porcelain", "-uno")
    done = {(r["seed"], r["arm"]) for r in map(json.loads, open(f))} if os.path.exists(f) else set()
    with ThreadPool(4) as P:
        F = V.cal(P); B = .92 * 120 * F; print("host factor", round(F, 3), len(J[k::n]), "draws", flush=True)
        for s, st in P.imap_unordered(lambda s: (s, [S.draw1(f"{W}/{a}", s, B, f, dict(arm=a, F=round(F, 3), code=ARMS[a])) for a in ("OE" if s // n % 2 else "EO") if (s, a) not in done]), J[k::n], chunksize=1): print(s, st, flush=True)
    print("ALL DONE", flush=True)
def report():
    R = {}; [R.__setitem__((r["arm"], r["seed"]), r) for f in sorted(glob.glob(f"{HERE}/results/ab_E_[0-6].jsonl")) for r in map(json.loads, open(f))]; assert set(R) == {(a, s) for a in ARMS for s in J}, len(R)
    v = lambda a, T, k: np.array([R[a, s][k] for s in T], float); G = {g: [s for s in J if R["O", s]["group"] == g] for g in ("classic", "rand", "wide", "nested")} | {"nested, new 60": [s for s in J if s >= 773020], "all": J}; print("failed", {a: sum(R[a, s]["status"] != "ok" for s in J) for a in ARMS})
    print("| group | n | right O / E | gained, lost | MSE in O / E | MSE ex O / E | MAE in O / E | MAE ex O / E | size O / E | median s O / E |\n|" + "---|" * 10)
    for g, T in G.items():
        d = v("E", T, "right") - v("O", T, "right"); p = lambda k, m=np.mean, w=".4f": f"{m(v('O', T, k)):{w}} / {m(v('E', T, k)):{w}}"; print(f"| {g} | {len(T)} | {p('right', np.sum, '.0f')} | +{(d > 0).sum()} -{(d < 0).sum()} | {p('mse_in')} | {p('mse_ex')} | {p('mae_in')} | {p('mae_ex')} | {p('size', w='.1f')} | " + " / ".join(f"{np.median([R[a, s]['secs'] / R[a, s]['F'] for s in T]):.0f}" for a in ARMS) + " |")
    D = lambda T: v("E", T, "right").sum() - v("O", T, "right").sum(); q = v("E", J, "mse_in").mean() / v("O", J, "mse_in").mean(); print("RULE", {"1 right, all": bool(D(J) >= -1), "2 right, nested": bool(D(G["nested"]) >= -1), f"3 MSE in range {q - 1:+.1%}": bool(q <= 1.02), "4 fresh test": "see core-poly"})
if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
