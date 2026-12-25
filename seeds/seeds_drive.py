"""How often does the answer depend on the random seed?  Rules: notes/seeds.md.  search-additive's drivers (repair_drive.py, start_drive.py), unchanged, from its frozen commit in $SA; only the seed and one longer limit are new.
Version rep = main_next2 + time_C.patch.  s0, s1, s2 = seeds 0, 1, 2 at the normal limit (120 reference s); long = seed 0 at three times that limit.  The four fits of a law run one after the other in one slot, the order rotating.
usage: HOST=.. NL=dir SA=checkout python seeds_drive.py setup | run seeds|dry K/10 OUT.jsonl | check OUT.jsonl seeds|dry K/10"""
import os, sys, io, json, contextlib; SA = os.environ["SA"]; sys.path.insert(0, f"{SA}/diag"); import repair_drive as T; D = T.D; import numpy as np
ARMS, LIM = ("s0", "s1", "s2", "long"), 120; V = {m: D.CODE["rep"] for m in ARMS}; SEED = dict(s0=0, s1=1, s2=2, long=0); D.__file__ = os.path.abspath(__file__)  # D.job starts this file, D.run writes its hash into the rows
D.LIMIT = dict(seeds=LIM, dry=20)
def setup(): D.CODE = dict(rep=V["s0"]); T.setup(); D.CODE = V
def laws():  # the draw: 30 of the 200 open family laws 811,500-811,699 and 30 of the 200 graded laws at 1,800 rows, by one fixed generator, no result looked at
    r = np.random.default_rng(20261225); A = sorted(map(int, json.load(open(f"{D.NL}/time200_sha256.json"))["sets"])); assert len(A) == 200; F, L = (sorted(map(int, r.choice(S, 30, replace=False))) for S in (range(811_500, 811_700), A)); return [q for f, l in zip(F, L) for q in (("fam400", f), ("time1800", l))]
def todo(what, shard): k, n = map(int, shard.split("/")); assert 0 <= k < n and (n == 10 or what == "dry" or shard == "0/1"); L = laws() if what == "seeds" else D.DRY[:3]; return [(b, s, ARMS[i % 4:] + ARMS[:i % 4]) for i, (b, s) in enumerate(L)][k::n]
def one(m, b, s, B):  # start_drive.one with the seed of m; adds the structure of the equation
    sys.path[0] = f"{D.NL}/rep"; import bench_unified as U; fit, keep = U.fit, []
    def seeded(*a, seed, **k): r = fit(*a, seed=SEED[m], **k); keep.append(r[1]); return r
    U.fit = seeded; o = io.StringIO()
    with contextlib.redirect_stdout(o): D.one("rep", b, s, B)
    r, st = json.loads(next(l for l in o.getvalue().splitlines() if l.startswith("ROW "))[4:]), keep[0]["st"]; assert len(keep) == 1 and st.lp == r["lp"]; print("ROW " + json.dumps(r | dict(fit_seed=SEED[m], key=U.key(st), logZ=keep[0]["logZ"], mass=keep[0]["mass"])))
job0 = D.job
def job(m, b, s, F, lim):  # three times .92 * 120 reference seconds for long; the driver writes the limit of the block, so the real one goes into fit_limit
    x = 3 * .92 * lim if m == "long" else lim; return job0(m, b, s, F, x) | dict(fit_limit=x if m == "long" or lim != 120 else .92 * lim)
D.job, D.setup, D.todo = job, setup, todo; D.CODE = V
if __name__ == "__main__": c, *a = sys.argv[1:]; dict(one=lambda m, b, s, B: one(m, b, s, float(B)), run=D.run, check=D.check, setup=setup)[c](*a)
