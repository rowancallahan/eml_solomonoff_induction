"""family_drive.py (frozen, e5a20f5939f5bb97, imported unchanged) on the files of real_block.py, with final-v3-fix (9db2177) as ours.  usage, rows and rules as there; a fit can read only the _X and _y of its own fold (real_block.watch; field keys).  Field code: "+main_next3:included" = the commit holds that patch.
Rows of ours have more: lead (log odds of "many small effects" over the equation), say (the whole printed output with the notes on near ties), dense = that State: b0, b (one coefficient per input), ln (True: exp of the sum)."""
import sys, os, family_drive as F, real_block as B
FIX = "9db21775da2431c0c27b08b31e726b0331b6a7f2"; assert F.sha(F.__file__)[:16] == "e5a20f5939f5bb97"
F.CODE["ours"], F.NEXT, F.PSHA, F.__file__ = FIX, "ours_" + FIX[:7], "included", os.path.abspath(__file__)
def setup():
    for m, c in F.CODE.items():
        d = f"{F.WT}/{F.NEXT if m == 'ours' else m}"
        if not os.path.exists(d): F.sh("git", "-C", F.ROOT, "worktree", "add", "--detach", d, c)
        assert F.sh("git", "-C", d, "rev-parse", "HEAD") == c and not F.sh("git", "-C", d, "diff", "HEAD", "--name-only"), m
ours0 = F.ours
def ours():
    fit0 = ours0(); import bench_unified as U, numpy as np; keep, ufit = [], U.fit  # fit0 calls U.fit: its whole result is kept
    def kept(*a, **k): r = ufit(*a, **k); keep.append(r[1]); return r
    U.fit = kept
    def fit(X, y, seed, B):
        r = fit0(X, y, seed, B); d = keep[-1]; s, lead = d["dense"]; b = np.zeros(X.shape[1]); assert {e[0] for e in s.trees} == {"x"} and len(s.trees) == len({e[1] for e in s.trees}) == len(b) == len(s.v) - 1; b[[e[1] for e in s.trees]] = s.v[1:]; mu = s.v[0] + X @ b; assert np.allclose(U.pred(s, X), np.exp(mu) if s.top else mu)
        return r | dict(lead=float(lead), say=d["say"], near=d.get("near", []), dense=dict(b0=float(s.v[0]), b=b.tolist(), ln=bool(s.top)))
    return fit
F.setup, F.ours = setup, ours
if __name__ == "__main__":
    c, *a = sys.argv[1:]; assert c in ("one", "run", "setup"); c == "one" and B.watch(F, a[1], a[2]); getattr(F, c)(*a)
    if c == "setup": print(F.json.dumps(F.versions()))
