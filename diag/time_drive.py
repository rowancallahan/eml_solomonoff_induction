"""Driver of the time patch (rules: notes/time_patch.md): start_drive.py with other versions and blocks.   next = main-next, tA, tB = main-next + notes/time_A.patch, time_B.patch
dev: 200 open laws at 1,800 rows (n1800 of the last test), tA and tB, limit 120: to choose the variant, no claim.   dry: 4 sets outside, 20 s"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import start_drive as D
M = D.CODE["next"]; D.CODE = dict(next=M, tA=("819d31ca58087e4beaf3f3525491719385c8eb4e604146efc53e6e33c38ea1ea", M[1]), tB=("befc2d37bd0cf8fa42ef6d05d1f065802e15f770fe6779e3194c7b848bf56814", M[1])); PATCH = dict(next=(), tA=("time_A",), tB=("time_B",)); D.LIMIT = dict(dev=120, dry=20); ARMS = dict(dev=("tA", "tB"), dry=("next", "tA", "tB"))
def setup():
    os.makedirs(D.NL, exist_ok=True); git = ("git", "-C", D.HERE)
    for m in D.CODE:
        d = f"{D.NL}/{m}"
        if not os.path.exists(d):
            D.shutil.rmtree(d + ".tmp", ignore_errors=True); os.makedirs(d + ".tmp"); D.sh("tar", "x", "-C", d + ".tmp", input=D.sh(*git, "archive", D.BASE)); D.sh("git", "init", "-q", ".", cwd=d + ".tmp"); D.sh("git", "apply", "-", cwd=d + ".tmp", input=D.sh(*git, "show", f"{D.SYN}:notes/main_next.patch"))
            for p in PATCH[m]: D.sh("git", "apply", f"{D.HERE}/notes/{p}.patch", cwd=d + ".tmp")
            os.rename(d + ".tmp", d)
        assert (D.fsha(f"{d}/infer.py"), D.fsha(f"{d}/model.py")) == D.CODE[m], (m, "not the version under test")
    if not os.path.exists(f"{D.NL}/host"): os.makedirs(f"{D.NL}/host"); D.sh("tar", "x", "-C", f"{D.NL}/host", input=D.sh(*git, "archive", D.HOSTJOB))
    os.makedirs(f"{D.NL}/aud", exist_ok=True); f = f"{D.NL}/aud/family.py"
    if not os.path.exists(f): open(f + ".tmp", "wb").write(D.sh(*git, "show", f"{D.AUD}:audit/family.py")); os.rename(f + ".tmp", f)
    assert D.fsha(f) == D.FAMILY and all(D.fsha(f"{D.HERE}/data_start/{b}.npz") == D.J["file"][b] for b in ("n1800", "vasst", "dry"))
def todo(what, shard): k, n = map(int, shard.split("/")); assert 0 <= k < n; A = ARMS[what]; L = D.DRY if what == "dry" else [("n1800", s) for s in D.J["seeds"]["n1800"]]; return [(b, s, A[i % len(A):] + A[:i % len(A)]) for i, (b, s) in enumerate(L)][k::n]
D.setup, D.todo = setup, todo
if __name__ == "__main__": c, *a = sys.argv[1:]; dict(run=D.run, check=D.check, setup=setup)[c](*a)
