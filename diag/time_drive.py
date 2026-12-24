"""Driver of the time patch (rules: notes/time_patch.md): start_drive.py with other versions and blocks.   next = main-next, tA, tB = main-next + notes/time_A.patch, time_B.patch
dev: 200 open laws at 1,800 rows (n1800 of the last test), tA and tB, limit 120: to choose the variant, no claim.   test: 200 closed laws at 1,800 and at their first 300 rows (old = a331ec8, next, patch = the variant chosen), 400 family sets (next, patch), limit 120.  vasst: 90 raw sets, all three, limit 200, only after test is graded.   dry: 4 sets outside, 20 s"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import start_drive as D
M = D.CODE["next"]; CHOSEN, FROZEN = "tA", False  # the variant under test: written here after the development, never from outside; until then the test does not start
D.CODE = dict(old=D.CODE["old"], next=M, tA=("83c87a549987567615b434ec590f4f8b5ea3f4374874e2c71bcb406266e8bf53", M[1]), tB=("d7e04f0f7230b902d2c23f1b66a7150363df27816c6ec379f8e6c4400c7428bb", M[1])); D.CODE["patch"] = D.CODE[CHOSEN]; PATCH = dict(next=(), tA=("time_A",), tB=("time_B",)); PATCH["patch"] = PATCH[CHOSEN]; D.LIMIT = dict(dev=120, dry=20, test=120, vasst=200); ALL = ("old", "next", "patch"); ARMS = dict(n1800=("tA", "tB"), dry=ALL, time1800=ALL, time300=ALL, fam400=("next", "patch"), vasst=ALL); D.ARMS = ARMS; AUD2, TIME = "5ebada0", "7fe8e8fd5e371a95"
def setup():
    os.makedirs(D.NL, exist_ok=True); git = ("git", "-C", D.HERE)
    for m in D.CODE:
        d = f"{D.NL}/{m}"
        if not os.path.exists(d):
            D.shutil.rmtree(d + ".tmp", ignore_errors=True); os.makedirs(d + ".tmp"); D.sh("tar", "x", "-C", d + ".tmp", input=D.sh(*git, "archive", D.BASE)); D.sh("git", "init", "-q", ".", cwd=d + ".tmp"); m == "old" or D.sh("git", "apply", "-", cwd=d + ".tmp", input=D.sh(*git, "show", f"{D.SYN}:notes/main_next.patch"))
            for p in PATCH.get(m, ()): D.sh("git", "apply", f"{D.HERE}/notes/{p}.patch", cwd=d + ".tmp")
            os.rename(d + ".tmp", d)
        assert (D.fsha(f"{d}/infer.py"), D.fsha(f"{d}/model.py")) == D.CODE[m], (m, "not the version under test")
    if not os.path.exists(f"{D.NL}/host"): os.makedirs(f"{D.NL}/host"); D.sh("tar", "x", "-C", f"{D.NL}/host", input=D.sh(*git, "archive", D.HOSTJOB))
    for f in ("time200.npz", "time200_sha256.json"):
        if not os.path.exists(f"{D.NL}/{f}"): open(f"{D.NL}/{f}.tmp", "wb").write(D.sh(*git, "show", f"{AUD2}:data_new_laws/{f}")); os.rename(f"{D.NL}/{f}.tmp", f"{D.NL}/{f}")
    assert D.fsha(f"{D.NL}/time200.npz").startswith(TIME); os.makedirs(f"{D.NL}/aud", exist_ok=True); f = f"{D.NL}/aud/family.py"
    if not os.path.exists(f): open(f + ".tmp", "wb").write(D.sh(*git, "show", f"{D.AUD}:audit/family.py")); os.rename(f + ".tmp", f)
    assert D.fsha(f) == D.FAMILY and all(D.fsha(f"{D.HERE}/data_start/{b}.npz") == D.J["file"][b] for b in ("n1800", "vasst", "dry"))
def todo(what, shard): k, n = map(int, shard.split("/")); assert 0 <= k < n; assert FROZEN or what in ("dev", "dry"), "the variant under test is not frozen yet"; seeds = lambda b: D.J["seeds"][b] if b[:4] != "time" else sorted(map(int, D.json.load(open(f"{D.NL}/time200_sha256.json"))["sets"])); L = D.DRY if what == "dry" else [(b, s) for b in dict(dev=("n1800",), test=("time1800", "time300", "fam400"), vasst=("vasst",))[what] for s in seeds(b)]; o = lambda b: ALL if what == "dry" else ARMS[b]; return [(b, s, (A := o(b))[i % len(A):] + A[:i % len(A)]) for i, (b, s) in enumerate(L)][k::n]
D.setup, D.todo = setup, todo
if __name__ == "__main__": c, *a = sys.argv[1:]; dict(run=D.run, check=D.check, setup=setup)[c](*a)
