"""Driver of the repair test (rules: notes/time_repair.md): start_drive.py with other versions and blocks.   next = main_next2 (synthesis 28a78f67, one patch against a331ec8), rep = next + notes/time_C.patch, old = a331ec8
test: 200 closed laws at 1,800 rows (old, next, rep); 87 open sets at which main-next reached the limit in the last test: 50 laws at 300 rows, 37 family sets (next, rep); limit 120.   dry: 4 sets outside, 20 s"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import start_drive as D
SYN2, PATCH2, BENCH, AUD2, TIME = "28a78f67", "54470d42d32ed952", "bb75526093bd75edbf5977dedb43256e60fe028f1f6bd5fda139c2945fb5fd6f", "5ebada0", "7fe8e8fd5e371a95"; M = D.CODE["next"][1]
D.CODE = dict(old=D.CODE["old"], next=("91cc316f8815fce82f7a29c777b9deb01a567d288232886dec85901991dfbb13", M), rep=("5e8f56a09b370a607070a638a13fa9fb24665136e9e4e4a7f89e295bf5a3b022", M)); ALL = ("old", "next", "rep"); ARMS = D.ARMS = dict(time1800=ALL, sin200=("next", "rep"), fam400=("next", "rep"), dry=ALL); D.LIMIT = dict(test=120, dry=20)
def setup():
    os.makedirs(D.NL, exist_ok=True); git = ("git", "-C", D.HERE); P = D.sh(*git, "show", f"{SYN2}:notes/main_next2.patch"); assert D.hashlib.sha256(P).hexdigest().startswith(PATCH2)
    for m in D.CODE:
        d = f"{D.NL}/{m}"
        if not os.path.exists(d):
            D.shutil.rmtree(d + ".tmp", ignore_errors=True); os.makedirs(d + ".tmp"); D.sh("tar", "x", "-C", d + ".tmp", input=D.sh(*git, "archive", D.BASE)); D.sh("git", "init", "-q", ".", cwd=d + ".tmp")
            if m != "old": D.sh("git", "apply", "-", cwd=d + ".tmp", input=P)
            if m == "rep": D.sh("git", "apply", f"{D.HERE}/notes/time_C.patch", cwd=d + ".tmp")
            os.rename(d + ".tmp", d)
        assert (D.fsha(f"{d}/infer.py"), D.fsha(f"{d}/model.py")) == D.CODE[m] and (m == "old" or D.fsha(f"{d}/bench_unified.py") == BENCH), (m, "not the version under test")
    for f in ("time200.npz", "time200_sha256.json"):
        if not os.path.exists(f"{D.NL}/{f}"): open(f"{D.NL}/{f}.tmp", "wb").write(D.sh(*git, "show", f"{AUD2}:data_new_laws/{f}")); os.rename(f"{D.NL}/{f}.tmp", f"{D.NL}/{f}")
    if not os.path.exists(f"{D.NL}/host"): os.makedirs(f"{D.NL}/host"); D.sh("tar", "x", "-C", f"{D.NL}/host", input=D.sh(*git, "archive", D.HOSTJOB))
    os.makedirs(f"{D.NL}/aud", exist_ok=True); f = f"{D.NL}/aud/family.py"
    if not os.path.exists(f): open(f + ".tmp", "wb").write(D.sh(*git, "show", f"{D.AUD}:audit/family.py")); os.rename(f + ".tmp", f)
    assert D.fsha(f) == D.FAMILY and D.fsha(f"{D.NL}/time200.npz").startswith(TIME) and all(D.fsha(f"{D.HERE}/data_start/{b}.npz") == D.J["file"][b] for b in ("sin200", "vasst", "dry"))
def sets(): L = D.json.load(open(f"{D.HERE}/data_start/at_limit.json")); return dict(time1800=sorted(map(int, D.json.load(open(f"{D.NL}/time200_sha256.json"))["sets"]))) | L
def todo(what, shard): k, n = map(int, shard.split("/")); assert 0 <= k < n; L = D.DRY if what == "dry" else [(b, s) for b, K in sets().items() for s in K]; o = lambda b: ALL if what == "dry" else ARMS[b]; return [(b, s, (A := o(b))[i % len(A):] + A[:i % len(A)]) for i, (b, s) in enumerate(L)][k::n]
D.setup, D.todo = setup, todo
if __name__ == "__main__": c, *a = sys.argv[1:]; dict(run=D.run, check=D.check, setup=setup)[c](*a)
