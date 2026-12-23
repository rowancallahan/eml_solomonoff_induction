"""Shard frame for the sealed family test around family_lib.py (frozen at c38c6bc, imported unchanged); the calibration and drift rule are family_drive.py's (synthesis).
usage: bash lin_env.sh; HOST=h $NL/py/bin/python family_lin.py run TAG_qq.npz K/N OUT.jsonl
K/N = every N-th set of the file, K from 0. Writes OUT.jsonl and OUT_own.npz (with .jsonl cut off); a drifted run writes OUT.jsonl.drift.T and OUT_own.drift.T.npz and the shard is repeated. The same command resumes."""
import os, sys, json, time, hashlib, shutil, subprocess, numpy as np
from multiprocessing.pool import ThreadPool
import family_lib as L
NL, REF, HOSTC = os.environ.get("NL", "/tmp/newlaw"), 20.3, "b3ada3167ea2cc996b2cea248d161fef34eec10d"
ROOT = os.path.dirname(os.path.abspath(__file__)); WT = f"{NL}/wt/host"
def sh(*a, **k): return subprocess.run(a, check=True, stdout=subprocess.PIPE, text=True, **k).stdout.strip()
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
def cal(P):
    def one(_): t = time.time(); sh(sys.executable, "rand_like.py", "fair_term", "109", cwd=WT); return (time.time() - t) / REF
    return float(np.median(P.map(one, range(4), chunksize=1)))
def run(block, shard, out):
    block = os.path.abspath(block); h = sha(block); assert json.load(open(block.rsplit("_", 1)[0] + "_sha256.json"))[os.path.basename(block)]["file"] == h, "not the exported file"
    if not os.path.exists(WT): sh("git", "-C", ROOT, "worktree", "add", "--detach", WT, HOSTC)
    assert sh("git", "-C", WT, "rev-parse", "HEAD") == HOSTC and not sh("git", "-C", ROOT, "status", "--porcelain", "-uno", "family_lib.py", "family_lin.py")
    with np.load(block) as f: S = sorted(int(k[:-2]) for k in f.files if k.endswith("_X"))
    k, n = map(int, shard.split("/")); assert 0 <= k < n and out.endswith(".jsonl"); S = S[k::n]; assert S
    tag = dict(file=os.path.basename(block), block=h[:16], driver=sha(__file__)[:16], lib=sha(L.__file__)[:16], host=os.environ["HOST"], shard=shard); part, parts = out + ".part", out + ".parts"
    with ThreadPool(4) as P:
        while True:
            os.makedirs(parts, exist_ok=True); R = [json.loads(l) for l in open(part)] if os.path.exists(part) else []; assert all(r[q] == tag[q] for r in R for q in ("block", "driver", "lib")), "rows of another version"
            F = R[0]["host_factor"] if R else cal(P); have = {(r["seed"], r["arm"]) for r in R}
            J = [(block, s, m, a, F, f"{parts}/{s}_{m}_{a}.npz") for s in S for m, a in L.METHODS if (s, L.arms(m, a)[0]) not in have]; print("host factor", round(F, 3), len(J), "fits", flush=True)
            for rows in P.imap_unordered(L.job, J, chunksize=1):
                rows = [r | tag for r in rows]; R += rows; open(part, "a").write("".join(json.dumps(r) + "\n" for r in rows)); print(rows[0]["seed"], rows[0]["arm"], rows[0]["status"][:30], rows[0]["secs"], flush=True)
            G = cal(P); bad = abs(G / F - 1) > .2; T = int(time.time()); dst = f"{out}.drift.{T}" if bad else out; own = out[:-6] + (f"_own.drift.{T}.npz" if bad else "_own.npz")
            assert len(R) == len({(r["seed"], r["arm"]) for r in R}) == len(S) * sum(len(L.arms(m, a)) for m, a in L.METHODS)
            Z = {}
            for s in S:
                for m, a in L.METHODS:
                    if any(r["seed"] == s and r["arm"] == L.arms(m, a)[-1] and r["status"] == "ok" for r in R):
                        with np.load(f"{parts}/{s}_{m}_{a}.npz") as f: Z |= {q: f[q] for q in f.files}
            for r in R:
                r["host_factor_after"] = G
                if r["arm"].endswith("_own") and r["status"] == "ok": r.pop("expr", None); r["own"] = dict(file=os.path.basename(own))
            np.savez_compressed(own, **Z); open(dst, "w").write("".join(json.dumps(r) + "\n" for r in R)); os.remove(part); shutil.rmtree(parts)
            print("host factor after", round(G, 3), "DRIFT: the whole shard runs again" if bad else "DONE", flush=True)
            if not bad: return
if __name__ == "__main__":
    assert sys.argv[1] == "run"; run(*sys.argv[2:])
