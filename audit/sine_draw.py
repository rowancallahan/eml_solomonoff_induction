"""Draw for notes/sine_test.md.  usage: sine_draw.py part DIR Q (60 laws from 870,120 + Q) | join DIR | fam     join: in seed order, a law that came before (also among 870,000-870,119) is drawn again, as one single run would do; writes X and y only to data_new_laws/, truths stay in DIR"""
import os, sys, json, hashlib, numpy as np; sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import new_laws as NL
C, FIRST, sha = ("X", "y", "Xt", "ft", "Xe", "fe"), 870_120, lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
row = lambda D: json.loads(json.dumps(dict(D["meta"], truth=D["truth"], sha256=NL.digest(D))))
def out(name, Z, S, **k):
    f = f"data_new_laws/{name}.npz"; np.savez_compressed(f, **{f"{s}_{c}": Z[f"{s}_{c}"] for s in S for c in ("X", "y")}); json.dump(dict(file=sha(f), sets={str(s): hashlib.sha256(np.ascontiguousarray(Z[f"{s}_X"]).tobytes() + Z[f"{s}_y"].tobytes()).hexdigest() for s in S}, **k), open(f"data_new_laws/{name}_sha256.json", "w"), indent=1); print(name, len(S), "sets, file", sha(f)[:16])
def part(d, q): S = range(FIRST + int(q), FIRST + int(q) + 60); NL.DEBUG = S; B = NL.build(S); np.savez_compressed(f"{d}/p_{q}.npz", **{f"{D['meta']['seed']}_{c}": D[c] for D in B for c in C}); json.dump([row(D) for D in B], open(f"{d}/p_{q}.json", "w"))
def join(d, old):
    NL.DEBUG = range(FIRST, FIRST + 240); seen = {t["key"] for t in json.load(open(old))}; assert len(seen) == 120; T, Z, n = [], {}, []
    for q in (0, 60, 120, 180): T += json.load(open(f"{d}/p_{q}.json")); Z |= dict(np.load(f"{d}/p_{q}.npz"))
    assert [t["seed"] for t in T] == list(NL.DEBUG)
    import pickle; new = pickle.load(open(f"{d}/redraw.pkl", "rb"))  # sine_redraw.py: the same laws as drawing them one after the other
    for i, t in enumerate(T):
        if t["seed"] in new: s = t["seed"]; D = new[s]; Z |= {f"{s}_{c}": D[c] for c in C}; T[i] = t = row(D); n.append(s)
        assert t["key"] not in seen; seen.add(t["key"])
        assert hashlib.sha256(b"".join(np.ascontiguousarray(Z[f"{t['seed']}_{c}"]).tobytes() for c in C) + t["truth"].encode()).hexdigest() == t["sha256"]
    assert all((Z[k] == v).all() for k, v in np.load("data_new_laws/laws240a.npz").items()), "a law already handed out has changed"
    np.savez_compressed(f"{d}/laws240_full.npz", **Z); json.dump(T, open(f"{d}/laws240_full.npz_truths.json", "w")); out("laws240", Z, [t["seed"] for t in T], truths_file=sha(f"{d}/laws240_full.npz_truths.json"), full_file=sha(f"{d}/laws240_full.npz")); A = {int(k.split("_")[0]) for k in np.load("data_new_laws/laws240a.npz").files}; out("laws240b", Z, [t["seed"] for t in T if t["seed"] not in A]); print("drawn again:", len(n))
def fam(): import family as F, collections; S = range(811_500, 811_700); B = [F.draw(s) for s in S]; print(collections.Counter(D["meta"]["cell"] for D in B)); out("fam200", {f"{s}_{c}": D[c] for s, D in zip(S, B) for c in ("X", "y")}, S)
if __name__ == "__main__": c, *a = sys.argv[1:]; dict(part=part, join=join, fam=fam)[c](*a)
