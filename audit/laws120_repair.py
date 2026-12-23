"""Makes the four parallel portions equal to one single run: in seed order, a seed whose law already came is drawn again with all earlier laws as `seen`.  usage, as new_laws_blocks.py: laws120_repair.py DIR (rewrites the portion files)"""
import sys, json, numpy as np, new_laws as NL
if __name__ == "__main__":
    d = sys.argv[1]; NL.DEBUG = range(870_000, 870_120); seen, n = set(), 0; name = lambda q: f"{d}/b_{q}.npz"
    for q in (0, 30, 60, 90):
        T, Z, new = json.load(open(name(q) + "_truths.json")), dict(np.load(name(q))), False
        for i, t in enumerate(T):
            if t["key"] in seen: D = NL.draw(t["seed"], seen); s = t["seed"]; Z |= {f"{s}_{c}": D[c] for c in ("X", "y", "Xt", "ft", "Xe", "fe")}; T[i] = t = json.loads(json.dumps(dict(D["meta"], truth=D["truth"], sha256=NL.digest(D)))); new, n = True, n + 1; print("drawn again:", s, flush=True)
            assert t["key"] not in seen; seen.add(t["key"])
        if new: np.savez_compressed(name(q), **Z); json.dump(T, open(name(q) + "_truths.json", "w"))
    print(n, "seeds drawn again")
