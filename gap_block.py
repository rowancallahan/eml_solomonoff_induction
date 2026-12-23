"""Gap block: what the old grid does not cover.  From the auditor's open development seeds 810,000-810,999, in seed order: the first 18 sets with linear + mild terms (cell M) and (p >= 50 or N < 100), at most 8 linear terms; the first 12 (L or M) with 10-40 linear terms.
python gap_block.py -> data_mild/gap.npz (X and y only, SEED_X, SEED_y) and its sha256 per set, format of new_law_drive."""
import sys, json, hashlib, numpy as np; sys.path.insert(0, "audit"); import family as F
def seeds():
    a, b = [], []
    for s in range(810_000, 811_000):
        m = F.draw(s)["meta"]; big = m["k"] > 8
        if big and len(b) < 12: b.append(s)
        if not big and m["cell"] == "M" and (m["p"] >= 50 or m["N"] < 100) and len(a) < 18: a.append(s)
        if len(a) == 18 and len(b) == 12: return sorted(a + b)
def block(name):  # gap: above; all: 810,000-810,099; rest: all without the gap shards 0-3 of 5 (run first)
    g = seeds(); A = list(range(810_000, 810_100)); return dict(gap=g, all=A, rest=[s for s in A if s not in g or g.index(s) % 5 == 4])[name]
if __name__ == "__main__":  # python gap_block.py NAME [check]: writes data_mild/NAME.npz and its sha256 file; check: the sha256 file exists and must agree
    n = sys.argv[1]; D = {s: F.draw(s) for s in block(n)}; np.savez(f"data_mild/{n}.npz", **{f"{s}_{k}": np.ascontiguousarray(D[s][k]) for s in D for k in "Xy"})
    H = {str(s): hashlib.sha256(np.ascontiguousarray(d["X"]).tobytes() + d["y"].tobytes()).hexdigest() for s, d in D.items()}; p = f"data_mild/{n}_sha256.json"
    if sys.argv[2:] == ["check"]: assert json.load(open(p)) == H, "other data than on the first host"
    else: json.dump(H, open(p, "w"))
    print(n, len(D), "sets")
