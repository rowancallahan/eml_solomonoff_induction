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
if __name__ == "__main__":
    D = {s: F.draw(s) for s in seeds()}; np.savez(p := "data_mild/gap.npz", **{f"{s}_{k}": np.ascontiguousarray(D[s][k]) for s in D for k in "Xy"})
    json.dump({s: hashlib.sha256(d["X"].tobytes() + d["y"].tobytes()).hexdigest() for s, d in D.items()}, open("data_mild/gap_sha256.json", "w"))
    for s, d in D.items(): m = d["meta"]; print(s, m["cell"], "p", m["p"], "N", m["N"], "k", m["k"], [t["kind"] for t in m["terms"] if t["kind"] != "lin"], "noise", m["noise"], "seen", sum(t["seen"] for t in m["terms"]), "/", len(m["terms"]))
