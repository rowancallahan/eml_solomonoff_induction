"""Side group (BMS, SISSO++; every set of a block with p <= 50, read from the exported X): grades and verdicts by the functions of the frozen family_grade.py, unchanged.  Only the two main goals, as entered in the plan; the secondary measures belong to the main test.
usage: FAMILY=.. FROZEN=.. python side_grade.py BLOCKDIR TAG ROWS.jsonl ..      rows of ours are cut to these sets; stops if an arm lacks a set or a side row lies outside them"""
import sys, os, json, glob, collections, multiprocessing, numpy as np, family_grade as G
SIDE = ("bms", "sissopp", "sissopp_bic")
if __name__ == "__main__":
    d, tag, *files = sys.argv[1:]; S = {int(k[:-2]) for f in glob.glob(f"{d}/{tag}_??.npz") for Z in [np.load(f)] for k in Z.files if k.endswith("_X") and Z[k].shape[1] <= 50}; assert S and (S <= set(G.F.TEST) or tag == "dev")
    R = [r for f in files for r in map(json.loads, open(f)) if r["arm"] in SIDE or r["arm"] == "ours" and r["seed"] in S]; have = collections.Counter((r["arm"], r["seed"]) for r in R); assert have == collections.Counter((a, s) for a in ("ours", *SIDE) for s in S), "not every arm has every set once"
    with multiprocessing.Pool(4) as P: Q = P.map(G.one, R, chunksize=2)
    print(f"{tag}: {len(S)} sets with p <= 50\n| part | arm | n | right terms | right variables | strict | found of detectable | false per set | mse_in | mse_ex | failed |\n|" + "---|" * 11)
    for c in ("all", *sorted({q["cell"] for q in Q})):
        for a in ("ours", *SIDE): V = [q for q in Q if q["arm"] == a and c in ("all", q["cell"])]; print(f"| {c} | {a} | {len(V)} {G.counts(a, V)} {np.mean([q['mse_in'] for q in V]):.4f} | {np.mean([q['mse_ex'] for q in V]):.4f} | {sum(q['failed'] for q in V)} |")
    G.versus(Q, "ours")
