"""The grader's verdicts per set against mild_right.py's.  usage: FAMILY=.. FROZEN=.. mild_compare.py MINE.jsonl ROWS.jsonl .."""
import sys, json, collections, multiprocessing, family_grade as G
if __name__ == "__main__":
    M = {(q["seed"], q["arm"]): q for q in map(json.loads, open(sys.argv[1]))}; R = [r for p in sys.argv[2:] for r in map(json.loads, open(p)) if (r["seed"], r["arm"]) in M]; X = {(r["seed"], r["arm"]): r.get("expr") for r in R}
    with multiprocessing.Pool(4) as P: Q = P.map(G.one, R, chunksize=4)
    N = collections.defaultdict(lambda: [0, 0, 0, 0])
    for q in Q: k = q["seed"], q["arm"]; a, b = bool(q["right"]), M[k]["right"]; n = N[k[1]]; n[0] += 1; n[1] += a; n[2] += b; n[3] += a != b; a != b and print(k, "grader", a, "mine", b, M[k]["why"], "|", G.F.draw(k[0])["truth"][:230], "|| EQ", X[k][:260])
    for a, n in N.items(): print(f"{a:18s} sets {n[0]} grader {n[1]} mine {n[2]} differ {n[3]}")
