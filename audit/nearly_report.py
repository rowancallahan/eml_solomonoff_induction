"""Order of methods by right against right + nearly (complete cells; v2 at 120 s, at 600 s only against other 600 s runs), and 12 random "nearly" rows.  python nearly_report.py"""
import json, itertools, random, collections, os
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"); C = [json.loads(l) for l in open(f"{R}/audit_cells.jsonl")]; A = [json.loads(l) for l in open(f"{R}/audit_rows.jsonl")]
S = collections.defaultdict(dict)
for r in C:
    if r["complete"] and not r["suite"].startswith("random_"): b = "600 s" if r["method"].endswith("_600") else "120 s"; S[r["suite"], b][r["method"]] = (r["right_120s"], r["right_120s"] + r["nearly_120s"]) if r["method"] in ("v2", "v2_new", "combined") else (r["right"], r["right"] + r["nearly"])
sg = lambda a, b: (a > b) - (a < b)
for (s, b), D in S.items():
    MAIN = [m for m in D if m.split("_")[0] in ("v2", "pysr", "operon", "bms")]; f = [f"{x} {D[x][0]}:{D[y][0]} {y} -> {D[x][1]}:{D[y][1]}" for x, y in itertools.combinations(MAIN, 2) if sg(D[x][0], D[y][0]) != sg(D[x][1], D[y][1])]
    top = [[m for m in D if D[m][i] == max(v[i] for v in D.values())] for i in (0, 1)]; print(s, b, "| best by right", top[0], "| best by right + nearly", top[1], "| changed pairs:", f or "none", "| all methods:", sum(sg(D[x][0], D[y][0]) * sg(D[x][1], D[y][1]) < 0 for x, y in itertools.combinations(D, 2)), "strict reversals")
q = [r for r in A if r["nearly"]]; rng = random.Random("nearly"); M = sorted({r["method"] for r in q}); print("\nnearly rows", len(q), "methods", len(M)); T = []
for m in rng.sample(M, 12): T.append(rng.choice([r for r in q if r["method"] == m]))
for i, r in enumerate(T, 1): print(f'\n{i}. {r["method"]}, {r["suite"]}, {r["case"]}, seed {r["seed"]}; error in range {100 * r["rms_in"]:.2g}%, extrapolation {"n/a" if r["rms_ex"] is None else format(100 * r["rms_ex"], ".2g") + "%"}; nodes {r["nodes"]} (truth {r["nodes_truth"]})\n   truth    {r["truth"]}\n   returned {r["expr"]}')
