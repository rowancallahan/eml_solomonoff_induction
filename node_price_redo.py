"""Draws to rerun for the deadline bug of f258d6a (a state adopted after a deadline lost its prior). usage: python node_price_redo.py ROWS.jsonl [SEEDS.json] > JOBS.txt   (SEEDS: draws started before the fix; default all rows)
A draw counts if in EITHER arm a fit can have reached its own deadline: total >= 97% of the budget, or, with two noise models, the first fit >= 97% of half of it. Both arms are then rerun."""
import sys, json
R = [json.loads(l) for l in open(sys.argv[1])]; pre = set(json.load(open(sys.argv[2]))) if len(sys.argv) > 2 else {r["seed"] for r in R}
hit = lambda r: "secs_fits" not in r or r["secs"] >= .97 * r["cap"] or len(r["secs_fits"]) > 1 and r["secs_fits"][0] / r["host_factor"] >= .97 * r["cap"] / 2
J = sorted({(r["suite"], r["case"], r["seed"]) for r in R if r["seed"] in pre and hit(r)}); print("\n".join(" ".join(map(str, j)) for j in J)); print(len(J), "of", len({r["seed"] for r in R if r["seed"] in pre}), "draws", file=sys.stderr)
