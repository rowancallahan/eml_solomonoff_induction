"""Tables of rand_diag.py rows. usage: python rand_diag_report.py ROWS.jsonl [FIELD]"""
import sys, json, collections, numpy as np
C = ["ok", "criterion", "search", "prior", "likelihood"]; NAMED = ("Monod", "Michaelis", "Hill", "Haldane", "Planck")
R = [json.loads(l) for l in open(sys.argv[1])]; F = sys.argv[2] if len(sys.argv) > 2 else "fam"
def line(n, S):
    c = collections.Counter(r["cls"] for r in S); L = [r for r in S if r["cls"] in ("prior", "likelihood")]; assert sum(c.values()) == sum(c[k] for k in C)
    paid = sum(r["D"]["fit"] > 0 for r in L); print(f"| {n} | {len(S)} | " + " | ".join(str(c[k]) for k in C) + f" | {paid}/{len(L)} | {sum(r['cls'] not in ('ok', 'criterion') and r['extra_root'] for r in S)} |")
print(f"| {F} | n | " + " | ".join(C) + " | truth fits better (of prior + likelihood) | MAP = truth + spurious root |\n|" + "---|" * (len(C) + 4))
for k in sorted({str(r[F]) for r in R}): line(k, [r for r in R if str(r[F]) == k])
line("all", R)
for n in NAMED if F == "fam" else (): line(n, [r for r in R if r["fam"] in ("law", None) and r["terms"][0].startswith(n)])
