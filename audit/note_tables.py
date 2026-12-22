"""Rewrite the generated tables of notes/grid_audit.md from results/audit_cells.jsonl and audit_rows.jsonl.  python note_tables.py"""
import json, os
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); C = {(r["suite"], r["method"]): r for r in map(json.loads, open(f"{H}/results/audit_cells.jsonl"))}; D = {}
for r in map(json.loads, open(f"{H}/results/audit_rows.jsonl")): D.setdefault((r["suite"], r["method"]), {})[r["case"], r["seed"]] = r
p = f"{H}/notes/grid_audit.md"; t = open(p).read(); S = "new_forms fair_term random nguyen odd autofe poisson wide classic".split(); M = "v2 v2_new pysr pysr_pick operon bms sissopp gplearn".split()
def cell(s, m):
    if (s, m) not in C: return "none yet"
    r = C[s, m]; e = "_120s" if m in ("v2", "v2_new") else ""; return " / ".join(str(r[k + e]) for k in ("right", "nearly", "right_form")) + ("" if r["complete"] else f" of {r['n']}")
def cut(a, b, new): global t; assert t.count(a) == 1, a; i = t.index(a); j = t.index(b, i + 5); t = t[:i] + new + t[j:]
right = lambda q: sum(r["right"] for r in q.values()); front = lambda q: sum(bool(r.get("front")) for r in q.values()); v2 = lambda s, q: sum(D[s, "v2"][k]["right"] and D[s, "v2"][k]["secs"] <= 121 for k in q); off = lambda s, m: "-" if (s, m) not in C or C[s, m]["official"] is None else C[s, m]["official"]
cut("| suite (n) | v2 | v2_new |", "\n\nSRBench, 54", "| suite (n) | " + " | ".join(M) + " |\n|" + "---|" * (len(M) + 1) + "\n" + "\n".join(f"| {s} ({C[s, 'v2']['n_full']}) | " + " | ".join(cell(s, m) for m in M) + " |" for s in S))
cut("| method | clean: right / nearly", "\n\n- The official", "| method | clean: right / nearly / right form | official | 1% noise: right / nearly / right form | official |\n|---|---|---|---|---|\n" + "\n".join(f"| {m} | {cell('srbench0', m)} | {off('srbench0', m)} | {cell('srbench1', m)} | {off('srbench1', m)} |" for m in ("v2_600", "pysr_600", "operon_600", "bms_600", "v2", "operon", "bms", "sissopp", "gplearn")))
cut("| suite | method | rows | default pick |", "\n\n- The length", "| suite | method | rows | default pick | length rule | front | v2 at 120 s |\n|---|---|---|---|---|---|---|\n" + "\n".join(f"| {s} | {m[:-5]} | {len(q)} of {C[s, m]['n_full']} | {right({k: D[s, m[:-5]][k] for k in q})} | {right(q)} | {front(q)} | {v2(s, q)} |" for (s, m), q in D.items() if m.endswith("_pick")))
part = [(s, m) for s in S for m in ("operon", "pysr", "bms") if (s, m) in C and not C[s, m]["complete"]]
cut("**Incomplete columns that could change a row:**", "\n", "**Incomplete columns that could change a row:** " + ("; ".join(f"{s} {m}: {right(D[s, m])} of {len(D[s, m])}, v2 on the same cases {v2(s, D[s, m])}" for s, m in part) or "none") + ".")
open(p, "w").write(t); print("incomplete:", part)
