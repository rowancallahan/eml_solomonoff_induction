"""Rewrite the generated tables of notes/grid_audit.md from results/audit_cells.jsonl and audit_rows.jsonl.  python note_tables.py"""
import json, os
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); C = {(r["suite"], r["method"]): r for r in map(json.loads, open(f"{H}/results/audit_cells.jsonl"))}; D = {}
for r in map(json.loads, open(f"{H}/results/audit_rows.jsonl")): D.setdefault((r["suite"], r["method"]), {})[r["case"], r["seed"]] = r
p = f"{H}/notes/grid_audit.md"; t = open(p).read(); S = "new_forms fair_term random nguyen odd autofe poisson wide classic".split(); M = "v2 v2_new combined pysr pysr_pick operon bms sissopp gplearn".split()
def cell(s, m):
    if (s, m) not in C: return "none yet"
    r = C[s, m]; e = "_120s" if m in ("v2", "v2_new", "combined") else ""; return " / ".join(str(r[k + e]) for k in ("right", "nearly", "right_form")) + ("" if r["complete"] else f" of {r['n']}")
def cut(a, b, new): global t; assert t.count(a) == 1, a; i = t.index(a); j = t.index(b, i + 5); t = t[:i] + new + t[j:]
right = lambda q: sum(r["right"] for r in q.values()); front = lambda q: sum(bool(r.get("front")) for r in q.values()); v2 = lambda s, q: sum(D[s, "v2"][k]["right"] and D[s, "v2"][k]["secs"] <= 121 for k in q); off = lambda s, m: "-" if (s, m) not in C or C[s, m]["official"] is None else C[s, m]["official"]
cut("| suite (n) | v2 | v2_new |", "\n\nSRBench, 54", "| suite (n) | " + " | ".join(M) + " |\n|" + "---|" * (len(M) + 1) + "\n" + "\n".join(f"| {s} ({C[s, 'v2']['n_full']}) | " + " | ".join(cell(s, m) for m in M) + " |" for s in S))
cut("| method | clean: right / nearly", "\n\n- The official", "| method | clean: right / nearly / right form | official | 1% noise: right / nearly / right form | official |\n|---|---|---|---|---|\n" + "\n".join(f"| {m} | {cell('srbench0', m)} | {off('srbench0', m)} | {cell('srbench1', m)} | {off('srbench1', m)} |" for m in ("combined_600", "v2_600", "v2_new_600", "pysr_600", "pysr_600_pick", "operon_600", "bms_600", "pysr", "pysr_pick", "v2", "operon", "bms", "sissopp", "gplearn")))
cut("| suite | method | rows | default pick |", "\n\n- The length", "| suite | method | rows | default pick | length rule | front | v2 at 120 s |\n|---|---|---|---|---|---|---|\n" + "\n".join(f"| {s} | {m[:-5]} | {len(q)} of {C[s, m]['n_full'] if s != 'linreg' else 60} | {right({k: D[s, m[:-5]][k] for k in q})} | {right(q)} | {front(q)} | {v2(s, q)} |" for (s, m), q in D.items() if m.endswith("_pick")))
part = [(s, m) for s in S for m in ("operon", "pysr", "bms") if (s, m) in C and not C[s, m]["complete"]]
cut("**Incomplete columns that could change a row:**", "\n", "**Incomplete columns that could change a row:** " + ("; ".join(f"{s} {m}: {right(D[s, m])} of {len(D[s, m])}, v2 on the same cases {v2(s, D[s, m])}" for s, m in part) or "none") + ".")
L = [json.loads(l) for l in open(f"{H}/results/audit_leads.jsonl")]; K = ("pysr", "pysr_pick", "operon", "bms", "sissopp"); X = {(r["suite"], r["method"], r["rival"], r["measure"]): r for r in L}
def lead(s, a, b, c): r = X.get((s, a, b, c)); return "-" if not r else f"{r['verdict']} ({r['wins']}:{r['losses']}, p {r['p']:.2g})" if c == "right" else f"{r['verdict']} ({r['diff']:.2g} [{r['lo']:.2g}, {r['hi']:.2g}])"
P = [(s, a, b) for s, a, b in dict.fromkeys((r["suite"], r["method"], r["rival"]) for r in L) if a in ("combined", "v2_new", "v2_600", "v2_new_600", "combined_600") and b.split("_600")[0] in K + ("v2_new",)]
T = """## Is a lead real?
`results/audit_leads.jsonl` (`audit/leads.py`), all rivals. Rule fixed before the first run, the same for every suite and not to be changed: the law is the independent unit, not the seed. Right answers: exact sign-flip test over laws, ahead / behind if p < 0.05. Squared error (capped at 1): 95% bootstrap interval over laws. Otherwise "level"; "unknown" if equations cut in storage could change the verdict.
**Our one column is `combined`, on every suite.** Decided before its classic, wide, new_forms and poisson rows existed; v2 and v2_new are history. A later version replaces it on all suites or on none. fair_term is shown as "tuned on this suite". A fair test is drafted in notes/new_law_test_plan.md.
**`combined` on fair_term is not an independent result.** Its factor screen was designed from v2's misses on these 40 laws and selected on noise seed 0; seeds 1 and 2 are the same laws, and some of their misses had been inspected too (notes/search_additive.md on search-additive). `tuned_on` marks these rows. Its gain on fresh random draws was 6 against 1 in the author's own test, p = 0.125. A fair test needs new laws with a linear term, run once by all methods.
**Other suites share those laws** (`tuned_overlap`): classic all 40, wide 10 of 18, new_forms 2 of 40 (same form up to constants and input order; the linear term is absent there). On wide the 8 laws outside the 40 give: combined 48 of 48, BMS 42 (6:0), PySR default 38 (10:0), PySR second pick 35 (13:0); only the last is ahead by the rule (8 laws). v2_new also has 48 there, so the factor screen adds nothing on them; its 7 gains and 2 losses on wide are all on the shared laws.
Limits: with about 60 comparisons a few verdicts are chance. autofe (7 laws), odd and poisson (8) are marked `few_laws`: the bootstrap interval is too narrow there, and a sign-flip test on 5 laws or fewer that differ can never reach p < 0.05. Columns with an old setup are included and marked (`setup`).

| suite | ours | rival | right (wins:losses) | squared error in range | squared error, extrapolation |
|---|---|---|---|---|---|
""" + "\n".join(f"| {s} | {a} | {b} | " + " | ".join(lead(s, a, b, c) for c in ("right", "mse_in", "mse_ex")) + " |" for s, a, b in P) + "\n"
A = [r for r in map(json.loads, open(f"{H}/results/audit_rows.jsonl")) if r["suite"] == "random"]; ok = lambda r: bool(r["right"]) and (r["method"] not in ("v2", "v2_new", "combined") or r["secs"] <= 121)
Q = {f: (lambda r, f=f: r["fam"] == f) for f in ("law", "sparse_lin", "lin_odd", "mult_log", "periodic", "rational")} | {"linear (sparse_lin + lin_odd)": lambda r: r["fam"] in ("sparse_lin", "lin_odd"), "p < 50": lambda r: r["p"] < 50, "p >= 50": lambda r: r["p"] >= 50} | {f"p >= 50, N = {n}": (lambda r, n=n: r["p"] >= 50 and r["N"] == n) for n in (50, 200, 1000)}
W = "v2 v2_new combined pysr pysr_pick operon bms sissopp susier_Lp susier_pairs boom lasso".split(); num = lambda f, m, k: sum(bool(k(r)) for r in A if r["method"] == m and f(r))
T += "\n### Random suite, right answers by part (120 s; in brackets: truth somewhere on the front)\n| part | n | " + " | ".join(W) + " |\n|" + "---|" * (len(W) + 2) + "\n" + "\n".join(f"| {g} | {num(f, 'v2', lambda r: 1)} | " + " | ".join(f"{num(f, m, ok)}" + (f" [{num(f, m, lambda r: r.get('front'))}]" if m in ("pysr", "operon") else "") for m in W) + " |" for g, f in Q.items()) + "\n"
G = [r for r in C.values() if r.get("limit_only") and not r["suite"].startswith("random_")]; assert all("limit_only" in r for r in C.values()), "run limit_guard.py first"
cut("## Right only in a limit", "\n## Is a lead real", """## Right only in a limit: side count
The refit in the grader can push a constant to an extreme where another formula turns into the truth: `sin(0.1 x)` with a huge factor becomes `x`, `log(cos(c x))` becomes `x^2`. Found by the runner of branch breadth.
- **The main count has no guard.** The grade was declared final before this was seen, every flip hits a rival, and no conclusion depends on it.
- **Side count, every method alike** (`audit/limit_guard.py`, `limit_only` and `right_guarded` in `audit_cells.jsonl`): a match must exist with every constant within a factor 10 of its stored value and with its sign. Our versions: """ + str(sum(r["limit_only"] for r in G if r["method"] in ("v2", "v2_new", "combined"))) + """ rows fail. Rows that could not be checked: """ + str(sum(r["guard_unknown"] for r in C.values() if not r["suite"].startswith("random_"))) + """.
- A first version (the refit that was found moves no constant by more than a factor 10) was dropped: it also failed 15 exact truths in which a scale only wandered between two constants.
- For the 360 new laws the guard is part of the main grade from the start (`notes/new_law_test_plan.md`).

| suite | method | right | right with the guard |
|---|---|---|---|
""" + "\n".join(f"| {r['suite']}{'' if r['complete'] else ' (' + str(r['n']) + ' of ' + str(r['n_full']) + ')'} | {r['method']} | {r['right']} | {r['right_guarded']} |" for r in G) + "\n")
cut("## Is a lead real?", "\n## Host speed", T)
open(p, "w").write(t); print("incomplete:", part)
