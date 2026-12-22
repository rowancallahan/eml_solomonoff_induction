import sys, json, pickle, collections as C; sys.path.insert(0, "."); import grid_mae as GM, bench_rand as BR
out = pickle.load(open("mae_gap/gap2.pkl", "rb")); D = {}
for f in ("fair_term_diag", "new_forms_diag", "rand_diag"):
    for r in map(json.loads, open(f"results/{f}.jsonl")):
        k = (r["cell"], *GM.CELL[r["cell"]][r["index"]]) if r["cell"] else ("random", r["suite"], r["seed"]); D[k] = r
for d in out:
    q = D.get(d["k"]); d["diag"] = q and q["rule_key"][:300] == d["v2"][:300] and dict(cls=q["cls"], d_lp=q.get("d_lp"), D=q.get("D"), tk=q.get("truth_key"), nf=q.get("noise_family"), terms=q.get("terms"))
    if d["k"][0] == "random" and not d["diag"]: m = (BR.sim_rand if d["k"][1] == "rand_rand" else BR.rand_classic)(d["k"][2]); d["meta"] = (m["meta"]["noise_family"], m["truth"][:90])
pickle.dump(out, open("mae_gap/gap3.pkl", "wb"))
for d in sorted(out, key=lambda d: (d["k"][0], -(d["ex"][0] - d["ex"][1]))):
    g = d.get("diag") or {}
    print(f"{d['k'][0][:6]}|{str(d['k'][1])[:34]}|{d['k'][2]} in {d['in_'][0]:.3f}/{d['in_'][1]:.3f}{'*' if d['clear_in_'] else ' '}{d['in_'][2][:5]} ex {d['ex'][0]:.3f}/{d['ex'][1]:.3f}{'*' if d['clear_ex'] else ' '}{d['ex'][2][:5]} {'EXACT' if d['exact'] else ''} {d['noise']} {g.get('cls','')} dlp={g.get('d_lp','')} {g.get('D','')} nf={g.get('nf') or d.get('meta','')}\n     v2: {d['v2'][:110]}\n     T : {g.get('tk') or ''} | pk: {list(d['pk'].values())[-1][:120]}")
