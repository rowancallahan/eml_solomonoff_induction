"""Table: BMS recovery per equation vs macro grammar and Operon -> notes/fm_bms_table.md (stdout)."""
import json, collections as C
L = lambda f: [json.loads(l) for l in open(f)]
B, M = L("results/fm_bms_classic.jsonl"), L("results/classic_macro.jsonl")
O = [r for r in L("results/fm_classic.jsonl") if r["method"] == "operon"]
b120 = [r for r in B if r["budget"] == 120]; b600 = [r for r in B if r["budget"] == 600]
cnt = lambda R, n: sum(r["recovered"] for r in R if r["target"] == n)
tot = lambda R: sum(r["recovered"] for r in R)
print(f"| equation | BMS 120s /6 | macro /6 | Operon /6 | BMS 120s (.01,s0) | BMS 600s (.01,s0) |\n|---|---|---|---|---|---|")
for n in dict.fromkeys(r["target"] for r in M):
    f = lambda R: next((int(r["recovered"]) for r in R if r["target"] == n and r["noise"] == .01 and r["seed"] == 0), "-")
    print(f"| {n} | {cnt(b120, n)} | {cnt(M, n)} | {cnt(O, n)} | {f(b120)} | {f(b600)} |")
print(f"| **total** | **{tot(b120)}/{len(b120)}** | **{tot(M)}/240** | **{tot(O)}/240** | {tot([r for r in b120 if r['noise']==.01 and r['seed']==0])}/40 | {tot(b600)}/{len(b600)} |")
for lv in (.01, .05): print(f"noise {lv}: BMS {tot([r for r in b120 if r['noise']==lv])}/{len([r for r in b120 if r['noise']==lv])}, macro {tot([r for r in M if r['noise']==lv])}/120, Operon {tot([r for r in O if r['noise']==lv])}/120")
print("median BMS secs", sorted(r["secs"] for r in b120)[len(b120) // 2])
