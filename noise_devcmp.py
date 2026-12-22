import json, glob, re, collections as C, statistics as S, os
R = "/home/user/eml_solomonoff_induction/results/noise/"
def L(d): return {os.path.basename(f)[:-6]: json.loads(open(f).read().splitlines()[-1]) for f in glob.glob(R + d + "/*.jsonl") if os.path.getsize(f)}
B, P = L("dev_base"), L("dev_ebsnapS"); ids = sorted(set(B) & set(P)); print("paired", len(ids), "of", len(B), len(P))
for gen in ("rand", "classic"):
    I = [i for i in ids if i.startswith(gen)]
    for k in ("rule_strict", "rule_numeric", "strict"):
        print(gen, k, "base", sum(bool(B[i].get(k)) for i in I), "new", sum(bool(P[i].get(k)) for i in I), "of", len(I), "lost", [i for i in I if B[i].get(k) and not P[i].get(k)], "gained", [i for i in I if not B[i].get(k) and P[i].get(k)])
    print(gen, "budget stubs base", sum("status" in B[i] for i in I), "new", sum("status" in P[i] for i in I), "| median secs (both finished)", [S.median(x[i]["rule_secs"] for i in I if B[i].get("rule_secs") and P[i].get("rule_secs")) for x in (B, P)] if any(B[i].get("rule_secs") and P[i].get("rule_secs") for i in I) else None)
    for snr in sorted({str(B[i]["snr"]) for i in I}): J = [i for i in I if str(B[i]["snr"]) == snr]; print("   snr", snr, "n", len(J), "rule_strict base", sum(bool(B[i].get("rule_strict")) for i in J), "new", sum(bool(P[i].get("rule_strict")) for i in J))
# snap audit: SNAP lines (each check call; keep distinct keys per draw), POLISH lines
T = C.Counter(); ex = []
for i in ids:
    f = R + "dev_ebsnapS/" + i + ".jsonl.err"; seen = set()
    for l in open(f) if os.path.exists(f) else ():
        if l.startswith("SNAP ") and P[i].get("rule_key") is not None:
            d = json.loads(l[5:])
            if d["key"][:300] != P[i]["rule_key"] or d["key"] in seen: continue  # the reported (domain-rule) MAP only
            seen.add(d["key"]); snr = str(P[i]["snr"])
            for j, r, v in d["snaps"]:
                r_ = eval("__import__('fractions').Fraction('%s')" % r); kind = "unjudged (structure not exact)" if not d["exact"] else "right" if abs(v - r_) <= 1e-6 * max(1, abs(float(r_))) else "wrong"
                T[snr, kind] += 1; T["all", kind] += 1
                if kind == "wrong": ex.append((i, snr, r, round(v, 4), P[i]["truth"][:80]))
for snr in sorted({k[0] for k in T}): print("snaps snr", snr, {k[1]: v for k, v in T.items() if k[0] == snr})
print("wrong snaps:", *ex, sep="\n  ")
n = C.Counter()
for i in ids:
    n["draws"] += 1; k = P[i].get("rule_key") or ""; n["with a coefficient snap"] += " | " in k; n["tree changed by polish vs base MAP"] += (B[i].get("rule_key") or "").split(" | ")[0] != k.split(" | ")[0]
print(dict(n))
